"""Anomaly sub-scores, learned score fusion and EVT threshold (paper Sec. IV-F..IV-H)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import genextreme
from sklearn.covariance import LedoitWolf

from .data import haversine

MAX_SPEED_KMH = 900.0


def impossibility_score(cur_lat, cur_lon, prev_lat, prev_lon, delta_min, device_changed) -> np.ndarray:
    """s_imp = 0.6 * clip(d_km / (900 * dt_h), 0, 2) + 0.4 * 1[device changed]  (paper Eq. 14)."""
    dt_h = np.maximum(np.asarray(delta_min, dtype=float) / 60.0, 1.0 / 60.0)
    speed_ratio = haversine(cur_lat, cur_lon, prev_lat, prev_lon) / (MAX_SPEED_KMH * dt_h)
    return 0.6 * np.clip(speed_ratio, 0, 2) + 0.4 * np.asarray(device_changed, dtype=float)


def is_impossible_travel(cur_lat, cur_lon, prev_lat, prev_lon, delta_min) -> np.ndarray:
    dt_h = np.maximum(np.asarray(delta_min, dtype=float) / 60.0, 1.0 / 60.0)
    return haversine(cur_lat, cur_lon, prev_lat, prev_lon) / dt_h > MAX_SPEED_KMH


class UserProfiles:
    """Per-user latent Gaussian (mu_u, Sigma_u) estimated from that user's normal training sessions."""

    def __init__(self, shrinkage: str = "ledoit_wolf", eps: float = 1e-3):
        self.shrinkage, self.eps = shrinkage, eps
        self.mu: dict[int, np.ndarray] = {}
        self.prec: dict[int, np.ndarray] = {}

    def fit(self, z: np.ndarray, users: np.ndarray) -> "UserProfiles":
        for u in np.unique(users):
            zu = z[users == u]
            if len(zu) < 2:
                continue
            if self.shrinkage == "ledoit_wolf":
                cov = LedoitWolf().fit(zu).covariance_
            else:
                cov = np.cov(zu.T)
            self.mu[int(u)] = zu.mean(0)
            self.prec[int(u)] = np.linalg.inv(cov + self.eps * np.eye(z.shape[1]))
        return self

    def score(self, z: np.ndarray, users: np.ndarray) -> np.ndarray:
        out = np.zeros(len(z))
        for i, (zi, u) in enumerate(zip(z, users)):
            u = int(u)
            if u in self.mu:
                d = zi - self.mu[u]
                out[i] = float(d @ self.prec[u] @ d)
        return out


def mahalanobis(z: np.ndarray, mu: np.ndarray, cov: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = np.atleast_2d(z) - mu
    prec = np.linalg.inv(cov + eps * np.eye(len(mu)))
    return np.einsum("ij,jk,ik->i", d, prec, d)


class ScoreNormalizer:
    """Monotone map of each raw score to [0, 1): s / (s + q), q = 95th pct of normal validation scores."""

    def fit(self, raw: np.ndarray) -> "ScoreNormalizer":
        self.q = np.maximum(np.percentile(raw, 95, axis=0), 1e-8)
        return self

    def transform(self, raw: np.ndarray) -> np.ndarray:
        raw = np.maximum(raw, 0)
        return raw / (raw + self.q)


class GatingFusion(nn.Module):
    """Three-layer gating MLP with softmax output: w = Softmax(MLP(s)), composite = w . s  (paper Eq. 15)."""

    def __init__(self, n_scores: int = 3, hidden: int = 16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_scores, hidden), nn.GELU(), nn.Linear(hidden, hidden), nn.GELU(),
                                 nn.Linear(hidden, n_scores))

    def weights(self, s: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.mlp(s), dim=-1)

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        return (self.weights(s) * s).sum(-1)


def fit_gate(s: np.ndarray, y: np.ndarray, epochs=300, lr=1e-2, seed=0) -> GatingFusion:
    """Fit the gate by class-balanced BCE on the composite (treated as a probability)."""
    torch.manual_seed(seed)
    gate = GatingFusion(s.shape[1])
    opt = torch.optim.Adam(gate.parameters(), lr=lr)
    st, yt = torch.tensor(s, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    pos_w = (1 - yt.mean()) / yt.mean().clamp(min=1e-6)
    w = torch.where(yt == 1, pos_w, torch.ones_like(yt))
    for _ in range(epochs):
        opt.zero_grad()
        p = gate(st).clamp(1e-6, 1 - 1e-6)
        loss = -(w * (yt * p.log() + (1 - yt) * (1 - p).log())).mean()
        loss.backward()
        opt.step()
    return gate.eval()


@torch.no_grad()
def apply_gate(gate: GatingFusion, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    st = torch.tensor(s, dtype=torch.float32)
    return gate(st).numpy(), gate.weights(st).numpy()


def gev_threshold(normal_scores: np.ndarray, tail_q=0.75, q=0.999) -> float:
    """Fit a GEV to the upper tail of normal scores and return its q-quantile."""
    tail = normal_scores[normal_scores >= np.quantile(normal_scores, tail_q)]
    c, loc, scale = genextreme.fit(tail)
    return float(genextreme.ppf(q, c, loc=loc, scale=scale))
