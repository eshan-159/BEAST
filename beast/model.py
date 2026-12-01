"""BEAST variational autoencoder (paper Sec. IV)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DIM_DEVICE, DIM_GEO, DIM_NETWORK, DIM_TEMPORAL
from .encoders import NUM_ACTIONS, BehaviorEncoder, CrossModalAttention, MLPEncoder, TemporalEncoder

MODALITIES = ["device", "geo", "temporal", "network", "behavior"]


class BEAST(nn.Module):
    def __init__(self, modal_dim=48, hidden_dim=128, latent_dim=64, lstm_hidden=32, action_emb=32,
                 seq_len=16, use_network=True):
        super().__init__()
        self.use_network = use_network
        self.seq_len = seq_len
        self.dev_enc = MLPEncoder(DIM_DEVICE, modal_dim)
        self.geo_enc = MLPEncoder(DIM_GEO, modal_dim)
        self.tmp_enc = TemporalEncoder(modal_dim, lstm_hidden)
        self.net_enc = MLPEncoder(DIM_NETWORK, modal_dim) if use_network else None
        self.beh_enc = BehaviorEncoder(modal_dim, action_emb, seq_len)
        self.fusion = CrossModalAttention(modal_dim, hidden_dim)
        self.mu = nn.Linear(hidden_dim, latent_dim)
        self.logvar = nn.Linear(hidden_dim, latent_dim)
        self.dec = nn.Sequential(nn.Linear(latent_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(),
                                 nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.h_dev = nn.Linear(hidden_dim, DIM_DEVICE)
        self.h_geo = nn.Linear(hidden_dim, DIM_GEO)
        self.h_tmp = nn.Linear(hidden_dim, DIM_TEMPORAL)
        self.h_net = nn.Linear(hidden_dim, DIM_NETWORK) if use_network else None
        self.h_beh = nn.Linear(hidden_dim, NUM_ACTIONS * seq_len)

    @classmethod
    def from_config(cls, cfg: dict) -> "BEAST":
        m = cfg["model"]
        return cls(m["modal_dim"], m["hidden_dim"], m["latent_dim"], m["lstm_hidden"], m["action_emb"],
                   cfg["data"]["action_len"], m.get("use_network", True))

    @property
    def modality_names(self) -> list[str]:
        return [m for m in MODALITIES if self.use_network or m != "network"]

    def encode(self, dev, geo, tmp, net, hist, act):
        parts = [self.dev_enc(dev), self.geo_enc(geo), self.tmp_enc(tmp, hist)]
        if self.use_network:
            parts.append(self.net_enc(net))
        parts.append(self.beh_enc(act))
        h, alpha = self.fusion(parts)
        return self.mu(h), self.logvar(h).clamp(-10, 4), alpha

    def forward(self, dev, geo, tmp, net, hist, act):
        mu, logvar, alpha = self.encode(dev, geo, tmp, net, hist, act)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        h = self.dec(z)
        out = dict(mu=mu, logvar=logvar, z=z, alpha=alpha,
                   dev=self.h_dev(h), geo=self.h_geo(h), tmp=self.h_tmp(h),
                   beh=self.h_beh(h).view(-1, self.seq_len, NUM_ACTIONS))
        if self.use_network:
            out["net"] = self.h_net(h)
        return out


def reconstruction_per_sample(out: dict, dev, geo, tmp, net, act) -> torch.Tensor:
    """Sum of squared errors over continuous modalities + mean CE over non-pad actions, per sample."""
    err = ((out["dev"] - dev) ** 2).sum(1) + ((out["geo"] - geo) ** 2).sum(1) + ((out["tmp"] - tmp) ** 2).sum(1)
    if "net" in out:
        err = err + ((out["net"] - net) ** 2).sum(1)
    B, L, V = out["beh"].shape
    ce = F.cross_entropy(out["beh"].reshape(B * L, V), act.reshape(B * L), ignore_index=0, reduction="none").view(B, L)
    n = (act != 0).sum(1).clamp(min=1)
    return err + ce.sum(1) / n


def kl_per_sample(mu, logvar) -> torch.Tensor:
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)


def info_nce_same_user(z: torch.Tensor, users: torch.Tensor, tau: float = 0.07) -> torch.Tensor:
    """InfoNCE over same-user pairs in the batch (paper Eq. 12). Returns 0 if no pairs."""
    zn = F.normalize(z, dim=1)
    sim = zn @ zn.t() / tau
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    pos = (users.unsqueeze(0) == users.unsqueeze(1)) & ~eye
    if not pos.any():
        return z.new_zeros(())
    log_prob = sim - torch.logsumexp(sim.masked_fill(eye, float("-inf")), dim=1, keepdim=True)
    return -log_prob[pos].mean()


def beast_loss(out, batch, beta, lambda_con, tau):
    rec = reconstruction_per_sample(out, batch["dev"], batch["geo"], batch["tmp"], batch["net"], batch["act"]).mean()
    kl = kl_per_sample(out["mu"], out["logvar"]).mean()
    con = info_nce_same_user(out["z"], batch["user"], tau) if lambda_con > 0 else rec.new_zeros(())
    return rec + beta * kl + lambda_con * con, dict(rec=rec.item(), kl=kl.item(), con=float(con.detach()))
