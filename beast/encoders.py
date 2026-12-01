"""Per-modality encoders and cross-modal attention fusion (paper Sec. IV-B, IV-C)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import DIM_DEVICE, DIM_GEO, DIM_NETWORK, DIM_TEMPORAL, ACTION_VOCAB

NUM_ACTIONS = len(ACTION_VOCAB)  # 15 (id 0 = pad)


class MLPEncoder(nn.Module):
    """Two-layer MLP with LayerNorm + GELU (device, geographic, network)."""

    def __init__(self, in_dim: int, out_dim: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, out_dim), nn.LayerNorm(out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TemporalEncoder(nn.Module):
    """2-layer LSTM over the 8-step history, concatenated with an MLP of the point features."""

    def __init__(self, out_dim: int, lstm_hidden: int = 32):
        super().__init__()
        self.lstm = nn.LSTM(DIM_TEMPORAL, lstm_hidden, num_layers=2, batch_first=True)
        self.point = nn.Sequential(nn.Linear(DIM_TEMPORAL, 16), nn.LayerNorm(16), nn.GELU())
        self.proj = nn.Sequential(nn.Linear(lstm_hidden + 16, out_dim), nn.LayerNorm(out_dim))

    def forward(self, t: torch.Tensor, hist: torch.Tensor) -> torch.Tensor:
        _, (h, _) = self.lstm(hist)
        return self.proj(torch.cat([h[-1], self.point(t)], dim=-1))


class BehaviorEncoder(nn.Module):
    """Token + positional embeddings, 2-layer Transformer (4 heads, ff 64), masked mean pool."""

    def __init__(self, out_dim: int, emb: int = 32, seq_len: int = 16):
        super().__init__()
        self.tok = nn.Embedding(NUM_ACTIONS, emb, padding_idx=0)
        self.pos = nn.Embedding(seq_len, emb)
        layer = nn.TransformerEncoderLayer(emb, nhead=4, dim_feedforward=64, dropout=0.1,
                                           batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.proj = nn.Sequential(nn.Linear(emb, out_dim), nn.LayerNorm(out_dim))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        L = a.shape[1]
        h = self.tok(a) + self.pos(torch.arange(L, device=a.device)).unsqueeze(0)
        pad = a == 0
        h = self.tf(h, src_key_padding_mask=pad)
        keep = (~pad).float().unsqueeze(-1)
        return self.proj((h * keep).sum(1) / keep.sum(1).clamp(min=1))


class CrossModalAttention(nn.Module):
    """s(h) = w2^T GELU(W1 h + b1); alpha = softmax over modalities; fused = Proj(sum alpha_m h_m)."""

    def __init__(self, modal_dim: int, hidden_dim: int):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(modal_dim, 16), nn.GELU(), nn.Linear(16, 1))
        self.proj = nn.Sequential(nn.Linear(modal_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU())

    def forward(self, modalities: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        m = torch.stack(modalities, dim=1)               # (B, M, d)
        alpha = F.softmax(self.score(m), dim=1)          # (B, M, 1)
        return self.proj((alpha * m).sum(1)), alpha.squeeze(-1)
