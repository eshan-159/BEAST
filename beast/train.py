"""Train BEAST on normal sessions only.

    python -m beast.train --config configs/paper.yaml [--seeds 42 43] [--epochs N]
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch

from .config import ROOT, load_config
from .data import Sessions, simulate_from_config
from .model import BEAST, beast_loss

MODEL_DIR = ROOT / "results" / "models"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class ModalityScalers:
    """One standard scaler per continuous modality, fit on normal training sessions only (Eq. 2)."""

    def fit(self, s: Sessions) -> "ModalityScalers":
        self.stats = {k: (getattr(s, k).mean(0), getattr(s, k).std(0) + 1e-6) for k in ("dev", "geo", "tmp", "net")}
        return self

    def tensors(self, s: Sessions) -> dict[str, torch.Tensor]:
        out = {}
        for k in ("dev", "geo", "tmp", "net"):
            mu, sd = self.stats[k]
            out[k] = torch.tensor((getattr(s, k) - mu) / sd, dtype=torch.float32)
        mu, sd = self.stats["tmp"]
        hist = (s.hist - mu) / sd
        hist[(s.hist == 0).all(-1)] = 0.0  # keep padded steps at zero
        out["hist"] = torch.tensor(hist, dtype=torch.float32)
        out["act"] = torch.tensor(s.act, dtype=torch.long)
        out["user"] = torch.tensor(s.meta.user.to_numpy(), dtype=torch.long)
        return out

    def state(self) -> dict:
        return {k: (v[0].tolist(), v[1].tolist()) for k, v in self.stats.items()}

    @classmethod
    def from_state(cls, st: dict) -> "ModalityScalers":
        obj = cls()
        obj.stats = {k: (np.array(v[0], np.float32), np.array(v[1], np.float32)) for k, v in st.items()}
        return obj


def batches(t: dict[str, torch.Tensor], batch_size: int, shuffle: bool, gen: torch.Generator | None = None):
    n = len(t["act"])
    idx = torch.randperm(n, generator=gen) if shuffle else torch.arange(n)
    for i in range(0, n, batch_size):
        j = idx[i:i + batch_size]
        yield {k: v[j] for k, v in t.items()}


def forward(model, b):
    return model(b["dev"], b["geo"], b["tmp"], b["net"], b["hist"], b["act"])


def train_one(cfg: dict, seed: int, log=print) -> dict:
    set_seed(seed)
    data = simulate_from_config(cfg, seed)
    split = data.meta.split.to_numpy()
    normal = data.label == 0
    tr, va = data.subset((split == "train") & normal), data.subset((split == "val") & normal)
    scalers = ModalityScalers().fit(tr)
    t_tr, t_va = scalers.tensors(tr), scalers.tensors(va)

    tc = cfg["train"]
    model = BEAST.from_config(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tc["epochs"], eta_min=tc["eta_min"])
    gen = torch.Generator().manual_seed(seed)

    best, best_state, bad, history = float("inf"), None, 0, []
    for ep in range(1, tc["epochs"] + 1):
        beta = tc["beta_kl"] * min(1.0, ep / max(1, tc["kl_anneal_epochs"]))
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for b in batches(t_tr, tc["batch_size"], True, gen):
            opt.zero_grad()
            loss, _ = beast_loss(forward(model, b), b, beta, tc["lambda_con"], tc["tau"])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"])
            opt.step()
            tot += loss.item() * len(b["act"]); n += len(b["act"])
        sched.step()

        model.eval()
        with torch.no_grad():
            vl, vn = 0.0, 0
            for b in batches(t_va, 1024, False):
                loss, _ = beast_loss(forward(model, b), b, beta, tc["lambda_con"], tc["tau"])
                vl += loss.item() * len(b["act"]); vn += len(b["act"])
        vl /= vn
        history.append(dict(epoch=ep, beta=beta, train_loss=tot / n, val_loss=vl, seconds=time.time() - t0))
        if ep == 1 or ep % 5 == 0:
            log(f"  seed {seed} epoch {ep:3d}  train {tot / n:.4f}  val {vl:.4f}  ({time.time() - t0:.1f}s)")
        if vl < best - 1e-4:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tc["patience"]:
                log(f"  seed {seed} early stop at epoch {ep}")
                break

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR / f"beast_{'nonet_' if not cfg['model'].get('use_network', True) else ''}seed{seed}.pt"
    torch.save(dict(state=best_state, scalers=scalers.state(), history=history, seed=seed,
                    n_params=sum(p.numel() for p in model.parameters())), path)
    return dict(path=str(path), best_val=best, epochs_run=len(history))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--epochs", type=int, help="override train.epochs")
    ap.add_argument("--no-network", action="store_true", help="ablation: drop the network modality")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    if args.epochs:
        cfg["train"]["epochs"] = args.epochs
    if args.no_network:
        cfg["model"]["use_network"] = False
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for seed in args.seeds or cfg["seeds"]:
        t0 = time.time()
        info = train_one(cfg, seed)
        print(json.dumps({**info, "minutes": round((time.time() - t0) / 60, 2)}))


if __name__ == "__main__":
    main()
