"""Score test sessions with trained BEAST models and write results/metrics.json + plots.

    python -m beast.evaluate --config configs/paper.yaml [--seeds 42 43] [--no-baselines] [--ablation]

Protocol (per seed):
  * data regenerated from the seed; per-user chronological split train/val/test
  * reconstruction + Mahalanobis (profiles from train normals) + impossibility sub-scores
  * sub-scores normalised to [0,1) with statistics of val normals
  * gating network fitted on the labelled val split (never on test)
  * GEV threshold fitted to val-normal composite scores
  * all metrics on the test split only
"""
from __future__ import annotations

import argparse
import json
import platform
from datetime import date
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from .config import ROOT, load_config
from .data import ATTACK_TYPES, Sessions, simulate_from_config
from .model import BEAST, reconstruction_per_sample
from .scoring import (ScoreNormalizer, UserProfiles, apply_gate, fit_gate, gev_threshold,
                      impossibility_score)
from .train import MODEL_DIR, ModalityScalers, batches, forward, set_seed

RESULTS = ROOT / "results"
OUTPUTS = ROOT / "outputs"
SCORE_NAMES = ["reconstruction", "mahalanobis", "impossibility", "composite_fixed", "composite_learned"]


@torch.no_grad()
def encode_all(model: BEAST, t: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    rec, mu, alpha = [], [], []
    for b in batches(t, 2048, False):
        out = forward(model, b)
        rec.append(reconstruction_per_sample(out, b["dev"], b["geo"], b["tmp"], b["net"], b["act"]).numpy())
        mu.append(out["mu"].numpy())
        alpha.append(out["alpha"].numpy())
    return np.concatenate(rec), np.concatenate(mu), np.concatenate(alpha)


def auroc_ap(y, s) -> dict:
    return dict(auroc=float(roc_auc_score(y, s)), ap=float(average_precision_score(y, s)))


def metric_block(y: np.ndarray, atype: np.ndarray, s: np.ndarray) -> dict:
    out = dict(overall=auroc_ap(y, s), per_attack={})
    normal = y == 0
    for a in ATTACK_TYPES:
        m = normal | (atype == a)
        if (atype[m] == a).any():
            out["per_attack"][a] = auroc_ap((atype[m] == a).astype(int), s[m])
    return out


def flat_features(s: Sessions) -> np.ndarray:
    return np.concatenate([s.dev, s.geo, s.tmp, s.net], axis=1)  # 34-d, as given to the baselines


def run_baselines(train: Sessions, test: Sessions, seed: int) -> dict:
    sc = StandardScaler().fit(flat_features(train))
    xtr, xte = sc.transform(flat_features(train)), sc.transform(flat_features(test))
    y, at = test.label, test.meta.attack_type.to_numpy()
    res = {}
    iso = IsolationForest(n_estimators=200, contamination=0.05, random_state=seed).fit(xtr)
    res["isolation_forest"] = metric_block(y, at, -iso.score_samples(xte))
    lof = LocalOutlierFactor(n_neighbors=20, novelty=True).fit(xtr)
    res["lof"] = metric_block(y, at, -lof.score_samples(xte))
    oc = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale").fit(xtr)
    res["ocsvm"] = metric_block(y, at, -oc.score_samples(xte))
    return res


def evaluate_seed(cfg: dict, seed: int, baselines: bool, tag: str = "") -> tuple[dict, dict]:
    set_seed(seed)
    ckpt = torch.load(MODEL_DIR / f"beast_{tag}seed{seed}.pt", weights_only=False)
    model = BEAST.from_config(cfg)
    model.load_state_dict(ckpt["state"])
    scalers = ModalityScalers.from_state(ckpt["scalers"])

    data = simulate_from_config(cfg, seed)
    meta = data.meta
    split, y, users, atype = meta.split.to_numpy(), data.label, meta.user.to_numpy(), meta.attack_type.to_numpy()

    rec, mu, alpha = encode_all(model, scalers.tensors(data))
    tr_norm = (split == "train") & (y == 0)
    profiles = UserProfiles(cfg["scoring"]["cov_shrinkage"]).fit(mu[tr_norm], users[tr_norm])
    mah = profiles.score(mu, users)

    # Device change relative to the devices the user used in normal training sessions.
    known = meta[tr_norm].groupby("user").device.agg(set).to_dict()
    dev_changed = np.array([d not in known.get(u, set()) for u, d in zip(users, meta.device)])
    imp = impossibility_score(meta.lat, meta.lon, meta.prev_lat, meta.prev_lon, meta.delta_min, dev_changed)

    raw = np.stack([rec, mah, imp], axis=1)
    val, test = split == "val", split == "test"
    norm = ScoreNormalizer().fit(raw[val & (y == 0)])
    s = norm.transform(raw)
    fixed = s @ np.array([0.5, 0.3, 0.2])  # the hand-set weights of the original notebook, for reference
    sc = cfg["scoring"]
    gate = fit_gate(s[val], y[val], sc["gate_epochs"], sc["gate_lr"], seed)
    learned, gate_w = apply_gate(gate, s)

    tau = gev_threshold(learned[val & (y == 0)], sc["gev_tail_quantile"], sc["gev_threshold_quantile"])
    pred = learned[test] > tau
    yt = y[test]

    scores = dict(reconstruction=rec, mahalanobis=mah, impossibility=imp, composite_fixed=fixed, composite_learned=learned)
    result = dict(
        seed=seed, n_params=ckpt["n_params"], epochs_run=len(ckpt["history"]),
        n_test=int(test.sum()), n_test_anomalies=int(yt.sum()),
        scores={k: metric_block(yt, atype[test], v[test]) for k, v in scores.items()},
        evt=dict(threshold=tau, test_false_positive_rate=float(pred[yt == 0].mean()),
                 test_recall=float(pred[yt == 1].mean()),
                 val_false_positive_rate=float((learned[val & (y == 0)] > tau).mean())),
        attention_by_type={t: dict(zip(model.modality_names, alpha[test & (atype == t)].mean(0).round(4).tolist()))
                           for t in ["none", *ATTACK_TYPES]},
        gate_weights_mean={t: gate_w[test & (atype == t)].mean(0).round(4).tolist() for t in ["none", *ATTACK_TYPES]},
    )
    if baselines:
        result["baselines"] = run_baselines(data.subset(tr_norm), data.subset(test), seed)
    arrays = dict(y=yt, atype=atype[test], alpha=alpha[test], net_req=data.net[test, 0], tau=tau,
                  modalities=model.modality_names, history=ckpt["history"],
                  **{k: v[test] for k, v in scores.items()})
    return result, arrays


def _collect(per_seed: list[dict], getter) -> dict:
    vals = np.array([getter(r) for r in per_seed])
    return dict(mean=round(float(vals.mean()), 4), std=round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4),
                values=[round(float(v), 4) for v in vals])


def aggregate(per_seed: list[dict]) -> dict:
    agg = {"scores": {}, "baselines": {}}
    for name in SCORE_NAMES:
        agg["scores"][name] = {
            "auroc": _collect(per_seed, lambda r: r["scores"][name]["overall"]["auroc"]),
            "ap": _collect(per_seed, lambda r: r["scores"][name]["overall"]["ap"]),
            "per_attack_auroc": {a: _collect(per_seed, lambda r: r["scores"][name]["per_attack"][a]["auroc"])
                                 for a in ATTACK_TYPES},
        }
    for b in per_seed[0].get("baselines", {}):
        agg["baselines"][b] = {
            "auroc": _collect(per_seed, lambda r: r["baselines"][b]["overall"]["auroc"]),
            "ap": _collect(per_seed, lambda r: r["baselines"][b]["overall"]["ap"]),
            "per_attack_auroc": {a: _collect(per_seed, lambda r: r["baselines"][b]["per_attack"][a]["auroc"])
                                 for a in ATTACK_TYPES},
        }
    agg["evt"] = {k: _collect(per_seed, lambda r: r["evt"][k]) for k in per_seed[0]["evt"]}
    return agg


def make_plots(a: dict, out: Path, suffix: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    out.mkdir(parents=True, exist_ok=True)
    y = a["y"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for k in SCORE_NAMES:
        fpr, tpr, _ = roc_curve(y, a[k]); p, r, _ = precision_recall_curve(y, a[k])
        ax[0].plot(fpr, tpr, label=f"{k} ({roc_auc_score(y, a[k]):.3f})")
        ax[1].plot(r, p, label=f"{k} ({average_precision_score(y, a[k]):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set(xlabel="FPR", ylabel="TPR", title="ROC (test split)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision-Recall (test split)")
    for x in ax: x.legend(fontsize=8); x.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / f"roc_pr{suffix}.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4))
    w = 0.16
    for i, k in enumerate(SCORE_NAMES):
        vals = []
        for t in ATTACK_TYPES:
            m = (a["atype"] == "none") | (a["atype"] == t)
            vals.append(roc_auc_score(a["atype"][m] == t, a[k][m]))
        ax.bar(np.arange(len(ATTACK_TYPES)) + (i - 2) * w, vals, w, label=k)
    ax.set_xticks(range(len(ATTACK_TYPES)), ATTACK_TYPES, rotation=20); ax.set_ylim(0, 1.05)
    ax.axhline(0.5, color="k", ls=":", lw=1); ax.set_ylabel("AUROC"); ax.set_title("Per-attack AUROC (test split)")
    ax.legend(fontsize=8, ncol=3); fig.tight_layout(); fig.savefig(out / f"per_attack_auroc{suffix}.png", dpi=130); plt.close(fig)

    types = ["none", *ATTACK_TYPES]
    mat = np.array([a["alpha"][a["atype"] == t].mean(0) for t in types])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(a["modalities"])), a["modalities"]); ax.set_yticks(range(len(types)), types)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im); ax.set_title("Mean cross-modal attention weight by session type")
    fig.tight_layout(); fig.savefig(out / f"attention_weights{suffix}.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 1, 60)
    ax.hist(a["composite_learned"][y == 0], bins, alpha=.6, density=True, label="normal")
    ax.hist(a["composite_learned"][y == 1], bins, alpha=.6, density=True, label="anomaly")
    ax.axvline(a["tau"], color="r", ls="--", label=f"GEV threshold {a['tau']:.3f}")
    ax.set(xlabel="learned composite score", ylabel="density", title="Composite score distribution (test split)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / f"score_distribution{suffix}.png", dpi=130); plt.close(fig)

    if a["history"]:
        h = a["history"]
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot([r["epoch"] for r in h], [r["train_loss"] for r in h], label="train")
        ax.plot([r["epoch"] for r in h], [r["val_loss"] for r in h], label="val (normal)")
        ax.set(xlabel="epoch", ylabel="loss", title="Training loss"); ax.legend(); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / f"training_loss{suffix}.png", dpi=130); plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--ablation", action="store_true", help="also evaluate models trained with --no-network")
    ap.add_argument("--out", default=str(RESULTS / "metrics.json"))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    seeds = args.seeds or cfg["seeds"]

    per_seed, first = [], None
    for seed in seeds:
        r, arrays = evaluate_seed(cfg, seed, not args.no_baselines)
        per_seed.append(r)
        first = first or arrays
        print(f"seed {seed}: composite_learned AUROC {r['scores']['composite_learned']['overall']['auroc']:.4f} "
              f"AP {r['scores']['composite_learned']['overall']['ap']:.4f}")
    report = dict(
        description="BEAST on the synthetic simulate_users_4d benchmark (NOT real data). Test split only.",
        date=str(date.today()), machine=f"{platform.platform()} / {platform.processor() or platform.machine()} / CPU",
        torch=torch.__version__, config=cfg, seeds=seeds, aggregate=aggregate(per_seed), per_seed=per_seed,
    )
    if args.ablation:
        abl_cfg = json.loads(json.dumps(cfg)); abl_cfg["model"]["use_network"] = False
        abl = [evaluate_seed(abl_cfg, s, False, tag="nonet_")[0] for s in seeds]
        report["ablation_no_network"] = dict(aggregate=aggregate(abl), per_seed=abl)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    make_plots(first, OUTPUTS)
    print(f"wrote {args.out} and plots in {OUTPUTS}")


if __name__ == "__main__":
    main()
