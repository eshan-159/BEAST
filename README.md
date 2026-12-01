# BEAST: Behavioral Anomaly Detection via Cross-Modal Attention Fusion and Learned Score Aggregation

[![tests](https://github.com/eshan-159/BEAST/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/eshan-159/BEAST/actions/workflows/tests.yml)

**Paper:** [BEAST — IIP Series Vol. 6 (2026), DOI 10.58532/nbennurDLIS2B3P1C2](https://www.doi.org/10.58532/nbennurDLIS2B3P1C2) · [chapter page](https://iipseries.org/viewpaper.php?pid=14144)

**Result:** **AUROC 0.985** (± 0.004, AP 0.870) on the synthetic 30,000-session benchmark across 5 seeds. For comparison, the best classical baseline scores AUROC 0.804. Details are in [Results](#results-synthetic-benchmark).

## Publication

Eshan and Saurav Kumar. **"BEAST: Behavioral Anomaly Detection via Cross-Modal Attention Fusion and
Learned Score Aggregation."** In *Deep Learning for Intelligent Systems: Methods, Tools, and Real-World
Solutions*, IIP Series, Vol. 6, pp. 26–43, November 2026. e-ISBN 978-81-6774-812-6.
DOI: [10.58532/nbennurDLIS2B3P1C2](https://www.doi.org/10.58532/nbennurDLIS2B3P1C2) ·
[chapter page](https://iipseries.org/viewpaper.php?pid=14144)

```bibtex
@incollection{eshan2026beast,
  author    = {Eshan and Kumar, Saurav},
  title     = {{BEAST}: Behavioral Anomaly Detection via Cross-Modal Attention Fusion and Learned Score Aggregation},
  booktitle = {Deep Learning for Intelligent Systems: Methods, Tools, and Real-World Solutions},
  series    = {IIP Series},
  volume    = {6},
  pages     = {26--43},
  year      = {2026},
  month     = nov,
  isbn      = {978-81-6774-812-6},
  doi       = {10.58532/nbennurDLIS2B3P1C2}
}
```

This repository is an open implementation of the method, together with a reproducible run on the
paper's **synthetic** benchmark.

## What it does

BEAST scores login sessions for anomalies. Each session is split into five modalities, and each
modality has its own encoder:

```mermaid
graph LR
  D[device 11] --> ED[MLP]
  G[geo 10] --> EG[MLP]
  T[temporal 5 + 8-step history] --> ET[LSTM + MLP]
  N[network 8] --> EN[MLP]
  A[16 action tokens] --> EA[Transformer]
  ED & EG & ET & EN & EA --> F[cross-modal attention<br/>softmax over 5 modalities]
  F --> Z[VAE latent 64]
  Z --> R[reconstruction score]
  Z --> M[per-user Mahalanobis score]
  S[haversine travel speed + device change] --> I[impossibility score]
  R & M & I --> GATE[learned gating network] --> C[composite score] --> E[GEV threshold]
```

- The loss is reconstruction + β·KL (β = 0.5, annealed over 10 epochs) + 0.1·InfoNCE that pulls together sessions from the same user.
- Impossibility = 0.6·clip(km / (900 km/h · Δh), 0, 2) + 0.4·[device not seen in the user's training sessions].
- Sub-scores are mapped to [0, 1). A three-layer softmax gate then learns, per session, how much weight each sub-score gets.
- Benchmark (`beast/data.py`): 500 users × 60 sessions = 30,000 sessions, 5 % anomalies, split evenly over six attacks:
  impossible travel, new device, abnormal time, abnormal session, credential stuffing and bot attack. The last two
  differ from normal sessions only in the network modality.

Code: `beast/data.py` (simulator), `encoders.py`, `model.py`, `scoring.py`, `train.py`, `evaluate.py`,
`configs/paper.yaml`. `beast.ipynb` is a short demo that imports the package.

## How to run

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m beast.train --config configs/paper.yaml      # 5 seeds, CPU is fine (~3 min per seed on an Apple M2)
python -m beast.evaluate --config configs/paper.yaml   # writes results/metrics.json and outputs/*.png
python -m pytest -q                                    # 13 tests
```

For the no-network ablation, run `python -m beast.train --no-network` and then `python -m beast.evaluate --ablation`.
It is implemented but has not been run for the results below.

### Evaluation protocol

Each user's sessions are split by time into train (60 %), validation (15 %) and test (25 %).

- The VAE trains only on **normal train** sessions, and the per-user profiles come from those same sessions.
- The score normaliser, the gating network and the GEV threshold are fit on the **validation** split.
- Every metric below is computed on the **test** split only: 7,500 sessions, about 375 of them anomalies.
- 5 seeds (42–46). Each seed regenerates the data and re-initialises the model.

## Results (synthetic benchmark)

Source: `results/metrics.json`, produced by `python -m beast.evaluate --config configs/paper.yaml` on
2026-12-01 (macOS arm64, Apple M2 CPU, torch 2.15.0, 60 epochs, 5 seeds). Values are mean ± std over the seeds, test split.

| Score | AUROC | AP |
|---|---|---|
| **BEAST composite (learned gate)** | **0.985 ± 0.004** | **0.870 ± 0.011** |
| BEAST composite (fixed 0.5/0.3/0.2) | 0.974 ± 0.002 | 0.800 ± 0.011 |
| BEAST reconstruction | 0.888 ± 0.017 | 0.742 ± 0.033 |
| BEAST Mahalanobis | 0.858 ± 0.005 | 0.454 ± 0.032 |
| BEAST impossibility | 0.686 ± 0.024 | 0.342 ± 0.019 |
| One-Class SVM (34-d flat features) | 0.804 ± 0.012 | 0.552 ± 0.017 |
| LOF (k = 20) | 0.783 ± 0.017 | 0.483 ± 0.016 |
| Isolation Forest (200 trees) | 0.774 ± 0.014 | 0.457 ± 0.012 |

Per-attack AUROC of the learned composite: impossible travel 0.999, new device 0.996,
abnormal time 0.929 ± 0.015, abnormal session 0.983 ± 0.009, credential stuffing 1.000, bot attack 1.000.
`results/metrics.json` has per-attack numbers for every score.

Plots for seed 42 are in `outputs/`: `roc_pr.png`, `per_attack_auroc.png`, `attention_weights.png`,
`score_distribution.png` and `training_loss.png`.

### How this differs from the paper

The paper reports, for a single seed: composite AUROC 1.000 / AP 0.999, and Mahalanobis 0.999 on its own.
This run is lower. The composite gets 0.985 / 0.870 and Mahalanobis gets 0.858. Likely reasons:

- **Stricter evaluation.** Here, only test sessions that come later in each user's timeline are scored.
  The profiles never see them, and nothing is fit on them. Per-user profiles are estimated from about
  36 sessions in 64 dimensions, which makes the Mahalanobis score much noisier.
- **Re-written simulator.** The original simulator code was not available. The network features in
  this version leave bot and credential-stuffing sessions separable in the flat 34-d vector too, so the
  baselines also reach about 1.0 on those two attacks. The paper's baselines failed on them.
- **Smaller model:** 126k parameters against the paper's about 480k. The paper's layer list does not add up to 480k.
- **Learned vs fixed fusion.** Here the learned gate clearly helps: AP 0.870 against 0.800 for the fixed weights.

**The GEV threshold does not work as configured.** The GEV is fitted to the upper quartile of normal
validation composites, and its 99.9th percentile comes out at 1.68 ± 0.11, which is above the
composite's [0, 1) range. As a result, test recall at that threshold is 0 and the false-positive
rate is also 0. Choosing a usable operating point (a lower quantile, or a recall target on
validation) is still to do. The paper reports τ = 0.698.

## Limitations

- **The data is synthetic.** The attacks are built so that each one shows up in a chosen modality, so the
  scores show that the architecture can use that structure. They are not an estimate of accuracy on real logs.
  The model has not been tested on real authentication telemetry.
- The baselines see only the 34 continuous features. BEAST also sees the temporal history and the action sequence.
- Cold start: the Mahalanobis score needs enough sessions per user to be reliable.
- Implementation choices the paper leaves open:
  - the gate is fit with class-balanced BCE on the labelled validation split;
  - sub-score normalisation is s/(s + q95 of normal validation scores);
  - the per-user covariance uses Ledoit–Wolf shrinkage + 1e-3·I.
  See `CLEANUP_PLAN.md`.
- Training was CPU-only. The attention weights are saved in `results/metrics.json`. With this
  simulator they are not flat: bot-attack sessions put more weight on the network modality (0.37,
  against 0.19 for normal sessions, seed 42). The paper reports roughly constant network attention.
