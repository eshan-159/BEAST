# Cleanup plan (branch `cleanup-jtp`)

## What was there
- One 936-line notebook cell with Colab-only paths (`/content/outputs`, `google.colab`).
- 300 users x 100 sessions, 5 attack types (no bot attack), 4 encoders (no network modality,
  no temporal history/LSTM), no contrastive loss, a hand-fixed composite `0.5*rec + 0.3*mah + 0.2*imp`,
  no EVT threshold.
- Evaluation scored *every* session, including the normal training sessions that the model and the
  Mahalanobis profiles were fit on (train/test leakage); one seed; min-max normalisation over the
  evaluated set itself.
- Committed plots from that run (AUROC: reconstruction 0.712, Mahalanobis 0.995, impossibility 0.750,
  composite 0.928 — the composite was worse than Mahalanobis alone). The architecture image showed
  the 4-modality model and those numbers.
- README described the published method but the code did not implement it; no requirements, no tests, `.DS_Store` committed.

## Paper settings (from the published chapter, Sec. III–V)
Read from the chapter PDF/LaTeX the author supplied: 5 modalities (device 11, geo 10, temporal 5 +
8-step history, network 8, 16-token action sequence over 15 actions), d_m = 48, attention MLP
48→16→1, fused 128, latent 64, LSTM hidden 32, Transformer 2 layers / 4 heads / ff 64; loss =
rec + β·KL (β = 0.5, annealed over 10 epochs) + 0.1·InfoNCE (τ = 0.07); AdamW 3e-4, wd 1e-4, cosine
to 1e-5, batch 256, grad clip 1.0, patience 12; 500 users, 30,000 sessions, 5 % anomalies, uniform
over 6 attack types (bot attack and credential stuffing deviate only in the network modality);
impossibility = 0.6·clip(d/(900·Δh), 0, 2) + 0.4·1[device changed]; three-layer softmax gating
network over the three [0,1]-normalised sub-scores; GEV fitted to the upper quartile of normal
validation composites, threshold at the 99.9th percentile.

## What I will do
1. Package `beast/` (data, encoders, model, scoring, train, evaluate) + `configs/paper.yaml` + CLI.
2. Implement the paper's model, loss, scoring, gating fusion and GEV threshold.
3. Per-user chronological split (train 60 % / val 15 % / test 25 %), train on normal train sessions
   only, fit profiles on train normals, fit normaliser/gate/GEV on val, report **test only**.
4. 5 seeds, mean ± std, AUROC and AP per score and per attack type, IF/LOF/OCSVM baselines, and the
   no-network ablation.
5. pytest suite + GitHub Actions; pinned requirements; .gitignore; remove .DS_Store and the stale plots.
6. README with the publication first and only numbers from `results/metrics.json`.

## Choices the paper does not pin down (documented in the README)
- The gate's training objective: fitted with class-balanced BCE on the labelled **validation** split
  (the paper's implementation section says anomalies are used only for evaluation, but a learned gate
  needs labels; it never sees the test split).
- Sub-score normalisation to [0,1]: monotone `s/(s+q95)` with q95 from normal validation sessions.
- Per-user covariance: Ledoit–Wolf shrinkage + 1e-3·I (36 training sessions per user in 64 dims makes
  the raw covariance singular).
- Simulator internals (network feature definitions, the 12 cities, transition table) are written from
  the paper's description; the original `simulate_users_4d` source was not available.
