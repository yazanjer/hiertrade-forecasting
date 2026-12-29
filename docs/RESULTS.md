# F-II results (HierTradeNet, T05-02)

Every number below comes from `src/hiertradenet/final_test.py` at commit 0a9e3cb (locked design, pilot log "Design lock"),
base forecasts r/f2-base-{bt,val,test} (commit cffa208) and r/f2-base-test2 (commit 47ed20a),
panel r/f2-panel. Outputs: experiments/final/. Forecasts are deterministic (no seeds). Each test year was scored once, 2026-12-18 ~16:50 UTC.
Validation (2023) numbers: pilot log.

## Point accuracy, mean MASE over nodes

| Method | 2024 national | partner | bottom | all | median | 2025 national | partner | bottom | all | median |
|---|---|---|---|---|---|---|---|---|---|---|
| Base-FM (paper-1 hybrid, reference) | 0.4342 | 0.8355 | 1.2128 | 1.1713 | 0.7901 | 0.3461 | 0.7469 | 1.1870 | 1.1369 | 0.7799 |
| Chronos-2 alone | 0.5101 | 0.8565 | 1.1008 | 1.0733 | 0.7772 | 0.3655 | 0.7444 | 1.0663 | **1.0289** | 0.7337 |
| AutoETS | 0.4834 | 0.8752 | 1.1579 | 1.1262 | 0.8360 | 0.3979 | 0.8450 | 1.1986 | 1.1573 | 0.8205 |
| AutoARIMA | 0.3854 | 0.8927 | 1.7556 | 1.6640 | 0.8731 | 0.4176 | 0.7915 | 1.5964 | 1.5080 | 0.8417 |
| Seasonal naive | 0.4255 | 1.0251 | 1.3809 | 1.3401 | 1.0034 | 0.5090 | 0.9071 | 1.3353 | 1.2865 | 0.9273 |
| R2-a learned per-level mix | 0.3854 | 0.8337 | 1.0853 | 1.0563 | 0.7786 | 0.4099 | 0.7484 | 1.0750 | 1.0375 | 0.7582 |
| **R2-c mix + anchored WLS-mase (main, coherent)** | **0.3749** | 0.8340 | 1.0854 | **1.0563** | 0.7732 | 0.3699 | 0.7170 | 1.0890 | 1.0466 | 0.7851 |
| R2-a + WLS-mase kappa = 1 (ablation) | 0.4714 | 0.8649 | 1.0826 | 1.0574 | 0.7833 | 0.3874 | 0.7160 | 1.0797 | 1.0383 | 0.7540 |

Nodes: 256 (2024), 227 (2025; China's 29 nodes dropped, no 2025 reports). Tuned on the previous year: 2024 weights national ARIMA 1.0, partner/bottom Chronos 0.7 / ETS 0.2 / SNaive 0.1, kappa 0.1; 2025 national ARIMA 0.7 / SNaive 0.3, partner 0.2/0.4/0.2/0.2, bottom 0.6/0.3/0/0.1, kappa 0.3 (experiments/final/final_info_*.json).

## Tests vs Base-FM (experiments/final/final_stats_*.csv)

| | 2024 R2-c | 2024 R2-a | 2025 R2-c | 2025 R2-a |
|---|---|---|---|---|
| change in mean MASE | -9.82 % | -9.82 % | -7.94 % | -8.74 % |
| node-bootstrap 95 % CI of difference | [-0.338, +0.004] | [-0.335, +0.002] | [-0.296, +0.019] | [-0.303, +0.009] |
| nodes better | 136/256 | 128/256 | 110/227 | 114/227 |
| Wilcoxon p (Holm) | 0.46 | 0.46 | 1.0 | 0.85 |
| DM h=1 p (Holm) | 0.13 | 0.11 | 0.87 | 1.0 |
| DM h=3 p (Holm) | **0.0067** | **0.002** | 0.51 | 0.51 |

Reading: the gain over the paper-1 hybrid is in the mean (driven by AutoARIMA failures on bottom series at long horizons, MASE_h12 1.75 -> 1.14 in 2024), not in the median node; it is significant only for 3-step-ahead aggregate loss in 2024. Chronos-2 alone is the most accurate single method in 2025 (1.0289 vs R2-c 1.0466). Coherence error of R2-c is zero by construction.

## Intervals (experiments/final/final_conformal_*.csv), all nodes

| | 2024 cov 80 / 95 | median scaled width 80 / 95 | median scaled Winkler 80 / 95 | 2025 cov 80 / 95 | width | Winkler |
|---|---|---|---|---|---|---|
| Base-FM native q0.1-q0.9 | 0.902 / - | 3.72 / - | 4.43 / - | 0.872 / - | 3.94 / - | 4.91 / - |
| Base-FM conformal level_h_norm | 0.834 / 0.965 | 3.45 / 7.34 | 4.34 / 7.87 | 0.788 / 0.942 | 3.30 / 7.35 | 4.62 / 8.13 |
| R2-c conformal level_h_norm | 0.839 / 0.972 | 3.59 / 7.96 | 4.45 / 8.33 | 0.797 / 0.953 | 3.48 / 7.42 | 4.57 / 8.07 |

## Robust summaries (added after the test, descriptive; `src/hiertradenet/robust_summary.py`, experiments/final/robust_summary.csv)

The mean-MASE gains above are dominated by ONE node, SA_X_HS74 (Saudi exports of copper to Iraq), where Base-FM has MASE 29.9 (2024) and 24.2 (2025) because its AutoARIMA member diverged; every method that down-weights AutoARIMA on bottoms removes that error. Without that node, and with the geometric mean of per-node MASE ratios (AvgRelMAE):

| | mean excl. SA_X_HS74 (method vs Base-FM) | median | GM ratio, nodes with MASE >= 0.1 [95 % CI] | GM ratio, all nodes [95 % CI] |
|---|---|---|---|---|
| 2023 R2-c | 1.0392 vs 1.0460 (-0.65 %) | 0.7243 vs 0.7527 | 0.997 [0.978, 1.019] | 1.120 [1.041, 1.228] |
| 2024 R2-c | 1.0506 vs 1.0589 (-0.78 %) | 0.7732 vs 0.7901 | 0.996 [0.964, 1.026] | 1.100 [1.031, 1.180] |
| 2025 R2-c | 1.0410 vs 1.0347 (+0.61 %) | 0.7851 vs 0.7799 | 1.007 [0.974, 1.034] | 1.129 [1.024, 1.291] |
| 2024 R2-a | 1.0501 vs 1.0589 | 0.7786 | 0.985 [0.958, 1.008] | 1.006 |
| 2025 R2-a | 1.0325 vs 1.0347 | 0.7582 | 0.988 [0.959, 1.008] | 1.029 |
| 2024 Chronos-2 | 1.0676 vs 1.0589 | 0.7772 | 0.996 [0.968, 1.019] | 0.997 |
| 2025 Chronos-2 | 1.0233 vs 1.0347 | 0.7337 | 0.980 [0.952, 1.003] | 0.976 |

Reading: on ordinary nodes the coherent model is as accurate as the paper-1 hybrid (ratio CI covers 1 in every year); the reported 8-10 % mean gain is robustness to one diverging member, not a general accuracy gain. The all-node GM ratio of R2-c is above 1 because reconciliation moves small amounts onto near-zero chapter series (e.g. FR_X_HS88 MASE 0.001 -> 0.035): negligible in absolute terms, large in ratio.

## Round 3 (19 Dec 2026): six tuning years + TimesFM, selection year 2023 only — NO-GO
Source: experiments/pilots/f2_r3/r3_val.csv, r3_info_val.json (src/hiertradenet/pilot_round3.py, commit d83d5d1, --cap 3);
base forecasts r/f2-base-b17..b21 (commit aa27907, MIN_HIST=36) and r/f2-tfm-bt, r/f2-tfm-val; deterministic (no seeds).
Base-FM clipped 1.049; unclipped 1.057; Chronos-2 1.048 (GM 0.990 [0.972, 1.007]); TimesFM 1.120 (1.041);
R3-a 1.043 (GM 0.989 [0.975, 1.003], 133/256 better, Wilcoxon p 0.14); R3-b WLS-v 1.055 (1.006); MinT-shrink anchored k=0.1 1.122 (1.085).
Manuscript v2 Table 6.

## Round 4 (19 Dec 2026): fully fine-tuned Chronos-2, second evaluation on 2024/2025 (scored once)
Pilot 2023: experiments/pilots/f2_r4 (see PILOTS.md). Test: commit 07941b4 code, forecasts r/f2-ft-test, r/f2-ft-test2
(5 seeds, full fine-tune lr 1e-6, 1000 steps, bs 256, windows ending at train_end 2023-12 / 2024-12).
Scoring: src/hiertradenet/final_round4.py -> experiments/final_r4/r4final_*.csv/json.
- 2024 (256 nodes): per-seed mean MASE 1.0383 +/- 0.0023 (5 seeds); 5-seed ensemble 1.0303; Base-FM 1.1713; zero-shot 1.0733; R2-c 1.0563.
  Ensemble vs Base-FM: -12.0 % [CI diff -0.364, -0.021], excl. SA_X_HS74 1.023 vs 1.059, GM 0.958 [0.931, 0.982], 154/256 better, Wilcoxon Holm 3e-4, DM h1/h3 Holm 0.002/<1e-4.
  vs zero-shot: -4.0 %, GM 0.963 [0.940, 0.985], Wilcoxon Holm 5e-4. R4-c (anchored WLS, kappa 0.3 from 2023 FT): 1.0327; conformal 80/95 % coverage 0.824/0.966, width 3.23/7.16.
- 2025 (227 nodes): per-seed 1.0190 +/- 0.0022; ensemble 1.0129; Base-FM 1.1369; zero-shot 1.0289; R2-c 1.0466.
  Ensemble vs Base-FM: -10.9 %, excl. SA_X_HS74 1.008 vs 1.035, GM 0.972 [0.942, 0.995], 127/227 better, Wilcoxon Holm 0.066, DM h1/h3 Holm 0.002/0.001.
  vs zero-shot: -1.6 %, GM 0.991 [0.973, 1.009], n.s. R4-c (kappa 1.0): 1.0148; conformal coverage 0.792/0.950, width 3.13/7.01.

### Manuscript v3 names (19 Dec)
FT-C2 = "FT (5-seed ensemble)" (c2-ftxl-full, seeds 0-4, r/f2-ft-test, r/f2-ft-test2); FT-C2-R = "R4-c: FT + anchored WLS";
Comb = R2-a; Comb-R = R2-c. All v3 numbers come from experiments/final_r4/r4final_*.csv, experiments/pilots/f2_r4/r4_val.csv,
experiments/final/*, experiments/pilots/f2_r3 (Table 6). Fig. 3/4 rebuilt by make_assets.py with FT_ROOT holding ft_test/ft_test2.
