"""Robust summaries added after the one-time test (2026-12-18), on the saved per-node results only:
mean MASE without node SA_X_HS74 (single series with an AutoARIMA failure that dominates the mean), and the geometric
mean of per-node MASE ratios vs Base-FM (all nodes, and nodes with both MASE >= 0.1, since near-zero series make the ratio degenerate) (AvgRelMAE, Davydenko and Fildes 2013) with a node-bootstrap 95 % CI."""
import numpy as np, pandas as pd
rng = np.random.default_rng(0); rows = []
SRC = {"val": ("experiments/pilots/f2_r2/r2_per_node_val.csv", {"R2-c (kappa=0.03)": "R2-c", "R2-a": "R2-a"}),
       "test": ("experiments/final/final_per_node_test.csv", {"R2-c": "R2-c", "R2-a": "R2-a", "Q-FM-c2-cov-xl": "Chronos-2"}),
       "test2": ("experiments/final/final_per_node_test2.csv", {"R2-c": "R2-c", "R2-a": "R2-a", "Q-FM-c2-cov-xl": "Chronos-2"})}
for ph, (f, ms) in SRC.items():
    per = pd.read_csv(f); b = per[per.method == "Base-FM"].set_index("unique_id").MASE
    for m, lab in ms.items():
        r = per[per.method == m].set_index("unique_id").MASE.reindex(b.index)
        ok = (r > 0) & (b > 0); lr = np.log(r[ok] / b[ok]).values
        bs = [np.exp(rng.choice(lr, len(lr)).mean()) for _ in range(5000)]
        nz = ok & (b >= 0.1) & (r >= 0.1); lz = np.log(r[nz] / b[nz]).values
        bz = [np.exp(rng.choice(lz, len(lz)).mean()) for _ in range(5000)]
        rows.append({"gm_ratio_nz": float(np.exp(lz.mean())), "gm_nz_lo": float(np.percentile(bz, 2.5)), "gm_nz_hi": float(np.percentile(bz, 97.5)), "n_nz": int(nz.sum()),"phase": ph, "method": lab, "mean": r.mean(), "base_mean": b.mean(),
                     "mean_excl_SA_X_HS74": r.drop("SA_X_HS74").mean(), "base_mean_excl": b.drop("SA_X_HS74").mean(),
                     "median": r.median(), "base_median": b.median(), "gm_ratio": float(np.exp(lr.mean())),
                     "gm_ci_lo": float(np.percentile(bs, 2.5)), "gm_ci_hi": float(np.percentile(bs, 97.5)), "n": int(ok.sum())})
out = pd.DataFrame(rows); out.to_csv("experiments/final/robust_summary.csv", index=False); print(out.round(4).to_string())
