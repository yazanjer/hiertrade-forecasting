"""Round 4 second evaluation on 2024/2025 (pilot log, 'F-II round 4'): fully fine-tuned Chronos-2 (5 seeds),
its coherent version (anchored WLS-mase, kappa chosen on the previous year's fine-tuned forecasts) and conformal intervals.

usage: PYTHONPATH=src python3 -m hiertradenet.final_round4 --base /tmp/fb2 --ft-root /tmp --panel /tmp/f2panel --out experiments/final_r4 --phase test
(fine-tuned forecasts in <ft-root>/ft_<phase>/fc_<phase>_c2-ftxl-full-s<k>.parquet)
"""
import argparse, glob, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from trackf.eval.protocol import metrics, seasonal_scale
from hiertradenet import hier, conformal
from hiertradenet.pilot_round2 import KAPPAS, load, level_of, combine, g_kappa, score, REF_W
from hiertradenet.pilot_round3 import boot_gm
from hiertradenet.final_test import dm_hln, holm

ROOT = Path(__file__).resolve().parents[2]
KEY = ["unique_id", "ds", "origin", "h"]
PREV = {"test": "val", "test2": "test"}
CAL = {"test": ["val"], "test2": ["val", "test"]}     # years with fine-tuned forecasts (no 2022 fine-tune exists)
LV = ("national", "partner", "bottom")
VAR = "c2-ftxl-full"


def ft_seeds(root, ph):
    fs = sorted(glob.glob(str(Path(root) / f"ft_{ph}" / f"fc_{ph}_{VAR}-s*.parquet")))
    return [pd.read_parquet(f)[KEY + ["yhat"]] for f in fs]


def ensemble(fcs):
    d = pd.concat(fcs); return d.groupby(KEY, as_index=False).yhat.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--ft-root", required=True); ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--phase", required=True, choices=["test", "test2"])
    a = ap.parse_args(); ph = a.phase
    P = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"]
    panel = pd.read_parquet(Path(a.panel) / "panel.parquet"); meta = pd.read_csv(Path(a.panel) / "panel_meta.csv")
    seeds = ft_seeds(a.ft_root, ph); ft = ensemble(seeds)
    Fc = load(a.base, ph)
    idset = set(Fc.unique_id) & set(ft.unique_id)
    meta = meta[meta.unique_id.isin(idset)]; ids, bottom, S = hier.structure(meta); lv = level_of(ids); idset = set(ids)
    Fc = Fc[Fc.unique_id.isin(idset)].reset_index(drop=True); ft = ft[ft.unique_id.isin(idset)]
    # kappa on the previous year's fine-tuned forecasts
    pv = PREV[ph]; ftp = ensemble(ft_seeds(a.ft_root, pv)); ftp = ftp[ftp.unique_id.isin(idset)]
    scp = seasonal_scale(panel, P[pv]["train_end"]).reindex(ids).fillna(1.0).clip(lower=1.0).values
    kt = {k: score(hier.reconcile(ftp, ids, S, g_kappa(S, scp, ids, k))[0], panel, P[pv], ids, lv)[0]["all"] for k in KAPPAS}
    kappa = min(kt, key=kt.get)
    fcs = {"Base-FM": combine(Fc, {l: REF_W for l in LV}, lv),
           "Chronos-2 zero-shot": Fc[KEY + ["Q-FM-c2-cov-xl"]].rename(columns={"Q-FM-c2-cov-xl": "yhat"}),
           "R2-c": pd.read_parquet(ROOT / "experiments/final" / f"fc_R2-c_{ph}.parquet")[KEY + ["yhat"]],
           "FT (5-seed ensemble)": ft,
           "R4-c: FT + anchored WLS": hier.reconcile(ft, ids, S, g_kappa(S, scp, ids, kappa))[0]}
    fcs["R2-c"] = fcs["R2-c"][fcs["R2-c"].unique_id.isin(idset)]
    rows, pers = [], {}
    for k, fc in fcs.items():
        r, per = score(fc, panel, P[ph], ids, lv); r["method"] = k; rows.append(r); pers[k] = per.set_index("unique_id").MASE
    seed_means = [score(s[s.unique_id.isin(idset)], panel, P[ph], ids, lv)[0]["all"] for s in seeds]
    base = pers["Base-FM"]
    scl = seasonal_scale(panel, P[ph]["train_end"]); act = panel.set_index(["unique_id", "ds"]).y
    def case_loss(fc, h):
        d = fc[fc.h == h].copy(); d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
        d["l"] = (d.y - d.yhat).abs() / scl.reindex(d.unique_id).values
        return d.groupby("origin").l.mean().sort_index()
    rng = np.random.default_rng(0); st = []
    for name in ("FT (5-seed ensemble)", "R4-c: FT + anchored WLS"):
        for refn in ("Base-FM", "Chronos-2 zero-shot", "R2-c"):
            ref = pers[refn]; x = pers[name].reindex(ref.index)
            diff = (x - ref).values; bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
            ok = (x >= 0.1) & (ref >= 0.1); g, glo, ghi = boot_gm((x[ok] / ref[ok]).values)
            keep = [i for i in ref.index if i != "SA_X_HS74"]
            rec = {"method": name, "vs": refn, "mean": x.mean(), "ref_mean": ref.mean(), "rel_change_pct": 100 * diff.mean() / ref.mean(),
                   "ci95_lo": np.percentile(bs, 2.5), "ci95_hi": np.percentile(bs, 97.5), "better_nodes": int((diff < 0).sum()),
                   "n_nodes": len(diff), "wilcoxon_p": stats.wilcoxon(x, ref).pvalue,
                   "mean_excl_SA74": x[keep].mean(), "ref_mean_excl_SA74": ref[keep].mean(), "gm_ratio": g, "gm_lo": glo, "gm_hi": ghi}
            for h in (1, 3):
                rec[f"dm_p_h{h}"] = dm_hln(case_loss(fcs[name], h), case_loss(fcs[refn], h), h)[1]
            st.append(rec)
    st = pd.DataFrame(st)
    for c in ("wilcoxon_p", "dm_p_h1", "dm_p_h3"):
        st[c + "_holm"] = holm(st[c].fillna(1))
    # conformal intervals on R4-c, calibrated on earlier fine-tuned years (reconciled with their own previous-year kappa when available)
    parts = []
    for p in CAL[ph]:
        fp = ensemble(ft_seeds(a.ft_root, p)); fp = fp[fp.unique_id.isin(idset)]
        if p in PREV and (Path(a.ft_root) / f"ft_{PREV[p]}").exists():
            pp = PREV[p]; fpp = ensemble(ft_seeds(a.ft_root, pp)); fpp = fpp[fpp.unique_id.isin(idset)]
            sc2 = seasonal_scale(panel, P[pp]["train_end"]).reindex(ids).fillna(1.0).clip(lower=1.0).values
            k2 = min(KAPPAS, key=lambda k: score(hier.reconcile(fpp, ids, S, g_kappa(S, sc2, ids, k))[0], panel, P[pp], ids, lv)[0]["all"])
        else:
            sc2, k2 = scp, kappa
        parts.append(hier.reconcile(fp, ids, S, g_kappa(S, sc2, ids, k2))[0])
    s = conformal.log_scale(panel, P[CAL[ph][0]]["train_end"])
    fi = conformal.intervals(fcs["R4-c: FT + anchored WLS"], conformal.scores(pd.concat(parts), panel), "level_h_norm", s=s)
    ev = conformal.evaluate(fi, panel, scl); ev["method"] = "R4-c conformal level_h_norm"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame(rows); summ["phase"] = ph
    summ.to_csv(out / f"r4final_{ph}.csv", index=False); st.to_csv(out / f"r4final_stats_{ph}.csv", index=False)
    ev.to_csv(out / f"r4final_conformal_{ph}.csv", index=False)
    pd.concat([v.rename("MASE").reset_index().assign(method=k) for k, v in pers.items()]).to_csv(out / f"r4final_per_node_{ph}.csv", index=False)
    fcs["R4-c: FT + anchored WLS"].to_parquet(out / f"fc_R4-c_{ph}.parquet"); fi.to_parquet(out / f"pi_R4-c_{ph}.parquet")
    info = {"phase": ph, "n_nodes": len(ids), "kappa": kappa, "kappa_grid": {str(k): v for k, v in kt.items()},
            "seed_mean_mase": seed_means, "seed_mean": float(np.mean(seed_means)), "seed_sd": float(np.std(seed_means, ddof=1)), "cal_years": CAL[ph]}
    (out / f"r4final_info_{ph}.json").write_text(json.dumps(info, indent=1))
    pd.set_option("display.width", 250)
    print(json.dumps(info, indent=1)); print(summ.round(4).to_string()); print(st.round(4).to_string()); print(ev[ev.group == "all"].round(3).to_string())


if __name__ == "__main__":
    main()
