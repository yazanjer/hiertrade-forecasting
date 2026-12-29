"""Final one-time test of the locked F-II design (pilot log, 'Design lock'). CPU, seconds.

usage: PYTHONPATH=src python3 -m hiertradenet.final_test --base /tmp/fb2 --panel /tmp/f2panel --out experiments/final --phase test
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from trackf.eval.protocol import metrics, seasonal_scale
from hiertradenet import hier, conformal
from hiertradenet.pilot_round2 import MEMBERS, REF_W, KAPPAS, load, level_of, combine, fit_weights, g_kappa, score
from hiertradenet.pilot_recon import base_fm, W as FM_W

ROOT = Path(__file__).resolve().parents[2]
PREV = {"val": "bt", "test": "val", "test2": "test"}
CAL = {"val": ["bt"], "test": ["bt", "val"], "test2": ["val", "test"]}
LV = ("national", "partner", "bottom")


def fit_design(F, panel, Pt, ids, S, lv):
    """Weights and kappa fitted on one phase's forecasts F (phase config Pt)."""
    wl = {L: v["w"] for L, v in fit_weights(F, panel, Pt, lv).items()}
    sc = seasonal_scale(panel, Pt["train_end"]).reindex(ids).fillna(1.0).clip(lower=1.0).values
    fc = combine(F, wl, lv)
    kt = {k: score(hier.reconcile(fc, ids, S, g_kappa(S, sc, ids, k))[0], panel, Pt, ids, lv)[0]["all"] for k in KAPPAS}
    return wl, min(kt, key=kt.get), sc, kt


def r2c(F, wl, kappa, sc, ids, S, lv):
    return hier.reconcile(combine(F, wl, lv), ids, S, g_kappa(S, sc, ids, kappa))[0]


def dm_hln(l1, l2, h):
    d = np.asarray(l1) - np.asarray(l2); T = len(d); dbar = d.mean()
    g = [np.mean((d[k:] - dbar) * (d[:T - k] - dbar)) for k in range(h)]
    v = (g[0] + 2 * sum(g[1:])) / T
    if v <= 0:
        return np.nan, np.nan
    stat = dbar / np.sqrt(v) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(stat), float(2 * stats.t.sf(abs(stat), T - 1))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", required=True, choices=["val", "test", "test2"])
    a = ap.parse_args()
    P = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"]
    panel = pd.read_parquet(Path(a.panel) / "panel.parquet"); meta = pd.read_csv(Path(a.panel) / "panel_meta.csv")
    Fc = load(a.base, a.phase)
    meta = meta[meta.unique_id.isin(set(Fc.unique_id))]
    ids, bottom, S = hier.structure(meta); lv = level_of(ids); idset = set(ids)
    L = lambda ph: (x := load(a.base, ph))[x.unique_id.isin(idset)].reset_index(drop=True)
    Fc = Fc[Fc.unique_id.isin(idset)].reset_index(drop=True)
    pv = PREV[a.phase]; Fp = L(pv)
    wl, kappa, sc, kt = fit_design(Fp, panel, P[pv], ids, S, lv)
    info = {"phase": a.phase, "n_nodes": len(ids), "n_bottom": len(bottom), "tuned_on": pv, "weights": wl, "kappa": kappa,
            "kappa_grid_all_mase": {str(k): float(v) for k, v in kt.items()}}
    ref = {l: REF_W for l in LV}
    fcs = {"Base-FM": combine(Fc, ref, lv)}
    for m in MEMBERS:
        fcs[m] = combine(Fc, {l: {k: float(k == m) for k in MEMBERS} for l in LV}, lv)
    fcs["R2-a"] = combine(Fc, wl, lv)
    fcs["R2-c"] = r2c(Fc, wl, kappa, sc, ids, S, lv)
    fcs["R2-a+WLS-mase(k=1)"] = hier.reconcile(fcs["R2-a"], ids, S, g_kappa(S, sc, ids, 1.0))[0]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, pers = [], {}
    for name, fc in fcs.items():
        r, per = score(fc, panel, P[a.phase], ids, lv); r["method"] = name; rows.append(r); pers[name] = per
        per2, _ = metrics(fc, panel, P[a.phase]); per2 = per2[per2.unique_id.isin(idset)]
        for c in ("MASE_h1", "MASE_h3", "MASE_h12", "sMAPE", "DirAcc"):
            r[c] = per2[c].mean()
    # statistics vs Base-FM
    base = pers["Base-FM"].set_index("unique_id").MASE
    rng = np.random.default_rng(0)
    scl = seasonal_scale(panel, P[a.phase]["train_end"])
    act = panel.set_index(["unique_id", "ds"]).y
    def case_loss(fc, h):
        d = fc[fc.h == h].copy(); d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
        d["l"] = (d.y - d.yhat).abs() / scl.reindex(d.unique_id).values
        return d.groupby("origin").l.mean().sort_index()
    comps = ["R2-c", "R2-a", "R2-a+WLS-mase(k=1)"]
    st = []
    for name in comps:
        x = pers[name].set_index("unique_id").MASE.reindex(base.index)
        diff = (x - base).values; bs = [rng.choice(diff, len(diff)).mean() for _ in range(5000)]
        rec = {"method": name, "mean_diff": float(diff.mean()), "rel_change_pct": float(100 * diff.mean() / base.mean()),
               "ci95_lo": float(np.percentile(bs, 2.5)), "ci95_hi": float(np.percentile(bs, 97.5)),
               "better_nodes": int((diff < 0).sum()), "n_nodes": int(len(diff)), "wilcoxon_p": float(stats.wilcoxon(x, base).pvalue)}
        for h in (1, 3):  # h=12 has a single in-year case per year
            s_, p_ = dm_hln(case_loss(fcs[name], h), case_loss(fcs["Base-FM"], h), h)
            rec[f"dm_h{h}"] = s_; rec[f"dm_p_h{h}"] = p_
        st.append(rec)
    st = pd.DataFrame(st); st["wilcoxon_p_holm"] = holm(st.wilcoxon_p)
    for h in (1, 3):
        st[f"dm_p_h{h}_holm"] = holm(st[f"dm_p_h{h}"].fillna(1))
    # conformal intervals (level_h_norm) on Base-FM and R2-c; native quantiles of Base-FM
    s = conformal.log_scale(panel, P[CAL[a.phase][0]]["train_end"])
    ev = []
    cur_q = base_fm(a.base, a.phase, FM_W); cur_q = cur_q[cur_q.unique_id.isin(idset)]
    nat = cur_q.rename(columns={"q0.1": "lo0.8", "q0.9": "hi0.8"})
    e = conformal.evaluate(nat, panel, scl, levels=(0.8,)); e["method"] = "Base-FM native q0.1-q0.9"; ev.append(e)
    calb = pd.concat([combine(L(p), ref, lv) for p in CAL[a.phase]])
    e = conformal.evaluate(conformal.intervals(fcs["Base-FM"], conformal.scores(calb, panel), "level_h_norm", s=s), panel, scl)
    e["method"] = "Base-FM conformal level_h_norm"; ev.append(e)
    parts = []
    for p in CAL[a.phase]:
        tp = PREV.get(p, p)  # bt has no earlier year: own fit (limitation, see PILOTS.md)
        w_, k_, sc_, _ = fit_design(L(tp), panel, P[tp], ids, S, lv)
        parts.append(r2c(L(p), w_, k_, sc_, ids, S, lv))
    fi = conformal.intervals(fcs["R2-c"], conformal.scores(pd.concat(parts), panel), "level_h_norm", s=s)
    e = conformal.evaluate(fi, panel, scl); e["method"] = "R2-c conformal level_h_norm"; ev.append(e)
    ev = pd.concat(ev)
    summ = pd.DataFrame(rows); summ["phase"] = a.phase
    summ.to_csv(out / f"final_{a.phase}.csv", index=False); st.to_csv(out / f"final_stats_{a.phase}.csv", index=False)
    ev.to_csv(out / f"final_conformal_{a.phase}.csv", index=False)
    pd.concat([p.assign(method=k) for k, p in pers.items()]).to_csv(out / f"final_per_node_{a.phase}.csv", index=False)
    fcs["R2-c"].to_parquet(out / f"fc_R2-c_{a.phase}.parquet"); fi.to_parquet(out / f"pi_R2-c_{a.phase}.parquet")
    (out / f"final_info_{a.phase}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1)); print(summ.round(4).to_string()); print(st.round(4).T.to_string())
    print(ev[ev.group == "all"].round(3).to_string())


if __name__ == "__main__":
    main()
