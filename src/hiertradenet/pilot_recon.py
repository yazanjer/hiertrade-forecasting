"""P1 (reconciliation) and P4 (conformal) analysis on saved F-II base forecasts. Runs on CPU in seconds.

Inputs: --base DIR with <phase>/fc_<phase>_Q-FM-c2-cov-xl.parquet, fc_<phase>_Q-AutoETS.parquet, fc_<phase>_Q-AutoARIMA.parquet
(trackf.models.prob_run outputs) for the phases used; --panel DIR with panel.parquet, panel_meta.csv.
Base-FM = 0.5 Chronos-2 + 0.25 AutoETS + 0.25 AutoARIMA (F-I TradeTSFormer-FM weights; quantiles averaged likewise).
--phase val : estimation on bt, scoring on val (selection).  --phase test / test2 : estimation on the preceding phase.
Writes per-node MASE per method, summary by level, reconciliation diagnostics and conformal coverage tables.
"""
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd
from trackf.eval.protocol import metrics, seasonal_scale
from hiertradenet import hier, conformal, graph_resid as gr

ROOT = Path(__file__).resolve().parents[2]
PREV = {"val": ["bt"], "test": ["val"], "test2": ["test"]}
CAL = {"val": ["bt"], "test": ["bt", "val"], "test2": ["val", "test"]}
W = {"Q-FM-c2-cov-xl": 0.5, "Q-AutoETS": 0.25, "Q-AutoARIMA": 0.25}
QCOLS = [f"q{q}" for q in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
KEY = ["unique_id", "ds", "origin", "h"]


def load_member(base, ph, name):
    return pd.read_parquet(Path(base) / ph / f"fc_{ph}_{name}.parquet")


def base_fm(base, ph, weights=W):
    out = None
    for name, w in weights.items():
        f = load_member(base, ph, name)[KEY + ["yhat"] + QCOLS]
        f[["yhat"] + QCOLS] = f[["yhat"] + QCOLS] * w
        out = f if out is None else out.set_index(KEY).add(f.set_index(KEY), fill_value=np.nan).reset_index()
    return out


def level_summary(per, ids_by_level):
    rows = {}
    for lv, ids in ids_by_level.items():
        x = per[per.unique_id.isin(ids)]
        rows[lv] = x.MASE.mean()
    rows["all"] = per.MASE.mean(); rows["median_all"] = per.MASE.median()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val"); ap.add_argument("--members", default=None, help="json weights override")
    ap.add_argument("--p2-method", default=None, help="P1 method whose forecasts P2 corrects (e.g. WLS-v)")
    ap.add_argument("--seeds", default="0,1")
    a = ap.parse_args()
    weights = json.loads(a.members) if a.members else W
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text()); P = proto["phases"]
    panel = pd.read_parquet(Path(a.panel) / "panel.parquet"); meta = pd.read_csv(Path(a.panel) / "panel_meta.csv")
    ids, bottom, S = hier.structure(meta)
    lvl = {"national": [i for i in ids if i.endswith("_ALL")], "partner": [i for i in ids if i.endswith("_TOTAL")], "bottom": bottom}
    cur = base_fm(a.base, a.phase, weights)
    prev = pd.concat([base_fm(a.base, p, weights) for p in PREV[a.phase]])
    Gs, info = hier.fit_all(prev, panel, ids, S)
    Gi, ii = hier.fit_insample(panel, ids, S, P[PREV[a.phase][-1]]["train_end"] if a.phase != "val" else P["bt"]["train_end"])
    Gs.update(Gi); info.update(ii)
    # WLS-mase: W = diag(MASE scale^2); minimises the sum of squared MASE-scaled adjustments (scale from data <= est. train_end)
    sc_est = seasonal_scale(panel, P[PREV[a.phase][-1]]["train_end"]).reindex(ids).fillna(1.0).clip(lower=1.0).values
    Gs["WLS-mase"] = hier.G_matrix(S, "WLS-mase", np.diag(sc_est ** 2))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, pers, recs = [], [], {}
    per, _ = metrics(cur[KEY + ["yhat"]], panel, P[a.phase]); per["method"] = "Base-FM"; pers.append(per)
    r = level_summary(per, lvl); r.update(method="Base-FM", neg_bottom=0); rows.append(r)
    for name, G in Gs.items():
        rec, neg, miss = hier.reconcile(cur, ids, S, G); recs[name] = rec
        per, _ = metrics(rec, panel, P[a.phase]); per["method"] = name; pers.append(per)
        r = level_summary(per, lvl); r.update(method=name, neg_bottom=neg, missing_cases=miss); rows.append(r)
    summ = pd.DataFrame(rows); summ["phase"] = a.phase
    summ.to_csv(out / f"p1_recon_{a.phase}.csv", index=False)
    pd.concat(pers).to_csv(out / f"p1_per_node_{a.phase}.csv", index=False)
    (out / f"p1_info_{a.phase}.json").write_text(json.dumps(info, indent=1))
    print(summ.round(4).to_string(), flush=True)
    if a.p2_method:
        p2(a, panel, ids, S, bottom, lvl, P, weights, Gs, recs, out)
    # P4: conformal on Base-FM and on every reconciled method, plus native quantiles of Base-FM
    sc = seasonal_scale(panel, P[a.phase]["train_end"])
    cal_ph = CAL[a.phase]
    s = conformal.log_scale(panel, P[cal_ph[0]]["train_end"])
    ev_rows = []
    nat = cur.rename(columns={"q0.1": "lo0.8", "q0.9": "hi0.8"}).assign(**{"lo0.95": np.nan, "hi0.95": np.nan})
    ev = conformal.evaluate(nat, panel, sc, levels=(0.8,)); ev["method"] = "Base-FM"; ev["pool"] = "native q0.1-q0.9"; ev_rows.append(ev)
    for name in ["Base-FM"] + list(Gs):
        if name == "Base-FM":
            calfc = prev if len(cal_ph) == 1 else pd.concat([base_fm(a.base, p, weights) for p in cal_ph]); fc = cur[KEY + ["yhat"]]
        else:
            parts = []
            for p in cal_ph:
                bp = base_fm(a.base, p, weights)
                pp = pd.concat([base_fm(a.base, q, weights) for q in PREV.get(p, [])]) if p in PREV else None
                Gp = hier.fit_all(pp, panel, ids, S)[0][name] if pp is not None else Gs[name]
                parts.append(hier.reconcile(bp, ids, S, Gp)[0])
            calfc = pd.concat(parts); fc = recs[name]
        cal = conformal.scores(calfc, panel)
        for pool in ("series", "level_h", "level_h_norm"):
            ev = conformal.evaluate(conformal.intervals(fc, cal, pool, s=s), panel, sc); ev["method"] = name; ev["pool"] = pool; ev_rows.append(ev)
    evs = pd.concat(ev_rows); evs["phase"] = a.phase
    evs.to_csv(out / f"p4_conformal_{a.phase}.csv", index=False)
    print(evs[evs.group == "all"].round(3).to_string(), flush=True)


def p2(a, panel, ids, S, bottom, lvl, P, weights, Gs, recs, out):
    """Estimation phase = PREV[phase][-1]; its forecasts reconciled with G fitted on itself (no earlier phase for bt)."""
    est = PREV[a.phase][-1]
    G = Gs[a.p2_method] if a.p2_method != "Base-FM" else None
    def rec(fc):
        return fc[KEY + ["yhat"]] if G is None else hier.reconcile(fc, ids, S, G)[0]
    est_fc = rec(base_fm(a.base, est, weights)).reset_index(drop=True)
    cur_fc = (recs[a.p2_method] if G is not None else base_fm(a.base, a.phase, weights)[KEY + ["yhat"]]).reset_index(drop=True)
    A = gr.build_graph(panel, ids, P[est]["train_end"], S=S, bottom=bottom)
    e_est = gr.log_errors(est_fc, panel); e_cur = gr.log_errors(cur_fc, panel)
    X_tr = gr.design(est_fc, gr.features(est_fc, e_est, ids), A, ids)
    r_tr = gr.log_errors(est_fc, panel).set_index(est_fc.index[est_fc.index.isin(e_est.index)]).r
    X_tr = X_tr.loc[r_tr.index]
    X_te = gr.design(cur_fc, gr.features(cur_fc, pd.concat([e_est, e_cur]), ids), A, ids)
    rows = []
    coef = gr.fit_lin(X_tr, r_tr.values)
    variants = {"GR-lin": gr.predict_lin(X_te, coef)}
    for sd in [int(x) for x in a.seeds.split(",")]:
        variants[f"GR-mp-s{sd}"] = gr.fit_predict_mp(X_tr, r_tr.values, X_te, seed=sd)
    pers = []
    for name, rh in variants.items():
        fc = gr.apply(cur_fc, rh, ids, S, bottom)
        per, _ = metrics(fc, panel, P[a.phase]); per["method"] = f"{a.p2_method}+{name}"; pers.append(per)
        r = level_summary(per, lvl); r.update(method=f"{a.p2_method}+{name}"); rows.append(r)
    per, _ = metrics(cur_fc, panel, P[a.phase]); r = level_summary(per, lvl); r.update(method=a.p2_method); rows.insert(0, r)
    s = pd.DataFrame(rows); s["phase"] = a.phase
    s.to_csv(out / f"p2_graph_{a.phase}.csv", index=False); pd.concat(pers).to_csv(out / f"p2_per_node_{a.phase}.csv", index=False)
    (out / f"p2_lin_coef_{a.phase}.json").write_text(json.dumps({k: list(map(float, v)) for k, v in coef.items()}))
    print(s.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
