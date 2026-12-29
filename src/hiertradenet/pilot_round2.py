"""F-II round 2 pilots (pilot log, 'F-II round 2'): learned per-level combination (R2-a), anchored WLS-mase (R2-b),
and both (R2-c). All tuning on `bt`; scoring on --phase (val for selection). Point forecasts only.

usage: PYTHONPATH=src python3 -m hiertradenet.pilot_round2 --base /tmp/fb2 --panel /tmp/f2panel --out experiments/pilots/f2_r2
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from trackf.eval.protocol import metrics, seasonal_scale
from hiertradenet import hier

ROOT = Path(__file__).resolve().parents[2]
MEMBERS = ["Q-FM-c2-cov-xl", "Q-AutoETS", "Q-AutoARIMA", "Q-SeasonalNaive"]
KEY = ["unique_id", "ds", "origin", "h"]
REF_W = {"Q-FM-c2-cov-xl": 0.5, "Q-AutoETS": 0.25, "Q-AutoARIMA": 0.25, "Q-SeasonalNaive": 0.0}
KAPPAS = (1.0, 0.3, 0.1, 0.03, 0.01, 0.001)


def load(base, ph):
    out = None
    for m in MEMBERS:
        f = pd.read_parquet(Path(base) / ph / f"fc_{ph}_{m}.parquet")[KEY + ["yhat"]].rename(columns={"yhat": m})
        out = f if out is None else out.merge(f, on=KEY, how="inner")
    return out


def level_of(ids):
    return {i: ("national" if i.endswith("_ALL") else "partner" if i.endswith("_TOTAL") else "bottom") for i in ids}


def combine(F, wlev, lv):
    lev = F.unique_id.map(lv)
    y = np.zeros(len(F))
    for L, w in wlev.items():
        msk = (lev == L).values
        y[msk] = F.loc[msk, MEMBERS].values @ np.array([w[m] for m in MEMBERS])
    out = F[KEY].copy(); out["yhat"] = y
    return out


def simplex(step=0.1, k=4):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)]) / n


def fit_weights(F, panel, P, lv):
    """Per-level simplex weights minimising mean MASE on the given (bt) forecasts."""
    act = panel.set_index(["unique_id", "ds"]).y
    y = act.reindex(list(zip(F.unique_id, F.ds))).values
    sc = seasonal_scale(panel, P["train_end"]).reindex(F.unique_id).values
    ok = np.isfinite(y) & np.isfinite(sc)
    X = F[MEMBERS].values
    grid = np.array(list(simplex()))                     # [g, 4]
    err = np.abs(y[ok, None] - X[ok] @ grid.T) / sc[ok, None]
    codes, uniq = pd.factorize(F.unique_id.values[ok])
    cnt = np.bincount(codes)
    node_mase = np.zeros((len(uniq), len(grid)))
    np.add.at(node_mase, codes, err); node_mase /= cnt[:, None]
    lev = np.array([lv[u] for u in uniq])
    res = {}
    for L in ("national", "partner", "bottom"):
        s = node_mase[lev == L].mean(axis=0); j = int(np.argmin(s))
        res[L] = {"w": dict(zip(MEMBERS, map(float, grid[j]))), "bt_mase": float(s[j])}
    return res


def g_kappa(S, sc, ids, kappa):
    k = np.array([1.0 if not (i.endswith("_ALL") or i.endswith("_TOTAL")) else kappa for i in ids])
    return hier.G_matrix(S, "WLS-mase", np.diag(sc ** 2 * k))


def score(fc, panel, Pph, ids, lv):
    per, _ = metrics(fc, panel, Pph)
    per = per[per.unique_id.isin(ids)]
    r = {L: per[per.unique_id.map(lv) == L].MASE.mean() for L in ("national", "partner", "bottom")}
    r["all"] = per.MASE.mean(); r["median_all"] = per.MASE.median()
    return r, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val"); ap.add_argument("--tune", default="bt")
    a = ap.parse_args()
    P = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"]
    panel = pd.read_parquet(Path(a.panel) / "panel.parquet"); meta = pd.read_csv(Path(a.panel) / "panel_meta.csv")
    ids, bottom, S = hier.structure(meta); lv = level_of(ids)
    Ft, Fc = load(a.base, a.tune), load(a.base, a.phase)
    ref = {L: REF_W for L in ("national", "partner", "bottom")}
    wfit = fit_weights(Ft, panel, P[a.tune], lv)
    learned = {L: v["w"] for L, v in wfit.items()}
    # scales for W: data up to the tuning phase's train_end (no scored-year data)
    sc = seasonal_scale(panel, P[a.tune]["train_end"]).reindex(ids).fillna(1.0).clip(lower=1.0).values
    info = {"weights": wfit, "kappa": {}}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, pers = [], {}
    for tag, wl in (("Base-FM", ref), ("R2-a", learned)):
        bt_fc, cur = combine(Ft, wl, lv), combine(Fc, wl, lv)
        r, per = score(cur, panel, P[a.phase], ids, lv); r.update(method=tag, neg_bottom=0); rows.append(r); pers[tag] = per
        # kappa on tune phase
        kt = {}
        for kp in KAPPAS:
            rec = hier.reconcile(bt_fc, ids, S, g_kappa(S, sc, ids, kp))[0]
            kt[kp] = score(rec, panel, P[a.tune], ids, lv)[0]["all"]
        kbest = min(kt, key=kt.get)
        info["kappa"][tag] = {"bt_all_mase": {str(k): float(v) for k, v in kt.items()}, "chosen": kbest}
        name = ("R2-b" if tag == "Base-FM" else "R2-c") + f" (kappa={kbest:g})"
        rec, neg, miss = hier.reconcile(cur, ids, S, g_kappa(S, sc, ids, kbest))
        r, per = score(rec, panel, P[a.phase], ids, lv); r.update(method=name, neg_bottom=neg); rows.append(r); pers[name] = per
        for kp in KAPPAS:   # diagnostic only (not used for selection)
            rec, neg, _ = hier.reconcile(cur, ids, S, g_kappa(S, sc, ids, kp))
            r, per = score(rec, panel, P[a.phase], ids, lv); r.update(method=f"[diag] {tag}+kappa={kp:g}", neg_bottom=neg); rows.append(r)
    base = pers["Base-FM"].set_index("unique_id").MASE
    for r in rows:
        m = r["method"]
        if m in pers and m != "Base-FM":
            x = pers[m].set_index("unique_id").MASE.reindex(base.index)
            r["better_nodes"] = int((x < base).sum()); r["wilcoxon_p"] = float(wilcoxon(x, base).pvalue)
    summ = pd.DataFrame(rows); summ["phase"] = a.phase
    summ.to_csv(out / f"r2_{a.phase}.csv", index=False)
    pd.concat([p.assign(method=k) for k, p in pers.items()]).to_csv(out / f"r2_per_node_{a.phase}.csv", index=False)
    (out / f"r2_info_{a.phase}.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1)); print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
