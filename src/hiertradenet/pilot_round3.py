"""F-II round 3 pilots (pilot log, 'F-II round 3'): multi-year stacking (R3-a) and pooled-covariance
reconciliation (R3-b: WLS-v, MinT-shrink, each plain and anchored), selected on 2023 (val) only.

Every weight, kappa and covariance for a target phase uses only phases whose score year is earlier (expanding window).
Base forecasts: <base>/<phase>/fc_<phase>_<member>.parquet (TimesFM files copied in from r/f2-tfm-<phase>).

usage: PYTHONPATH=src python3 -m hiertradenet.pilot_round3 --base /tmp/fb3 --panel /tmp/f2panel --out experiments/pilots/f2_r3 [--phase val]
"""
import argparse, itertools, json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from trackf.eval.protocol import metrics, seasonal_scale
from hiertradenet import hier

ROOT = Path(__file__).resolve().parents[2]
M5 = ["Q-FM-c2-cov-xl", "TimesFM", "Q-AutoETS", "Q-AutoARIMA", "Q-SeasonalNaive"]
KEY = ["unique_id", "ds", "origin", "h"]
REF_W = np.array([0.5, 0.0, 0.25, 0.25, 0.0])            # Base-FM (paper 1 hybrid)
ORDER = ["b17", "b18", "b19", "b20", "b21", "bt", "val", "test", "test2"]
BUCKETS = {"h1-3": (1, 3), "h4-6": (4, 6), "h7-12": (7, 12)}
LEVELS = ("national", "partner", "bottom")
KAPPAS = (1.0, 0.3, 0.1, 0.03, 0.01)
BIG = 10.0          # nodes with MASE above this under any method are excluded from the trimmed mean (criterion b)
FLOOR = 0.1         # GM ratio uses nodes with MASE >= FLOOR under both methods (criterion a)


def level_of(i):
    return "national" if i.endswith("_ALL") else "partner" if i.endswith("_TOTAL") else "bottom"


def bucket_of(h):
    return np.select([h <= 3, h <= 6], ["h1-3", "h4-6"], "h7-12")


def load(base, ph, members=M5):
    out = None
    for m in members:
        f = pd.read_parquet(Path(base) / ph / f"fc_{ph}_{m}.parquet")[KEY + ["yhat"]].rename(columns={"yhat": m})
        out = f if out is None else out.merge(f, on=KEY, how="inner")
    out["level"] = out.unique_id.map(level_of); out["bucket"] = bucket_of(out.h.values)
    return out


CAP = 3.0          # sanity cap: member forecast <= CAP x the series' largest value observed up to the origin


def cap_members(F, panel, k=CAP):
    """Clip every member forecast at k x the running maximum of the series up to (and including) the origin.
    Uses only data available at the origin; applied to every phase and every method alike."""
    pm = panel.sort_values(["unique_id", "ds"]).copy()
    pm["runmax"] = pm.groupby("unique_id").y.cummax()
    mx = pm.set_index(["unique_id", "ds"]).runmax
    lim = k * mx.reindex(list(zip(F.unique_id, F.origin))).values
    F = F.copy()
    for m in M5:
        v = F[m].values
        F[m] = np.where(np.isfinite(lim), np.minimum(v, lim), v)
    return F


def simplex(k, step=0.1):
    n = int(round(1 / step))
    for c in itertools.product(range(n + 1), repeat=k - 1):
        if sum(c) <= n:
            yield np.array(list(c) + [n - sum(c)]) / n


def attach_truth(F, panel, P):
    act = panel.set_index(["unique_id", "ds"]).y
    F = F.copy()
    F["y"] = act.reindex(list(zip(F.unique_id, F.ds))).values
    F["sc"] = seasonal_scale(panel, P["train_end"]).reindex(F.unique_id).values
    return F[np.isfinite(F.y) & np.isfinite(F.sc) & (F.sc > 0)]


def fit_stack(train, grid):
    """train: list of per-phase frames with truth. Weight vector per level x bucket minimising the mean over
    (phase, node) of the bucket MASE."""
    res = {}
    for L in LEVELS:
        for B in BUCKETS:
            tot, cnt = np.zeros(len(grid)), 0
            for F in train:
                d = F[(F.level == L) & (F.bucket == B)]
                if d.empty:
                    continue
                err = np.abs(d.y.values[:, None] - d[M5].values @ grid.T) / d.sc.values[:, None]
                codes, uniq = pd.factorize(d.unique_id.values)
                nm = np.zeros((len(uniq), len(grid))); np.add.at(nm, codes, err); nm /= np.bincount(codes)[:, None]
                tot += nm.sum(axis=0); cnt += len(uniq)
            j = int(np.argmin(tot / cnt))
            res[(L, B)] = {"w": grid[j], "pooled_mase": float(tot[j] / cnt), "ref_mase": float((tot / cnt)[np.argmin(np.abs(grid - REF_W).sum(1))])}
    return res


def apply_stack(F, wts):
    y = np.zeros(len(F))
    for (L, B), v in wts.items():
        m = ((F.level == L) & (F.bucket == B)).values
        y[m] = F.loc[m, M5].values @ v["w"]
    out = F[KEY].copy(); out["yhat"] = y
    return out


def apply_ref(F):
    out = F[KEY].copy(); out["yhat"] = F[M5].values @ REF_W
    return out


def pooled_scaled_resid(train_fc, ids, skip=None):
    """Stack scaled residuals (y - yhat)/scale of every training phase except index `skip`:
    [n_cases_total, n_nodes] (NaN where a node is absent)."""
    rows = []
    for j, F in enumerate(train_fc):
        if j == skip:
            continue
        F = F.assign(e=(F.y - F.yhat) / F.sc)
        w = F.pivot_table(index=["origin", "h"], columns="unique_id", values="e").reindex(columns=ids)
        rows.append(w.values)
    return np.vstack(rows)


def W_from(E, kind, sc, ids, kappa):
    """Covariance in original units for the target phase: D Sigma_scaled D, D = diag(current scale); anchored by kappa."""
    k = np.array([kappa if level_of(i) != "bottom" else 1.0 for i in ids])
    if kind == "WLS-v":
        v = np.nanmean(E ** 2, axis=0); v = np.where(np.isfinite(v) & (v > 0), v, np.nanmedian(v))
        return np.diag(v * sc ** 2 * k)
    Sig, lam = hier.shrink_cov(E)
    d = np.sqrt(np.clip(np.diag(Sig), 1e-12, None))
    Sig = np.where(np.isfinite(Sig), Sig, 0.0)
    D = sc * np.sqrt(k)
    return Sig * np.outer(D, D) + 1e-9 * np.diag(D ** 2)


def per_node(fc, panel, P, ids):
    per, _ = metrics(fc, panel, P)
    return per[per.unique_id.isin(ids)].set_index("unique_id").MASE


def boot_gm(r, n=2000, seed=0):
    rng = np.random.default_rng(seed); lr = np.log(r)
    b = rng.choice(lr, (n, len(lr))).mean(axis=1)
    return float(np.exp(lr.mean())), float(np.exp(np.quantile(b, 0.025))), float(np.exp(np.quantile(b, 0.975)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--panel", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="val"); ap.add_argument("--cap", type=float, default=CAP)
    a = ap.parse_args()
    P = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"]
    panel = pd.read_parquet(Path(a.panel) / "panel.parquet"); meta = pd.read_csv(Path(a.panel) / "panel_meta.csv")
    tgt = a.phase
    prev = [p for p in ORDER if P[p]["score_year"] < P[tgt]["score_year"] and (Path(a.base) / p).exists()]
    grid = np.array(list(simplex(len(M5))))
    ap_cap = a.cap > 0
    ld = (lambda p: cap_members(load(a.base, p), panel, a.cap)) if ap_cap else (lambda p: load(a.base, p))
    train = [attach_truth(ld(p), panel, P[p]) for p in prev]
    Fraw = load(a.base, tgt); Fc = ld(tgt)
    meta = meta[meta.unique_id.isin(set(Fc.unique_id))]
    ids, bottom, S = hier.structure(meta)
    wts = fit_stack(train, grid)
    info = {"target": tgt, "train_phases": prev, "n_train_rows": [len(t) for t in train],
            "weights": {f"{L}|{B}": {"w": dict(zip(M5, map(float, v["w"]))), "pooled_mase": v["pooled_mase"], "ref_pooled_mase": v["ref_mase"]}
                        for (L, B), v in wts.items()}}
    # training-phase stacked forecasts (for covariance and kappa)
    tr_fc = []
    for F in train:
        s = apply_stack(F, wts); s = s.merge(F[KEY + ["y", "sc"]], on=KEY)
        tr_fc.append(s)
    E = pooled_scaled_resid(tr_fc, ids)
    info["n_resid_cases"] = int(E.shape[0])
    sc_now = seasonal_scale(panel, P[tgt]["train_end"]).reindex(ids).fillna(1.0).clip(lower=1.0).values
    cand = {"Base-FM": apply_ref(Fc), "R3-a": apply_stack(Fc, wts), "[ref] Base-FM uncapped (paper 1)": apply_ref(Fraw)}
    for m in M5:
        c = Fc[KEY].copy(); c["yhat"] = Fc[m].values; cand[f"[member] {m}"] = c
    # kappa per reconciler chosen on pooled training phases (mean MASE, nodes > BIG excluded); for each training phase the
    # covariance leaves that phase out (no in-sample covariance), and the scales are that phase's own
    info["kappa"] = {}
    for kind in ("WLS-v", "MinT-shrink"):
        kt = {}
        for kp in KAPPAS:
            vals = []
            for jp, (p, s) in enumerate(zip(prev, tr_fc)):
                Ej = pooled_scaled_resid(tr_fc, ids, skip=jp) if len(tr_fc) > 1 else E
                idp = [i for i in ids if i in set(s.unique_id)]
                if len(idp) < len(ids):      # earlier years lack some nodes: reconcile on the sub-hierarchy present
                    mp = meta[meta.unique_id.isin(idp)]; idp, _, Sp = hier.structure(mp)
                else:
                    Sp = S
                pos = [ids.index(i) for i in idp]
                scp = seasonal_scale(panel, P[p]["train_end"]).reindex(idp).fillna(1.0).clip(lower=1.0).values
                G = hier.G_matrix(Sp, "W", W_from(Ej[:, pos], kind, scp, idp, kp))
                rec = hier.reconcile(s[KEY + ["yhat"]][s.unique_id.isin(idp)], idp, Sp, G)[0]
                mm = per_node(rec, panel, P[p], idp)
                vals.append(mm[mm <= BIG].mean())
            kt[kp] = float(np.mean(vals))
        kb = min(kt, key=kt.get)
        info["kappa"][kind] = {"pooled": {str(k): v for k, v in kt.items()}, "chosen": kb}
        for kp, tag in ((1.0, f"R3-b {kind}"), (kb, f"R3-b {kind} anchored (kappa={kb:g})")):
            G = hier.G_matrix(S, "W", W_from(E, kind, sc_now, ids, kp))
            rec, neg, miss = hier.reconcile(cand["R3-a"], ids, S, G)
            cand[tag] = rec; info.setdefault("neg_bottom", {})[tag] = neg
    # scoring
    pers = {k: per_node(v, panel, P[tgt], ids) for k, v in cand.items()}
    base = pers["Base-FM"]
    big_all = pd.concat([v.reindex(base.index) for v in pers.values()], axis=1).max(axis=1) > BIG
    rows = []
    for k, x in pers.items():
        x = x.reindex(base.index)
        r = {"method": k, "mean_all": x.mean(), "median": x.median(), "mean_trim": x[~((x > BIG) | (base > BIG))].mean(),
             "base_trim": base[~((x > BIG) | (base > BIG))].mean(), "n_trim_excl": int(((x > BIG) | (base > BIG)).sum())}
        for L in LEVELS:
            r[L] = x[[level_of(i) == L for i in x.index]].mean()
        ok = (x >= FLOOR) & (base >= FLOOR)
        r["gm_ratio"], r["gm_lo"], r["gm_hi"] = boot_gm((x[ok] / base[ok]).values)
        r["n_gm"] = int(ok.sum())
        if k != "Base-FM":
            r["better_nodes"] = int((x < base).sum()); r["wilcoxon_p"] = float(wilcoxon(x, base).pvalue)
        rows.append(r)
    summ = pd.DataFrame(rows)
    a_bot = summ.set_index("method").loc["R3-a", "bottom"]
    summ["GO"] = [(not m.startswith("[") and m != "Base-FM") and (g <= 0.98) and (hi < 1) and (t < bt_)
                  and (not m.startswith("R3-b") or bo <= 1.01 * a_bot)
                  for m, g, hi, t, bt_, bo in zip(summ.method, summ.gm_ratio, summ.gm_hi, summ.mean_trim, summ.base_trim, summ.bottom)]
    summ["phase"] = tgt; info["n_big_any_method"] = int(big_all.sum()); info["cap"] = a.cap
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    summ.to_csv(out / f"r3_{tgt}.csv", index=False)
    pd.concat([v.rename("MASE").reset_index().assign(method=k) for k, v in pers.items()]).to_csv(out / f"r3_per_node_{tgt}.csv", index=False)
    for k in [c for c in cand if not c.startswith("[member]")]:
        cand[k].to_parquet(out / f"fc_{k.split(' (')[0].replace(' ', '_')}_{tgt}.parquet", index=False)
    (out / f"r3_info_{tgt}.json").write_text(json.dumps(info, indent=1, default=float))
    pd.set_option("display.width", 250)
    print(json.dumps({k: info[k] for k in ("train_phases", "n_resid_cases", "kappa", "n_big_any_method", "cap")}, indent=1, default=float))
    print(summ.round(4).to_string())


if __name__ == "__main__":
    main()
