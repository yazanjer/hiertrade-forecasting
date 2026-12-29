"""Split-conformal prediction intervals for (reconciled) point forecasts, on the log1p scale.

Nonconformity score: r = log1p(y) - log1p(yhat) from calibration phases strictly before the scored year.
Interval at level 1 - a: [expm1(log1p(yhat) + q_lo), expm1(log1p(yhat) + q_hi)], clipped at 0, where q_lo, q_hi are
the a/2 and 1 - a/2 empirical quantiles of r with the finite-sample correction ceil((n+1)(1-a/2))/n.
Pools:
  'series'      per series, all horizons pooled
  'level_h'     per hierarchy level (national / partner / bottom) and horizon bucket (1-3, 4-6, 7-12)
  'level_h_norm' as level_h, with scores divided by a per-series scale s_i (mean absolute 12-month log change
                over training data up to the calibration train_end) and intervals multiplied back by s_i
Scores: empirical coverage, mean width relative to the MASE scale, and the interval (Winkler) score scaled by the
same in-sample seasonal-naive MAE used for MASE.
"""
import numpy as np
import pandas as pd

LEVELS = (0.8, 0.95)


def hbucket(h):
    return np.where(h <= 3, "h1-3", np.where(h <= 6, "h4-6", "h7-12"))


def level_of(uid):
    return np.where(pd.Series(uid).str.endswith("_ALL"), "national",
                    np.where(pd.Series(uid).str.endswith("_TOTAL"), "partner", "bottom"))


def scores(cal_fc, panel):
    act = panel.set_index(["unique_id", "ds"]).y
    d = cal_fc.copy()
    d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
    d = d.dropna(subset=["y"])
    d["r"] = np.log1p(d.y.clip(lower=0)) - np.log1p(d.yhat.clip(lower=0))
    d["level"] = level_of(d.unique_id.values); d["hb"] = hbucket(d.h.values)
    return d


def _q(r, p):
    r = np.sort(np.asarray(r)); n = len(r)
    if n == 0:
        return np.nan
    k = int(np.ceil((n + 1) * p)) if p > 0.5 else int(np.floor((n + 1) * p))
    k = min(max(k, 1), n)
    return r[k - 1]


def log_scale(panel, train_end, m=12):
    """Per-series mean absolute 12-month change of log1p(y) up to train_end (score normaliser)."""
    tr = panel[panel.ds <= pd.Timestamp(train_end + "-01")].sort_values(["unique_id", "ds"])
    z = np.log1p(tr.y.clip(lower=0)); tr = tr.assign(z=z)
    s = tr.groupby("unique_id").z.apply(lambda v: np.mean(np.abs(v.values[m:] - v.values[:-m])) if len(v) > m else np.nan)
    return s.clip(lower=1e-3).rename("s")


def intervals(fc, cal, pool="series", levels=LEVELS, s=None):
    norm = pool.endswith("_norm")
    keys = {"series": ["unique_id"], "level_h": ["level", "hb"], "level_h_norm": ["level", "hb"]}[pool]
    f = fc.copy(); f["level"] = level_of(f.unique_id.values); f["hb"] = hbucket(f.h.values)
    c = cal.copy()
    if norm:
        c["r"] = c.r / s.reindex(c.unique_id).values
        f["_s"] = s.reindex(f.unique_id).values
    for lv in levels:
        a = 1 - lv
        qs = c.groupby(keys).r.agg(lo=lambda r: _q(r.dropna(), a / 2), hi=lambda r: _q(r.dropna(), 1 - a / 2)).reset_index()
        f = f.merge(qs.rename(columns={"lo": f"lo{lv}", "hi": f"hi{lv}"}), on=keys, how="left")
        if norm:
            f[f"lo{lv}"] *= f["_s"]; f[f"hi{lv}"] *= f["_s"]
        z = np.log1p(f.yhat.clip(lower=0))
        f[f"lo{lv}"] = np.clip(np.expm1(z + f[f"lo{lv}"]), 0, None)
        f[f"hi{lv}"] = np.clip(np.expm1(z + f[f"hi{lv}"]), 0, None)
    return f.drop(columns=["level", "hb"] + (["_s"] if norm else []))


def evaluate(fi, panel, scale, levels=LEVELS):
    """fi: intervals with columns lo{lv}, hi{lv}; scale: Series indexed by unique_id (seasonal-naive MAE)."""
    act = panel.set_index(["unique_id", "ds"]).y
    d = fi.copy(); d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
    d = d.dropna(subset=["y"]); d["scale"] = scale.reindex(d.unique_id).values
    d["level"] = level_of(d.unique_id.values)
    rows = []
    for lv in levels:
        a = 1 - lv; lo, hi = d[f"lo{lv}"], d[f"hi{lv}"]
        cov = ((d.y >= lo) & (d.y <= hi)).astype(float)
        wink = (hi - lo) + (2 / a) * (lo - d.y).clip(lower=0) + (2 / a) * (d.y - hi).clip(lower=0)
        x = pd.DataFrame({"unique_id": d.unique_id, "level": d.level, "cov": cov,
                          "width": (hi - lo) / d.scale, "winkler": wink / d.scale})
        per = x.groupby(["unique_id", "level"]).mean().reset_index()
        for grp, g in [("all", per)] + list(per.groupby("level")):
            rows.append({"nominal": lv, "group": grp, "coverage": g["cov"].mean(), "width_scaled": g.width.median(),
                         "winkler_scaled_mean": g.winkler.mean(), "winkler_scaled_median": g.winkler.median(), "n_series": len(g)})
    return pd.DataFrame(rows)
