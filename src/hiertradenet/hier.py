"""Cross-sectional hierarchy of the F-II mirror panel and forecast reconciliation.

Levels (per flow f in {X, M}):
  bottom   partner x f x {selected HS chapters, OTHER}      (F-I series without TOTAL)
  partner  partner x f TOTAL                                 (F-I TOTAL series; sum of its bottom series)
  national IRQ x f ALL = sum over partners of partner TOTAL  (added here, from the common start month)
Each aggregate equals the sum of its bottom series by construction, so y = S b holds exactly in the data.

Reconciliation (Wickramasuriya, Athanasopoulos and Hyndman, 2019; Ben Taieb and Koo, 2019):
  y~ = S G y^,  with G = (S' W^-1 S)^-1 S' W^-1 for the MinT family and a learned G for ERM.
  BU     G = [0 | I_bottom]
  OLS    W = I
  WLS-s  W = diag(S 1)                      (structural scaling)
  WLS-v  W = diag(residual variances)
  MinT-shrink  W = shrunk residual covariance (Schaefer-Strimmer target diag)
  ERM    G minimises ||Y - S G Y^||^2 + lam ||G - G_MinT||^2 on calibration-period forecasts.
Residuals and ERM training pairs come from the previous phase only (e.g. 2022 forecasts for the 2023 year),
so no information from the scored year enters. Reconciliation runs on original values, separately for every
(origin, h); negative reconciled bottom-level values are set to zero before aggregation (count reported).
"""
import numpy as np
import pandas as pd


def add_national(panel, meta, start=None):
    """Append IRQ_{f}_ALL = sum of the partner TOTALs observed in every month from `start` to the panel end
    (default start: the latest start among partners that reach the panel end). Members are stored in meta['members']."""
    tot = meta[meta.kind == "TOTAL"]
    rows, extra = [], []
    for f, g in tot.groupby("flow"):
        p = panel[panel.unique_id.isin(g.unique_id)]
        w = p.pivot(index="ds", columns="unique_id", values="y")
        st = w.apply(lambda s: s.first_valid_index()); en = w.apply(lambda s: s.last_valid_index())
        full = [c for c in w.columns if en[c] == w.index.max()]
        s0 = pd.Timestamp(start) if start is not None else st[full].max()
        cols = [c for c in full if st[c] <= s0]
        w = w.loc[w.index >= s0, cols]
        assert not w.isna().any().any()
        uid = f"IRQ_{f}_ALL"
        rows.append(pd.DataFrame({"unique_id": uid, "ds": w.index, "y": w.sum(axis=1).values}))
        extra.append({"unique_id": uid, "partner": "IRQ", "flow": f, "kind": "ALL", "n_months": len(w),
                      "zero_months": 0, "sel_share": None,
                      "members": ";".join(sorted(meta.set_index("unique_id").loc[cols, "partner"]))})
    return (pd.concat([panel] + rows, ignore_index=True), pd.concat([meta, pd.DataFrame(extra)], ignore_index=True))


def structure(meta):
    """Return (all_ids, bottom_ids, S) with rows ordered: national, partner totals, bottom."""
    m = meta.copy()
    bottom = m[~m.kind.isin(["TOTAL", "ALL"])].sort_values(["flow", "partner", "unique_id"]).unique_id.tolist()
    ptot = m[m.kind == "TOTAL"].sort_values(["flow", "partner"]).unique_id.tolist()
    nat = m[m.kind == "ALL"].sort_values("flow").unique_id.tolist()
    ids = nat + ptot + bottom
    bm = m.set_index("unique_id").loc[bottom]
    S = np.zeros((len(ids), len(bottom)))
    for j, b in enumerate(bottom):
        f, p = bm.loc[b, "flow"], bm.loc[b, "partner"]
        S[ids.index(b), j] = 1
        S[ids.index(f"{p}_{f}_TOTAL"), j] = 1
        if f"IRQ_{f}_ALL" in ids and p in str(m.set_index("unique_id").loc[f"IRQ_{f}_ALL", "members"]).split(";"):
            S[ids.index(f"IRQ_{f}_ALL"), j] = 1
    return ids, bottom, S


def shrink_cov(E):
    """Schaefer-Strimmer shrinkage of the residual covariance towards its diagonal. E: [n_obs, n_series]."""
    E = E - np.nanmean(E, axis=0)
    E = np.nan_to_num(E)
    n = E.shape[0]
    W = E.T @ E / n
    d = np.sqrt(np.clip(np.diag(W), 1e-12, None))
    X = E / d
    R = X.T @ X / n
    v = (1.0 / (n * (n - 1))) * ((X ** 2).T @ (X ** 2) - n * R ** 2)
    np.fill_diagonal(v, 0); r2 = R.copy(); np.fill_diagonal(r2, 0)
    lam = float(np.clip(v.sum() / max((r2 ** 2).sum(), 1e-12), 0, 1))
    Rs = (1 - lam) * R; np.fill_diagonal(Rs, 1)
    return Rs * np.outer(d, d), lam


def G_matrix(S, method, W=None):
    n, m = S.shape
    if method == "BU":
        G = np.zeros((m, n)); G[:, n - m:] = np.eye(m); return G
    if method == "OLS":
        W = np.eye(n)
    elif method == "WLS-s":
        W = np.diag(S.sum(axis=1))
    if W is None:
        raise ValueError("W required")
    Wi = np.linalg.pinv(W)
    return np.linalg.solve(S.T @ Wi @ S, S.T @ Wi)


def G_erm(S, Yhat, Y, G0, lam):
    """Ridge ERM towards G0: min_G ||Y - S G Yhat||_F^2 + lam ||G - G0||_F^2.  Yhat, Y: [n_nodes, n_obs] (scaled)."""
    # vec form: closed solution via Sylvester-like normal equations; S'S G (Yh Yh') + lam G = S'Y Yh' + lam G0
    A = S.T @ S; B = Yhat @ Yhat.T; C = S.T @ Y @ Yhat.T + lam * G0
    ea, Ua = np.linalg.eigh(A); eb, Ub = np.linalg.eigh(B)
    Ct = Ua.T @ C @ Ub
    Gt = Ct / (np.outer(ea, eb) + lam)
    return Ua @ Gt @ Ub.T


def wide(fc, ids, col="yhat"):
    """fc rows (unique_id, origin, h, ds, col) -> array [n_nodes, n_cases] and the case index."""
    w = fc.pivot_table(index=["origin", "h", "ds"], columns="unique_id", values=col)
    w = w.reindex(columns=ids)
    return w.T.values, w.index


def reconcile(base_fc, ids, S, G):
    """Apply y~ = S G y^ to every (origin, h). Missing nodes (NaN) make the case fall back to BU on available bottoms."""
    Yh, idx = wide(base_fc, ids)
    ok = ~np.isnan(Yh).any(axis=0)
    out = np.full_like(Yh, np.nan)
    B = G @ Yh[:, ok]
    neg = int((B < 0).sum())
    out[:, ok] = S @ np.clip(B, 0, None)  # negative bottom-level values set to zero, then aggregated (stays coherent)
    r = pd.DataFrame(out.T, index=idx, columns=pd.Index(ids, name="unique_id")).reset_index()
    r = r.melt(id_vars=["origin", "h", "ds"], var_name="unique_id", value_name="yhat").dropna(subset=["yhat"])
    return r[["unique_id", "ds", "origin", "h", "yhat"]], neg, int((~ok).sum())


def residual_matrix(prev_fc, panel, ids, scale=None):
    """Residuals (actual - forecast) of the previous phase, one row per (origin, h): [n_cases, n_nodes]."""
    act = panel.set_index(["unique_id", "ds"]).y
    d = prev_fc.copy()
    d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
    d["e"] = d.y - d.yhat
    w = d.pivot_table(index=["origin", "h"], columns="unique_id", values="e").reindex(columns=ids)
    E = w.values
    if scale is not None:
        E = E / scale.reindex(ids).values
    return E


def fit_all(prev_fc, panel, ids, S, erm_lams=(0.1, 1.0, 10.0)):
    """G matrices for every method from previous-phase forecasts (no scored-year data)."""
    E = residual_matrix(prev_fc, panel, ids)
    E = E[~np.isnan(E).any(axis=1)]
    Gs = {m: G_matrix(S, m) for m in ("BU", "OLS", "WLS-s")}
    var = np.nanvar(E, axis=0) + 1e-9
    Gs["WLS-v"] = G_matrix(S, "WLS-v", np.diag(var))
    Wsh, lam = shrink_cov(E)
    Gs["MinT-shrink"] = G_matrix(S, "MinT-shrink", Wsh + 1e-9 * np.eye(len(ids)))
    # ERM on scale-normalised values so large aggregates do not dominate
    Yh, _ = wide(prev_fc, ids)
    act = panel.set_index(["unique_id", "ds"]).y
    pf = prev_fc.copy(); pf["yhat"] = act.reindex(list(zip(pf.unique_id, pf.ds))).values
    Y, _ = wide(pf, ids)
    ok = ~(np.isnan(Yh).any(axis=0) | np.isnan(Y).any(axis=0))
    sd = np.sqrt(var)[:, None]
    D = sd[:, 0]; Db = D[-S.shape[1]:]
    S2 = (S / D[:, None]) * Db[None, :]          # maps scaled bottoms u = Db^-1 b to scaled nodes z = D^-1 y
    G0 = (Gs["MinT-shrink"] * D[None, :]) / Db[:, None]
    for l in erm_lams:
        # fully scale-normalised ERM: z = D^-1 y, u = Db^-1 b, u = G2 z; G = Db G2 D^-1
        G2 = G_erm(S2, Yh[:, ok] / sd, Y[:, ok] / sd, G0, l * ok.sum())
        Gs[f"ERM-l{l:g}"] = (G2 * Db[:, None]) / D[None, :]
    return Gs, {"shrink_lambda": lam, "n_resid_cases": int(E.shape[0])}


def insample_residuals(panel, ids, train_end, window=72, n_jobs=4):
    """One-step in-sample residuals (original scale) of AutoETS fitted on log1p(y) up to train_end, last `window` months.
    Standard MinT practice (Wickramasuriya et al., 2019): W estimated from in-sample one-step errors."""
    from statsforecast import StatsForecast
    from statsforecast.models import AutoETS
    lg = panel[(panel.ds <= pd.Timestamp(train_end + "-01")) & panel.unique_id.isin(ids)][["unique_id", "ds", "y"]].copy()
    lg["y"] = np.log1p(lg.y.clip(lower=0))
    sf = StatsForecast(models=[AutoETS(season_length=12)], freq="MS", n_jobs=n_jobs)
    sf.forecast(df=lg, h=1, fitted=True)
    fv = sf.forecast_fitted_values().reset_index() if "unique_id" not in sf.forecast_fitted_values().columns else sf.forecast_fitted_values()
    fv["e"] = np.expm1(fv.y) - np.expm1(fv.AutoETS)
    w = fv.pivot(index="ds", columns="unique_id", values="e").reindex(columns=ids)
    w = w[w.index > w.index.max() - pd.DateOffset(months=window)]
    return w.values


def fit_insample(panel, ids, S, train_end):
    E = insample_residuals(panel, ids, train_end)
    E = E[~np.isnan(E).any(axis=1)]
    var = np.nanvar(E, axis=0) + 1e-9
    Wsh, lam = shrink_cov(E)
    return {"WLS-v-ins": G_matrix(S, "WLS-v", np.diag(var)),
            "MinT-shrink-ins": G_matrix(S, "MinT", Wsh + 1e-9 * np.eye(len(ids)))}, {"ins_lambda": lam, "ins_cases": int(E.shape[0])}
