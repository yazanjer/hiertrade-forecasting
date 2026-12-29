"""P2: graph-based residual correction of (reconciled) forecasts on the partner-commodity graph.

Graph: nodes = hierarchy nodes; edge weights from the correlation of 12-month log changes over training months
(<= train_end of the estimation phase); each node keeps its k strongest positive neighbours (row-normalised A).
Hierarchy edges (bottom - partner total - national) are added with weight 1 before normalisation.

Feature at origin o for node i: recent log error e_i(o) = mean over forecasts with origin < o and target month in
(o-3, o] of log1p(y) - log1p(yhat) (0 when none). Errors from earlier phases are included, so the first origins of a
phase still have features. Neighbour feature: (A e)(o).
Models (target: log error of the forecast at origin o, horizon h):
  GR-lin  r_hat = a_hb * e_i + b_hb * (A e)_i, least squares per horizon bucket on the estimation phase
  GR-mp   one-hop message-passing network (MLP on [e, A e, h/12], torch), trained on the estimation phase, seeds
Corrected forecast: expm1(log1p(yhat) + r_hat), clipped at 0; bottom-up re-aggregation keeps coherence when the
input is coherent (corrections are applied to bottom series, aggregates recomputed with S).
"""
import numpy as np
import pandas as pd
from hiertradenet.conformal import hbucket


def build_graph(panel, ids, train_end, k=5, S=None, bottom=None):
    w = panel[panel.ds <= pd.Timestamp(train_end + "-01")].pivot(index="ds", columns="unique_id", values="y").reindex(columns=ids)
    z = np.log1p(w.clip(lower=0)); d = (z - z.shift(12)).iloc[12:]
    C = d.corr(min_periods=24).fillna(0).values
    np.fill_diagonal(C, 0); C = np.clip(C, 0, None)
    A = np.zeros_like(C)
    for i in range(len(ids)):
        nb = np.argsort(-C[i])[:k]; A[i, nb] = C[i, nb]
    if S is not None:
        nb_ = len(bottom); off = len(ids) - nb_
        for j in range(nb_):
            for r in np.where(S[:, j] > 0)[0]:
                if r != off + j:
                    A[off + j, r] = A[r, off + j] = 1.0
    A = A / np.clip(A.sum(axis=1, keepdims=True), 1e-9, None)
    return A


def log_errors(fcs, panel):
    act = panel.set_index(["unique_id", "ds"]).y
    d = fcs.copy(); d["y"] = act.reindex(list(zip(d.unique_id, d.ds))).values
    d = d.dropna(subset=["y"]); d["r"] = np.log1p(d.y.clip(lower=0)) - np.log1p(d.yhat.clip(lower=0))
    return d


def features(cur, hist_err, ids):
    """e[o] vector per origin of cur: mean log error over forecasts with origin < o and target in (o-3, o]."""
    feats = {}
    he = hist_err[["unique_id", "origin", "ds", "r"]]
    for o in sorted(cur.origin.unique()):
        m = he[(he.origin < o) & (he.ds <= o) & (he.ds > o - pd.DateOffset(months=3))]
        feats[o] = m.groupby("unique_id").r.mean().reindex(ids).fillna(0).values
    return feats


def design(cur, feats, A, ids, panel=None):
    pos = {u: i for i, u in enumerate(ids)}
    rows = []
    for o, g in cur.groupby("origin"):
        e = feats[o]; ae = A @ e
        idx = g.unique_id.map(pos).values
        rows.append(pd.DataFrame({"row": g.index, "e": e[idx], "ae": ae[idx], "h": g.h.values}))
    return pd.concat(rows).set_index("row").loc[cur.index]


def fit_lin(X, r):
    coef = {}
    for hb, g in X.assign(r=r).groupby(hbucket(X.h.values)):
        M = g[["e", "ae"]].values
        coef[hb] = np.linalg.lstsq(M, g.r.values, rcond=None)[0]
    return coef


def predict_lin(X, coef):
    hb = hbucket(X.h.values)
    out = np.zeros(len(X))
    for k, c in coef.items():
        m = hb == k; out[m] = X.loc[m, ["e", "ae"]].values @ c
    return out


def fit_predict_mp(X_tr, r_tr, X_te, seed=0, epochs=300, hidden=16):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    def t(X):
        return torch.tensor(np.c_[X.e, X.ae, X.h / 12.0], dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(3, hidden), torch.nn.Tanh(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    x, y = t(X_tr), torch.tensor(r_tr, dtype=torch.float32)[:, None]
    for _ in range(epochs):
        opt.zero_grad(); loss = torch.nn.functional.huber_loss(net(x), y, delta=0.5); loss.backward(); opt.step()
    with torch.no_grad():
        return net(t(X_te)).numpy()[:, 0]


def apply(cur, rhat, ids, S, bottom, shrink=1.0):
    """Correct bottom forecasts in log space and re-aggregate with S (coherent output)."""
    c = cur.copy()
    c["yhat"] = np.clip(np.expm1(np.log1p(c.yhat.clip(lower=0)) + shrink * rhat), 0, None)
    w = c.pivot_table(index=["origin", "h", "ds"], columns="unique_id", values="yhat").reindex(columns=ids)
    B = w[bottom].values.T
    Y = S @ B
    r = pd.DataFrame(Y.T, index=w.index, columns=pd.Index(ids, name="unique_id")).reset_index()
    return r.melt(id_vars=["origin", "h", "ds"], var_name="unique_id", value_name="yhat").dropna(subset=["yhat"])
