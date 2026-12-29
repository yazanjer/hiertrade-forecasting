"""F-II panel: F-I construction rule (trackf.panel) applied to every partner-flow pulled in Gate 1 of F-II.

Differences from F-I, all fixed before any forecast is made:
- partners and flows come from the F-II pull (partner_selection.json + the four F-I partners);
- the window of a partner-flow ends at its last reported month (which must be >= `min_end`, else it is dropped;
  e.g. China has no monthly 2025 data in the preview API as of 2026-12-18 and ends in 2024-12) and starts at the
  first month of the run of consecutively reported months ending there, not earlier than `min_start`;
  a partner-flow is dropped if that run is shorter than `min_months`;
- chapter selection (value_share of value up to selection_end) is unchanged from F-I.
"""
import json, sys
from pathlib import Path
import pandas as pd
from trackf.panel import load_cache

F1_PARTNERS = {"TR": 792, "CN": 156, "IN": 699, "US": 842}


def contiguous_start(reported, end, min_start):
    months = pd.date_range(min_start, end, freq="MS")
    start = None
    for m in reversed(months):
        if m in reported:
            start = m
        else:
            break
    return start


def build(cache_dir, selection_json, cfg):
    raw = load_cache(cache_dir)
    raw["ds"] = pd.to_datetime(raw["period"], format="%Y%m")
    end = pd.Timestamp(cfg["end"] + "-01"); sel_end = pd.Timestamp(cfg["selection_end"] + "-01")
    min_start = pd.Timestamp(cfg["min_start"] + "-01")
    partners = {k: {"reporter": v, "flows": ["X", "M"]} for k, v in F1_PARTNERS.items()}
    sel = json.loads(Path(selection_json).read_text())["selected"]
    for s in sel:
        partners[s["name"]] = {"reporter": s["reporter"], "flows": s["flows"]}
    out, meta, cover = [], [], []
    for pname, pc in partners.items():
        for fl in pc["flows"]:
            sub = raw[(raw.reporter == pc["reporter"]) & (raw.flow == fl) & (raw.ds <= end)]
            reported = set(sub.loc[sub.reported, "ds"])
            last = max(reported) if reported else None
            if last is None or last < pd.Timestamp(cfg["min_end"] + "-01"):
                cover.append({"partner": pname, "flow": fl, "start": None, "end": None, "months": 0, "kept": False}); continue
            start = contiguous_start(reported, last, min_start)
            n = len(pd.date_range(start, last, freq="MS"))
            cover.append({"partner": pname, "flow": fl, "start": start.strftime("%Y-%m"), "end": last.strftime("%Y-%m"), "months": n,
                          "kept": n >= cfg["min_months"]})
            if n < cfg["min_months"]:
                continue
            months = pd.date_range(start, last, freq="MS")
            sub = sub[(sub.ds >= start) & (sub.ds <= last)]
            v = sub.dropna(subset=["chapter"]).pivot_table(index="ds", columns="chapter", values="value", aggfunc="sum")
            v = v.reindex(months).fillna(0.0)
            share = v.loc[:sel_end].sum().sort_values(ascending=False)
            cum = share.cumsum() / share.sum()
            chosen = list(cum.index[: int((cum < cfg["value_share"]).sum()) + 1])
            series = {f"{pname}_{fl}_HS{c}": v[c] for c in chosen}
            rest = [c for c in v.columns if c not in chosen]
            if rest:
                series[f"{pname}_{fl}_OTHER"] = v[rest].sum(axis=1)
            series[f"{pname}_{fl}_TOTAL"] = v.sum(axis=1)
            for uid, s in series.items():
                out.append(pd.DataFrame({"unique_id": uid, "ds": s.index, "y": s.values}))
                kind = uid.split("_")[-1]
                meta.append({"unique_id": uid, "partner": pname, "flow": fl, "kind": kind, "n_months": len(s),
                             "zero_months": int((s == 0).sum()),
                             "sel_share": float(share.get(kind[2:], 0) / share.sum()) if kind.startswith("HS") else None})
    return pd.concat(out, ignore_index=True), pd.DataFrame(meta), pd.DataFrame(cover)


if __name__ == "__main__":
    from hiertradenet.hier import add_national
    cache, selj, cfgp, outd = sys.argv[1:5]
    cfg = json.loads(Path(cfgp).read_text())
    p, m, c = build(cache, selj, cfg)
    p, m = add_national(p, m, cfg.get("national_start"))
    o = Path(outd); o.mkdir(parents=True, exist_ok=True)
    p.to_parquet(o / "panel.parquet", index=False); m.to_csv(o / "panel_meta.csv", index=False); c.to_csv(o / "partner_coverage.csv", index=False)
    print(len(m), "series;", len(p), "rows"); print(c.to_string()); print(m.groupby(["partner", "flow"]).size().to_string())
