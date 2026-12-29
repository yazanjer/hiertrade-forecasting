"""F-II round 4 pilot scoring (pilot log, 'F-II round 4'): fine-tuned Chronos-2 on 2023.

usage: PYTHONPATH=src python3 -m hiertradenet.pilot_round4 --base /tmp/fb3 --ft /tmp/ft_val --panel /tmp/f2panel --out experiments/pilots/f2_r4
"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from trackf.eval.protocol import metrics
from hiertradenet.pilot_round3 import boot_gm, level_of

ROOT = Path(__file__).resolve().parents[2]
KEY = ["unique_id", "ds", "origin", "h"]
FLOOR = 0.1


def mase(fc, panel, P):
    per, _ = metrics(fc, panel, P)
    return per.set_index("unique_id").MASE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--ft", required=True); ap.add_argument("--panel", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--phase", default="val")
    a = ap.parse_args(); ph = a.phase
    P = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"][ph]
    panel = pd.read_parquet(Path(a.panel) / "panel.parquet")
    mem = {m: pd.read_parquet(Path(a.base) / ph / f"fc_{ph}_{m}.parquet")[KEY + ["yhat"]]
           for m in ("Q-FM-c2-cov-xl", "Q-AutoETS", "Q-AutoARIMA")}
    def hybrid(fm):
        d = fm.merge(mem["Q-AutoETS"], on=KEY, suffixes=("", "_e")).merge(mem["Q-AutoARIMA"], on=KEY, suffixes=("", "_a"))
        d["yhat"] = 0.5 * d.yhat + 0.25 * d.yhat_e + 0.25 * d.yhat_a
        return d[KEY + ["yhat"]]
    pers = {"Base-FM": mase(hybrid(mem["Q-FM-c2-cov-xl"]), panel, P), "Chronos-2 zero-shot": mase(mem["Q-FM-c2-cov-xl"], panel, P)}
    r2c = ROOT / "experiments/final" / f"fc_R2-c_{ph}.parquet"
    if r2c.exists():
        pers["R2-c (round 2, test-year forecasts)"] = mase(pd.read_parquet(r2c)[KEY + ["yhat"]], panel, P)
    files = sorted(glob.glob(str(Path(a.ft) / f"fc_{ph}_*-s*.parquet")))
    by_var = {}
    for f in files:
        v, s = re.match(rf"fc_{ph}_(.+)-s(\d+)\.parquet", Path(f).name).groups()
        by_var.setdefault(v, []).append(pd.read_parquet(f)[KEY + ["yhat"]])
    seeds = {}
    for v, fcs in by_var.items():
        ms = [mase(fc, panel, P) for fc in fcs]
        pers[f"{v} (mean of {len(ms)} seeds)"] = pd.concat(ms, axis=1).mean(axis=1)
        hs = [mase(hybrid(fc), panel, P) for fc in fcs]
        pers[f"Base-FM with {v}"] = pd.concat(hs, axis=1).mean(axis=1)
        seeds[v] = [float(m.mean()) for m in ms]
    base, zs = pers["Base-FM"], pers["Chronos-2 zero-shot"]
    rows = []
    for k, x in pers.items():
        x = x.reindex(base.index)
        r = {"method": k, "mean": x.mean(), "median": x.median()}
        for L in ("national", "partner", "bottom"):
            r[L] = x[[level_of(i) == L for i in x.index]].mean()
        for nm, ref in (("base", base), ("zs", zs)):
            ok = (x >= FLOOR) & (ref.reindex(x.index) >= FLOOR)
            r[f"gm_{nm}"], r[f"gm_{nm}_lo"], r[f"gm_{nm}_hi"] = boot_gm((x[ok] / ref.reindex(x.index)[ok]).values)
        if k != "Base-FM":
            r["better_than_base"] = int((x < base).sum()); r["wilcoxon_p_base"] = float(wilcoxon(x, base).pvalue)
        rows.append(r)
    s = pd.DataFrame(rows)
    s["GO"] = [(m not in ("Base-FM", "Chronos-2 zero-shot")) and g <= 0.98 and hi < 1 and z <= 0.99
               for m, g, hi, z in zip(s.method, s.gm_base, s.gm_base_hi, s.gm_zs)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s.to_csv(out / f"r4_{ph}.csv", index=False)
    pd.concat([v.rename("MASE").reset_index().assign(method=k) for k, v in pers.items()]).to_csv(out / f"r4_per_node_{ph}.csv", index=False)
    (out / f"r4_info_{ph}.json").write_text(json.dumps({"seed_mean_mase": seeds, "files": [Path(f).name for f in files]}, indent=1))
    pd.set_option("display.width", 250); print(json.dumps(seeds)); print(s.round(4).to_string())


if __name__ == "__main__":
    main()
