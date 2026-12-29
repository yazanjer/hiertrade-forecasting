"""F-II job: build the F-II panel from r/f2-pull and compute base forecasts for every node of the hierarchy.

PHASES (default bt,val,test,test2): for each phase, trackf.models.prob_run with parts chronos,stat
(Chronos-2 with covariates and cross-learning = F-I 'FM-c2-cov-xl', AutoETS, AutoARIMA, SeasonalNaive; quantiles 0.1..0.9)
and, when TIMESFM=1, TimesFM. Outputs saved to $WORK/results/r/f2-base-<phase>.
A 4-series smoke run precedes the full run.
"""
import json, os, subprocess, sys, tarfile, time, datetime, glob
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from trackf.data.gate1_job import push_dir, sh, STORE, WORK  # noqa: E402

PHASES = os.environ.get("PHASES", "bt,val,test,test2").split(",")
PARTS = "timesfm,chronos" if os.environ.get("TIMESFM") == "1" else "chronos"
TFM_ONLY = [p for p in os.environ.get("TFM_ONLY_PHASES", "").split(",") if p]   # TimesFM only, pushed to r/f2-tfm-<phase>
MIN_HIST = int(os.environ.get("MIN_HIST", "0"))  # backtest phases: keep series with >= MIN_HIST months before the first origin
OUT = WORK / "f2"; T0 = time.time()


def status(state, extra=None):
    s = {"job": "f2-base", "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3),
         "commit": sh("git rev-parse HEAD", cwd=ROOT).stdout.strip(), "phases": PHASES}
    s.update(extra or {}); p = WORK / "status_f2_base.json"; p.write_text(json.dumps(s, indent=1))
    push_dir([p], "r/status-f2-base", f"status {state}"); print("STATUS", json.dumps(s), flush=True)


def main():
    status("started")
    d = WORK / "pull"
    sh(f"rm -rf {d} && cp -r {STORE}/r/f2-pull {d}")
    for t in ("trackf_f2_comtrade_raw.tar.gz", "trackf_f2_aux_raw.tar.gz"):
        with tarfile.open(d / t) as tf:
            tf.extractall(WORK, filter="data")
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    r = subprocess.run([sys.executable, "-m", "hiertradenet.panel2", str(WORK / "comtrade_cache"), str(d / "partner_selection.json"),
                        str(ROOT / "configs/data/f2_panel.json"), str(OUT / "panel")], env=env, capture_output=True, text=True)
    print(r.stdout[-3000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0:
        status("failed", {"ok": False, "error": "panel: " + r.stderr[-600:]}); sys.exit(1)
    if os.environ.get("DROP_ENDED") == "1":
        # series that end before the panel end (CN: no 2025 data) are removed for phases whose origins pass their end;
        # Chronos-2 requires every series to reach the origin. Used for phase test2 only.
        import pandas as pd
        pnl = pd.read_parquet(OUT / "panel" / "panel.parquet"); mt = pd.read_csv(OUT / "panel" / "panel_meta.csv")
        last = pnl.groupby("unique_id").ds.max(); keep = last[last == pnl.ds.max()].index
        pnl[pnl.unique_id.isin(keep)].to_parquet(OUT / "panel" / "panel.parquet", index=False)
        mt[mt.unique_id.isin(keep)].to_csv(OUT / "panel" / "panel_meta.csv", index=False)
        print("DROP_ENDED kept", len(keep), "of", len(last), flush=True)
    elif os.environ.get("SKIP_PANEL_PUSH") != "1":
        push_dir([OUT / "panel" / f for f in ("panel.parquet", "panel_meta.csv", "partner_coverage.csv")], "r/f2-panel", "F-II panel")
    py = sys.executable
    common = f"--panel {OUT}/panel/panel.parquet --meta {OUT}/panel/panel_meta.csv --aux {WORK}/aux"
    sm = subprocess.run(f"{py} -m trackf.models.prob_run {common} --out {OUT}/smoke --phase val --parts {PARTS},stat --series-limit 4 --n-jobs 2",
                        shell=True, env=env, capture_output=True, text=True)
    print(sm.stdout[-800:], sm.stderr[-2500:], flush=True)
    if sm.returncode != 0:
        status("failed", {"ok": False, "error": "smoke: " + sm.stderr[-600:]}); sys.exit(1)
    status("smoke_ok")
    ncpu = os.cpu_count() or 8
    th = max(1, ncpu // max(1, len(PHASES)))
    procs = []
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"]
    def phase_common(ph):
        if not MIN_HIST:
            return common
        import pandas as pd
        pnl = pd.read_parquet(OUT / "panel" / "panel.parquet"); mt = pd.read_csv(OUT / "panel" / "panel_meta.csv")
        o1 = pd.Timestamp(proto[ph]["origins"][0] + "-01"); o2 = pd.Timestamp(proto[ph]["origins"][1] + "-01")
        g = pnl.groupby("unique_id").ds; first, last = g.min(), g.max()
        keep = first[(first <= o1 - pd.DateOffset(months=MIN_HIST - 1)) & (last >= o2)].index
        dd = OUT / f"panel_{ph}"; dd.mkdir(parents=True, exist_ok=True)
        pnl[pnl.unique_id.isin(keep)].to_parquet(dd / "panel.parquet", index=False); mt[mt.unique_id.isin(keep)].to_csv(dd / "panel_meta.csv", index=False)
        print("phase", ph, "series kept", len(keep), "of", len(first), flush=True)
        return f"--panel {dd}/panel.parquet --meta {dd}/panel_meta.csv --aux {WORK}/aux"
    for ph in PHASES:
        cm = phase_common(ph)
        cmd = (f"{py} -m trackf.models.prob_run {cm} --out {OUT}/{ph} --phase {ph} --parts stat --n-jobs {th} > {OUT}/{ph}_stat.log 2>&1; "
               f"{py} -m trackf.models.prob_run {cm} --out {OUT}/{ph} --phase {ph} --parts {PARTS} --n-jobs {th} > {OUT}/{ph}_fm.log 2>&1")
        procs.append((ph, subprocess.Popen(cmd, shell=True, env=env)))
    res = {}
    for ph, p in procs:
        res[ph] = p.wait()
        files = sorted(glob.glob(str(OUT / ph / "*"))) + [str(OUT / f"{ph}_stat.log"), str(OUT / f"{ph}_fm.log")]
        push_dir(files, f"r/f2-base-{ph}", f"F-II base forecasts {ph} rc={res[ph]}")
        status("running", {"done": {k: v for k, v in res.items()}})
    for ph in TFM_ONLY:
        r = subprocess.run(f"{py} -m trackf.models.prob_run {common} --out {OUT}/tfm_{ph} --phase {ph} --parts timesfm > {OUT}/tfm_{ph}.log 2>&1",
                           shell=True, env=env)
        res["tfm_" + ph] = r.returncode
        push_dir(sorted(glob.glob(str(OUT / f"tfm_{ph}" / "*"))) + [str(OUT / f"tfm_{ph}.log")], f"r/f2-tfm-{ph}", f"F-II TimesFM {ph} rc={r.returncode}")
        status("running", {"done": dict(res)})
    ok = all(v == 0 for v in res.values())
    status("done" if ok else "failed", {"ok": ok, "rc": res})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
        status("failed", {"ok": False, "error": str(e)[:500]}); sys.exit(1)
