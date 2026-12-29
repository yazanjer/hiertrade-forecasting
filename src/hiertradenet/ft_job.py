"""F-II GPU job (round 4): fine-tuned Chronos-2 on the F-II panel.

For each phase in PHASES, variant in FT_VARIANTS and seed in SEEDS: fine-tune Chronos-2 on windows that end by the phase's
train_end (no scored-year data), then forecast the 12 rolling origins with covariates and cross-learning (as c2-cov-xl).
Forecasts -> $WORK/results/r/f2-ft-<phase> (fc_<phase>_<variant>-s<seed>.parquet). Checkpoints are saved
in the same folder. Env: PHASES, FT_VARIANTS, SEEDS, SMOKE (4 series, 5 steps).
"""
import datetime, json, os, shutil, subprocess, sys, tarfile, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from trackf.data.gate1_job import push_dir, sh, STORE, WORK  # noqa: E402

PHASES = os.environ.get("PHASES", "val").split(",")
VARIANTS = os.environ.get("FT_VARIANTS", "c2-ftxl-lora,c2-ftxl-full").split(",")
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1").split(",")]
SMOKE = os.environ.get("SMOKE") == "1"
OUT = WORK / "f2ft"; T0 = time.time()
QS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def status(state, extra=None):
    s = {"job": "f2-ft", "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3),
         "commit": sh("git rev-parse HEAD", cwd=ROOT).stdout.strip(), "phases": PHASES, "variants": VARIANTS, "seeds": SEEDS}
    s.update(extra or {}); p = WORK / "status_f2_ft.json"; p.write_text(json.dumps(s, indent=1))
    if not SMOKE:
        push_dir([p], "r/status-f2-ft", f"status {state}")
    print("STATUS", json.dumps(s), flush=True)


def run_ft(variant, seed, panel, meta, cal, brent, phase, cfg, ckpt_dir, steps=None):
    """tsfm_run.run with the model on the GPU and the fine-tuned checkpoint kept in ckpt_dir."""
    import numpy as np, pandas as pd, torch
    from chronos import Chronos2Pipeline
    from chronos.chronos2.preprocess import from_data_frame
    from trackf.eval.protocol import month, origins
    from trackf.models import tsfm_run
    from trackf.models.tradetsformer import CAL_COLS
    v = cfg["variants"][variant]; H = cfg["h"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = Chronos2Pipeline.from_pretrained(cfg["model_id"], device_map=dev, torch_dtype=torch.float32)
    torch.manual_seed(seed); np.random.seed(seed)
    tr = tsfm_run.frames(panel, cal, brent, month(phase["train_end"]), v["covariates"])
    inputs = from_data_frame(tr, target_columns=["target"], prediction_length=H, known_covariates_names=CAL_COLS,
                             id_column="item_id", timestamp_column="timestamp")
    t = time.time()
    pipe = pipe.fit(inputs, prediction_length=H, finetune_mode=v["ft_mode"], learning_rate=v["lr"],
                    num_steps=steps or (5 if SMOKE else v["steps"]), batch_size=v["batch_size"],
                    context_length=v.get("context_length", cfg["context_length"]), seed=seed, output_dir=str(ckpt_dir))
    t_fit = time.time() - t
    ids = meta.unique_id.tolist(); rows = []
    for o in origins(phase):
        df = tsfm_run.frames(panel, cal, brent, o, v["covariates"]); df = df[df.item_id.isin(ids)]
        fdf = tsfm_run.future(df.item_id.unique(), cal, o, H, v["covariates"])
        p = pipe.predict_df(df, future_df=fdf, cross_learning=v["cross_learning"], id_column="item_id", timestamp_column="timestamp",
                            target="target", prediction_length=H, quantile_levels=QS,
                            context_length=v.get("context_length", cfg["context_length"]), batch_size=128)
        col = "predictions" if "predictions" in p.columns else "0.5"
        p = p.rename(columns={"item_id": "unique_id", "timestamp": "ds"}); p["origin"] = o
        p["h"] = ((p.ds.dt.year - o.year) * 12 + p.ds.dt.month - o.month).astype(int)
        p["yhat"] = np.clip(np.expm1(np.clip(p[col].values, None, 60)), 0, None)
        for q in QS:
            p[f"q{q}"] = np.clip(np.expm1(np.clip(p[str(q)].values, None, 60)), 0, None)
        rows.append(p[["unique_id", "ds", "origin", "h", "yhat"] + [f"q{q}" for q in QS]])
    return pd.concat(rows, ignore_index=True), t_fit


def save_weights(ckpt_dir, tag):
    """Tar the checkpoint; it is saved beside the forecasts."""
    tar = OUT / f"ckpt_{tag}.tar.gz"
    with tarfile.open(tar, "w:gz") as tf:
        tf.add(ckpt_dir, arcname=tag)
    mb = tar.stat().st_size / 1e6; res = {"mb": round(mb, 1)}
    return res, (None if SMOKE else tar)


def main():
    import pandas as pd
    from trackf.models.tts_run import load_brent
    status("started")
    if not SMOKE:
        d = WORK / "pull"
        sh(f"rm -rf {d} && cp -r {STORE}/r/f2-pull {d}")
        with tarfile.open(d / "trackf_f2_aux_raw.tar.gz") as tf:
            tf.extractall(WORK, filter="data")
        pd_ = WORK / "panel"
        sh(f"rm -rf {pd_} && cp -r {STORE}/r/f2-panel {pd_}")
    else:
        pd_ = Path(os.environ["SMOKE_PANEL"])
    aux = WORK / "aux"
    cfg = json.loads((ROOT / "configs/gate3/tsfm.json").read_text())
    proto = json.loads((ROOT / "configs/gate2/protocol.json").read_text())["phases"]
    panel0 = pd.read_parquet(pd_ / "panel.parquet"); meta0 = pd.read_csv(pd_ / "panel_meta.csv")
    cal = pd.read_csv(ROOT / "data_static/calendar_monthly.csv", parse_dates=["ds"]); brent = load_brent(aux)
    OUT.mkdir(parents=True, exist_ok=True); log = []
    if not SMOKE:   # smoke: 4 series, 5 steps, every variant, before any full run
        from trackf.eval.protocol import month
        ph0 = proto[PHASES[0]]; last0 = month(ph0["origins"][1])
        ids4 = meta0.unique_id.tolist()[:4]
        try:
            for v in VARIANTS:
                fc, _ = run_ft(v, 0, panel0[(panel0.ds <= last0) & panel0.unique_id.isin(ids4)], meta0[meta0.unique_id.isin(ids4)],
                               cal, brent[brent.ds <= last0], ph0, cfg, OUT / f"smoke_{v}", steps=5)
                assert len(fc) > 0 and fc.yhat.notna().all()
                shutil.rmtree(OUT / f"smoke_{v}", ignore_errors=True)
        except Exception:
            status("failed", {"ok": False, "error": "smoke: " + traceback.format_exc()[-1500:]}); sys.exit(1)
        status("smoke_ok")
    for ph in PHASES:
        phase = proto[ph]
        from trackf.eval.protocol import month, scored
        last = month(phase["origins"][1])
        panel, meta = panel0[panel0.ds <= last], meta0
        endp = panel.groupby("unique_id").ds.max()
        keep = endp[endp == last].index                      # Chronos-2 needs every series to reach the last origin
        if SMOKE:
            keep = keep[:4]
        panel, meta = panel[panel.unique_id.isin(keep)], meta[meta.unique_id.isin(keep)]
        files = []
        for v in VARIANTS:
            for s in SEEDS:
                tag = f"{ph}_{v}-s{s}"; ck = OUT / f"ck_{tag}"
                try:
                    fc, t_fit = run_ft(v, s, panel, meta, cal, brent[brent.ds <= last], phase, cfg, ck)
                    fc = scored(fc, phase); f = OUT / f"fc_{ph}_{v}-s{s}.parquet"; fc.to_parquet(f, index=False); files.append(f)
                    w, small = save_weights(ck, tag)
                    if small is not None:
                        files.append(small)
                    log.append({"phase": ph, "variant": v, "seed": s, "fit_sec": round(t_fit, 1), "n_series": len(keep), "weights": w})
                    shutil.rmtree(ck, ignore_errors=True)
                except Exception:
                    log.append({"phase": ph, "variant": v, "seed": s, "error": traceback.format_exc()[-1500:]})
                    print(log[-1]["error"], flush=True)
                lp = OUT / f"ft_log_{ph}.json"; lp.write_text(json.dumps(log, indent=1))
                status("running", {"log": log})
        if not SMOKE:
            push_dir(files + [OUT / f"ft_log_{ph}.json"], f"r/f2-ft-{ph}", f"F-II fine-tuned Chronos-2 {ph}")
    ok = all("error" not in r for r in log)
    status("done" if ok else "failed", {"ok": ok, "log": log})


if __name__ == "__main__":
    main()
