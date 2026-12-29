"""Paper F-II data job: extend the F-I mirror panel with more monthly reporters and with 2025.

Steps (resumable; every Comtrade response cached with URL and retrieval time, as in F-I):
 1. Restore the own result branch (resume) or, on the first run, seed the cache with the F-I raw cache
    ($WORK/results/r/gate1-pull), so F-I calls are not repeated.
 2. Auxiliary sources (F-I list + monthly exchange rates of partner currencies from FRED).
 3. Candidate scan: annual TOTAL 2023 (X, M) and one monthly TOTAL probe per candidate reporter.
    Selection uses 2023 annual values only (training-period information; 2023 is the validation year,
    the selection does not look at 2024 or 2025). Partners with monthly reporting are ranked by value;
    flow X (resp. M) enters when its 2023 value >= min_x_usd (resp. min_m_usd); at most max_new_partners.
 4. Monthly AG2 pull of the old four partners through last_year and of the selected partners from
    new_earliest_year (first-year scan as in F-I), plus annual UAE AG2 and Iraq-reported totals.
 5. Pack and save to $WORK/results/r/f2-pull, write status.
"""
import json, os, sys, tarfile, time, datetime
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("RESULT_BRANCH", "r/f2-pull")
os.environ.setdefault("STATUS_BRANCH", "r/status-f2-pull")
from trackf.data.comtrade_pull import Client, plan_and_pull, coverage  # noqa: E402
from trackf.data import gate1_job as g1  # noqa: E402  (local result store)

WORK = Path(os.environ.get("WORK", "/workspace"))
BRANCH = os.environ["RESULT_BRANCH"]
STATUS_BRANCH = os.environ["STATUS_BRANCH"]
SEED_BRANCH = os.environ.get("SEED_BRANCH", "r/gate1-pull")
MAX_HOURS = float(os.environ.get("MAX_HOURS", "24"))
SMOKE = os.environ.get("SMOKE") == "1"
CACHE = WORK / "cache"
AUX = WORK / "aux"
T0 = time.time()
TGZ = "trackf_f2_comtrade_raw.tar.gz"

FX = {  # FRED monthly / daily exchange rates (national currency per USD unless noted)
    "fred_DEXCHUS.csv": "DEXCHUS", "fred_DEXINUS.csv": "DEXINUS", "fred_DEXKOUS.csv": "DEXKOUS",
    "fred_DEXJPUS.csv": "DEXJPUS", "fred_DEXUSEU.csv": "DEXUSEU", "fred_DEXBZUS.csv": "DEXBZUS",
    "fred_DEXTHUS.csv": "DEXTHUS", "fred_DEXMAUS.csv": "DEXMAUS", "fred_CCUSMA02TRM618N.csv": "CCUSMA02TRM618N",
    "fred_DTWEXBGS.csv": "DTWEXBGS",
}


def log(*a):
    print(*a, flush=True)


def status(state, extra=None):
    s = {"job": "f2-pull", "state": state, "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
         "elapsed_h": round((time.time() - T0) / 3600, 3)}
    s.update(extra or {})
    p = WORK / "status.json"; p.write_text(json.dumps(s, indent=1))
    g1.push_dir([p], STATUS_BRANCH, f"status {state}")
    log("STATUS", json.dumps(s))


def _restore_from(branch, tgz_name):
    d = WORK / f"restore_{branch.replace('/', '_')}"
    r = g1.sh(f"rm -rf {d} && cp -r {g1.STORE}/{branch} {d}", check=False)
    t = d / tgz_name
    if r.returncode != 0 or not t.exists():
        return 0
    with tarfile.open(t) as tf:
        tf.extractall(WORK / "seed", filter="data")
    src = WORK / "seed" / "comtrade_cache"
    (CACHE / "raw").mkdir(parents=True, exist_ok=True)
    n = 0
    for f in (src / "raw").glob("*.json"):
        dst = CACHE / "raw" / f.name
        if not dst.exists():
            f.replace(dst); n += 1
    if (src / "manifest.jsonl").exists():
        with open(CACHE / "manifest.jsonl", "a") as fh:
            fh.write((src / "manifest.jsonl").read_text())
    g1.sh(f"rm -rf {WORK / 'seed'} {d}")
    return n


def restore():
    own = _restore_from(BRANCH, TGZ)
    seed = _restore_from(SEED_BRANCH, "trackf_gate1_comtrade_raw.tar.gz")
    log(f"RESTORED own={own} seed={seed} total={len(list((CACHE / 'raw').glob('*.json')))}")


def aux():
    from trackf.data import aux_pull
    aux_pull.main(AUX)
    man = json.loads((AUX / "aux_manifest.json").read_text())
    for name, sid in FX.items():
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"
        try:
            r = requests.get(url, timeout=300)
            (AUX / name).write_bytes(r.content)
            man.append({"file": name, "url": url, "status": r.status_code, "bytes": len(r.content),
                        "retrieved_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()})
        except Exception as e:
            man.append({"file": name, "url": url, "status": -1, "error": str(e)[:200]})
    (AUX / "aux_manifest.json").write_text(json.dumps(man, indent=1))


def value(rec):
    if rec is None or rec["status"] != 200 or not rec["data"]:
        return 0.0
    return float(sum(float(x.get("primaryValue") or 0) for x in rec["data"]))


def scan(cfg, cl):
    rows = []
    for name, code in cfg["candidates"].items():
        r = {"name": name, "reporter": code}
        for fl in ("X", "M"):
            rec = cl.get("A", {"reporterCode": code, "partnerCode": cfg["partner_iraq"], "period": str(cfg["scan_year"]),
                               "cmdCode": "TOTAL", "flowCode": fl})
            if rec is None:
                return None
            r[f"{fl}_{cfg['scan_year']}"] = value(rec)
        rec = cl.get("M", {"reporterCode": code, "partnerCode": cfg["partner_iraq"], "period": cfg["scan_month_check"],
                           "cmdCode": "TOTAL", "flowCode": "X"})
        if rec is None:
            return None
        r["monthly"] = bool(rec["status"] == 200 and rec["data"])
        rows.append(r)
        log("SCAN", json.dumps(r))
    return rows


def select(cfg, rows):
    s, y = cfg["select"], cfg["scan_year"]
    ok = [r for r in rows if r["monthly"] and (r[f"X_{y}"] >= s["min_x_usd"] or r[f"M_{y}"] >= s["min_m_usd"])]
    ok.sort(key=lambda r: -(r[f"X_{y}"] + r[f"M_{y}"]))
    out = []
    for r in ok[: s["max_new_partners"]]:
        flows = [fl for fl, k in (("X", "min_x_usd"), ("M", "min_m_usd")) if r[f"{fl}_{y}"] >= s[k]]
        out.append({"name": r["name"], "reporter": r["reporter"], "earliest_year": cfg["new_earliest_year"], "flows": flows})
    return out


def pack():
    t = WORK / TGZ
    with tarfile.open(t, "w:gz") as tf:
        tf.add(CACHE, arcname="comtrade_cache")
    (WORK / "coverage.json").write_text(json.dumps(coverage(CACHE), indent=1))
    return t


def main(http_get=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    restore()
    status("started", {"cached": len(list((CACHE / 'raw').glob('*.json')))})
    if not SMOKE:
        aux()
    cfg = json.loads((ROOT / "configs/data/f2_pull.json").read_text())
    if SMOKE:
        cfg["candidates"] = dict(list(cfg["candidates"].items())[:3])
    cl = Client(CACHE, pace=cfg["pace_seconds"], deadline=T0 + (MAX_HOURS - 0.5) * 3600, log=log, http_get=http_get)

    def ck():
        t = pack()
        g1.push_dir([t, WORK / "coverage.json"], BRANCH, f"checkpoint {cl.new_calls} new calls")
        status("running", {"new_calls": cl.new_calls, "cached": len(list((CACHE / 'raw').glob('*.json'))), "quota_waits": cl.quota_waits})

    rows = scan(cfg, cl)
    if rows is None:
        ck(); status("incomplete", {"phase": "scan"}); return
    sel = select(cfg, rows)
    (WORK / "partner_selection.json").write_text(json.dumps({"scan": rows, "selected": sel, "rule": cfg["select"],
                                                             "scan_year": cfg["scan_year"]}, indent=1))
    log("SELECTED", json.dumps(sel))
    pcfg = {k: cfg[k] for k in ("partner_iraq", "last_year", "annual_series", "iraq_reported_annual", "monthly_cmd",
                                "scan_month", "checkpoint_every")}
    pcfg["monthly_series"] = cfg["old_monthly_series"] + sel
    ok = plan_and_pull(pcfg, cl, on_checkpoint=ck, smoke=SMOKE)
    t = pack()
    files = [t, WORK / "coverage.json", WORK / "partner_selection.json"]
    auxt = None
    if AUX.exists():
        auxt = WORK / "trackf_f2_aux_raw.tar.gz"
        with tarfile.open(auxt, "w:gz") as tf:
            tf.add(AUX, arcname="aux")
        files.append(auxt)
    g1.push_dir(files, BRANCH, f"final complete={ok} new_calls={cl.new_calls}")
    status("done" if ok else "incomplete", {"complete": ok, "new_calls": cl.new_calls, "quota_waits": cl.quota_waits,
                                            "cached": len(list((CACHE / 'raw').glob('*.json'))), "selected": [s["name"] for s in sel]})


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback; traceback.print_exc()
        try:
            status("failed", {"ok": False, "error": str(e)[:500]})
        except Exception:
            pass
        sys.exit(1)
