"""Build and execute all generation runs (E1-E5), resumable. Each run writes runs/<exp>/<cond>/<topic_id>/ with
run_meta.json (or meta.json for baselines) and is normalized right after completion.

Plan v6 (topics_v6.jsonl, Gemini stack; see Publication/paper/draft_plan.md).
Usage (inside a compute_submit job):  python3 -I code/orchestrate.py [--pilot] [--only E1,E3] [--runs FILE] [--dry-run]
Concurrency per system is capped (env overrides: CONC_SS, CONC_STORM, CONC_GEMINI); total stays within $PGSAGE_CPU_BUDGET.
OpenAlex budget guard: a ScienceSage run that may query OpenAlex (Auto/Paper retriever) is not started while the API key's
remaining budget is below OA_MIN_USD (default 0.15); it is logged as skipped-budget and does not use up an attempt.
"""
import argparse, json, os, subprocess, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EV = HERE.parent
# One interpreter per system (see evaluation/README.md): ScienceSage (this repo's requirements), upstream knowledge-storm
# 1.1.0, the Gemini quickstart backend, and the judges/normalizer. Each defaults to the current interpreter.
PY = {"sciencesage": os.getenv("SSDR_PYTHON") or sys.executable, "storm": os.getenv("STORM_PYTHON") or sys.executable,
      "gemini": os.getenv("GEMINI_QS_PYTHON") or sys.executable, "sys": os.getenv("JUDGE_PYTHON") or sys.executable}
NORM_SYS = {"sciencesage": "sciencesage", "storm": "storm_upstream", "gemini": "gemini_quickstart"}
PILOT = {"pub01", "pg02"}  # plan v6 pilot: one external (also E4) and one internal (also E2/SLR) topic
MAX_ATTEMPTS = 2
# Plan v6 priority (authors, 2026-11-25): 1 = three-system comparison, 2 = rest of E1 + E2, 3 = E4
PRIORITY = {("E1", "Auto"): 1, ("E3", "storm_upstream"): 1, ("E5", "gemini_quickstart"): 1, ("E4", "nofeedback"): 3, ("E4", "simuser"): 3}


def load(name):
    return [json.loads(l) for l in open(EV / "config" / name)]


def build_jobs():
    """Plan v6/v7 matrix on the topic file (EVAL_TOPICS, default config/topics_v6.jsonl: 20 external + 20 internal),
    written under EVAL_RUNS (default runs/). V1/AutoV1 = ScienceSage v1 snapshot (development set only; on the
    evaluation topics the plan-v6 reports are reused)."""
    sys.path.insert(0, str(HERE))
    from runs_index import RUNS, TOPICS_FILE

    topics = [json.loads(l) for l in open(TOPICS_FILE)]
    ext = [t for t in topics if t["group"] == "external"]
    internal = [t for t in topics if t["group"] == "internal"]
    jobs = []

    def add(exp, cond, t, system, script, extra):
        jobs.append({"exp": exp, "cond": cond, "topic_id": t["id"], "topic": t["topic"], "purpose": t.get("purpose", ""),
                     "system": system, "script": script, "extra": extra, "out": str(RUNS / exp / cond / t["id"]),
                     "priority": PRIORITY.get((exp, cond), 2)})

    for t in topics:  # E1 sources (E1/Auto is also the ScienceSage side of E3/E5 and the Wiki side of E2)
        for r in ["Auto", "Web", "Paper", "Patent"]:
            add("E1", r, t, "sciencesage", "run_autopilot.py", ["--retriever", r, "--style-id", "wikipedia"])
    for t in topics:  # ScienceSage v1 for the ablation; only selected with --conds V1/AutoV1
        add("V1", "AutoV1", t, "sciencesage", "run_autopilot.py",
            ["--retriever", "Auto", "--style-id", "wikipedia", "--snapshot", "v1"])
    for t in topics:  # plan v7.1: Free style (AutoPilot, Auto source)
        add("E6", "Free", t, "sciencesage", "run_autopilot.py", ["--retriever", "Auto", "--style-id", "Free"])
    for t in internal:
        add("E1", "SLR", t, "sciencesage", "run_autopilot.py", ["--retriever", "SLR", "--style-id", "wikipedia"])
        add("E2", "JTBDbyConsumer", t, "sciencesage", "run_autopilot.py", ["--retriever", "Auto", "--style-id", "JTBDbyConsumer"])
    for t in topics:
        add("E3", "storm_upstream", t, "storm", "run_storm_upstream.py", [])
        add("E5", "gemini_quickstart", t, "gemini", "run_gemini_baseline.py", ["--effort", "medium"])
    for t in ext:
        intent = t["purpose"]
        for m in ["nofeedback", "simuser"]:
            j = dict(t, purpose="")  # E4: the system gets no purpose; the simulated user holds the intent
            add("E4", m, j, "sciencesage", "run_copilot.py",
                ["--mode", m, "--intent", intent, "--retriever", "Auto", "--style-id", "wikipedia", "--budget", "10", "--feedback-at", "1,4,7"])
        add("E6", "FreeCoPilot", dict(t, purpose=""), "sciencesage", "run_copilot.py",
            ["--mode", "simuser", "--intent", intent, "--retriever", "Auto", "--style-id", "Free", "--budget", "10", "--feedback-at", "1,4,7"])
    return jobs


def meta_path(out):
    for n in ("run_meta.json", "meta.json"):
        p = Path(out) / n
        if p.exists():
            return p
    return None


def is_done(job):
    p = meta_path(job["out"])
    return bool(p) and json.load(open(p)).get("status") == "completed" and (Path(job["out"]) / "report_norm.md").exists()


def attempts(job):
    p = Path(job["out"]) / "_attempts"
    return int(p.read_text()) if p.exists() else 0


LOCK = threading.Lock()
OA_MIN_USD = float(os.environ.get("OA_MIN_USD", "0.15"))


def uses_openalex(job):
    return job["system"] == "sciencesage" and "--retriever" in job["extra"] and \
        job["extra"][job["extra"].index("--retriever") + 1] in ("Auto", "Paper")


def openalex_remaining():
    """Remaining OpenAlex budget (daily + prepaid, USD) for the repo key; None if the check itself fails."""
    import urllib.parse, urllib.request
    sys.path.insert(0, str(HERE)); import pg_auth
    pg_auth.load_repo_env()
    q = urllib.parse.urlencode({"api_key": os.environ.get("OPENALEX_API_KEY", "")})
    try:
        rl = json.load(urllib.request.urlopen(f"https://api.openalex.org/rate-limit?{q}", timeout=30))["rate_limit"]
        return (rl.get("daily_remaining_usd") or 0) + (rl.get("prepaid_remaining_usd") or 0)
    except Exception:
        return None


def log(msg):
    with LOCK:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        runs_name = os.environ.get("EVAL_RUNS", "runs")
        log_name = "orchestrator.log" if runs_name == "runs" else f"orchestrator_{runs_name}.log"
        with open(EV / "logs" / log_name, "a") as f:
            f.write(line + "\n")


def run_job(job, sems):
    out = Path(job["out"]); out.mkdir(parents=True, exist_ok=True)
    with sems[job["system"]]:
        # Re-check right before starting (another pass may have finished it meanwhile) and claim the run with a lock
        # file holding the PID, so two orchestrator passes never run or overwrite the same run.
        if is_done(job):
            return "completed"
        lock = out / "_running"
        try:
            pid = int(lock.read_text()) if lock.exists() else None
            if pid and pid != os.getpid():
                os.kill(pid, 0)  # raises if that orchestrator is gone
                return "skipped-running"
        except (ProcessLookupError, ValueError):
            pass
        lock.write_text(str(os.getpid()))
        try:
            return _run_job_locked(job, out)
        finally:
            lock.unlink(missing_ok=True)


def _run_job_locked(job, out):
    if uses_openalex(job):
        rem = openalex_remaining()
        if rem is not None and rem < OA_MIN_USD:
            log(f"{job['exp']}/{job['cond']}/{job['topic_id']}: skipped-budget (OpenAlex remaining ${rem:.3f})")
            return "skipped-budget"
    n = attempts(job) + 1
    (out / "_attempts").write_text(str(n))
    for stale in ("run_meta.json", "meta.json", "report_norm.md"):
        (out / stale).unlink(missing_ok=True)
    cmd = [PY[job["system"]], "-I", str(HERE / job["script"]), "--topic-id", job["topic_id"], "--topic", job["topic"],
           "--out", str(out), "--purpose", job["purpose"]] + job["extra"]
    env = dict(os.environ, SCIENCESAGE_PYTHON=PY["sciencesage"])
    t0 = time.time()
    with open(out / "harness.log", "w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=str(EV))
    p = meta_path(out)
    st = json.load(open(p)).get("status") if p else "no-meta"
    if st == "completed":
        nr = subprocess.run([PY["sys"], "-I", str(HERE / "normalize.py"), NORM_SYS[job["system"]], str(out)],
                            capture_output=True, text=True)
        if nr.returncode != 0:
            st = "normalize-failed"; (out / "normalize_error.log").write_text(nr.stderr[-4000:])
    elif gateway_outage(out):  # the LLM gateway was down: not the system's fault, so the attempt is not counted
        (out / "_attempts").write_text(str(n - 1))
        st = "failed-gateway"
    log(f"{job['exp']}/{job['cond']}/{job['topic_id']} attempt {n}: {st} ({time.time() - t0:.0f}s)")
    return st


GATEWAY_ERRORS = ("no healthy upstream", "ServiceUnavailableError", "APIConnectionError", "502 Bad Gateway",
                  "503 Service Unavailable")


def gateway_outage(out):
    """True when the run's logs end in a gateway/transport error (e.g. the 2026-11-26 21:02 'no healthy upstream')."""
    for name in ("runner_stdout.log", "harness.log"):
        p = Path(out) / name
        if p.exists():
            with open(p, "rb") as f:
                f.seek(max(0, p.stat().st_size - 20000))
                tail = f.read().decode("utf-8", "replace")
            if any(e in tail for e in GATEWAY_ERRORS):
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true"); ap.add_argument("--only", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--runs", default="", help="file with one run id per line (e.g. E1/Paper/pg02); only these are run")
    ap.add_argument("--conds", default="", help="comma-separated exp/cond to run (e.g. E1/Auto,E3/storm_upstream)")
    a = ap.parse_args()
    (EV / "logs").mkdir(exist_ok=True)
    jobs = build_jobs()
    if a.pilot:
        jobs = [j for j in jobs if j["topic_id"] in PILOT]
    if a.only:
        keep = set(a.only.split(",")); jobs = [j for j in jobs if j["exp"] in keep]
    if a.conds:  # e.g. E1/Auto,E3/storm_upstream
        keep = set(a.conds.split(",")); jobs = [j for j in jobs if f"{j['exp']}/{j['cond']}" in keep]
    else:
        jobs = [j for j in jobs if j["exp"] != "V1"]
    if a.runs:
        keep = set(l.strip() for l in open(a.runs) if l.strip())
        jobs = [j for j in jobs if f"{j['exp']}/{j['cond']}/{j['topic_id']}" in keep]
    # priority tiers first; within a tier, round-robin across (exp, cond) so partial results stay balanced
    rr = []
    for tier in sorted({j["priority"] for j in jobs}):
        groups = defaultdict(list)
        for j in jobs:
            if j["priority"] == tier:
                groups[(j["exp"], j["cond"])].append(j)
        i = 0
        while any(i < len(g) for g in groups.values()):
            rr += [g[i] for g in groups.values() if i < len(g)]; i += 1
    jobs = rr
    todo = [j for j in jobs if not is_done(j) and attempts(j) < MAX_ATTEMPTS]
    by = defaultdict(int)
    for j in todo:
        by[f"{j['exp']}/{j['cond']}"] += 1
    log(f"jobs total={len(jobs)} todo={len(todo)} " + json.dumps(by))
    if a.dry_run:
        return
    # ScienceSage/STORM embed snippets locally on the Mac GPU (MPS); >2 concurrent runs exhausted MPS memory.
    conc = {"sciencesage": int(os.environ.get("CONC_SS", "2")), "storm": int(os.environ.get("CONC_STORM", "1")),
            "gemini": int(os.environ.get("CONC_GEMINI", "2"))}
    sems = {k: threading.Semaphore(v) for k, v in conc.items()}
    # one pool per system, so a queue of ScienceSage jobs never blocks STORM / Gemini jobs (head-of-line blocking)
    by_sys = defaultdict(list)
    for j in todo:
        by_sys[j["system"]].append(j)
    results = []
    pools = {k: ThreadPoolExecutor(max_workers=conc[k]) for k in by_sys}
    futs = [pools[k].submit(run_job, j, sems) for k, js in by_sys.items() for j in js]
    for f in futs:
        results.append(f.result())
    for p in pools.values():
        p.shutdown()
    done = sum(1 for j in jobs if is_done(j))
    log(f"finished: {done}/{len(jobs)} completed; this pass statuses: " + json.dumps({s: results.count(s) for s in set(results)}))


if __name__ == "__main__":
    main()
