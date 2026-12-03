"""Run one ScienceSage AutoPilot (STORM-based) report with the production entry point backend/run_storm_gpt.py.

Plan v6 stack (code/stack.py): Gemini-4-argon for every LLM role, Web/Patent via Gemini grounding, frozen worktree
code_references/sciencesage-eval-v6. Other arguments = production defaults
(the API passes only --topic/--retriever/--style-id/--writing-purpose/--output-dir).
Run with co_storm_env python. Usage: run_autopilot.py --topic-id ID --topic T --purpose P --retriever Auto --style-id wikipedia --out DIR
"""
import argparse, datetime, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pg_auth  # noqa: E402
from stack import WORKTREES, gen_model, sciencesage_env  # noqa: E402


def token_usage(out):
    tin = tout = calls = 0
    for p in out.rglob("llm_call_history.jsonl"):
        for line in open(p, errors="ignore"):
            try:
                u = json.loads(line).get("usage") or {}
            except Exception:
                continue
            tin += u.get("prompt_tokens") or 0; tout += u.get("completion_tokens") or 0; calls += 1
    return {"prompt_tokens": tin, "completion_tokens": tout, "calls": calls}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic-id", required=True); ap.add_argument("--topic", required=True)
    ap.add_argument("--purpose", default=""); ap.add_argument("--retriever", default="Auto")
    ap.add_argument("--style-id", default="wikipedia"); ap.add_argument("--out", required=True)
    ap.add_argument("--timeout-min", type=float, default=90)
    ap.add_argument("--snapshot", default="v2", choices=sorted(WORKTREES))
    a = ap.parse_args()
    WORKTREE = WORKTREES[a.snapshot]
    pg_auth.load_repo_env()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("SCIENCESAGE_PYTHON", sys.executable)
    env = dict(sciencesage_env(os.environ), PYTHONPATH=f"{WORKTREE}:{HERE / 'mps_shim'}", SS_PAD_MULTIPLE="128",  # MPS shape shim (see mps_shim/)
               PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               COSTORM_REQUEST_TIMEOUT_SEC=os.environ.get("COSTORM_REQUEST_TIMEOUT_SEC", "12"))
    cmd = [py, "-u", "run_storm_gpt.py", "--topic", a.topic, "--retriever", a.retriever, "--style-id", a.style_id,
           "--writing-purpose", a.purpose, "--output-dir", str(out)]
    t0 = time.time(); status, err = "completed", ""
    with open(out / "runner_stdout.log", "w") as log:
        try:
            rc = subprocess.run(cmd, cwd=WORKTREE / "backend", env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=a.timeout_min * 60).returncode
            if rc != 0:
                status, err = "failed", f"exit {rc}"
        except subprocess.TimeoutExpired:
            status, err = "failed", "timeout"
    if status == "completed" and not (out / "report.md").exists():
        status, err = "failed", "report.md missing"
    meta = {"system": "sciencesage_autopilot", "snapshot": a.snapshot, "model": gen_model(), "retriever": a.retriever, "style": a.style_id,
            "topic_id": a.topic_id, "topic": a.topic, "purpose": a.purpose, "status": status, "error": err,
            "seconds": round(time.time() - t0, 1), "usage": token_usage(out),
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: meta[k] for k in ("topic_id", "status", "seconds", "error")}))


if __name__ == "__main__":
    main()
