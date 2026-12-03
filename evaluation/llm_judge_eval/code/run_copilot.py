"""Drive a ScienceSage CoPilot (Co-STORM) session non-interactively over its stdin protocol.

Protocol (backend/run_costorm_gpt.py): prints "Topic:" then reads one line; every later prompt ends with
"Your utterance:" and reads one line: "__COSTORM_CONTROL__:continue", "__COSTORM_CONTROL__:report", or free-text feedback.
After a report request it writes report.md and prints "Report generated...". The session loop is open-ended, so
the driver stops the process after the report.

Conditions (E4):
  nofeedback : answer every prompt with "continue" for --budget prompts, then request the report.
  simuser    : identical budget, but at prompt indices --feedback-at a simulated user (Gemini-4-argon, conditioned on the
               hidden WildSeek intent; Co-STORM-style simulated user) writes a short steering utterance.
Plan v6 stack (code/stack.py): Gemini-4-argon for every LLM role, Web/Patent via Gemini grounding.
Run with co_storm_env python. Usage: run_copilot.py --topic-id ID --topic T --out DIR [--mode simuser --intent I]
"""
import argparse, datetime, json, os, queue, subprocess, sys, threading, time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pg_auth  # noqa: E402

from stack import WORKTREES, direct_api, gen_model, sciencesage_env  # noqa: E402
CONT, REPORT = "__COSTORM_CONTROL__:continue", "__COSTORM_CONTROL__:report"
SIM_PROMPT = """You are a researcher using an AI research assistant that runs a round-table discussion among AI experts about a topic.
Your private goal (do not quote it verbatim): {intent}
Topic: {topic}

Below is the latest part of the discussion and the assistant's current request to you.
Write ONE short message (1-2 sentences, max 50 words) that steers the discussion toward an aspect of your goal that has not yet
been covered well. Be specific and natural, like a real user. Do not mention that you have a hidden goal. Reply with the message only.

--- latest discussion ---
{context}
--- assistant request ---
{request}"""


def sim_user(topic, intent, context, request, usage):
    messages = [{"role": "user", "content": SIM_PROMPT.format(intent=intent, topic=topic, context=context[-6000:], request=request[-800:])}]
    if direct_api():  # OpenAI Chat Completions with OPENAI_API_KEY
        url = (os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {os.environ['OPENAI_API_KEY']}"}
        body = {"model": gen_model(), "max_completion_tokens": 6000, "messages": messages}
    else:
        base = os.environ["GEMINI_URL"].rstrip("/")
        proj, loc = os.environ.get("GEMINI_VERTEX_PROJECT", "genai-platform"), os.environ.get("GEMINI_VERTEX_LOCATION", "global")
        url = f"{base}/v1/projects/{proj}/locations/{loc}/endpoints/openapi/chat/completions"  # Vertex OpenAI-compatible
        headers = None
        body = {"model": gen_model(), "max_tokens": 6000, "messages": messages}
    for attempt in range(5):
        try:
            r = requests.post(url, headers=headers or pg_auth.headers(), json=body, timeout=300)
            r.raise_for_status()
            j = r.json(); u = j.get("usage", {})
            usage["prompt_tokens"] += u.get("prompt_tokens", 0); usage["completion_tokens"] += u.get("completion_tokens", 0)
            text = (j["choices"][0]["message"].get("content") or "").strip().replace("\n", " ")
            if text:
                return text
        except Exception:
            time.sleep(5 * (attempt + 1))
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--topic-id", required=True); ap.add_argument("--topic", required=True)
    ap.add_argument("--purpose", default="", help="writing purpose given to the system (E4: empty)")
    ap.add_argument("--intent", default="", help="hidden user intent for the simulated user")
    ap.add_argument("--mode", choices=["nofeedback", "simuser"], default="nofeedback")
    ap.add_argument("--budget", type=int, default=10, help="number of prompts answered before requesting the report")
    ap.add_argument("--feedback-at", default="1,4,7", help="1-based prompt indices where the simulated user speaks")
    ap.add_argument("--retriever", default="Auto"); ap.add_argument("--style-id", default="wikipedia")
    ap.add_argument("--out", required=True); ap.add_argument("--timeout-min", type=float, default=120)
    ap.add_argument("--snapshot", default="v2", choices=sorted(WORKTREES))
    a = ap.parse_args()
    WORKTREE = WORKTREES[a.snapshot]
    pg_auth.load_repo_env()
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("SCIENCESAGE_PYTHON", sys.executable)
    env = dict(sciencesage_env(os.environ), PYTHONPATH=f"{WORKTREE}:{HERE / 'mps_shim'}", SS_PAD_MULTIPLE="128",  # MPS shape shim (see mps_shim/)
               PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               COSTORM_REQUEST_TIMEOUT_SEC=os.environ.get("COSTORM_REQUEST_TIMEOUT_SEC", "12"))
    cmd = [py, "-u", "run_costorm_gpt.py", "--retriever", a.retriever, "--output-dir", str(out), "--style-id", a.style_id,
           "--writing-purpose", a.purpose, "--enable_log_print"]
    proc = subprocess.Popen(cmd, cwd=WORKTREE / "backend", env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    q = queue.Queue(); tlog = open(out / "driver_transcript.log", "w")

    def reader():
        for line in proc.stdout:
            tlog.write(line); tlog.flush(); q.put(line)
        q.put(None)

    threading.Thread(target=reader, daemon=True).start()
    feedback_at = {int(x) for x in a.feedback_at.split(",") if x.strip()} if a.mode == "simuser" else set()
    usage = {"prompt_tokens": 0, "completion_tokens": 0}
    events, buf, k, t0 = [], [], 0, time.time()
    deadline = t0 + a.timeout_min * 60
    status, err, report_requested = "running", "", False

    def send(text):
        proc.stdin.write(text + "\n"); proc.stdin.flush()

    try:
        while True:
            if time.time() > deadline:
                status, err = "failed", "timeout"; break
            try:
                line = q.get(timeout=30)
            except queue.Empty:
                if proc.poll() is not None:
                    status, err = "failed", f"runner exited {proc.returncode}"; break
                continue
            if line is None:
                status = status if status != "running" else "failed"; err = err or "runner stdout closed"; break
            buf.append(line)
            s = line.strip()
            if s == "Topic:":
                send(a.topic); buf = []; continue
            if s != "Your utterance:":
                continue
            request = "".join(buf[-6:]); context = "".join(buf)
            buf = []
            if report_requested:  # "Report generated..." prompt: we are done
                status = "completed"; break
            k += 1
            if k > a.budget:
                send(REPORT); report_requested = True
                events.append({"k": k, "action": "report", "t": round(time.time() - t0, 1)}); continue
            if k in feedback_at:
                fb = sim_user(a.topic, a.intent, context, request, usage)
                if fb:
                    send(fb); events.append({"k": k, "action": "feedback", "text": fb, "request": request.strip()[-300:], "t": round(time.time() - t0, 1)}); continue
            send(CONT); events.append({"k": k, "action": "continue", "t": round(time.time() - t0, 1)})
    finally:
        try:
            proc.terminate(); proc.wait(timeout=30)
        except Exception:
            proc.kill()
        tlog.close()
    if status == "completed" and not (out / "report.md").exists():
        status, err = "failed", "report.md missing"
    meta = {"system": "sciencesage_copilot", "mode": a.mode, "model": gen_model(), "retriever": a.retriever, "style": a.style_id,
            "topic_id": a.topic_id, "topic": a.topic, "purpose": a.purpose, "intent": a.intent, "budget": a.budget,
            "feedback_at": sorted(feedback_at), "status": status, "error": err, "seconds": round(time.time() - t0, 1),
            "sim_user_usage": usage, "events": events,
            "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    json.dump(meta, open(out / "run_meta.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k2: meta[k2] for k2 in ("topic_id", "mode", "status", "seconds", "error")}))


if __name__ == "__main__":
    main()
