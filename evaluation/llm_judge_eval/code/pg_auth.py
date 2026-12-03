"""Shared auth for the P&G GenAI proxy (Azure SP bearer + custom headers). Never prints secrets."""
import json, os, threading, time
from pathlib import Path

# The repository .env (evaluation/llm_judge_eval/code -> repository root); override with SSDR_ENV_FILE.
REPO_ENV = Path(os.getenv("SSDR_ENV_FILE") or Path(__file__).resolve().parents[3] / ".env")
_lock = threading.Lock()
_tok = {"value": None, "exp": 0}


def load_repo_env(path: Path = REPO_ENV) -> None:
    """Load KEY=VALUE pairs from the repo .env into os.environ; the .env wins over the shell.

    (The shell profile exported a stale OPENALEX_API_KEY, so .env values override, as the
    product's own load_dotenv(override=True) does. Runners set their stack variables after this.)"""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ[k.strip()] = v.strip().strip('"').strip("'")


def bearer_token() -> str:
    from azure.identity import ClientSecretCredential
    with _lock:
        if _tok["value"] and _tok["exp"] - time.time() > 300:
            return _tok["value"]
        cred = ClientSecretCredential(os.environ["AZURE_TENANT_ID"], os.environ["AZURE_CLIENT_ID"], os.environ["AZURE_CLIENT_SECRET"])
        t = cred.get_token(os.environ.get("COGNITIVE_SERVICES", "https://cognitiveservices.azure.com/.default"))
        _tok.update(value=t.token, exp=t.expires_on)
        return t.token


def custom_headers() -> dict:
    try:
        return json.loads(os.environ.get("AZURE_CUSTOM_HEADERS", "{}"))
    except Exception:
        return {}


def headers() -> dict:
    return {"Authorization": f"Bearer {bearer_token()}", "Content-Type": "application/json", **custom_headers()}
