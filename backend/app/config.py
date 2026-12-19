import logging
import os
import time
import warnings
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

warnings.filterwarnings(
    "ignore",
    message=r".*uses fixed sampling defaults; the sampling parameter\(s\) temperature will be ignored.*",
    category=UserWarning,
)

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("COPILOT_DATA_DIR") or (BACKEND_DIR / "data"))
DB_PATH: str = str(DATA_DIR / "enterprise_ops.db")
DOCS_DIR: str = str(DATA_DIR / "policy_docs")
CHROMA_DIR: str = str(DATA_DIR / "chroma_db")
DEFAULT_DB_URL: str = f"sqlite:///{DB_PATH.replace(chr(92), '/')}"
REGISTRY_PATH: str = str(DATA_DIR / "sources_registry.json")
RULES_DIR: str = str(DATA_DIR / "compliance_rules")
WORKSPACES_DIR: str = str(DATA_DIR / "workspaces")

_raw_cors = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ORIGINS: list[str] = [o.strip() for o in _raw_cors.split(",") if o.strip()]
DEMO_MODE: bool = os.getenv("DEMO_MODE", "false").strip().lower() in ("1", "true", "yes")
RATE_LIMIT_PER_MIN: int = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
SCHEMA_SAMPLE_ROWS: int = int(os.getenv("SCHEMA_SAMPLE_ROWS", "2"))

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
GEMINI_API_KEY: str = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
GOOGLE_API_KEY: str = GEMINI_API_KEY
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "").strip()

PINNED_PROVIDER: str = ""
PINNED_MODEL: str = ""
DISABLE_FALLBACK: bool = os.getenv("DISABLE_FALLBACK", "false").strip().lower() in ("1", "true", "yes")

LAST_MODEL_USED: dict = {"provider": "uninitialized", "model": ""}
FALLBACK_USED: bool = False


def _set_last_model(provider: str, model: str) -> None:
    LAST_MODEL_USED.clear()
    LAST_MODEL_USED.update({"provider": provider, "model": model})


def refresh_paths_from_env() -> None:
    """Keep path constants synced if COPILOT_DATA_DIR is changed dynamically (e.g. during tests)."""
    global DATA_DIR, DB_PATH, DOCS_DIR, CHROMA_DIR, DEFAULT_DB_URL, REGISTRY_PATH, RULES_DIR, WORKSPACES_DIR
    override = os.getenv("COPILOT_DATA_DIR")
    target_dir = Path(override) if override else (BACKEND_DIR / "data")
    if target_dir != DATA_DIR:
        DATA_DIR = target_dir
        DB_PATH = str(DATA_DIR / "enterprise_ops.db")
        DOCS_DIR = str(DATA_DIR / "policy_docs")
        CHROMA_DIR = str(DATA_DIR / "chroma_db")
        DEFAULT_DB_URL = f"sqlite:///{DB_PATH.replace(chr(92), '/')}"
        REGISTRY_PATH = str(DATA_DIR / "sources_registry.json")
        RULES_DIR = str(DATA_DIR / "compliance_rules")
        WORKSPACES_DIR = str(DATA_DIR / "workspaces")


def reset_run_telemetry() -> None:
    global FALLBACK_USED
    FALLBACK_USED = False


def configure_model_pin(model: str | None = None, disable_fallback: bool = False) -> None:
    """Pin a single provider/model and optionally disable fallback for deterministic eval runs."""
    global PINNED_PROVIDER, PINNED_MODEL, DISABLE_FALLBACK
    raw = (model or "").strip()
    if not raw:
        PINNED_PROVIDER = ""
        PINNED_MODEL = ""
        DISABLE_FALLBACK = bool(disable_fallback)
        return
    if ":" in raw:
        prov, mod = raw.split(":", 1)
        PINNED_PROVIDER = prov.strip().lower()
        PINNED_MODEL = mod.strip()
    else:
        low = raw.lower()
        PINNED_PROVIDER = "groq" if any(k in low for k in ("llama", "gpt-oss", "mixtral", "qwen", "groq")) else "gemini"
        PINNED_MODEL = raw
    DISABLE_FALLBACK = True if model else bool(disable_fallback)


def get_model_info() -> dict:
    return {
        "primary_provider": PINNED_PROVIDER or "gemini",
        "primary_model": PINNED_MODEL or GEMINI_MODEL,
        "fallback_provider": "none" if DISABLE_FALLBACK else "groq",
        "fallback_model": "" if DISABLE_FALLBACK else GROQ_MODEL,
        "last_used": dict(LAST_MODEL_USED),
        "fallback_used": FALLBACK_USED,
    }


def _text(resp) -> str:
    c = getattr(resp, "content", resp)
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(
            p if isinstance(p, str) else p.get("text", "")
            for p in c
            if isinstance(p, str) or (isinstance(p, dict) and p.get("type", "text") == "text")
        )
    return str(c)


def _active_gemini_model() -> str:
    return PINNED_MODEL if (PINNED_PROVIDER == "gemini" and PINNED_MODEL) else GEMINI_MODEL


def _active_groq_model() -> str:
    return PINNED_MODEL if (PINNED_PROVIDER == "groq" and PINNED_MODEL) else GROQ_MODEL


def _build_gemini(temperature: float = 0.0):
    api_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return None
    model = _active_gemini_model()
    kwargs = {"model": model, "google_api_key": api_key, "max_retries": 0, "timeout": 45}
    if not model.lower().startswith("gemini-3"):
        kwargs["temperature"] = temperature
    return ChatGoogleGenerativeAI(**kwargs)


def _build_groq(temperature: float = 0.0):
    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key:
        return None
    return ChatGroq(model=_active_groq_model(), groq_api_key=api_key, temperature=temperature, max_retries=0, timeout=45)


def get_llm(temperature: float = 0.0):
    if PINNED_PROVIDER == "groq":
        llm = _build_groq(temperature=temperature)
        if llm is not None:
            return llm
        if DISABLE_FALLBACK:
            raise RuntimeError("Pinned Groq provider requested, but GROQ_API_KEY is not configured.")
    llm = _build_gemini(temperature=temperature)
    if llm is not None:
        return llm
    if not DISABLE_FALLBACK:
        llm = _build_groq(temperature=temperature)
        if llm is not None:
            return llm
    raise RuntimeError("No LLM API key configured (set GEMINI_API_KEY or GROQ_API_KEY).")


def _extract_status_code(exc: Exception) -> int | None:
    import re
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and 100 <= val <= 599:
            return val
    resp = getattr(exc, "response", None)
    val = getattr(resp, "status_code", None)
    if isinstance(val, int) and 100 <= val <= 599:
        return val
    msg = str(exc)
    for pat in (
        r"(?:status(?:_code)?|http|code|error)\s*[:= ]\s*([45]\d{2})\b",
        r"^\s*([45]\d{2})\b",
        r"\b([45]\d{2})\s+(?:resource_exhausted|too many requests|bad request|unauthorized|forbidden|not found|internal|bad gateway|service unavailable|gateway timeout)\b",
    ):
        m = re.search(pat, msg, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def _is_retryable(exc: Exception) -> bool:
    msg = str(exc).lower()
    if "per day" in msg or "requestsperday" in msg:
        return False
    code = _extract_status_code(exc)
    if code is not None:
        if code in (400, 401, 403, 404):
            return False
        if code in (408, 429, 500, 502, 503, 504):
            return True
    non_retryable = ("invalid_argument", "permission_denied", "not_found", "unauthenticated", "api key not valid")
    if any(tok in msg for tok in non_retryable):
        return False
    retryable = ("resource_exhausted", "rate limit", "rate_limit", "too many requests", "timeout", "timed out", "connection")
    return any(tok in msg for tok in retryable)


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    import re
    m = re.search(r"retry\s+(?:in|after)\s+(\d+(?:\.\d+)?)\s*s", str(exc), re.IGNORECASE)
    if m:
        return min(max(float(m.group(1)) + 0.5, 4.0), 30.0)
    return (6.0, 12.0, 20.0)[min(attempt, 2)]


def _invoke_with_retries(client, prompt, provider: str, model_name: str, max_attempts: int = 4) -> str:
    for attempt in range(max_attempts):
        try:
            resp = client.invoke(prompt)
            _set_last_model(provider, model_name)
            return _text(resp)
        except Exception as exc:
            if _is_retryable(exc) and attempt < max_attempts - 1:
                delay = _retry_delay_seconds(exc, attempt)
                logger.warning("%s transient error (%s); retrying in %.1fs.", provider, exc, delay)
                time.sleep(delay)
                continue
            raise


def invoke_text(llm_or_messages, messages=None, temperature: float = 0.0) -> str:
    """Invoke primary LLM (or injected test/mock LLM) with transient retry/backoff and optional Groq fallback."""
    global FALLBACK_USED

    if messages is None:
        llm = None
        prompt = llm_or_messages
    else:
        llm = llm_or_messages
        prompt = messages

    if llm is not None and type(llm).__name__ == "FakeChat":
        resp = llm.invoke(prompt)
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", "fake-gemini")
        _set_last_model("gemini", model_name)
        return _text(resp)

    if PINNED_PROVIDER == "groq":
        groq = _build_groq(temperature=temperature)
        if groq is not None:
            return _invoke_with_retries(groq, prompt, "groq", _active_groq_model(), max_attempts=3)
        raise RuntimeError("Pinned Groq model requested, but GROQ_API_KEY is not configured.")

    gemini = _build_gemini(temperature=temperature)
    if gemini is not None:
        try:
            return _invoke_with_retries(gemini, prompt, "gemini", _active_gemini_model(), max_attempts=4)
        except Exception as exc:
            if DISABLE_FALLBACK or PINNED_PROVIDER == "gemini":
                raise
            logger.warning("Gemini invocation failed (%s); attempting Groq fallback if configured.", exc)

    if not DISABLE_FALLBACK:
        groq = _build_groq(temperature=temperature)
        if groq is not None:
            FALLBACK_USED = True
            return _invoke_with_retries(groq, prompt, "groq", _active_groq_model(), max_attempts=2)

    if llm is not None:
        resp = llm.invoke(prompt)
        return _text(resp)

    raise RuntimeError("No working LLM provider available (check GEMINI_API_KEY / GROQ_API_KEY).")