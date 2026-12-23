"""Workspace registry, read-only SQL sandbox, schema inspection and JSON-safety helpers."""
import json
import logging
import math
import os
import re
import shutil
import sqlite3
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.pool import NullPool

from app import config
from app.config import DEFAULT_DB_URL, REGISTRY_PATH, RULES_DIR, WORKSPACES_DIR

logger = logging.getLogger(__name__)

os.makedirs(WORKSPACES_DIR, exist_ok=True)
METRICS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "metrics.yaml"))
MAX_ROWS = 5000

# Defence in depth: the real guard is the read-only connection (see get_active_engine).
FORBIDDEN_SQL = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|ATTACH|DETACH|PRAGMA|GRANT|REVOKE|VACUUM)\b",
    re.IGNORECASE,
)


# ----------------------------------------------------------------------------- JSON safety
def json_safe(obj):
    """Recursively convert numpy / pandas / Decimal / NaN values into plain JSON-safe types."""
    if obj is None or isinstance(obj, (str, bool)):
        return obj
    if isinstance(obj, np.generic):
        return json_safe(obj.item())
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, Decimal):
        return json_safe(float(obj))
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [json_safe(v) for v in obj]
    if obj is pd.NaT:
        return None
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def sanitize_df(df: pd.DataFrame) -> pd.DataFrame:
    """Kept for compatibility: NaN/inf -> None. Prefer json_safe() at the API boundary."""
    return df.replace({np.nan: None, np.inf: None, -np.inf: None})


# ----------------------------------------------------------------------------- registry
def _default_registry() -> dict:
    return {
        "active_id": "default_ops",
        "sources": {
            "default_ops": {
                "id": "default_ops",
                "name": "Enterprise Ops (Default 5K Orders)",
                "type": "database",
                "url": DEFAULT_DB_URL,
                "collection": "enterprise_policies",
            }
        },
    }


def _load_registry() -> dict:
    if not os.path.exists(REGISTRY_PATH):
        reg = _default_registry()
        _save_registry(reg)
        return reg
    with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
        reg = json.load(f)
    # keep the default workspace pointing at the configured database
    reg.setdefault("sources", {}).setdefault("default_ops", _default_registry()["sources"]["default_ops"])
    reg["sources"]["default_ops"]["url"] = DEFAULT_DB_URL
    return reg


def _save_registry(reg: dict) -> None:
    with open(REGISTRY_PATH, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=2)


def list_sources() -> dict:
    return _load_registry()


def public_sources() -> dict:
    reg = json.loads(json.dumps(_load_registry()))
    for s in reg.get("sources", {}).values():
        raw_url = str(s.get("url", ""))
        try:
            s["url"] = make_url(raw_url).render_as_string(hide_password=True)
        except Exception:
            s["url"] = re.sub(r"(://[^:/@\s]+):[^@\s]+@", r"\1:***@", raw_url)
    return reg


def get_active_source() -> dict:
    reg = _load_registry()
    return reg["sources"].get(reg.get("active_id", "default_ops"), reg["sources"]["default_ops"])


def get_active_dialect() -> str:
    url = get_active_source().get("url", DEFAULT_DB_URL).lower()
    if url.startswith(("postgresql", "postgres")):
        return "PostgreSQL"
    if url.startswith("mysql"):
        return "MySQL"
    return "SQLite"


def workspace_metrics_path(source_id: str) -> str:
    safe_id = re.sub(r"[^a-zA-Z0-9_]", "_", source_id)
    return os.path.join(WORKSPACES_DIR, f"{safe_id}_metrics.yaml")


def _parse_metrics_yaml(raw_text: str) -> dict:
    data = yaml.safe_load(raw_text) if raw_text.strip() else {}
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("Metrics YAML must be a mapping with a 'metrics' section.")
    metrics = data.get("metrics")
    if metrics is None:
        raise ValueError("Metrics YAML must contain a top-level 'metrics' mapping.")
    if not isinstance(metrics, dict):
        raise ValueError("'metrics' must be a mapping of metric_name -> {formula, description}.")
    for name, info in metrics.items():
        if not isinstance(info, dict) or not str(info.get("formula") or "").strip():
            raise ValueError(f"Metric '{name}' must define a non-empty 'formula'.")
    return metrics


def get_workspace_metrics_yaml() -> str:
    active_id = get_active_source().get("id", "default_ops")
    path = METRICS_PATH if active_id == "default_ops" else workspace_metrics_path(active_id)
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def save_workspace_metrics_yaml(raw_yaml: str) -> str:
    active_id = get_active_source().get("id", "default_ops")
    if active_id == "default_ops":
        raise ValueError("Default demo workspace metrics are read-only.")
    cleaned = (raw_yaml or "").strip()
    if cleaned:
        _parse_metrics_yaml(cleaned)
    path = workspace_metrics_path(active_id)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if cleaned:
        with open(path, "w", encoding="utf-8") as f:
            f.write(cleaned + "\n")
    elif os.path.exists(path):
        os.remove(path)
    return cleaned


def get_metrics_glossary() -> str:
    active_id = get_active_source().get("id", "default_ops")
    path = METRICS_PATH if active_id == "default_ops" else workspace_metrics_path(active_id)
    if not os.path.exists(path):
        return ""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    lines = ["Canonical Business Metrics (use these exact SQL formulas when requested):"]
    for name, info in (data.get("metrics") or {}).items():
        if isinstance(info, dict) and info.get("formula"):
            lines.append(f"- {name}: {info['formula']}  -- {info.get('description', '')}")
    return "\n".join(lines) if len(lines) > 1 else ""


# ----------------------------------------------------------------------------- engines
def _quote_ident(name: str, dialect: str) -> str:
    clean = str(name).replace("`", "").replace('"', "")
    return f"`{clean}`" if dialect == "MySQL" else f'"{clean}"'


def _sqlite_ro_uri(db_path: str) -> str:
    file_uri = Path(db_path).resolve().as_uri()
    return f"{file_uri}{'&' if '?' in file_uri else '?'}mode=ro"


def _sqlite_path(url: str) -> str:
    """File path of a sqlite:/// URL (works for relative, absolute and Windows paths)."""
    return make_url(url).database or ""


def _connect_readonly(db_path: str) -> sqlite3.Connection:
    """Two layers: mode=ro on the file, plus PRAGMA query_only and 15s timeout. Fails loudly if missing."""
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"SQLite database not found at: {os.path.abspath(db_path)}  "
            "(run `python -m app.db.seed_data` from the backend folder, or re-select a workspace)"
        )
    try:
        conn = sqlite3.connect(_sqlite_ro_uri(db_path), uri=True, check_same_thread=False)
    except sqlite3.OperationalError:  # unusual path/URI problem: fall back to a normal handle
        conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.execute("PRAGMA query_only = ON")
    deadline = time.monotonic() + 15.0
    conn.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    return conn


_ENGINES: dict = {}


def _dispose_engine(url: str) -> None:
    for key in [k for k in _ENGINES if k[0] == url]:
        _ENGINES.pop(key).dispose()


def get_active_engine(readonly: bool = True):
    """Cached engine for the active workspace with read-only + 15s statement timeout guards."""
    url = get_active_source().get("url", DEFAULT_DB_URL)
    key = (url, readonly)
    if key in _ENGINES:
        return _ENGINES[key]

    if url.startswith("sqlite:///"):
        raw_path = _sqlite_path(url)
        if readonly:
            engine = create_engine("sqlite://", creator=lambda: _connect_readonly(raw_path),
                                   poolclass=NullPool)
        else:
            engine = create_engine(url, poolclass=NullPool)
    elif readonly and url.lower().startswith(("postgresql", "postgres")):
        engine = create_engine(url, connect_args={"options": "-c default_transaction_read_only=on -c statement_timeout=15000"})
    elif readonly and url.lower().startswith("mysql"):
        engine = create_engine(url)

        @event.listens_for(engine, "connect")
        def _mysql_ro_guard(dbapi_conn, _record):
            cur = dbapi_conn.cursor()
            try:
                cur.execute("SET SESSION TRANSACTION READ ONLY")
                try:
                    cur.execute("SET SESSION MAX_EXECUTION_TIME=15000")
                except Exception:
                    pass
            finally:
                cur.close()
    else:
        engine = create_engine(url)
    _ENGINES[key] = engine
    return engine


# ----------------------------------------------------------------------------- workspaces
def switch_active_source(source_id: str) -> dict:
    reg = _load_registry()
    if source_id not in reg["sources"]:
        raise ValueError(f"Unknown workspace: {source_id}")
    reg["active_id"] = source_id
    _save_registry(reg)
    return reg


def _unique_source_id(reg: dict, name: str, fallback: str) -> str:
    base = re.sub(r"[^a-zA-Z0-9_]", "_", name.lower()).strip("_") or fallback
    source_id, n = base, 2
    while source_id in reg["sources"]:
        source_id, n = f"{base}_{n}", n + 1
    return source_id


def add_db_source(name: str, url: str) -> dict:
    engine = create_engine(url)
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
    finally:
        engine.dispose()
    reg = _load_registry()
    source_id = _unique_source_id(reg, name, "custom_db")
    reg["sources"][source_id] = {
        "id": source_id, "name": name, "type": "database", "url": url,
        "collection": f"docs_{source_id}",
    }
    reg["active_id"] = source_id
    _save_registry(reg)
    return reg


def _safe_name(raw: str, fallback: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "_", str(raw).strip().lower()).strip("_") or fallback
    return f"t_{cleaned}" if cleaned[0].isdigit() else cleaned


def _clean_columns(columns) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, c in enumerate(columns):
        name = _safe_name(c, f"col_{i + 1}")
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name}_{seen[name]}")
    return out


_NULL_TOKENS = {"", "nan", "None", "NaN", "NaT", "<NA>"}
_LEADING_ZERO_RE = re.compile(r"^0\d+$")
_CURRENCY_RE = re.compile(r"[$%₹€£]")
_PLAIN_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][+-]\d+)?$")
_SPACE_THOUS_RE = re.compile(r"^[+-]?\d{1,3}(?: \d{3})+(?:[.,]\d+)?$")
_US_THOUS_DEC_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3})+\.\d+$")
_US_THOUS_MULTI_RE = re.compile(r"^[+-]?\d{1,3}(?:,\d{3}){2,}$")
_US_THOUS_ONE_RE = re.compile(r"^[+-]?\d{1,3},\d{3}$")
_US_DEC_NON3_RE = re.compile(r"^[+-]?\d*\.(?:\d{1,2}|\d{4,})$")
_US_DOT_ONE3_RE = re.compile(r"^[+-]?\d{1,3}\.\d{3}$")
_INDIAN_NUM_RE = re.compile(r"^[+-]?\d{1,2}(?:,\d{2})+,\d{3}(?:\.\d+)?$")
_EU_THOUS_DEC_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3})+,\d+$")
_EU_THOUS_MULTI_RE = re.compile(r"^[+-]?\d{1,3}(?:\.\d{3}){2,}$")
_EU_DEC_NON3_RE = re.compile(r"^[+-]?\d+,(?:\d{1,2}|\d{4,})$")
_NUM_COMMA_RE = re.compile(r"^[+-]?\d[\d.]*,\d+$")


def _normalize_text_series(s: pd.Series) -> pd.Series:
    is_na = s.isna()
    s_str = s.astype(str).str.strip()
    return s_str.astype(object).where(~(is_na | s_str.isin(_NULL_TOKENS)), None)


def _strip_currency_token(v: str) -> str:
    t = _CURRENCY_RE.sub("", v).strip()
    t = re.sub(r"^([+-])\s+", r"\1", t)
    if _SPACE_THOUS_RE.match(t):
        t = t.replace(" ", "")
    return t


def _detect_num_style(tokens: list[str]) -> str:
    has_eu = any(
        _EU_THOUS_DEC_RE.match(t) or _EU_THOUS_MULTI_RE.match(t) or _EU_DEC_NON3_RE.match(t)
        for t in tokens
    )
    has_us = any(
        _US_THOUS_DEC_RE.match(t)
        or _US_THOUS_MULTI_RE.match(t)
        or _INDIAN_NUM_RE.match(t)
        or _US_DEC_NON3_RE.match(t)
        for t in tokens
    )
    if has_eu and has_us:
        return "mixed"
    return "eu" if has_eu else "us"


def _normalize_num_token(t: str, style: str) -> str | None:
    if re.match(r"^[+-]?\d+$", t):
        return t
    if _EU_THOUS_DEC_RE.match(t):
        return t.replace(".", "").replace(",", ".")
    if _US_THOUS_DEC_RE.match(t) or _INDIAN_NUM_RE.match(t) or _US_THOUS_MULTI_RE.match(t):
        return t.replace(",", "")
    if _EU_THOUS_MULTI_RE.match(t):
        return t.replace(".", "")
    if _EU_DEC_NON3_RE.match(t):
        return t.replace(",", ".")
    if _US_THOUS_ONE_RE.match(t):
        if style == "us":
            return t.replace(",", "")
        if style == "eu":
            return t.replace(",", ".")
        return None
    if _US_DOT_ONE3_RE.match(t):
        if style == "eu":
            return t.replace(".", "")
        if style == "us":
            return t
        return None
    if _PLAIN_NUM_RE.match(t):
        return t
    return None


def _format_empty_note(bad_vals: list, kind: str) -> str:
    examples = list(dict.fromkeys(str(v) for v in bad_vals))
    shown = ", ".join(repr(v) for v in examples[:5])
    if len(examples) > 5:
        shown += ", ..."
    noun = "value" if len(bad_vals) == 1 else "values"
    return f"{len(bad_vals)} {kind} {noun} turned empty: {shown}"


def _has_leading_zeros(non_null: pd.Series) -> bool:
    return bool(len(non_null) and non_null.map(lambda v: bool(_LEADING_ZERO_RE.match(v))).any())


def _parse_numeric_series(s: pd.Series) -> tuple[pd.Series | None, list]:
    non_null = s.dropna()
    if not len(non_null) or _has_leading_zeros(non_null):
        return None, []
    cleaned_non_null = [_strip_currency_token(v) for v in non_null]
    style = _detect_num_style(cleaned_non_null)
    norm_non_null = [_normalize_num_token(t, style) for t in cleaned_non_null]
    nums_non_null = pd.to_numeric(pd.Series(norm_non_null, index=non_null.index), errors="coerce")
    if nums_non_null.notna().mean() < 0.9:
        return None, []
    bad_vals = non_null[nums_non_null.isna()].tolist()
    norm_all = s.map(lambda v: _normalize_num_token(_strip_currency_token(v), style) if isinstance(v, str) else v)
    return pd.to_numeric(norm_all, errors="coerce"), bad_vals


def _parse_dates(s):
    vals = s.dropna().astype(str)
    if not len(vals):
        return None, None
    non_eu_vals = vals[~vals.str.match(_NUM_COMMA_RE)]
    if not len(non_eu_vals):
        return None, None
    if not non_eu_vals.str.contains(r"[/-]|[A-Za-z]{3}|^\d{1,2}\.\d{1,2}\.\d{2,4}$", regex=True).any():
        return None, None
    sl = non_eu_vals[non_eu_vals.str.match(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$")]
    dayfirst, note = False, None
    if len(sl):
        p = sl.str.split(r"[/-]", expand=True).astype(int)
        if (p[0] > 12).any() and not (p[1] > 12).any():
            dayfirst = True
        elif (p[1] > 12).any() and not (p[0] > 12).any():
            dayfirst = False
        elif (p[0] > 12).any() and (p[1] > 12).any():
            return None, None  # mixed day/month orders: leave the column as text
        else:
            note = "ambiguous day/month order; read as MM/DD"
    safe_s = s.where(s.isna() | ~s.astype(str).str.match(_NUM_COMMA_RE), None)
    return pd.to_datetime(safe_s, dayfirst=dayfirst, format="mixed", errors="coerce"), note


def _clean_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    profile: dict[str, str] = {}
    df = df.copy()
    text_cols: set[str] = set()
    for c in df.columns:
        s = df[c]
        if not pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_datetime64_any_dtype(s) and not pd.api.types.is_bool_dtype(s):
            df[c] = _normalize_text_series(s)
            text_cols.add(c)
    df = df.dropna(how="all").dropna(axis=1, how="all").copy()
    for c in df.columns:
        s = df[c]
        if c in text_cols:
            non_null = s.dropna()
            if _has_leading_zeros(non_null):
                df[c] = s
                profile[c] = "text"
                continue
            nums, bad_nums = _parse_numeric_series(s)
            if nums is not None:
                df[c] = nums
                if bad_nums:
                    note = _format_empty_note(bad_nums, "non-numeric")
                    logger.warning("Column '%s': %s", c, note)
                    profile[c] = f"number ({note})"
                else:
                    profile[c] = "number"
                continue
            if len(non_null):
                dates, date_note = _parse_dates(s)
                if dates is not None and dates.loc[non_null.index].notna().mean() >= 0.9:
                    df[c] = dates.dt.strftime("%Y-%m-%d").where(dates.notna(), None)
                    bad_dates = non_null[dates.loc[non_null.index].isna()].tolist()
                    notes = [date_note] if date_note else []
                    if bad_dates:
                        empty_note = _format_empty_note(bad_dates, "unparsed")
                        logger.warning("Column '%s': %s", c, empty_note)
                        notes.append(empty_note)
                    profile[c] = f"date ({'; '.join(notes)})" if notes else "date"
                    continue
            df[c] = s
            profile[c] = "text"
        else:
            profile[c] = "number" if pd.api.types.is_numeric_dtype(s) else str(s.dtype)
    return df, profile


def _detect_header_row(raw_df: pd.DataFrame) -> int | None:
    for r in range(min(10, len(raw_df))):
        row = raw_df.iloc[r]
        if len(row) == 0:
            continue
        non_empty = row.notna() & (row.astype(str).str.strip() != "")
        if non_empty.mean() >= 0.8:
            return r
    return None


def _needs_header_rescan(cleaned_cols: list[str]) -> bool:
    if not cleaned_cols:
        return False
    unnamed = sum(1 for c in cleaned_cols if c.startswith("unnamed_"))
    return unnamed > (len(cleaned_cols) / 2.0)


def _unique_table_name(base_name: str, used: set[str]) -> str:
    candidate, n = base_name, 2
    while candidate in used:
        candidate, n = f"{base_name}_{n}", n + 1
    used.add(candidate)
    return candidate


def create_tabular_workspace(name: str, file_path: str, original_filename: str) -> dict:
    return create_multi_tabular_workspace(name, [(file_path, original_filename)])


def create_multi_tabular_workspace(name: str, files: list[tuple[str, str]]) -> dict:
    reg = _load_registry()
    source_id = _unique_source_id(reg, name, "sheet_ws")
    ws_db_path = os.path.join(WORKSPACES_DIR, f"{source_id}.db")
    ws_url = "sqlite:///" + ws_db_path.replace("\\", "/")
    ws_engine = create_engine(ws_url, poolclass=NullPool)
    loaded: list[str] = []
    used_tables: set[str] = set()
    profiles: dict[str, dict[str, str]] = {}
    try:
        for idx, (file_path, original) in enumerate(files):
            ext = os.path.splitext(original)[1].lower()
            base = _safe_name(os.path.splitext(original)[0], f"table_{idx + 1}")
            if ext == ".csv":
                df = pd.read_csv(file_path, dtype=str, keep_default_na=False)
                cols = _clean_columns(df.columns)
                if _needs_header_rescan(cols):
                    raw_df = pd.read_csv(file_path, header=None, nrows=10, dtype=str, keep_default_na=False)
                    hdr = _detect_header_row(raw_df)
                    if hdr is not None:
                        df = pd.read_csv(file_path, header=hdr, dtype=str, keep_default_na=False)
                        cols = _clean_columns(df.columns)
                df.columns = cols
                df, prof = _clean_frame(df)
                table = _unique_table_name(base, used_tables)
                df.to_sql(table, ws_engine, if_exists="replace", index=False)
                loaded.append(table)
                profiles[table] = prof
            elif ext in (".xlsx", ".xls"):
                sheets = pd.read_excel(file_path, sheet_name=None, dtype=str, keep_default_na=False)
                for s_idx, (sheet, df) in enumerate(sheets.items()):
                    s_clean = _safe_name(sheet, f"sheet_{s_idx + 1}")
                    raw_table = base if len(sheets) == 1 else f"{base}_{s_clean}"
                    table = _unique_table_name(raw_table, used_tables)
                    cols = _clean_columns(df.columns)
                    if _needs_header_rescan(cols):
                        raw_df = pd.read_excel(file_path, sheet_name=sheet, header=None, nrows=10, dtype=str, keep_default_na=False)
                        hdr = _detect_header_row(raw_df)
                        if hdr is not None:
                            df = pd.read_excel(file_path, sheet_name=sheet, header=hdr, dtype=str, keep_default_na=False)
                            cols = _clean_columns(df.columns)
                    df.columns = cols
                    df, prof = _clean_frame(df)
                    df.to_sql(table, ws_engine, if_exists="replace", index=False)
                    loaded.append(table)
                    profiles[table] = prof
            else:
                raise ValueError(f"Unsupported file format for {original}. Use .csv, .xlsx or .xls")
    except Exception:
        ws_engine.dispose()
        if os.path.exists(ws_db_path):
            os.remove(ws_db_path)
        raise
    ws_engine.dispose()

    reg["sources"][source_id] = {
        "id": source_id, "name": name, "type": "spreadsheet", "url": ws_url,
        "collection": f"docs_{source_id}", "tables": loaded, "profiles": profiles,
    }
    reg["active_id"] = source_id
    _save_registry(reg)
    return reg


def workspace_docs_dir(source: dict) -> str:
    from app.config import DOCS_DIR
    if source.get("id") == "default_ops":
        return DOCS_DIR
    path = os.path.join(WORKSPACES_DIR, f"docs_{source['id']}")
    os.makedirs(path, exist_ok=True)
    return path


def rules_file_path(source_id: str) -> str:
    return os.path.join(RULES_DIR, f"compliance_rules_{re.sub(r'[^a-zA-Z0-9_]', '_', source_id)}.json")


def dashboard_file_path(source_id: str) -> str:
    dash_dir = os.path.join(str(config.DATA_DIR), "dashboards")
    os.makedirs(dash_dir, exist_ok=True)
    return os.path.join(dash_dir, f"{re.sub(r'[^a-zA-Z0-9_]', '_', source_id)}.json")


def delete_source(source_id: str) -> dict:
    """Remove a workspace and everything derived from it (db file, PDFs, rules, vector collection)."""
    if source_id == "default_ops":
        raise ValueError("Cannot delete the default Enterprise Ops database.")
    reg = _load_registry()
    src = reg["sources"].pop(source_id, None)
    if src:
        _dispose_engine(src.get("url", ""))
        if src.get("type") in ("spreadsheet", "folder_db"):
            db_file = _sqlite_path(src["url"])
            if os.path.exists(db_file):
                os.remove(db_file)
        shutil.rmtree(os.path.join(WORKSPACES_DIR, f"docs_{source_id}"), ignore_errors=True)
        rules = rules_file_path(source_id)
        if os.path.exists(rules):
            os.remove(rules)
        metrics_f = workspace_metrics_path(source_id)
        if os.path.exists(metrics_f):
            os.remove(metrics_f)
        dash_f = dashboard_file_path(source_id)
        if os.path.exists(dash_f):
            os.remove(dash_f)
        try:
            from app.db.vector_store import delete_collection
            delete_collection(src.get("collection", f"docs_{source_id}"))
        except Exception:
            pass
    if reg.get("active_id") == source_id:
        reg["active_id"] = "default_ops"
    _save_registry(reg)
    return reg


# ----------------------------------------------------------------------------- schema + SQL
_SCHEMA_CACHE: dict[tuple, str] = {}
_TEXT_TYPE_TOKENS = ("CHAR", "TEXT", "VARCHAR", "STRING")


def _distinct_col_values(table: str, col: str, dialect: str, limit: int = 25) -> list[str]:
    try:
        q_table = _quote_ident(table, dialect)
        q_col = _quote_ident(col, dialect)
        df = execute_readonly_sql(
            f"SELECT DISTINCT {q_col} FROM {q_table} WHERE {q_col} IS NOT NULL LIMIT {int(limit)}"
        )
        if df.empty:
            return []
        return [str(v) for v in df.iloc[:, 0].tolist()]
    except Exception:
        return []


def _distinct_col_count(table: str, col: str, dialect: str) -> int:
    try:
        q_table = _quote_ident(table, dialect)
        q_col = _quote_ident(col, dialect)
        df = execute_readonly_sql(f"SELECT COUNT(DISTINCT {q_col}) AS cnt FROM {q_table} WHERE {q_col} IS NOT NULL")
        return int(df.iloc[0]["cnt"]) if not df.empty else 0
    except Exception:
        return 0


def _ident_words(name: str) -> set[str]:
    parts = re.split(r"[^a-z0-9]+", (name or "").lower())
    return {p for p in parts if len(p) >= 3}


def _select_relevant_tables(inspector, all_tables: list[str], question: str) -> tuple[list[str], bool]:
    if len(all_tables) <= 25 or not (question or "").strip():
        return all_tables, False
    q_words = set(re.findall(r"[a-z0-9]{3,}", question.lower()))
    if not q_words:
        return all_tables, False

    matched: set[str] = set()
    for t in all_tables:
        words = _ident_words(t)
        for c in inspector.get_columns(t):
            words |= _ident_words(c["name"])
        if words & q_words:
            matched.add(t)
    if not matched:
        return all_tables, False

    linked = set(matched)
    for t in all_tables:
        for fk in inspector.get_foreign_keys(t):
            ref = fk.get("referred_table")
            if not ref:
                continue
            if t in matched or ref in matched:
                linked.add(t)
                linked.add(ref)
    return [t for t in all_tables if t in linked], True


def _truncate_sample_rows(records: list[dict]) -> list[dict]:
    out = []
    for row in records:
        clean_row = {}
        for k, v in row.items():
            clean_row[k] = v[:60] if isinstance(v, str) and len(v) > 60 else v
        out.append(clean_row)
    return out


def get_schema_context(question: str = "") -> str:
    source = get_active_source()
    url = source.get("url", DEFAULT_DB_URL)
    sample_rows = max(0, int(os.getenv("SCHEMA_SAMPLE_ROWS", str(config.SCHEMA_SAMPLE_ROWS))))

    engine = get_active_engine(readonly=True)
    dialect = get_active_dialect()
    inspector = inspect(engine)
    all_tables = inspector.get_table_names()
    tables, filtered = _select_relevant_tables(inspector, all_tables, question)

    cache_key = None
    if url.startswith("sqlite:///"):
        db_path = _sqlite_path(url)
        if os.path.exists(db_path):
            q_sig = tuple(sorted(re.findall(r"[a-z0-9]{3,}", question.lower()))) if filtered else None
            cache_key = (source.get("id"), url, os.path.getmtime(db_path), sample_rows, q_sig)
            if cache_key in _SCHEMA_CACHE:
                return _SCHEMA_CACHE[cache_key]

    lines = [f"SQL Dialect: {dialect}"]
    for table in tables:
        cols = inspector.get_columns(table)
        col_parts = []
        for c in cols:
            cname = c["name"]
            ctype = str(c["type"])
            part = f"{cname} ({ctype})"
            if any(tok in ctype.upper() for tok in _TEXT_TYPE_TOKENS):
                cnt = _distinct_col_count(table, cname, dialect)
                if 1 <= cnt <= 25:
                    vals = _distinct_col_values(table, cname, dialect, limit=25)
                    if vals:
                        part += f" [distinct: {vals}]"
            col_parts.append(part)
        lines.append(f"Table `{table}`: " + ", ".join(col_parts))
        if sample_rows > 0:
            with engine.connect() as conn:
                sample = pd.read_sql_query(
                    text(f"SELECT * FROM {_quote_ident(table, dialect)} LIMIT {sample_rows}"),
                    conn,
                )
                if not sample.empty:
                    lines.append(f"  Sample rows: {_truncate_sample_rows(json_safe(sample.to_dict(orient='records')))}")
    schema_text = "\n".join(lines)
    if cache_key is not None:
        _SCHEMA_CACHE[cache_key] = schema_text
    return schema_text


_STRING_LITERAL = re.compile(r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"")
_LEADING_SQL_COMMENTS = re.compile(r"^(?:\s*--[^\n]*(?:\n|$))+")


def validate_readonly_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";").strip()
    head = _LEADING_SQL_COMMENTS.sub("", cleaned).strip()
    if not re.match(r"^(SELECT|WITH)\b", head, re.IGNORECASE):
        raise ValueError("Security Policy Violation: Only SELECT or WITH queries are permitted.")
    skeleton = _STRING_LITERAL.sub("''", cleaned)  # ignore keywords inside string literals
    if ";" in skeleton:
        raise ValueError("Security Policy Violation: Multiple statements are not permitted.")
    if FORBIDDEN_SQL.search(skeleton):
        raise ValueError("Security Policy Violation: Mutating or DDL SQL keywords are blocked.")
    return cleaned


def execute_readonly_sql(sql: str) -> pd.DataFrame:
    cleaned = validate_readonly_sql(sql)
    engine = get_active_engine(readonly=True)
    try:
        with engine.connect() as conn:
            result = conn.execute(text(cleaned))
            rows = result.fetchmany(MAX_ROWS)
            df = pd.DataFrame(rows, columns=list(result.keys()))
            df.attrs["truncated"] = len(rows) == MAX_ROWS
            return df
    except Exception as exc:
        if "interrupted" in str(exc).lower():
            raise ValueError("Query took longer than 15 seconds") from exc
        raise