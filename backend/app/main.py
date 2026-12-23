"""FastAPI server for the Enterprise Analytics Copilot Studio.

API contract matches frontend/index.html. DEMO_MODE=true makes the public instance
read-only (no uploads, deletions, DB connections or rule edits) and RATE_LIMIT_PER_MIN
protects the LLM key.
"""
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from collections import OrderedDict, defaultdict, deque

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app import config
from app.agents.graph import copilot_app as analytics_graph
from app.agents.sql_agent import _extract_sql
from app.agents.viz_agent import _build_chart
from app.config import get_llm, invoke_text
from app.db.session import (
    add_db_source, create_multi_tabular_workspace, dashboard_file_path, delete_source,
    execute_readonly_sql, get_active_dialect, get_active_source, get_metrics_glossary,
    get_schema_context, get_workspace_metrics_yaml, json_safe, public_sources,
    rules_file_path, save_workspace_metrics_yaml, switch_active_source, workspace_docs_dir,
    _quote_ident,
)
from app.db.vector_store import (
    SUPPORTED_DOC_EXTS, get_collection_chunks, get_collection_stats, ingest_documents,
    list_active_pdfs,
)

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(title="Enterprise Analytics Studio API")
app.add_middleware(
    CORSMiddleware, allow_origins=config.CORS_ORIGINS, allow_credentials=False,
    allow_methods=["*"], allow_headers=["*"],
)
if os.path.isdir(FRONTEND_DIR):
    app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

# ------------------------------------------------------------------------------ guards
_HITS: dict[str, deque] = defaultdict(deque)


def rate_limit(request: Request) -> None:
    limit = config.RATE_LIMIT_PER_MIN
    if limit <= 0:
        return
    now = time.monotonic()
    ip = request.client.host if request.client else "unknown"
    hits = _HITS[ip]
    while hits and now - hits[0] > 60:
        hits.popleft()
    if len(hits) >= limit:
        raise HTTPException(status_code=429, detail=f"Rate limit reached ({limit}/min). Please slow down.")
    hits.append(now)
    if len(_HITS) > 5000:  # drop idle clients
        for k in [k for k, v in _HITS.items() if not v or now - v[-1] > 60]:
            _HITS.pop(k, None)


def block_in_demo(action: str) -> None:
    if config.DEMO_MODE:
        raise HTTPException(status_code=403, detail=f"{action} is disabled in DEMO_MODE.")


# Keyed "<workspace>:<session>" so switching workspaces never leaks context; bounded size.
SESSION_MEMORY: "OrderedDict[str, list[dict]]" = OrderedDict()
MAX_SESSIONS, MAX_HISTORY = 200, 12


def _history(key: str) -> list[dict]:
    return list(SESSION_MEMORY.get(key, []))


def _remember(key: str, question: str, answer: str) -> None:
    hist = _history(key) + [{"role": "user", "content": question},
                            {"role": "assistant", "content": answer[:1500]}]
    SESSION_MEMORY[key] = hist[-MAX_HISTORY:]
    SESSION_MEMORY.move_to_end(key)
    while len(SESSION_MEMORY) > MAX_SESSIONS:
        SESSION_MEMORY.popitem(last=False)


class QueryRequest(BaseModel):
    question: str
    session_id: str = "default_session"


class DbSourceRequest(BaseModel):
    name: str
    url: str


class ComplianceRuleItem(BaseModel):
    id: str = ""
    name: str
    description: str = ""
    threshold_label: str = ""
    source_doc: str = "Workspace Policy"
    audit_sql: str
    enabled: bool = True
    status: str = "active"


class ComplianceRulesUpdate(BaseModel):
    rules: list[ComplianceRuleItem]


class WorkspaceMetricsUpdate(BaseModel):
    yaml: str = ""


class DashboardPayload(BaseModel):
    items: list[dict] = []


class DashboardSqlRequest(BaseModel):
    sql: str
    kind: str = "table"
    chart_type: str | None = None


def _mem_key(session_id: str) -> str:
    return f"{get_active_source()['id']}:{session_id}"


# ------------------------------------------------------------------------------ pages / health
@app.get("/")
def serve_ui():
    index = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index):
        return FileResponse(index)
    return {"status": "ok", "message": "Enterprise Analytics Studio API running."}


@app.get("/api/health")
def health():
    active = get_active_source()
    db_file = active["url"].replace("sqlite:///", "", 1) if active["url"].startswith("sqlite:///") else None
    return {"status": "ok", "workspace": active["id"], "demo_mode": config.DEMO_MODE,
            "database_file": db_file, "database_exists": bool(db_file and os.path.exists(db_file)),
            "model_info": dict(config.LAST_MODEL_USED),
            "llm_configured": bool(config.GEMINI_API_KEY or config.GOOGLE_API_KEY or config.GROQ_API_KEY)}


# ------------------------------------------------------------------------------ workspaces
@app.get("/api/workspaces")
def get_workspaces():
    reg = public_sources()
    return {**reg, "demo_mode": config.DEMO_MODE, "model_info": dict(config.LAST_MODEL_USED)}


@app.get("/api/workspaces/docs")
def get_workspace_docs():
    return list_active_pdfs()


@app.get("/api/workspaces/metrics")
def get_workspace_metrics():
    active = get_active_source()
    return {
        "workspace_id": active["id"],
        "yaml": get_workspace_metrics_yaml(),
        "readonly": active["id"] == "default_ops",
    }


@app.post("/api/workspaces/metrics")
def save_workspace_metrics(payload: WorkspaceMetricsUpdate):
    block_in_demo("Editing workspace metrics")
    try:
        saved = save_workspace_metrics_yaml(payload.yaml)
        return {"workspace_id": get_active_source()["id"], "yaml": saved}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/workspaces/switch/{source_id}")
def switch_workspace(source_id: str):
    block_in_demo("Switching workspaces")
    try:
        switch_active_source(source_id)
        return public_sources()
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.delete("/api/workspaces/{source_id}")
def remove_workspace(source_id: str):
    block_in_demo("Deleting workspaces")
    try:
        delete_source(source_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    for key in [k for k in SESSION_MEMORY if k.startswith(f"{source_id}:")]:
        SESSION_MEMORY.pop(key, None)
    return public_sources()


@app.post("/api/workspaces/db")
def connect_db_workspace(req: DbSourceRequest):
    block_in_demo("Connecting external databases")
    if not req.name.strip() or not req.url.strip():
        raise HTTPException(status_code=400, detail="Workspace name and DB URL are required.")
    if req.url.strip().lower().startswith("sqlite"):
        raise HTTPException(status_code=400, detail="Use the file upload for SQLite/CSV data.")
    try:
        add_db_source(req.name.strip(), req.url.strip())
        return public_sources()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Database connection failed: {exc}")


async def _read_limited(f: UploadFile) -> bytes:
    data = await f.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"{f.filename} exceeds the 20 MB limit.")
    return data


@app.post("/api/workspaces/upload-sheet")
async def upload_sheet_workspace(name: str = Form(...), files: list[UploadFile] = File(...)):
    block_in_demo("Uploading datasets")
    valid = [f for f in files if os.path.splitext(f.filename or "")[1].lower() in {".csv", ".xlsx", ".xls"}]
    if not valid:
        raise HTTPException(status_code=400, detail="No valid .csv, .xlsx, or .xls files found.")
    tmp = tempfile.mkdtemp(prefix="ws_upload_")
    try:
        pairs = []
        for idx, f in enumerate(valid):
            clean = os.path.basename(f.filename)
            path = os.path.join(tmp, f"{idx}_{clean}")
            with open(path, "wb") as out:
                out.write(await _read_limited(f))
            pairs.append((path, clean))
        create_multi_tabular_workspace(name.strip() or "Dataset", pairs)
        reg = public_sources()
        active_src = reg["sources"].get(reg["active_id"], {})
        return {**reg, "profiles": active_src.get("profiles", {})}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Spreadsheet import failed: {exc}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _on_documents_changed() -> None:
    """Documents are the source of truth: drop chat memory and cached compliance rules of the active workspace."""
    active = get_active_source()
    for k in [k for k in SESSION_MEMORY if k.startswith(f"{active['id']}:")]:
        SESSION_MEMORY.pop(k, None)
    try:
        os.remove(rules_file_path(active["id"]))
    except OSError:
        pass


@app.post("/api/workspaces/upload-docs")
async def upload_workspace_docs(files: list[UploadFile] = File(...)):
    block_in_demo("Uploading documents")
    docs = [f for f in files if (f.filename or "").lower().endswith(SUPPORTED_DOC_EXTS)]
    if not docs:
        raise HTTPException(status_code=400, detail="No valid .pdf, .docx, or .txt files selected.")
    active = get_active_source()
    target = workspace_docs_dir(active)
    for f in docs:
        with open(os.path.join(target, os.path.basename(f.filename)), "wb") as out:
            out.write(await _read_limited(f))
    res = ingest_documents(target, active["collection"])
    failed = res.get("failed", [])
    for fn in failed:
        try:
            os.remove(os.path.join(target, fn))
        except Exception:
            pass
    _on_documents_changed()
    saved = len(docs) - len(failed)
    if saved <= 0 and failed:
        raise HTTPException(400, "None of the uploaded documents could be read: " + ", ".join(failed))
    return {"saved_files": saved, "chunks": res["chunks"], "needs_ocr": res["needs_ocr"], "failed": failed, "history_cleared": True}


@app.delete("/api/workspaces/docs/{filename}")
def delete_workspace_doc(filename: str):
    block_in_demo("Deleting documents")
    clean_name = os.path.basename(filename)
    if not clean_name or clean_name != filename or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid document filename.")
    active = get_active_source()
    target_dir = workspace_docs_dir(active)
    path = os.path.join(target_dir, clean_name)
    if os.path.exists(path):
        os.remove(path)
    res = ingest_documents(target_dir, active["collection"])
    _on_documents_changed()
    return {"deleted": clean_name, "chunks": res["chunks"], "needs_ocr": res["needs_ocr"], "history_cleared": True}


@app.get("/api/schema")
def read_schema():
    glossary = get_metrics_glossary()
    schema = get_schema_context()
    return {"schema": f"{glossary}\n\n{schema}".strip(), "dialect": get_active_dialect()}


# ------------------------------------------------------------------------------ LLM endpoints
@app.post("/api/enhance", dependencies=[Depends(rate_limit)])
def enhance_prompt(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    hist = "\n".join(f"- {m['role'].upper()}: {m['content']}" for m in _history(_mem_key(req.session_id))[-4:])
    prompt = f"""You are a Senior BI & Data Analytics Prompt Engineer.
Rewrite the user's rough question into a clear, specific analytics prompt grounded in the schema and metric definitions below, keeping its intent. 1-2 sentences. Output ONLY the improved prompt.

{get_metrics_glossary()}
Schema:
{get_schema_context()}
Recent History:
{hist}

Rough User Prompt: {req.question}"""
    try:
        return {"enhanced_prompt": invoke_text(get_llm(0.2), prompt).strip('" \n')}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM request failed: {exc}")


def _format_kpi(value) -> str:
    value = json_safe(value)
    if isinstance(value, bool) or value is None:
        return str(value)
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.2f}"
    return str(value)


@app.post("/api/kpi", dependencies=[Depends(rate_limit)])
def compute_kpi_metric(req: QueryRequest):
    label = req.question.strip()
    if not label:
        raise HTTPException(status_code=400, detail="KPI metric request cannot be empty.")
    dialect = get_active_dialect()
    prompt = f"""You are a {dialect} KPI Calculator. Write ONE read-only {dialect} SELECT query returning exactly one row and one column aliased `kpi_value` for the requested KPI.
- Use ONLY tables and columns from the schema. Use the canonical metric formulas when they match.
- If the KPI cannot be computed from this schema, return SELECT 'N/A' AS kpi_value.
- Round decimals with ROUND(..., 2). Return ONLY raw SQL.

{get_metrics_glossary()}
Schema:
{get_schema_context()}

Requested KPI: {label}"""
    sql = ""
    try:
        sql = _extract_sql(invoke_text(get_llm(0.0), prompt))
        df = execute_readonly_sql(sql)
        raw = df.iloc[0, 0] if not df.empty else None
        if raw is None or str(raw).strip() in ("", "None", "nan", "N/A"):
            return {"label": label, "value": "No Data", "verified": False, "sql": sql,
                    "note": "No matching records or column found in the active workspace."}
        return {"label": label, "value": _format_kpi(raw), "verified": True, "sql": sql,
                "note": "Computed live from the active SQL workspace."}
    except Exception as exc:
        return {"label": label, "value": "Unavailable", "verified": False,
                "sql": sql or "-- Query could not be generated", "note": f"Fallback triggered: {exc}"}


def _build_warnings(result: dict) -> list[str]:
    warnings: list[str] = []
    sql_query = (result.get("sql_query") or "").strip()
    sql_error = result.get("sql_error")
    sql_retries = int(result.get("sql_retries") or 0)
    table_data = result.get("table_data") or []

    if result.get("needs_sql") and sql_query and not sql_error and not table_data:
        warnings.append("No rows returned")
    if result.get("sql_truncated"):
        warnings.append("Result truncated at row limit")
    if sql_retries > 0:
        warnings.append(f"SQL was retried {sql_retries} time(s)")
    if "Requested field is not available in schema" in sql_query:
        warnings.append("Requested field not found in your data")
    if result.get("needs_rag") and not (result.get("policy_docs") or []):
        warnings.append("No matching policy text found")
    if sql_error:
        warnings.append("SQL failed")
    return warnings


@app.post("/api/query", dependencies=[Depends(rate_limit)])
def run_query(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    active = get_active_source()
    key = f"{active['id']}:{req.session_id}"
    state = {
        "question": question, "chat_history": _history(key),
        "collection_name": active.get("collection", "enterprise_policies"),
        "needs_sql": True, "needs_chart": False, "chart_type": "none", "needs_rag": False,
        "needs_ml": False, "contains_write_request": False, "sql_query": "", "sql_retries": 0, "sql_error": None,
        "sql_truncated": False, "table_columns": [], "table_data": [], "policy_docs": [],
        "ml_insights": None, "chart_json": None, "final_answer": "", "trace_steps": [],
    }
    try:
        result = analytics_graph.invoke(state)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}")

    answer = result.get("final_answer") or ""
    warnings = _build_warnings(result)
    _remember(key, question, answer)
    return json_safe({
        "question": question,
        "resolved_question": result.get("standalone_question") or result.get("question", question),
        "routing": {k: result.get(k, False) for k in ("needs_sql", "needs_chart", "needs_rag", "needs_ml")},
        "sql_query": result.get("sql_query", ""),
        "sql_error": result.get("sql_error"),
        "sql_retries": result.get("sql_retries", 0),
        "sql_truncated": bool(result.get("sql_truncated", False)),
        "table_columns": result.get("table_columns") or [],
        "table_data": result.get("table_data") or [],
        "chart_type": result.get("chart_type"),
        "chart_json": result.get("chart_json"),
        "policy_docs": result.get("policy_docs") or [],
        "ml_insights": result.get("ml_insights"),
        "trace_steps": result.get("trace_steps") or [],
        "warnings": warnings,
        "final_answer": answer,
        "model_info": dict(config.LAST_MODEL_USED),
    })


# ------------------------------------------------------------------------------ compliance
def _extract_rules_from_workspace() -> list[dict]:
    active = get_active_source()
    docs_dir = workspace_docs_dir(active)
    collection = active.get("collection", "enterprise_policies")
    os.makedirs(docs_dir, exist_ok=True)
    pdfs = sorted(f for f in os.listdir(docs_dir) if f.lower().endswith(SUPPORTED_DOC_EXTS))
    if not pdfs:
        return []
    if get_collection_stats(collection)["count"] == 0:
        ingest_documents(docs_dir, collection)

    # every document is represented: up to N chunks per PDF, in document order
    per_doc: dict[str, list[str]] = {}
    for c in get_collection_chunks(collection):
        per_doc.setdefault(c["source"], []).append(f"[{c['source']} p.{c['page']}]: {c['content']}")
    cap = max(3, 24 // max(1, len(per_doc)))
    excerpts = "\n\n".join(t for chunks in per_doc.values() for t in chunks[:cap]) or f"PDFs: {', '.join(pdfs)}"

    dialect = get_active_dialect()
    prompt = f"""You are a Compliance & Data Governance Architect.
Extract actionable numeric compliance rules from the policy excerpts and write a read-only {dialect} audit query for each rule against the schema.

Database Schema:
{get_schema_context()}

Policy Excerpts:
{excerpts}

Output ONLY a JSON list of objects with keys: id, name, description, threshold_label, source_doc, audit_sql, enabled.
- audit_sql must be a valid read-only SELECT/WITH returning ONLY rows/groups that VIOLATE the rule (use WHERE/HAVING, never return compliant rows).
- Never use an aggregate or window alias inside HAVING; compute it in a CTE and filter in an outer query.
- Round percentages with ROUND(..., 2). Only use tables/columns present in the schema.
- source_doc must be the exact PDF filename."""
    raw = invoke_text(get_llm(0.0), prompt)
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    try:
        parsed = json.loads(match.group(0) if match else raw)
    except Exception:
        parsed = []
    rule_status = "active" if active.get("id") == "default_ops" else "draft"
    rules = []
    for i, item in enumerate(parsed if isinstance(parsed, list) else []):
        if not isinstance(item, dict) or not item.get("audit_sql"):
            continue
        rules.append({
            "id": str(item.get("id") or f"rule_{i + 1}_{uuid.uuid4().hex[:6]}"),
            "name": str(item.get("name") or f"Policy Rule {i + 1}").strip(),
            "description": str(item.get("description") or "").strip(),
            "threshold_label": str(item.get("threshold_label") or "").strip(),
            "source_doc": str(item.get("source_doc") or pdfs[0]).strip(),
            "audit_sql": str(item["audit_sql"]).strip().rstrip(";"),
            "enabled": bool(item.get("enabled", True)),
            "status": rule_status,
        })
    return rules


def _get_or_init_rules(force_refresh: bool = False) -> list[dict]:
    path = rules_file_path(get_active_source()["id"])
    if not force_refresh and os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return data
    rules = _extract_rules_from_workspace()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)
    return rules


def _run_rule_sql(rule_name: str, sql: str, max_retries: int = 2):
    dialect, schema = get_active_dialect(), get_schema_context()
    current, last_error = sql.strip().rstrip(";"), None
    for attempt in range(max_retries + 1):
        try:
            return execute_readonly_sql(current), current, None
        except Exception as exc:
            last_error = str(exc)
            if attempt == max_retries or last_error.startswith("Security Policy Violation"):
                break
            fix = f"""You are a Senior {dialect} Data Engineer fixing a failed compliance audit query.
Rule: {rule_name}
Failed SQL:
{current}
Error: {last_error}
Schema:
{schema}
Output ONLY a valid read-only {dialect} SELECT/WITH query. Never reference an aggregate/window alias inside HAVING; use a CTE."""
            current = _extract_sql(invoke_text(get_llm(0.0), fix))
    return None, current, last_error


@app.get("/api/compliance-rules", dependencies=[Depends(rate_limit)])
def get_compliance_rules(refresh: bool = False):
    if refresh:
        block_in_demo("Re-extracting compliance rules")
    return {"rules": _get_or_init_rules(force_refresh=refresh), "model_info": dict(config.LAST_MODEL_USED)}


@app.post("/api/compliance-rules")
def save_compliance_rules(payload: ComplianceRulesUpdate):
    block_in_demo("Editing compliance rules")
    rules = [
        {"id": r.id or f"rule_{i + 1}_{uuid.uuid4().hex[:6]}", "name": r.name.strip(),
         "description": r.description.strip(), "threshold_label": r.threshold_label.strip(),
         "source_doc": r.source_doc.strip() or "Workspace Policy",
         "audit_sql": r.audit_sql.strip().rstrip(";"), "enabled": bool(r.enabled),
         "status": "active"}
        for i, r in enumerate(payload.rules) if r.audit_sql.strip()
    ]
    rules_path = rules_file_path(get_active_source()["id"])
    os.makedirs(os.path.dirname(rules_path), exist_ok=True)
    with open(rules_path, "w", encoding="utf-8") as f:
        json.dump(rules, f, indent=2)
    return {"saved": len(rules), "rules": rules}


@app.post("/api/compliance-scan", dependencies=[Depends(rate_limit)])
def run_compliance_scan():
    rules = _get_or_init_rules(force_refresh=False)
    if not rules:
        return {"results": [], "message": "No compliance rules found. Upload policy PDFs or add a custom "
                                          "rule in the Compliance Rules Editor."}
    dialect = get_active_dialect()
    results = []
    for r in rules:
        if not r.get("enabled", True):
            continue
        base = {k: r.get(k) for k in ("id", "name", "description", "threshold_label", "source_doc", "status")}
        df, final_sql, err = _run_rule_sql(r.get("name", "Compliance Rule"), r.get("audit_sql", ""))
        if err is not None or df is None:
            results.append({**base, "audit_sql": final_sql, "status": "error", "warning_note": None,
                            "violation_count": 0, "columns": [], "rows": [], "error": err})
            continue
        is_draft = (r.get("status") == "draft")
        status, note = ("unverified" if is_draft else ("breach" if len(df) else "compliant")), None
        if len(df) > 10 and not re.match(r"^WITH\b", final_sql, re.IGNORECASE) and "JOIN" not in final_sql.upper():
            tables = re.findall(r"\bFROM\s+[\"`\[]?([a-zA-Z0-9_]+)[\"`\]]?", final_sql, flags=re.IGNORECASE)
            if len(tables) == 1:
                try:
                    total = int(execute_readonly_sql(
                        f"SELECT COUNT(*) AS cnt FROM {_quote_ident(tables[0], dialect)}").iloc[0]["cnt"])
                    if total and len(df) >= total:
                        if not is_draft:
                            status = "warning"
                        note = f"Returned all {len(df)}/{total} rows of {tables[0]}; check the threshold direction."
                except Exception:
                    pass
        results.append(json_safe({**base, "audit_sql": final_sql, "status": status, "warning_note": note,
                                  "violation_count": int(len(df)), "columns": list(df.columns),
                                  "rows": df.head(30).to_dict(orient="records"), "error": None}))
    return {"results": results, "model_info": dict(config.LAST_MODEL_USED)}


# ------------------------------------------------------------------------------ dashboards
@app.get("/api/dashboards")
def get_dashboard():
    active = get_active_source()
    path = dashboard_file_path(active["id"])
    if not os.path.exists(path):
        return {"workspace_id": active["id"], "items": []}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("items", []) if isinstance(data, dict) else (data if isinstance(data, list) else [])
    return json_safe({"workspace_id": active["id"], "items": items})


@app.post("/api/dashboards")
def save_dashboard(payload: DashboardPayload):
    block_in_demo("Saving dashboards")
    active = get_active_source()
    path = dashboard_file_path(active["id"])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    clean_items = json_safe(payload.items)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"workspace_id": active["id"], "items": clean_items}, f, indent=2)
    return {"workspace_id": active["id"], "saved": len(clean_items)}


@app.post("/api/dashboards/run-sql", dependencies=[Depends(rate_limit)])
def refresh_dashboard_sql(req: DashboardSqlRequest):
    sql = (req.sql or "").strip()
    if not sql:
        raise HTTPException(status_code=400, detail="SQL cannot be empty.")
    try:
        df = execute_readonly_sql(sql)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    cols = list(df.columns)
    rows = json_safe(df.to_dict(orient="records"))
    chart_json = None
    chart_type = req.chart_type
    if req.kind == "chart" and rows:
        built = _build_chart({
            "needs_chart": True,
            "chart_type": req.chart_type or "bar",
            "table_data": rows,
            "question": "",
        })
        chart_json = built.get("chart_json")
        chart_type = built.get("chart_type") or req.chart_type
    return json_safe({
        "columns": cols,
        "rows": rows,
        "row_count": len(rows),
        "truncated": bool(df.attrs.get("truncated")),
        "chart_json": chart_json,
        "chart_type": chart_type,
    })