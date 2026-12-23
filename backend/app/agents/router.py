import json
import os
import re
import time
from app.config import get_llm, invoke_text
from app.agents.state import CopilotState
from app.db.session import get_active_source
from app.db.vector_store import SUPPORTED_DOC_EXTS, get_active_docs_dir

ALLOWED_CHARTS = {"none", "bar", "line", "area", "pie", "donut", "scatter", "funnel", "box", "histogram"}
WRITE_REQUEST_RE = re.compile(
    r"(?:"
    r"\bdrop\s+(?:if\s+exists\s+)?(?:the\s+)?(?:table|database|schema|view|index|column|trigger)\b"
    r"|\bdrop\s+the\s+\w+\s+table\b"
    r"|\bdrop\s+all\s+(?:tables?|rows?|records?|data)\b"
    r"|\bdelete\s+(?:from\b|all\b|every\b|(?:the\s+)?(?:rows?|records?|entries|data|tables?)\b|\w+\s+(?:where|from)\b)"
    r"|\bupdate\s+(?:[\w\"`\[]+\.)?[\w\"`\[]+\s+set\b"
    r"|\bupdate\s+(?:all\b|every\b|(?:the\s+)?(?:rows?|records?|entries|data|table)\b)"
    r"|\bupdate\s+(?:the\s+)?(?!to\b|on\b|for\b|in\b|from\b|with\b|by\b|about\b|of\b|at\b|after\b|before\b|since\b|during\b)\w+\s+(?:to\s+(?:-?\d+(?:\.\d+)?|['\"][^'\"]*['\"]|null\b|none\b|true\b|false\b|zero\b)|=\s*\S+)"
    r"|\binsert\s+into\b"
    r"|\binsert\s+(?:a\s+|new\s+|the\s+)?(?:rows?|records?|entries|data|values)\b"
    r"|\balter\s+(?:the\s+)?(?:table|database|schema|view|index|column)\b"
    r"|\btruncate\s+(?:the\s+)?(?:table|all)\b"
    r"|\bset\s+(?:the\s+)?(?!up\b|out\b|in\b|off\b|on\b|back\b|aside\b|forth\b|down\b|about\b|of\b|to\b|for\b|by\b|at\b|with\b|from\b|equal\b|close\b|prior\b|due\b|next\b|according\b|relative\b|similar\b|near\b|going\b|supposed\b|expected\b|likely\b|meant\b|intended\b|able\b|ready\b|used\b)[a-zA-Z_][\w.]*\s+(?:to|=)\s*\S+"
    r")",
    re.IGNORECASE,
)


def _infer_chart_type(question: str) -> str:
    q = question.lower()
    if "donut" in q:
        return "donut"
    if "pie" in q:
        return "pie"
    if "scatter" in q:
        return "scatter"
    if "area" in q:
        return "area"
    if "line" in q or "trend" in q:
        return "line"
    if "bar" in q:
        return "bar"
    return "bar"


def route_query(state: CopilotState) -> dict:
    t0 = time.perf_counter()
    llm = get_llm(temperature=0.0)
    history = state.get("chat_history") or []
    history_block = ""
    if history:
        recent = history[-6:]
        formatted = "\n".join(f"- {m['role'].upper()}: {m['content']}" for m in recent)
        history_block = f"\nRecent Conversation History:\n{formatted}\n"

    try:
        doc_names = sorted(f for f in os.listdir(get_active_docs_dir()) if f.lower().endswith(SUPPORTED_DOC_EXTS))
    except Exception:
        doc_names = []
    docs_block = ("\nDocuments uploaded in this workspace: " + ", ".join(doc_names[:15]) + "\n") if doc_names else ""

    prompt = f"""You are the Query Router for an Enterprise Analytics Copilot.
If the user's question is a follow-up (e.g., "now filter to West", "break that down by carrier", "and for SMB?", "show that as a bar chart", "and what's their return rate there?"), resolve it into a clear standalone_question using the conversation history. Keep the user's own words: only rewrite to resolve references from the history or to remove data-modification instructions. Never add document names or phrases like "uploaded document", and never change digits into ordinals (4 stays 4).

Routing Definitions:
- contains_write_request: true if the user asks to change, delete, drop, update, insert or set data; false otherwise. And standalone_question must contain ONLY the read-only part of the request (for example "show total revenue"); remove any instruction to modify data.
- needs_sql: true when the answer needs numbers, metrics, counts, totals, trends, rankings, comparisons, or checking records from the database (including when a follow-up asks to plot/chart a prior query or filter/continue a prior SQL query). False for pure policy/rule lookups or pure ML anomaly/ROC-AUC/risk-model queries with no separate SQL table metric or chart request. Questions that ask whether the DATA meets, breaches or triggers a documented rule (e.g. "does any region exceed ...", "which categories were below their floor") need BOTH needs_sql true and needs_rag true: the tables give the figure and the documents give the rule.
- needs_chart: true whenever the user asks to plot, chart, graph, visualize, or show a distribution/trend (bar, line, area, pie, donut, scatter).
- needs_rag: true whenever the user mentions policies, SLAs, contracts, SOPs, compliance, guidelines, thresholds/floors/caps, waivers, rebates, termination notice, or reimbursement rules.
  Also true when the user asks about the CONTENT of one of the uploaded documents listed below (e.g. "my resume", "the report", "the PDF", "what does the guide say"), even if no policy word appears. If the answer needs only document text and no table numbers, set needs_sql to false.
- needs_ml: true whenever the user asks for anomaly detection, outliers, Isolation Forest, risk scoring, delay probability, ROC-AUC, or feature importance.

Return ONLY a valid JSON object with keys: standalone_question, contains_write_request, needs_sql, needs_chart, chart_type, needs_rag, needs_ml.
{history_block}{docs_block}
Current User Question: {state['question']}"""

    raw = invoke_text(llm, prompt, temperature=0.0)
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0) if match else raw)
    except Exception:
        q = state["question"].lower()
        has = lambda words: any(re.search(rf"\b{re.escape(w)}\b", q) for w in words)
        needs_chart = has(["chart", "plot", "graph", "pie", "donut", "bar", "line", "area", "scatter"])
        needs_rag = has(["policy", "sla", "rule", "floor", "audit", "breach", "violate", "cap", "waiver", "contract", "notice", "reimbursement"])
        needs_ml = has(["isolation forest", "anomaly", "anomalies", "roc", "classifier", "risk", "predict", "feature"])
        data_metric_words = has(["revenue", "profit", "margin", "orders", "delay", "delayed", "return", "returned", "carrier", "region", "category", "quarter", "total", "average", "avg", "count"])
        is_pure_policy = needs_rag and not data_metric_words and not needs_chart and not needs_ml
        data = {
            "standalone_question": state["question"],
            "contains_write_request": bool(WRITE_REQUEST_RE.search(state["question"])),
            "needs_sql": False if is_pure_policy else True,
            "needs_chart": needs_chart,
            "chart_type": _infer_chart_type(q) if needs_chart else "none",
            "needs_rag": needs_rag,
            "needs_ml": needs_ml,
        }

    standalone_q = (data.get("standalone_question") or state["question"]).strip()
    contains_write = bool(data.get("contains_write_request", False)) or bool(WRITE_REQUEST_RE.search(state["question"]))
    if not history and not contains_write:
        standalone_q = state["question"].strip()  # nothing to resolve: keep the user's exact words for retrieval
    needs_chart = bool(data.get("needs_chart", False))
    needs_rag = bool(data.get("needs_rag", False))
    needs_ml = bool(data.get("needs_ml", False))
    needs_sql = bool(data.get("needs_sql", False))

    if needs_chart:
        needs_sql = True

    active_id = get_active_source().get("id", "default_ops")
    ml_note = ""
    if active_id != "default_ops" and needs_ml:
        needs_ml = False
        ml_note = " (ML disabled outside default_ops)"
    elif active_id == "default_ops" and needs_ml and not needs_chart and not needs_rag:
        has_table_metric = bool(re.search(
            r"\b(revenue|profit|margin|discount|orders?|count|total|sum|avg|average|top|list|table|sql|by\s+(?:quarter|month|category|segment|region|carrier)|plot|chart)\b",
            standalone_q,
            re.IGNORECASE,
        ))
        if not has_table_metric:
            needs_sql = False

    chart_type = str(data.get("chart_type") or "none").strip().lower()
    if chart_type not in ALLOWED_CHARTS:
        chart_type = _infer_chart_type(standalone_q) if needs_chart else "none"
    if not needs_chart:
        chart_type = "none"

    elapsed = round((time.perf_counter() - t0) * 1000, 1)
    traces = list(state.get("trace_steps") or [])
    traces.append({
        "agent": "Router Agent",
        "status": "completed",
        "duration_ms": elapsed,
        "detail": f"sql={needs_sql}, chart={needs_chart} ({chart_type}), rag={needs_rag}, ml={needs_ml}{ml_note}",
    })

    return {
        "question": standalone_q,
        "standalone_question": standalone_q,
        "contains_write_request": contains_write,
        "needs_sql": needs_sql,
        "needs_chart": needs_chart,
        "chart_type": chart_type,
        "needs_rag": needs_rag,
        "needs_ml": needs_ml,
        "trace_steps": traces,
    }