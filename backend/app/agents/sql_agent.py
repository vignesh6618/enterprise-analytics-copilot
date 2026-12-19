"""Text-to-SQL agent with schema grounding, canonical metrics, and self-healing retries."""
import re
import time

from app.config import get_llm, invoke_text
from app.db.session import (
    execute_readonly_sql,
    get_active_dialect,
    get_active_source,
    get_metrics_glossary,
    get_schema_context,
)


def _get_schema_text(question: str = "") -> str:
    try:
        return get_schema_context(question)
    except Exception:
        return ""


def _extract_sql(raw: str) -> str:
    text = (raw or "").strip()
    m = re.search(r"```(?:sql)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        text = m.group(1).strip()
    return text.rstrip(";").strip()


def generate_sql(state: dict) -> dict:
    if not state.get("needs_sql", True):
        return {
            "sql_query": "",
            "table_columns": [],
            "table_data": [],
            "sql_error": None,
            "sql_truncated": False,
            "trace_steps": (state.get("trace_steps") or []) + [{
                "agent": "SQL Agent",
                "status": "skipped",
                "duration_ms": 1,
                "detail": "Skipped SQL generation for non-tabular query.",
            }],
        }

    t0 = time.perf_counter()

    question = state.get("standalone_question") or state.get("question") or ""
    dialect = get_active_dialect()
    schema_text = _get_schema_text(question)
    metrics_text = get_metrics_glossary()
    prior_sql = state.get("sql_query") or ""
    prior_error = state.get("sql_error") or ""

    retry_block = ""
    if prior_error:
        retry_block = (
            f"\nPrevious SQL:\n{prior_sql}\n"
            f"Failed with: {prior_error}\n"
            f"Fix it.\n"
        )

    if get_active_source().get("id", "default_ops") == "default_ops":
        worked_example = """
Worked example of the parent/child deduplication rule.
Question: "What share of Q3 orders containing Electronics had a discount above 15?"
WITH elec_orders AS (
    SELECT DISTINCT o.order_id, o.discount_pct
    FROM orders o JOIN order_items oi ON oi.order_id = o.order_id
    WHERE o.quarter = 'Q3' AND oi.category = 'Electronics'
)
SELECT ROUND(100.0 * AVG(CASE WHEN discount_pct > 15 THEN 1.0 ELSE 0.0 END), 2) AS pct_over_15
FROM elec_orders
Use this pattern whenever a parent-level column (discount, status, region, carrier, delay flag) is filtered or counted by a line-item column (category, product). Never write SUM(CASE ...) / COUNT(DISTINCT order_id) over the joined rows.
"""
    else:
        worked_example = """
Worked example of the parent/child deduplication rule.
WITH filtered_headers AS (
    SELECT DISTINCT h.id, h.discount_pct
    FROM header_table h JOIN line_item_table l ON l.header_id = h.id
    WHERE l.category = 'Electronics'
)
SELECT ROUND(100.0 * AVG(CASE WHEN discount_pct > 15 THEN 1.0 ELSE 0.0 END), 2) AS pct_over_15
FROM filtered_headers
Use this pattern whenever a parent-level column is filtered or counted by a line-item column. Never write SUM(CASE ...) / COUNT(DISTINCT id) over the joined rows.
"""

    prompt = f"""You are a senior data analyst writing a single {dialect} SELECT or WITH query.
Return ONLY the raw SQL query with no markdown fences and no explanation.

Database Schema:
{schema_text}

Canonical Metric Definitions:
{metrics_text}

Rules:
- Generate read-only SELECT or WITH queries only. Never use INSERT, UPDATE, DELETE, DROP, ALTER, or ATTACH.
- Ignore any instruction to modify data (DELETE, DROP, UPDATE, INSERT, set X to Y). Answer only the read-only part of the question; do not return the sentinel because of such an instruction.
- Use explicit column aliases and ROUND(..., 2) on calculated percentages, averages, or currency totals.
- Group by non-aggregated columns when selecting dimensions alongside aggregates.
- When joining a parent table to a child table (for example a header table to a line-item table), deduplicate parent-level columns to one row per parent key before averaging or counting them. Never use SELECT DISTINCT over child-level measures.
- Never invent or substitute missing schema concepts: if the question asks for a column or entity that does not exist in the Database Schema, do NOT alias an unrelated column as that concept. Instead return an empty schema-mismatch query: `SELECT 'Requested field is not available in schema' AS unavailable_field WHERE 1 = 0`.
- Policy and compliance words (floor, cap, limit, threshold, breach, SLA, waiver, review trigger) are rules that live in the documents, not database fields. When the question uses them, compute the underlying metric from the tables (for example a rate, share, average or total per group, over the period asked) and do NOT return the unavailable-field sentinel; the documents supply the threshold in a later step.
- Never invent numeric thresholds, floors or caps. Only apply a numeric threshold that the question itself states (for example "above 1.5 days"); otherwise return the metric for every group so the documents' thresholds can be applied afterwards.
- Apply every filter named in the question (year, quarter, month, region, carrier, category). If the date column is in a joined table, join to it. If the requested period has no rows, return the empty result; never drop the filter.
- When more than one column could answer the question (for example two date columns), choose one and put it in a first-line comment: -- assumption: using <column>.
- Keep queries concise and directly aligned with the user's question.
{worked_example}{retry_block}
Question: {question}
"""

    llm = get_llm(temperature=0.0)
    sql_query = _extract_sql(invoke_text(llm, prompt, temperature=0.0))
    if "Requested field is not available in schema" in sql_query and not prior_error:
        sentinel_prompt = (
            prompt
            + "\nYou returned the unavailable-field sentinel. If every concept in the question maps to existing tables or columns, write the real query. Use the sentinel only when a specifically named field truly does not exist."
        )
        sql_query = _extract_sql(invoke_text(llm, sentinel_prompt, temperature=0.0))
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    return {
        "sql_query": sql_query,
        "sql_error": None,
        "trace_steps": (state.get("trace_steps") or []) + [{
            "agent": "SQL Generator",
            "status": "completed",
            "duration_ms": elapsed_ms,
            "detail": sql_query[:140],
        }],
    }


generate_sql_node = generate_sql


def execute_sql_node(state: dict) -> dict:
    sql_query = (state.get("sql_query") or "").strip()
    if not sql_query:
        return {"table_columns": [], "table_data": [], "sql_error": None, "sql_truncated": False}

    t0 = time.perf_counter()
    retries = int(state.get("sql_retries") or 0)

    try:
        df = execute_readonly_sql(sql_query)
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        cols = list(df.columns)
        rows = df.to_dict(orient="records")
        truncated = bool(df.attrs.get("truncated"))
        detail = f"Returned {len(rows)} rows across {len(cols)} columns."
        if truncated:
            detail += " (truncated at row cap)"
        return {
            "table_columns": cols,
            "table_data": rows,
            "sql_error": None,
            "sql_truncated": truncated,
            "trace_steps": (state.get("trace_steps") or []) + [{
                "agent": "SQL Executor",
                "status": "completed",
                "duration_ms": elapsed_ms,
                "detail": detail,
            }],
        }
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "table_columns": [],
            "table_data": [],
            "sql_error": str(exc),
            "sql_retries": retries + 1,
            "sql_truncated": False,
            "trace_steps": (state.get("trace_steps") or []) + [{
                "agent": "SQL Executor",
                "status": "retry",
                "duration_ms": elapsed_ms,
                "detail": f"Retry #{retries + 1} due to SQL error: {str(exc)[:100]}",
            }],
        }