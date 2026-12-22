import json
import os
import re
import time
import pandas as pd
from app.config import get_llm, invoke_text
from app.agents.state import CopilotState
from app.db.session import get_active_source
from app.db.vector_store import SUPPORTED_DOC_EXTS, get_active_docs_dir


def _clean_answer(text: str) -> str:
    text = (text or "").replace("\u202f", " ").replace("\u00a0", " ").replace("\u2011", "-").replace("\u2010", "-")
    return re.sub(r"【[^】]*】", "", text).strip()


def synthesize_answer(state: CopilotState) -> dict:
    t0 = time.perf_counter()
    llm = get_llm(temperature=0.0)

    table_data = state.get("table_data") or []
    policy_docs = state.get("policy_docs") or []
    ml_insights = state.get("ml_insights")
    sql_error = state.get("sql_error")
    history = state.get("chat_history") or []

    history_context = ""
    if history:
        recent = history[-6:]
        lines = [f"- {m.get('role', 'user').upper()}: {m.get('content', '')}" for m in recent]
        history_context = "\n--- RECENT CONVERSATION HISTORY ---\n" + "\n".join(lines)

    sql_context = "No new database query was executed on this turn."
    if sql_error:
        sql_context = f"SQL execution failed after retries: {sql_error}"
    elif state.get("needs_sql"):
        if not table_data:
            sql_context = (
                f"Executed SQL:\n{state.get('sql_query')}\n\n"
                "Query Results: No rows returned (empty result / no matching data)."
            )
        else:
            df = pd.DataFrame(table_data)
            all_null = bool(df.notna().sum().sum() == 0)
            shown = min(25, len(df))
            null_note = "\nNote: All returned metric values are NULL / no data." if all_null else ""
            sql_context = (
                f"Executed SQL:\n{state.get('sql_query')}\n\n"
                f"Query Results (showing {shown} of {len(df)} rows):{null_note}\n"
                f"{df.head(25).to_string(index=False)}"
            )

    rag_context = ""
    if state.get("needs_rag"):
        if policy_docs:
            formatted_docs = [
                f"[{d['source']} - Page {d['page']}]: {d['content']}" for d in policy_docs
            ]
            rag_context = "\n--- POLICY & AUDIT DOCUMENTS ---\n" + "\n\n".join(formatted_docs)
        else:
            try:
                names = sorted(f for f in os.listdir(get_active_docs_dir()) if f.lower().endswith(SUPPORTED_DOC_EXTS))
            except Exception:
                names = []
            scope = f"currently uploaded documents ({', '.join(names)})" if names else "workspace (no documents are uploaded)"
            rag_context = f"\n--- POLICY & AUDIT DOCUMENTS ---\nNo matching content found in the {scope}."

    ml_context = ""
    q_text = state.get("standalone_question") or state.get("question") or ""
    if state.get("needs_ml") and ml_insights:
        ml_context = "\n--- ML ANOMALY & RISK MODEL OUTPUT ---\n" + json.dumps(ml_insights, indent=2)
    elif re.search(r"\b(anomal\w*|roc(?:-auc)?|risk model)\b", q_text, re.I) and not ml_insights and get_active_source().get("id") != "default_ops":
        ml_context = "\n--- ML SCOPE NOTE ---\nML insights are available on the demo dataset only."

    write_note = ""
    if state.get("contains_write_request"):
        write_note = (
            "\n--- READ-ONLY NOTICE ---\n"
            "The user asked to change data. Begin the answer with one sentence stating that this "
            "copilot is read-only and cannot modify data, then answer only the read-only part."
        )
    chart_note = ""
    if state.get("chart_json"):
        chart_note = (
            "\n--- CHART STATUS ---\n"
            "An interactive chart for these results is already displayed in the "
            "Visual tab. Never say you cannot create, generate or display charts. Do not describe the chart's "
            "colors or layout; just present the key figures."
        )

    prompt = f"""You are an Enterprise Data Analyst & AI/ML Operations Copilot.
Answer the user's question accurately using ONLY the SQL query results, Policy Documents, ML Model Outputs, and Recent Conversation History provided below.
Rules:
1. Cite exact numbers from the SQL results, ML model metrics, or Recent Conversation History—never invent or approximate figures.
2. Only cite a document in brackets if it appears in the POLICY & AUDIT DOCUMENTS section above (e.g., [Pricing_and_Margin_Guidelines.pdf]); never cite documents when that section is absent. If policy documents say none were found, state that briefly.
3. Do NOT mention agents that did not run (and only mention Policy Documents if a `--- POLICY & AUDIT DOCUMENTS ---` section is provided below), and NEVER write Python, SQL, or ASCII charts in your response.
4. Present key insights and recommended actions cleanly in concise bullet points.
5. If the user asks about a number or result shown earlier, answer directly from Recent Conversation History.
6. If rows shown < total rows, say the list is partial.
7. Never extrapolate or invent rules: if the retrieved documents do not state a specific rule, floor, cap, or clause for the requested category, topic, or contract term (e.g., a floor, cap or notice period for a category or contract the documents do not cover), explicitly state that the documents do not specify it and never apply a rule from another category.
8. Empty, NULL, or unavailable SQL results: if no rows are returned or metric values are NULL/empty, or if the SQL alias indicates an unavailable schema field (e.g. `unavailable_field`), state clearly that no data is available (or that the requested field is not available in the schema) and do not invent figures or claim a chart was produced.
9. ML scope & metrics: when reporting ML model results, cite the cross-validated ROC-AUC to 3 decimal places and list the top features accurately, and explicitly state whether `analysis_scope` is global or filtered to a specific slice. If the question asks about anomaly, ROC, or risk model and ML did not run (non-demo workspace), state clearly: "ML insights are available on the demo dataset only." Always write the ML score as "5-fold cross-validated ROC-AUC".
10. Ambiguous questions: if a question is ambiguous (e.g., "Which region is best?"), state the metric(s) used or ask which metric is preferred.
11. If the executed SQL starts with an -- assumption comment, repeat that assumption in one short line.
12. Never claim you cannot generate charts, plots or visualizations. If no chart was produced because there were no rows, say there is no data to plot.
13. Document facts: state a policy rule, threshold, floor, cap, SLA, deadline or any other document fact ONLY if it appears in this turn's POLICY & AUDIT DOCUMENTS section. Recent conversation history, SQL text and general knowledge are NOT sources for document facts. If the section is absent or empty, say the currently uploaded documents do not contain it.
14. When comparing groups against a threshold stated in the documents, name any group the documents give no threshold for and say it cannot be assessed; never apply another group's threshold to it.
15. Use the exact values from the results; do not state rounded, approximate or derived figures (for example "over $179,000" or shares) that do not appear in the results. If a filter such as segment, region or period applies, name it in one short plain-language phrase; never paste SQL fragments, column names or date patterns into the answer.
{history_context}

User Question: {q_text}

--- DATABASE CONTEXT ---
{sql_context}
{rag_context}
{ml_context}{write_note}{chart_note}"""

    response = _clean_answer(invoke_text(llm, prompt, temperature=0.0))
    if state.get("contains_write_request") and "read-only" not in response[:300].lower():
        response = "This copilot is read-only and cannot modify data. Here is the read-only part of your request:\n\n" + response
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)
    traces = list(state.get("trace_steps") or [])
    traces.append({
        "agent": "Executive Synthesizer",
        "status": "completed",
        "duration_ms": elapsed_ms,
        "detail": "Synthesized grounded executive answer",
    })
    return {"final_answer": response, "trace_steps": traces}