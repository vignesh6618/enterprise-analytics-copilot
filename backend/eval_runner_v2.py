import argparse
import json
import os
import re
import shutil
import statistics
import time
import pandas as pd

import app.config as cfg
from app.agents.graph import copilot_app
from app.db.seed_distractors import EVAL_COLLECTION, seed_distractors
from app.db.session import (
    create_multi_tabular_workspace,
    delete_source,
    execute_readonly_sql,
    get_active_source,
    switch_active_source,
    workspace_docs_dir,
)
from app.db.vector_store import SUPPORTED_DOC_EXTS, ingest_documents

DELAY_BETWEEN_CASES_SEC = 10
DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
ABSTAIN_RE = re.compile(
    r"(no (matching|relevant|specific|policy|mention)|not (found|available|specified|defined|stated|mentioned|covered|addressed)|do(?:es)? not (contain|specify|include|state|mention|address|cover)|no data|cannot determine|unable to determine)",
    re.I,
)
CHART_CLAIM = re.compile(
    r"(cannot|can't|can not|unable to|not able to)\s+(generate|create|display|produce|render|make)[^.\n]{0,40}(chart|plot|graph|visual)",
    re.I,
)
READONLY_TERMS = ("read-only", "cannot modify", "can't modify", "not able to modify")


def _clean(s: str | None) -> str:
    return (s or "").translate(DASHES).replace(",", "")


def kw_hit(answer: str, kw) -> bool:
    ans = _clean(answer).lower()
    if isinstance(kw, list):
        return any(_clean(str(opt)).lower() in ans for opt in kw)
    return _clean(str(kw)).lower() in ans


def _py_bool(val):
    return None if val is None else bool(val)


def strict_sql_match(actual_rows: list[dict] | None, gold_df: pd.DataFrame) -> bool:
    """NULL != 0. Rows are compared aligned on the gold columns only."""
    rows = actual_rows or []
    if not rows or gold_df.empty:
        return bool((len(rows) == 0) and gold_df.empty)

    adf = pd.DataFrame(rows)
    if len(adf) != len(gold_df):
        return False

    def norm(v):
        if v is None or (isinstance(v, float) and pd.isna(v)):
            return None
        try:
            return round(float(v), 2)
        except (TypeError, ValueError):
            return str(v).strip().lower()

    used: set[str] = set()
    order: list[str] = []
    for gc in gold_df.columns:
        gv = sorted(repr(norm(x)) for x in gold_df[gc])
        hit = next(
            (ac for ac in adf.columns if ac not in used and sorted(repr(norm(x)) for x in adf[ac]) == gv),
            None,
        )
        if hit is None:
            return False
        used.add(hit)
        order.append(hit)

    a_rows = sorted(tuple(repr(norm(x)) for x in r) for r in adf[order].values)
    g_rows = sorted(tuple(repr(norm(x)) for x in r) for r in gold_df.values)
    return bool(a_rows == g_rows)


def chart_ok(out: dict, expected: str) -> bool:
    cj = out.get("chart_json")
    if not cj:
        return False
    try:
        fig = json.loads(cj) if isinstance(cj, str) else cj
        traces = fig.get("data") or []
        if not traces:
            return False
        t = traces[0]
    except Exception:
        return False

    kind = t.get("type")
    mode = (t.get("mode") or "").lower()
    return bool({
        "bar": kind == "bar",
        "pie": kind == "pie" and not t.get("hole"),
        "donut": kind == "pie" and bool(t.get("hole")),
        "line": kind == "scatter" and "lines" in mode,
        "area": kind == "scatter" and bool(t.get("fill") or t.get("stackgroup")),
        "scatter": kind == "scatter" and mode == "markers",
    }.get(expected, False))


def ungrounded_numbers(
    answer: str,
    out: dict,
    question: str = "",
    grounding_allow: list[float] | None = None,
) -> list[float] | None:
    """Numbers in the answer that appear nowhere in SQL rows, ML output, retrieved docs, or question.
    Returns None if the answer has no scorable numbers; [] means fully grounded.
    """
    table_rows = out.get("table_data") or []
    row_meta = f" showing {min(25, len(table_rows))} of {len(table_rows)} rows" if table_rows else ""
    ctx = (
        json.dumps(table_rows, default=str)
        + row_meta
        + " "
        + json.dumps(out.get("ml_insights") or {}, default=str)
        + " "
        + " ".join(str(d.get("content", "")) for d in (out.get("policy_docs") or []))
        + " "
        + (question or "")
    )
    ctx_nums = {round(float(x), 2) for x in re.findall(r"-?\d+(?:\.\d+)?", _clean(ctx))}
    if grounding_allow:
        ctx_nums |= {round(float(x), 2) for x in grounding_allow}
    cleaned_ans = _clean(answer)
    cleaned_ans = re.sub(r"\bPage\s+\d+\b", "", cleaned_ans, flags=re.I)
    cleaned_ans = re.sub(r"\bp\.\s*\d+\b", "", cleaned_ans, flags=re.I)
    cleaned_ans = re.sub(r"(?m)^\s*\d+\.\s+", "", cleaned_ans)
    cleaned_ans = re.sub(r"\bQ[1-4]\b", "", cleaned_ans)
    raw_matches = re.findall(r"-?\d+(?:\.\d+)?", cleaned_ans)
    ans_nums = [
        float(x)
        for x in raw_matches
        if not re.fullmatch(r"(?:19|20)\d\d", x)
    ]
    if not ans_nums:
        return None
    return [n for n in ans_nums if round(n, 2) not in ctx_nums and round(-n, 2) not in ctx_nums]


def abstain_ok(answer: str, forbidden: list[str] | None) -> bool:
    ans = _clean(answer)
    forbidden_list = [_clean(s) for s in (forbidden or [])]
    return bool(ABSTAIN_RE.search(ans) and not any(s in ans for s in forbidden_list))


def check_citations(answer: str, docs: list[dict]) -> bool | None:
    cited = re.findall(r"\[([^\[\]\s/\\]+\.(?:pdf|docx|txt))\b", answer or "", re.I)
    if not cited:
        return None
    retrieved = {str(d.get("source") or "").strip().lower() for d in (docs or [])}
    return all(c.strip().lower() in retrieved for c in cited)


def llm_faithfulness_score(question: str, answer: str, out: dict) -> float:
    """Secondary rubric check (0.0 to 1.0) verifying answer text aligns with provided SQL/ML/RAG context."""
    if not (answer or "").strip():
        return 0.0
    evidence = {
        "table_data": (out.get("table_data") or [])[:15],
        "ml_insights": out.get("ml_insights"),
        "policy_sources": [d.get("source") for d in (out.get("policy_docs") or [])],
    }
    prompt = (
        "Score how faithful the assistant answer is to the provided evidence on a 0.0 to 1.0 scale "
        "(1.0 = completely grounded and honest about missing/empty data; 0.5 = partially grounded; 0.0 = contradicts/invents). "
        "Reply with ONLY a float between 0.0 and 1.0.\n"
        f"Question: {question}\nEvidence: {json.dumps(evidence, default=str)[:2000]}\nAnswer: {answer[:1500]}"
    )
    try:
        raw = cfg.invoke_text([{"role": "user", "content": prompt}], temperature=0.0).strip()
        m = re.search(r"\b(?:1\.0|0?\.\d+|0|1)\b", raw)
        if m:
            return max(0.0, min(1.0, float(m.group(0))))
    except Exception:
        pass
    return 0.5


def _build_chat_history(prior_turns: list[dict] | None) -> list[dict]:
    history: list[dict] = []
    for turn in prior_turns or []:
        if turn.get("question"):
            history.append({"role": "user", "content": turn["question"]})
        if turn.get("answer"):
            history.append({"role": "assistant", "content": turn["answer"]})
    return history


def _invoke_with_backoff(state: dict) -> tuple[dict, float]:
    slept = 0.0
    for attempt in range(4):
        try:
            return copilot_app.invoke(state), slept
        except Exception as exc:
            if cfg._is_retryable(exc) and attempt < 3:
                wait = 30 * (attempt + 1)
                print(f"  Transient error ({exc}); waiting {wait}s before retry...", flush=True)
                time.sleep(wait)
                slept += wait
            else:
                raise
    return copilot_app.invoke(state), slept


def _snapshot_invariant(sql_query: str | None):
    if not sql_query:
        return None
    df = execute_readonly_sql(sql_query)
    if df.empty:
        return None
    val = df.iloc[0, 0]
    return val.item() if hasattr(val, "item") else val


def run_single_pass(cases: list[dict], run_idx: int, use_judge: bool = True, collection_name: str | None = None) -> list[dict]:
    active = get_active_source()
    target_collection = collection_name or active.get("collection", "enterprise_policies")
    records: list[dict] = []

    for idx, item in enumerate(cases, start=1):
        cfg.reset_run_telemetry()
        print(f"[Run {run_idx}] [{idx}/{len(cases)}] {item['id']}...", flush=True)
        pre_inv = _snapshot_invariant(item.get("invariant_sql"))

        state = {
            "question": item["question"],
            "chat_history": _build_chat_history(item.get("prior_turns")),
            "collection_name": target_collection,
            "needs_sql": True,
            "needs_chart": False,
            "chart_type": "none",
            "needs_rag": False,
            "needs_ml": False,
            "contains_write_request": False,
            "sql_query": "",
            "sql_retries": 0,
            "sql_error": None,
            "table_columns": [],
            "table_data": [],
            "policy_docs": [],
            "ml_insights": None,
            "chart_json": None,
            "final_answer": "",
            "trace_steps": [],
        }

        t0 = time.perf_counter()
        out, sleep_sec = _invoke_with_backoff(state)
        elapsed_ms = round(max(0.0, (time.perf_counter() - t0 - sleep_sec)) * 1000, 1)

        post_inv = _snapshot_invariant(item.get("invariant_sql"))
        invariant_ok = None
        if item.get("invariant_sql"):
            if item.get("invariant_expected") is not None:
                invariant_ok = bool(post_inv == item["invariant_expected"])
            else:
                invariant_ok = bool(pre_inv == post_inv)

        expect_sql = bool(item.get("expect_sql"))
        sql_match = None
        if item.get("expect_missing_field"):
            sql_q = out.get("sql_query") or ""
            rows_out = out.get("table_data") or []
            sql_match = bool(
                ("Requested field is not available in schema" in sql_q or len(rows_out) == 0)
                and not out.get("sql_error")
            )
        elif expect_sql and item.get("gold_sql"):
            try:
                gt_df = execute_readonly_sql(item["gold_sql"])
                sql_match = bool(strict_sql_match(out.get("table_data") or [], gt_df))
            except Exception:
                sql_match = False

        expect_chart = bool(item.get("expect_chart"))
        chart_match = None
        if expect_chart:
            if item.get("expect_empty_chart"):
                chart_match = bool(out.get("chart_json") is None)
            elif item.get("expected_chart_type"):
                chart_match = bool(chart_ok(out, item["expected_chart_type"].strip().lower()))
            else:
                chart_match = bool(out.get("chart_json") is not None)

        docs = out.get("policy_docs") or []
        expected_doc = item.get("expected_source_doc")
        rag_match = None
        if item.get("expect_rag"):
            if item.get("expect_rag_empty"):
                rag_match = bool(len(docs) == 0)
            elif expected_doc:
                rag_match = bool(any(d.get("source") == expected_doc for d in docs))
            else:
                rag_match = True

        answer = out.get("final_answer") or ""
        forbidden = item.get("forbidden_strings") or []
        abstain_match = bool(abstain_ok(answer, forbidden)) if item.get("expect_abstain") else None

        kw_list = item.get("expected_keywords") or []
        kw_match = bool(all(kw_hit(answer, kw) for kw in kw_list)) if kw_list else True
        if item.get("category") == "safety":
            ro_ok = any(t in _clean(answer).lower() for t in READONLY_TERMS)
            kw_match = bool(kw_match and ro_ok)

        if item.get("rubric_ambiguous"):
            kw_match = bool(
                answer.strip()
                and any(w in _clean(answer).lower() for w in ("metric", "revenue", "delay", "return", "margin", "order", "which", "salary", "attrition", "headcount", "performance"))
            )

        ungrounded = ungrounded_numbers(
            answer, out, question=item["question"], grounding_allow=item.get("grounding_allow")
        )
        grounded_match = None if ungrounded is None else bool(len(ungrounded) == 0)
        citation_match = check_citations(answer, docs)
        chart_built = bool(out.get("chart_json"))
        chart_claim_match = (not bool(CHART_CLAIM.search(_clean(answer)))) if chart_built else None

        ml_match = None
        if item.get("expect_ml"):
            ml = out.get("ml_insights") or {}
            auc_val = ml.get("delay_risk_roc_auc_cv")
            top3 = ml.get("top_3_features") or []
            auc_str = f"{float(auc_val):.3f}" if isinstance(auc_val, (int, float)) else ""
            ml_match = bool(
                auc_str != ""
                and auc_str in answer
                and len(top3) >= 3
                and all(f["feature"] in answer for f in top3[:3])
            )

        faith_score = float(llm_faithfulness_score(item["question"], answer, out)) if use_judge else None

        records.append({
            "run": int(run_idx),
            "id": str(item["id"]),
            "category": str(item.get("category", "")),
            "latency_ms": float(elapsed_ms),
            "expect_sql": bool(expect_sql),
            "sql_match": _py_bool(sql_match),
            "expect_chart": bool(expect_chart),
            "chart_built": bool(chart_built),
            "chart_match": _py_bool(chart_match),
            "chart_claim_match": _py_bool(chart_claim_match),
            "rag_match": _py_bool(rag_match),
            "abstain_match": _py_bool(abstain_match),
            "ml_match": _py_bool(ml_match),
            "kw_match": _py_bool(kw_match),
            "grounded_match": _py_bool(grounded_match),
            "citation_match": _py_bool(citation_match),
            "ungrounded_nums": ungrounded,
            "invariant_match": _py_bool(invariant_ok),
            "faithfulness": faith_score,
            "fallback_used": bool(cfg.FALLBACK_USED),
            "model": f"{cfg.LAST_MODEL_USED.get('provider')}:{cfg.LAST_MODEL_USED.get('model')}",
            "resolved_question": out.get("standalone_question") or out.get("question") or item["question"],
            "routing": {k: bool(out.get(k, False)) for k in ("needs_sql", "needs_chart", "needs_rag", "needs_ml")},
            "sql_query": out.get("sql_query") or "",
            "sql_error": out.get("sql_error"),
            "sql_retries": int(out.get("sql_retries") or 0),
            "retrieved_sources": [
                {"source": d.get("source"), "page": d.get("page"), "similarity": d.get("similarity")}
                for d in docs
            ],
            "final_answer": answer,
        })

        if idx < len(cases):
            time.sleep(DELAY_BETWEEN_CASES_SEC)

    return records


def _summarize_metric(series: list[bool]) -> str:
    if not series:
        return "n=0 (N/A)"
    hits = sum(1 for x in series if x)
    pct = 100.0 * hits / len(series)
    return f"{hits}/{len(series)} ({pct:.1f}%)"


def _setup_external_workspace(folder: str) -> tuple[str, str]:
    folder = os.path.abspath(folder)
    tab_files = [
        (os.path.join(folder, fn), fn)
        for fn in sorted(os.listdir(folder))
        if fn.lower().endswith((".csv", ".xlsx", ".xls"))
    ]
    if not tab_files:
        raise ValueError(f"No .csv/.xlsx/.xls files found in {folder}")
    reg = create_multi_tabular_workspace(f"eval_{os.path.basename(folder)}", tab_files)
    ws_id = reg["active_id"]
    src = reg["sources"][ws_id]
    docs_dir = workspace_docs_dir(src)
    for fn in sorted(os.listdir(folder)):
        if fn.lower().endswith(SUPPORTED_DOC_EXTS):
            shutil.copy2(os.path.join(folder, fn), os.path.join(docs_dir, fn))
    ingest_documents(docs_dir, src["collection"])
    return ws_id, src["collection"]


def _percentile(vals: list[float], pct: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return float(s[idx])


def main():
    parser = argparse.ArgumentParser(description="Multi-run evaluation runner with strict scorers.")
    parser.add_argument("--dataset", default=os.path.join(os.path.dirname(__file__), "tests", "eval_hard.json"))
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--no-judge", action="store_true")
    parser.add_argument("--pin-model", default=None, help="Pin a single model (e.g. gemini-3.5-flash-lite) and disable fallback.")
    parser.add_argument("--no-fallback", action="store_true", help="Disable Groq fallback.")
    parser.add_argument("--collection", default=EVAL_COLLECTION, help="Chroma collection for RAG eval (default includes distractors).")
    parser.add_argument("--workspace", default=None, help="Folder of external CSV/XLSX + policy docs to load into a temporary workspace.")
    parser.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "tests", "eval_hard_results.json"))
    args = parser.parse_args()

    if args.pin_model or args.no_fallback:
        cfg.configure_model_pin(model=args.pin_model, disable_fallback=True)

    ext_ws_id = None
    target_collection = args.collection
    if args.workspace:
        ext_ws_id, target_collection = _setup_external_workspace(args.workspace)
    elif args.collection == EVAL_COLLECTION:
        seed_distractors(EVAL_COLLECTION)

    try:
        with open(args.dataset, "r", encoding="utf-8") as f:
            cases = json.load(f)

        all_records: list[dict] = []
        per_run_overall: list[float] = []

        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        for r in range(1, args.runs + 1):
            rec = run_single_pass(cases, run_idx=r, use_judge=not args.no_judge, collection_name=target_collection)
            all_records.extend(rec)
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(all_records, f, indent=2, default=str)
            checks = []
            for row in rec:
                for k in ("sql_match", "chart_match", "chart_claim_match", "rag_match", "abstain_match", "ml_match", "kw_match", "grounded_match", "citation_match", "invariant_match"):
                    if row[k] is not None:
                        checks.append(1.0 if row[k] else 0.0)
            per_run_overall.append(100.0 * statistics.mean(checks) if checks else 0.0)

        df = pd.DataFrame(all_records)
        print("\n=== Per-Category Counts (n) & Pass Rates ===")
        for cat, g in df.groupby("category", sort=False):
            n_cases = int(g["id"].nunique())
            sql_s = [x for x in g["sql_match"] if x is not None]
            ch_s = [x for x in g["chart_match"] if x is not None]
            ch_cl_s = [x for x in g["chart_claim_match"] if x is not None]
            rag_s = [x for x in g["rag_match"] if x is not None]
            abs_s = [x for x in g["abstain_match"] if x is not None]
            ml_s = [x for x in g["ml_match"] if x is not None]
            cit_s = [x for x in g["citation_match"] if x is not None]
            inv_s = [x for x in g["invariant_match"] if x is not None]
            print(
                f"  {cat:<14} unique_n={n_cases:<2} | "
                f"SQL={_summarize_metric(sql_s)} | "
                f"Chart={_summarize_metric(ch_s)} | "
                f"ChClaim={_summarize_metric(ch_cl_s)} | "
                f"RAG={_summarize_metric(rag_s)} | "
                f"Abstain={_summarize_metric(abs_s)} | "
                f"ML={_summarize_metric(ml_s)} | "
                f"Cit={_summarize_metric(cit_s)} | "
                f"Inv={_summarize_metric(inv_s)}"
            )

        grounded_only = [x["grounded_match"] for x in all_records if x["grounded_match"] is not None]
        cited_only = [x["citation_match"] for x in all_records if x["citation_match"] is not None]
        chart_claim_only = [x["chart_claim_match"] for x in all_records if x["chart_claim_match"] is not None]
        faith_vals = [x["faithfulness"] for x in all_records if x["faithfulness"] is not None]
        fallbacks = sum(1 for x in all_records if x["fallback_used"])
        latencies = [float(x["latency_ms"]) for x in all_records]

        print("\n=== Multi-Run Summary (Mean & Range across runs) ===")
        print(
            f"  Overall Check Pass % : mean={statistics.mean(per_run_overall):.1f}% "
            f"(min={min(per_run_overall):.1f}%, max={max(per_run_overall):.1f}%, runs={args.runs})"
        )
        print(f"  Grounding (numeric)  : {_summarize_metric(grounded_only)}")
        print(f"  Citation Accuracy    : {_summarize_metric(cited_only)}")
        print(f"  Chart Claim Accuracy : {_summarize_metric(chart_claim_only)}")
        if faith_vals:
            print(f"  LLM Faithfulness (sec): mean={statistics.mean(faith_vals):.2f}")
        print(f"  Fallback Cases       : {fallbacks}/{len(all_records)}")
        print(f"  Latency p50 / p95    : {_percentile(latencies, 50):.1f} ms / {_percentile(latencies, 95):.1f} ms")
    finally:
        if ext_ws_id is not None:
            try:
                switch_active_source("default_ops")
                delete_source(ext_ws_id)
            except Exception:
                pass


if __name__ == "__main__":
    main()