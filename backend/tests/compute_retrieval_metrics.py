"""Compute offline document-level retrieval and abstention metrics from saved eval results.

No LLM or network calls are made. Joins saved results by case ID to their source datasets
and reuses ``ABSTAIN_RE`` and ``_clean`` from ``eval_runner_v2.py``.
"""

from __future__ import annotations

import json
import os
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.abspath(os.path.join(TESTS_DIR, ".."))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from eval_runner_v2 import ABSTAIN_RE, _clean  # noqa: E402

EXPECTED_MODEL = "gemini:gemini-3.5-flash-lite"

DATASETS = [
    ("eval_hard", "eval_hard.json", "eval_hard_results.json", 3),
    ("eval_frozen", "eval_frozen.json", "eval_frozen_results.json", 3),
    ("eval_external", os.path.join("external", "eval_external.json"), "eval_external_results.json", 3),
    ("eval_blind", os.path.join("blind", "eval_blind.json"), "eval_blind_results.json", 3),
]


def _fmt(num: int, den: int) -> str:
    if den == 0:
        return "N/A (0/0)"
    return f"{(100.0 * num / den):.1f}% ({num}/{den})"


def _validate_dataset(dataset: list[dict], results: list[dict], expected_runs: int) -> tuple[bool, str]:
    if not isinstance(results, list) or not results:
        return False, "results file is empty or invalid JSON list"

    ds_ids = {c["id"] for c in dataset}
    runs_seen = sorted({r.get("run") for r in results})
    if len(runs_seen) < expected_runs or len(results) != len(dataset) * expected_runs:
        return False, f"incomplete results: got {len(results)} rows across runs {runs_seen}, expected {len(dataset) * expected_runs}"

    for run_no in range(1, expected_runs + 1):
        run_ids = {r.get("id") for r in results if r.get("run") == run_no}
        if run_ids != ds_ids:
            return False, f"incomplete case set in run {run_no}"

    bad_models = sorted({r.get("model") for r in results if r.get("model") != EXPECTED_MODEL})
    if bad_models:
        return False, f"INVALID model(s): {bad_models} (expected {EXPECTED_MODEL})"

    fallbacks = sum(1 for r in results if r.get("fallback_used"))
    if fallbacks:
        return False, f"INVALID: fallback_used=True on {fallbacks} row(s)"

    return True, f"complete and valid ({len(results)} rows, {expected_runs} runs, {EXPECTED_MODEL}, 0 fallbacks)"


def _source_name(entry) -> str:
    if isinstance(entry, dict):
        return str(entry.get("source") or "")
    return str(entry or "")


def compute_dataset_metrics(name: str, dataset: list[dict], results: list[dict]) -> dict:
    ds_by_id = {c["id"]: c for c in dataset}

    hit_num = hit_den = 0
    prec_num = prec_den = 0
    abs_rec_num = abs_rec_den = 0
    abs_prec_num = abs_prec_den = 0
    false_ans_num = false_ans_den = 0
    false_abstentions: list[dict] = []

    for rec in results:
        case = ds_by_id[rec["id"]]
        exp_doc = case.get("expected_source_doc")
        retrieved = rec.get("retrieved_sources") or []

        if exp_doc:
            exp_docs = set(exp_doc) if isinstance(exp_doc, list) else {exp_doc}
            sources = [_source_name(item) for item in retrieved]
            hit_den += 1
            if any(src in exp_docs for src in sources):
                hit_num += 1
            prec_den += len(sources)
            prec_num += sum(1 for src in sources if src in exp_docs)

        abstained = bool(ABSTAIN_RE.search(_clean(rec.get("final_answer"))))
        expect_abs = bool(case.get("expect_abstain"))

        if expect_abs:
            abs_rec_den += 1
            false_ans_den += 1
            if abstained:
                abs_rec_num += 1
            else:
                false_ans_num += 1

        if abstained:
            abs_prec_den += 1
            if expect_abs:
                abs_prec_num += 1
            else:
                false_abstentions.append({
                    "dataset": name,
                    "id": rec["id"],
                    "run": rec.get("run"),
                    "category": rec.get("category") or case.get("category", ""),
                    "resolved_question": rec.get("resolved_question") or case.get("question", ""),
                })

    return {
        "name": name,
        "records": len(results),
        "hit": (hit_num, hit_den),
        "prec_k": (prec_num, prec_den),
        "abs_rec": (abs_rec_num, abs_rec_den),
        "abs_prec": (abs_prec_num, abs_prec_den),
        "false_ans": (false_ans_num, false_ans_den),
        "false_abstentions": false_abstentions,
    }


def main() -> int:
    rows: list[dict] = []
    skipped: list[tuple[str, str]] = []
    validation_lines: list[str] = []

    for name, ds_rel, res_rel, exp_runs in DATASETS:
        ds_path = os.path.join(TESTS_DIR, ds_rel)
        res_path = os.path.join(TESTS_DIR, res_rel)
        if not os.path.exists(ds_path) or not os.path.exists(res_path):
            reason = f"missing file ({ds_rel} or {res_rel})"
            skipped.append((name, reason))
            validation_lines.append(f"- `{name}`: SKIPPED — {reason}")
            continue

        with open(ds_path, encoding="utf-8") as f:
            dataset = json.load(f)
        with open(res_path, encoding="utf-8") as f:
            results = json.load(f)

        ok, msg = _validate_dataset(dataset, results, exp_runs)
        if not ok:
            skipped.append((name, msg))
            validation_lines.append(f"- `{name}`: SKIPPED — {msg}")
            continue

        validation_lines.append(f"- `{name}`: {msg}")
        rows.append(compute_dataset_metrics(name, dataset, results))

    overall = {
        "name": "overall",
        "records": sum(r["records"] for r in rows),
        "hit": (sum(r["hit"][0] for r in rows), sum(r["hit"][1] for r in rows)),
        "prec_k": (sum(r["prec_k"][0] for r in rows), sum(r["prec_k"][1] for r in rows)),
        "abs_rec": (sum(r["abs_rec"][0] for r in rows), sum(r["abs_rec"][1] for r in rows)),
        "abs_prec": (sum(r["abs_prec"][0] for r in rows), sum(r["abs_prec"][1] for r in rows)),
        "false_ans": (sum(r["false_ans"][0] for r in rows), sum(r["false_ans"][1] for r in rows)),
    }
    all_false_abs = [fa for r in rows for fa in r["false_abstentions"]]

    md_lines = [
        "# Retrieval & Abstention Metrics",
        "",
        "> **Note:** These are **document-level**, not chunk-level, measures. Retrieval Hit Rate and Precision@k check whether retrieved chunks come from each case's `expected_source_doc`, and Abstention metrics reuse `ABSTAIN_RE` and `_clean` from `eval_runner_v2.py` across every run record.",
        "",
        "## Dataset Completeness & Validity",
        *validation_lines,
        "",
        "## Metrics by Dataset and Overall",
        "",
        "| Dataset | Run Records | Retrieval Hit Rate | Retrieval Precision@k | Abstention Recall | Abstention Precision | False-Answer Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in [*rows, overall]:
        label = "**Overall**" if row["name"] == "overall" else f"`{row['name']}`"
        md_lines.append(
            f"| {label} | {row['records']} | {_fmt(*row['hit'])} | {_fmt(*row['prec_k'])} | {_fmt(*row['abs_rec'])} | {_fmt(*row['abs_prec'])} | {_fmt(*row['false_ans'])} |"
        )

    md_lines.extend(["", "## False Abstentions (`ABSTAIN_RE` matched on `expect_abstain` != true)", ""])
    if all_false_abs:
        md_lines.append("| Dataset | Case ID | Run | Category | Resolved Question |")
        md_lines.append("| --- | --- | ---: | --- | --- |")
        for fa in all_false_abs:
            q_esc = fa["resolved_question"].replace("|", "\\|")
            md_lines.append(f"| `{fa['dataset']}` | `{fa['id']}` | {fa['run']} | `{fa['category']}` | {q_esc} |")
    else:
        md_lines.append("None.")

    md_text = "\n".join(md_lines) + "\n"
    out_path = os.path.join(TESTS_DIR, "retrieval_metrics.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md_text)

    print(md_text)
    if skipped:
        print("Skipped datasets:", skipped)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
