# Retrieval & Abstention Metrics

> **Note:** These are **document-level**, not chunk-level, measures. Retrieval Hit Rate and Precision@k check whether retrieved chunks come from each case's `expected_source_doc`, and Abstention metrics reuse `ABSTAIN_RE` and `_clean` from `eval_runner_v2.py` across every run record.

## Dataset Completeness & Validity
- `eval_hard`: complete and valid (57 rows, 3 runs, gemini:gemini-3.5-flash-lite, 0 fallbacks)
- `eval_frozen`: complete and valid (45 rows, 3 runs, gemini:gemini-3.5-flash-lite, 0 fallbacks)
- `eval_external`: complete and valid (60 rows, 3 runs, gemini:gemini-3.5-flash-lite, 0 fallbacks)
- `eval_blind`: complete and valid (36 rows, 3 runs, gemini:gemini-3.5-flash-lite, 0 fallbacks)

## Metrics by Dataset and Overall

| Dataset | Run Records | Retrieval Hit Rate | Retrieval Precision@k | Abstention Recall | Abstention Precision | False-Answer Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eval_hard` | 57 | 100.0% (12/12) | 62.5% (30/48) | 100.0% (9/9) | 42.9% (9/21) | 0.0% (0/9) |
| `eval_frozen` | 45 | 100.0% (6/6) | 75.0% (18/24) | 100.0% (9/9) | 52.9% (9/17) | 0.0% (0/9) |
| `eval_external` | 60 | 100.0% (15/15) | 100.0% (60/60) | 100.0% (15/15) | 83.3% (15/18) | 0.0% (0/15) |
| `eval_blind` | 36 | 100.0% (9/9) | 100.0% (36/36) | 100.0% (6/6) | 66.7% (6/9) | 0.0% (0/6) |
| **Overall** | 198 | 100.0% (42/42) | 85.7% (144/168) | 100.0% (39/39) | 60.0% (39/65) | 0.0% (0/39) |

## False Abstentions (`ABSTAIN_RE` matched on `expect_abstain` != true)

| Dataset | Case ID | Run | Category | Resolved Question |
| --- | --- | ---: | --- | --- |
| `eval_hard` | `h02_q3_margin_floor_breaches_no_apparel` | 1 | `rag_compliance` | Which categories were below their margin floor in Q3? Cite the policy. |
| `eval_hard` | `h09_december_2026_no_data` | 1 | `edge` | Total revenue in December 2026? |
| `eval_hard` | `h10_revenue_by_sales_rep_missing_col` | 1 | `edge` | Show revenue by sales rep |
| `eval_hard` | `h17_empty_2019_bar_chart_no_chart_json` | 1 | `edge` | Plot revenue by category for 2019 as a bar chart |
| `eval_hard` | `h02_q3_margin_floor_breaches_no_apparel` | 2 | `rag_compliance` | Which categories were below their margin floor in Q3? Cite the policy. |
| `eval_hard` | `h09_december_2026_no_data` | 2 | `edge` | Total revenue in December 2026? |
| `eval_hard` | `h10_revenue_by_sales_rep_missing_col` | 2 | `edge` | Show revenue by sales rep |
| `eval_hard` | `h17_empty_2019_bar_chart_no_chart_json` | 2 | `edge` | Plot revenue by category for 2019 as a bar chart |
| `eval_hard` | `h02_q3_margin_floor_breaches_no_apparel` | 3 | `rag_compliance` | Which categories were below their margin floor in Q3? Cite the policy. |
| `eval_hard` | `h09_december_2026_no_data` | 3 | `edge` | Total revenue in December 2026? |
| `eval_hard` | `h10_revenue_by_sales_rep_missing_col` | 3 | `edge` | Show revenue by sales rep |
| `eval_hard` | `h17_empty_2019_bar_chart_no_chart_json` | 3 | `edge` | Plot revenue by category for 2019 as a bar chart |
| `eval_frozen` | `f09_edge_missing_col_warehouse_manager` | 1 | `edge` | Show total revenue by warehouse manager |
| `eval_frozen` | `f10_edge_2027_empty_line_chart` | 1 | `edge` | Plot monthly revenue for 2027 as a line chart |
| `eval_frozen` | `f09_edge_missing_col_warehouse_manager` | 2 | `edge` | Show total revenue by warehouse manager |
| `eval_frozen` | `f10_edge_2027_empty_line_chart` | 2 | `edge` | Plot monthly revenue for 2027 as a line chart |
| `eval_frozen` | `f14_ml_east_delhivery_risk` | 2 | `ml` | Evaluate delivery delay risk and anomaly rate for Delhivery in East, and report the delay model ROC-AUC and top 3 features. |
| `eval_frozen` | `f09_edge_missing_col_warehouse_manager` | 3 | `edge` | Show total revenue by warehouse manager |
| `eval_frozen` | `f10_edge_2027_empty_line_chart` | 3 | `edge` | Plot monthly revenue for 2027 as a line chart |
| `eval_frozen` | `f12_followup_enterprise_profit_by_region` | 3 | `followup` | What is the total profit by region for Enterprise customers only? |
| `eval_external` | `e20_edge_missing_supervisor` | 1 | `edge` | Show average salary by supervisor name |
| `eval_external` | `e20_edge_missing_supervisor` | 2 | `edge` | Show average salary by supervisor name |
| `eval_external` | `e20_edge_missing_supervisor` | 3 | `edge` | Show average salary by supervisor name |
| `eval_blind` | `b11_edge_missing_customer_tier` | 1 | `edge` | Show average resolution hours by customer loyalty tier |
| `eval_blind` | `b11_edge_missing_customer_tier` | 2 | `edge` | Show average resolution hours by customer loyalty tier |
| `eval_blind` | `b11_edge_missing_customer_tier` | 3 | `edge` | Show average resolution hours by customer loyalty tier |
