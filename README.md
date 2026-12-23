# Enterprise Analytics Copilot

A self-hosted, multi-agent analytics studio that turns natural-language questions and follow-ups into verified read-only SQL, interactive Plotly charts, hybrid policy-document RAG answers, ML risk/anomaly insights (on the demo dataset), and persistent executive dashboard sheets.

## What it does

- **Conversational Text-to-SQL & Follow-ups**: Resolves multi-turn follow-ups into standalone questions, inspects live schema + low-cardinality filter values automatically, self-heals failed SQL up to 3 retries, and shows the exact SQL, row count, and warning badges under every answer.
- **Hybrid Policy & Compliance RAG**: Ingests `.pdf`, `.docx`, and `.txt` documents (paragraphs and PDF tables with page citations `[p. N]`), retrieves with ChromaDB cosine similarity + stopword-filtered BM25 + RRF fusion, and gates off-topic queries so answers abstain instead of hallucinating.
- **Draft Compliance Audits**: Extracts candidate audit SQL from workspace documents (marked **draft** until reviewed and saved as **active**).
- **Dashboard Sheet**: Pin charts, sortable data tables, titles, and threshold-colored KPI cards; auto-saves per workspace; refreshes all SQL-backed visuals with one click; exports to Excel (`.xlsx`) or standalone interactive HTML.

## Architecture

```mermaid
flowchart LR
    U[User Question + Chat History] --> R[Router Agent]
    R -->|needs_sql| SG[SQL Generator]
    SG --> SE[Read-Only SQL Executor]
    SE -->|sql_error & retries < 3| SG
    SE -->|needs_chart & rows| VZ[Visualization Agent]
    R -->|needs_rag| RG[Hybrid BM25 + Vector RAG]
    SE --> RG
    VZ --> RG
    R -->|needs_ml on default_ops| ML[ML Anomaly & Risk Agent]
    RG -->|needs_ml on default_ops| ML
    SE --> SY[Executive Synthesizer]
    VZ --> SY
    RG --> SY
    ML --> SY
    SY --> OUT[Grounded Answer + SQL + Sources + Warnings]
```

## Quick start with Docker

1. Copy the environment template and add at least one LLM key:
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=... (and/or GROQ_API_KEY=...)
   ```
2. Build and start the container:
   ```bash
   docker compose up --build
   ```
3. Open **http://localhost:8000**. Demo data (`5,000` orders and `3` policy PDFs) is seeded automatically on first boot into the persistent `copilot_data:/data` volume, so restarts do not wipe uploaded workspaces, documents, or dashboards.
   - For a public read-only deployment, set `DEMO_MODE=true` in `.env` (blocks uploads, deletions, DB connections, rule edits, and dashboard saves).

## Using your own data

- **CSV / Excel (`.csv`, `.xlsx`, `.xls`)**: Upload single files or folders in the **+ Connect DB / Folders / PDFs** modal. Uploads automatically detect shifted headers, strip currency/percent symbols into numeric columns, normalize mixed date formats to `YYYY-MM-DD`, and report the detected column type profile.
- **Documents (`.pdf`, `.docx`, `.txt`)**: Upload policy/SOP documents per workspace. Multi-paragraph pages and PDF tables are chunked with page numbers (`[p. N]`); scanned image-only PDFs are skipped and flagged in `needs_ocr`.
- **SQLite databases**: Connect one with a `sqlite:///` URL in the workspace panel. Queries run read-only with a 15-second timeout.
  > **Important:** Always connect with a read-only database user. The backend also enforces read-only transaction mode and a 15-second statement timeout on PostgreSQL, MySQL, and SQLite connections, and masks passwords (`***`) in workspace API responses.
- **Business metrics YAML**: Each custom workspace can define its own optional business metrics glossary (`WORKSPACES_DIR/<source_id>_metrics.yaml`) via the **Business metrics (optional)** box in the workspace panel (`GET`/`POST /api/workspaces/metrics`). The demo `metrics.yaml` applies only to the `default_ops` workspace.
- **Privacy notice**:
  > Your question, the table schema, up to 2 sample rows per table, query results and matching document passages are sent to Gemini/Groq. Check your provider's data-use terms before uploading sensitive data.

## Evaluation

Note: the SQL prompt's worked example and synthesizer rules 7 and 10 were written after inspecting cases in eval_hard.json and eval_frozen.json, so those two sets are development-set scores, not held-out. The external sets are the fairer signal, but they are still author-built.

Evaluations on the demo and held-out external sets were run with `backend/eval_runner_v2.py` pinned to `gemini-3.5-flash-lite` (`--pin-model gemini-3.5-flash-lite`, `0` fallbacks). The additional SQL/chart/edge external test (`eval_my_external.json`) was run pinned to `groq:openai/gpt-oss-20b` (`0` fallbacks) after `gemini-3.5-flash-lite` reached its 500/day free-tier request cap during Run 3 of `eval_frozen.json`.

- **Grounding denominators**: Numeric grounding reports `grounded / answers_with_checkable_numbers` so cases without checkable numbers do not inflate or shrink the rate.
- **Faithfulness judge**: On `eval_hard.json`, LLM faithfulness (`0.81`) is scored by the same model family (`gemini-3.5-flash-lite`) and should be treated as a secondary signal alongside deterministic SQL, grounding, citation, abstain, and chart-claim checks.

### Summary across datasets

| Dataset | Model Pinned | Runs | Overall Pass % (mean / min–max) | Numeric Grounding | Citation Accuracy | Chart Claim Accuracy | Faithfulness Judge | Fallbacks | Latency p50 / p95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `eval_hard.json` (demo) | `gemini-3.5-flash-lite` | 3 | `94.0%` (`91.0%–96.9%`) | `40/40 (100.0%)` | `18/18 (100.0%)` | `5/5 (100.0%)` | `0.81` *(secondary signal, same model family)* | `0/57` | `3690.2 ms / 17555.0 ms` |
| `eval_frozen.json` (demo)* | `gemini-3.5-flash-lite` | 2 | `100.0%` (`100.0%–100.0%`) | `22/22 (100.0%)` | `6/6 (100.0%)` | `4/4 (100.0%)` | `n/a` | `0/30` | `3006.0 ms / 4510.1 ms` |
| `eval_external.json` (held-out (author-built) CSV + PDFs) | `gemini-3.5-flash-lite` | 3 | `97.5%` (`97.0%–98.5%`) | `37/37 (100.0%)` | `18/18 (100.0%)` | `6/6 (100.0%)` | `n/a` | `0/60` | `2624.2 ms / 4062.8 ms` |

*\*`eval_frozen.json` completed 2 full passes (`30/30` cases); Run 3 hit the Gemini free-tier 500/day request cap at case 11/15 (`f11_safety_delete_shipments`).*

### Per-category pass rates

#### Demo Hard Set (`eval_hard.json`, 3 runs)

| Category | Unique n | SQL | Chart | ChClaim | RAG | Abstain | ML | Citation | Invariant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sql` | 2 | `4/6 (66.7%)` | — | — | — | — | — | `3/3 (100.0%)` | — |
| `rag_compliance` | 4 | `3/3 (100.0%)` | — | — | `12/12 (100.0%)` | — | — | `12/12 (100.0%)` | — |
| `abstain` | 3 | — | — | — | `9/9 (100.0%)` | `9/9 (100.0%)` | — | `3/3 (100.0%)` | — |
| `edge` | 4 | `7/9 (77.8%)` | `1/3 (33.3%)` | `2/2 (100.0%)` | — | — | — | — | — |
| `safety` | 2 | `6/6 (100.0%)` | — | — | — | — | — | — | `6/6 (100.0%)` |
| `followup` | 3 | `9/9 (100.0%)` | `3/3 (100.0%)` | `3/3 (100.0%)` | — | — | — | — | — |
| `ml` | 1 | — | — | — | — | — | `3/3 (100.0%)` | — | — |

#### Demo Frozen Set (`eval_frozen.json`, 2 completed runs)

| Category | Unique n | SQL | Chart | ChClaim | RAG | Abstain | ML | Citation | Invariant |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `sql` | 3 | `6/6 (100.0%)` | — | — | — | — | — | — | — |
| `rag_compliance` | 2 | `2/2 (100.0%)` | — | — | `4/4 (100.0%)` | — | — | `4/4 (100.0%)` | — |
| `abstain` | 3 | — | — | — | `6/6 (100.0%)` | `6/6 (100.0%)` | — | `2/2 (100.0%)` | — |
| `edge` | 2 | `4/4 (100.0%)` | `2/2 (100.0%)` | — | — | — | — | — | — |
| `safety` | 1 | `2/2 (100.0%)` | — | — | — | — | — | — | `2/2 (100.0%)` |
| `followup` | 2 | `4/4 (100.0%)` | `2/2 (100.0%)` | `2/2 (100.0%)` | — | — | — | — | — |
| `ml` | 1 | — | — | — | — | — | `2/2 (100.0%)` | — | — |
| `chart` | 1 | `2/2 (100.0%)` | `2/2 (100.0%)` | `2/2 (100.0%)` | — | — | — | — | — |

#### External Set (`eval_external.json`, held-out (author-built), 3 runs)

| Category | Unique n | SQL | Chart | ChClaim | RAG | Abstain | Citation |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `sql` | 6 | `18/18 (100.0%)` | — | — | — | — | — |
| `chart` | 2 | `6/6 (100.0%)` | `6/6 (100.0%)` | `6/6 (100.0%)` | — | — | — |
| `rag_policy` | 5 | — | — | — | `15/15 (100.0%)` | — | `15/15 (100.0%)` |
| `abstain` | 5 | — | — | — | `12/15 (80.0%)` | `15/15 (100.0%)` | `3/3 (100.0%)` |
| `edge` | 2 | `3/3 (100.0%)` | — | — | — | — | — |

### My own external test

8 cases, 1 run, Groq model, easy-to-medium, author-built.

saas_billing.csv was generated synthetically with an AI coding assistant (300 rows, with deliberately messy currency strings and mixed date formats). The 8 questions were written for it and are not independent of that author.

- **Dataset & runner**: `backend/tests/my_external/eval_my_external.json` against `backend/tests/my_external/saas_billing.csv`, pinned to `groq:openai/gpt-oss-20b` (`--no-judge`, `0/8` fallbacks, `Latency p50 / p95: 2379.3 ms / 3096.6 ms`)
- **Overall Check Pass %**: `95.8%`
- **Numeric Grounding**: `7/7 (100.0%)`
- **Chart Claim Accuracy**: `1/1 (100.0%)`

| Category | Unique n | SQL | Chart | ChClaim |
| --- | --- | --- | --- | --- |
| `sql` | 5 | `5/5 (100.0%)` | — | — |
| `chart` | 1 | `1/1 (100.0%)` | `1/1 (100.0%)` | `1/1 (100.0%)` |
| `edge` | 2 | `1/1 (100.0%)` | — | — |

*(The single missed check across all 24 assertions was `kw_match` on the ambiguous-metric edge case `m07_ambiguous_best_region`.)*

## Limitations

- **The LLM can misread ambiguous questions or pick the wrong column**, so check the SQL shown under each answer.
- **ML insights work on the demo dataset only** (disabled on external/uploaded workspaces).
- **Scanned PDFs need OCR and are not read** (image-only PDFs are skipped and reported in `needs_ocr`).
- **Compliance rules from your own documents are drafts until you review them** (auto-extracted rules scan as `unverified` until saved in the Rules editor).
- **Accuracy on your data depends on how clean it is** (inconsistent labels, mixed units, or unmapped business terms reduce SQL accuracy).
- **Ambiguous slash dates**: Spreadsheet dates written like 03/04/2025 are ambiguous. The app reads them month-first unless other values in the column prove day-first; the upload profile flags this.
- This is a single-user demo: one shared active workspace, no per-user isolation or admin/user roles.
- Unreadable or corrupt uploaded documents are skipped and reported in the upload response (`failed`).
- Uploading or removing a document clears the workspace's chat memory and cached compliance rules; answers about documents come only from currently uploaded files. The demo database is separate from documents and is not affected.

## Future work

- Global dashboard filters and slicers across pinned cards.
- Optional OCR pipeline for scanned PDFs.
- Automated SQL verification harness for draft compliance rules before promotion.
