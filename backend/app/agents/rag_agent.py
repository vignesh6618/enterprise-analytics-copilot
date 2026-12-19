import time

from app.agents.state import CopilotState
from app.db.vector_store import retrieve_policy_docs


def retrieve_policies(state: CopilotState) -> dict:
    if not state.get("needs_rag"):
        return {"policy_docs": []}

    t0 = time.perf_counter()
    query = state.get("standalone_question") or state.get("question") or ""
    docs = retrieve_policy_docs(
        query, collection_name=state.get("collection_name"), top_k=4
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    traces = list(state.get("trace_steps") or [])
    traces.append({
        "agent": "Hybrid BM25 + Vector RAG",
        "status": "completed" if docs else "gated",
        "duration_ms": elapsed_ms,
        "detail": f"Retrieved {len(docs)} chunks via RRF fusion" if docs
        else "Similarity gate triggered (no matching rules)",
    })
    return {"policy_docs": docs, "trace_steps": traces}
