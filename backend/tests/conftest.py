"""Offline test setup: throwaway data dir, deterministic hash embeddings and a scripted fake LLM.
No API keys, network access or model downloads are needed."""
import json
import os
import re
import sys
import tempfile
import types
from types import SimpleNamespace

BACKEND = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, BACKEND)

os.environ["COPILOT_DATA_DIR"] = tempfile.mkdtemp(prefix="copilot_test_")
os.environ["EMBEDDINGS_BACKEND"] = "hash"
os.environ["GOOGLE_API_KEY"] = "test-key"
os.environ["GROQ_API_KEY"] = ""
os.environ["RATE_LIMIT_PER_MIN"] = "0"
os.environ["DEMO_MODE"] = "false"
os.environ["DATABASE_URL"] = "sqlite:///C:/definitely/not/here.db"  # a stale .env value must be ignored

import pytest  # noqa: E402

GOLDEN_RULES = [
    {"id": "r1", "name": "Electronics margin floor", "description": "Electronics margin below 18%",
     "threshold_label": "Margin >= 18.0%", "source_doc": "Pricing_and_Margin_Guidelines.pdf", "enabled": True,
     "audit_sql": "SELECT o.quarter, ROUND(100.0*SUM(oi.profit)/SUM(oi.revenue),2) AS margin_pct FROM order_items oi "
                  "JOIN orders o ON o.order_id=oi.order_id WHERE oi.category='Electronics' GROUP BY o.quarter "
                  "HAVING 100.0*SUM(oi.profit)/SUM(oi.revenue) < 18.0"},
    {"id": "r2", "name": "Carrier volume cap", "description": "Carrier share above 45% in a region",
     "threshold_label": "Share <= 45%", "source_doc": "Logistics_and_Vendor_SLAs_2026.pdf", "enabled": True,
     "audit_sql": "WITH s AS (SELECT region, quarter, carrier, 100.0*COUNT(*)/SUM(COUNT(*)) OVER (PARTITION BY region, quarter) "
                  "AS share_pct FROM orders GROUP BY region, quarter, carrier) "
                  "SELECT region, quarter, carrier, ROUND(share_pct,1) AS share_pct FROM s WHERE share_pct > 45"},
    {"id": "r3", "name": "Regional return rate", "description": "Return rate above 10%",
     "threshold_label": "Return rate <= 10%", "source_doc": "Logistics_and_Vendor_SLAs_2026.pdf", "enabled": True,
     "audit_sql": "SELECT o.region, ROUND(100.0*AVG(s.is_returned),2) AS return_rate FROM orders o JOIN shipments_returns s "
                  "ON s.order_id=o.order_id GROUP BY o.region HAVING AVG(s.is_returned) > 0.10"},
    {"id": "r4", "name": "Badly written rule", "description": "Returns every row", "threshold_label": "n/a",
     "source_doc": "Pricing_and_Margin_Guidelines.pdf", "enabled": True, "audit_sql": "SELECT * FROM orders"},
]

SQL_BY_QUESTION = [
    ("margin by category", "SELECT oi.category, o.quarter, ROUND(100.0*SUM(oi.profit)/SUM(oi.revenue),2) AS margin_pct "
                           "FROM order_items oi JOIN orders o ON o.order_id=oi.order_id GROUP BY 1,2 ORDER BY 1,2"),
    ("null case", "SELECT o.region, CASE WHEN o.region='West' THEN NULL ELSE COUNT(*) END AS n FROM orders o GROUP BY o.region"),
    ("electronics margin", "SELECT o.quarter, ROUND(100.0*SUM(oi.profit)/SUM(oi.revenue),2) AS margin_pct FROM order_items oi "
                           "JOIN orders o ON o.order_id=oi.order_id WHERE oi.category='Electronics' GROUP BY o.quarter"),
]


def _scripted_reply(prompt: str) -> str:
    if "Query Router" in prompt:
        q = prompt.split("Current User Question:")[-1].strip().lower()
        has = lambda *w: any(x in q for x in w)
        return json.dumps({
            "standalone_question": prompt.split("Current User Question:")[-1].strip(),
            "needs_sql": not has("anomal"), "needs_chart": has("chart", "plot"),
            "chart_type": "bar" if has("chart", "plot") else "none",
            "needs_rag": has("policy", "floor", "breach", "cap"), "needs_ml": has("anomal", "roc"),
        })
    if "KPI Calculator" in prompt:
        kpi = prompt.split("Requested KPI:")[-1].strip().lower()
        if "nothing" in kpi:
            return "SELECT NULL AS kpi_value"
        if "margin" in kpi:
            return "```sql\nSELECT ROUND(100.0*SUM(profit)/SUM(revenue),2) AS kpi_value FROM order_items;\n```"
        return "SELECT COUNT(*) AS kpi_value FROM orders"
    if "select or with query" in prompt.lower():
        question = prompt.split("Question:")[-1].strip().lower()
        if "heal test" in question:
            return "SELECT COUNT(*) AS n FROM orders" if "Failed with:" in prompt else "SELECT nonexistent_col FROM orders"
        for key, sql in SQL_BY_QUESTION:
            if key in question:
                return sql
        return "SELECT COUNT(*) AS n FROM orders"
    if "Compliance & Data Governance Architect" in prompt:
        return json.dumps(GOLDEN_RULES)
    if "Prompt Engineer" in prompt:
        return '"Show total orders by region for 2026."'
    return "- Electronics margin breached the 18.0% floor [Pricing_and_Margin_Guidelines.pdf]"


class FakeChat:
    model = "fake-gemini"
    temperature = 0.0

    def __init__(self, *args, **kwargs):
        pass

    def invoke(self, prompt):
        return SimpleNamespace(content=_scripted_reply(prompt))


_fake_module = types.ModuleType("langchain_google_genai")
_fake_module.ChatGoogleGenerativeAI = FakeChat
sys.modules["langchain_google_genai"] = _fake_module


@pytest.fixture(scope="session", autouse=True)
def seeded_environment():
    from app.db import seed_data
    from app.db.vector_store import ingest_pdfs
    from app.config import DOCS_DIR
    stats = seed_data.seed_all()
    ingest_pdfs(DOCS_DIR, "enterprise_policies")
    return stats


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient
    from app import main
    from app.db.session import switch_active_source
    switch_active_source("default_ops")
    main.SESSION_MEMORY.clear()
    return TestClient(main.app)
