"""The shipped frontend/index.html must only call routes the backend really serves, and the
response shapes it reads must exist."""
import io
import os
import re

import pymupdf


def _frontend_text():
    here = os.path.dirname(__file__)
    return open(os.path.join(here, "..", "..", "frontend", "index.html"), encoding="utf-8").read()


def test_every_frontend_route_exists():
    from app import main
    served = [r.path for r in main.app.routes]
    called = set(re.findall(r"/api/[a-zA-Z0-9/_-]*", _frontend_text()))
    assert called, "no API calls found in index.html?"
    for path in called:
        prefix = path.rstrip("/")
        assert any(s == prefix or s.startswith(prefix + "/") for s in served), f"frontend calls missing route {path}"


def test_workspace_payload_shapes(client):
    ws = client.get("/api/workspaces").json()
    assert ws["active_id"] == "default_ops" and isinstance(ws["sources"], dict)
    assert {"id", "name", "type"} <= set(ws["sources"]["default_ops"])
    docs = client.get("/api/workspaces/docs").json()
    assert {"files", "indexed_chunks", "workspace_name"} <= set(docs) and len(docs["files"]) == 3
    q_res = client.post("/api/query", json={"question": "heal test", "session_id": "contract"}).json()
    assert isinstance(q_res.get("warnings"), list)


def test_pdf_upload_index_and_delete_in_a_new_workspace(client):
    client.post("/api/workspaces/upload-sheet", data={"name": "Docs WS"},
                files=[("files", ("t.csv", b"a,b\n1,2\n", "text/csv"))])
    pdf = pymupdf.open()
    pdf.new_page().insert_textbox(pymupdf.Rect(50, 50, 500, 200), "Rule Book\n1. Refunds above 500 dollars need approval.\n2. Cap is 3 per day.")
    buf = io.BytesIO(pdf.tobytes())
    up = client.post("/api/workspaces/upload-docs", files=[("files", ("rules.pdf", buf.getvalue(), "application/pdf"))]).json()
    assert up["saved_files"] == 1 and up["chunks"] >= 2
    assert client.get("/api/workspaces/docs").json()["files"] == ["rules.pdf"]
    assert client.delete("/api/workspaces/docs/rules.pdf").json()["chunks"] == 0
    client.post("/api/workspaces/switch/default_ops")
    assert client.delete("/api/workspaces/docs_ws").status_code == 200
    assert not os.path.exists(os.path.join(os.environ["COPILOT_DATA_DIR"], "workspaces", "docs_docs_ws"))


def test_dashboard_save_load_and_refresh_sql(client):
    empty = client.get("/api/dashboards").json()
    assert empty["workspace_id"] == "default_ops" and empty["items"] == []
    sample_item = {
        "id": "item_1",
        "kind": "table",
        "title": "Orders Count",
        "x": 20, "y": 20, "w": 400, "h": 260,
        "bgStyle": "white",
        "chartType": None,
        "palette": "corporate",
        "sql": "SELECT region, COUNT(*) AS cnt FROM orders GROUP BY region",
    }
    saved = client.post("/api/dashboards", json={"items": [sample_item]})
    assert saved.status_code == 200 and saved.json()["saved"] == 1
    loaded = client.get("/api/dashboards").json()
    assert len(loaded["items"]) == 1 and loaded["items"][0]["sql"] == sample_item["sql"]
    ref = client.post("/api/dashboards/run-sql", json={"sql": sample_item["sql"], "kind": "table"})
    assert ref.status_code == 200 and ref.json()["row_count"] == 4
    client.post("/api/dashboards", json={"items": []})
