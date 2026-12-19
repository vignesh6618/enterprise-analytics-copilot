import os
import re
import shutil
import tempfile

import pymupdf


def test_corrupt_pdf_is_reported_not_fatal(client):
    up_ws = client.post(
        "/api/workspaces/upload-sheet",
        data={"name": "Robust WS"},
        files=[("files", ("tiny.csv", b"a,b\n1,2\n", "text/csv"))],
    )
    assert up_ws.status_code == 200, up_ws.text
    ws_id = up_ws.json()["active_id"]
    try:
        bad_res = client.post(
            "/api/workspaces/upload-docs",
            files=[("files", ("bad.pdf", b"not a valid pdf payload", "application/pdf"))],
        )
        assert bad_res.status_code == 400, bad_res.text

        pdf = pymupdf.open()
        pdf.new_page().insert_textbox(
            pymupdf.Rect(50, 50, 500, 220),
            "Logistics Policy\n1. All carriers must keep damage rate below 2 percent.\n2. Express orders require tracking numbers.",
        )
        good_res = client.post(
            "/api/workspaces/upload-docs",
            files=[("files", ("valid.pdf", pdf.tobytes(), "application/pdf"))],
        )
        pdf.close()
        assert good_res.status_code == 200, good_res.text
        body = good_res.json()
        assert body["failed"] == [] and body["chunks"] >= 2

        docs_dir = os.path.join(os.environ["COPILOT_DATA_DIR"], "workspaces", f"docs_{ws_id}")
        assert not os.path.exists(os.path.join(docs_dir, "bad.pdf"))
    finally:
        client.post("/api/workspaces/switch/default_ops")
        assert client.delete(f"/api/workspaces/{ws_id}").status_code == 200


def test_large_document_batches():
    from app.db import vector_store as vs

    tmp_dir = tempfile.mkdtemp(prefix="robust_big_")
    try:
        para = ("Enterprise logistics compliance policy requires verified carrier tracking and SLA audit logging. " * 7)[:700]
        content = "\n\n".join(f"Section {i}: {para}" for i in range(5600))
        with open(os.path.join(tmp_dir, "big.txt"), "w", encoding="utf-8") as f:
            f.write(content)
        res = vs.ingest_documents(tmp_dir, "robust_big")
        assert res["chunks"] > 5461
        assert res["failed"] == []
    finally:
        try:
            vs.delete_collection("robust_big")
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def test_dompurify_present():
    here = os.path.dirname(__file__)
    html_path = os.path.abspath(os.path.join(here, "..", "..", "frontend", "index.html"))
    text = open(html_path, encoding="utf-8").read()
    assert "DOMPurify.sanitize(marked.parse" in text
    for m in re.finditer(r"marked\.parse\(", text):
        prefix = text[max(0, m.start() - 25):m.start()]
        assert "DOMPurify.sanitize(" in prefix
