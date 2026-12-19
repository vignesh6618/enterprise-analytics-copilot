"""Adds ~36 realistic distractor policy chunks across 3 non-matching enterprise policy PDFs
so retrieval recall@k and off-topic/near-miss gating are tested against realistic noise.
"""
import hashlib
from app.config import DOCS_DIR
from app.db import vector_store as vs
from app.db.vector_store import get_chroma_collection, ingest_pdfs

DISTRACTOR_CHUNKS = [
    ("IT_Security_and_Access_Control_2026.pdf", 1, "Employee laptops must enforce full-disk encryption and rotate MFA tokens every 90 days."),
    ("IT_Security_and_Access_Control_2026.pdf", 1, "Production database credentials are stored in the secrets vault and never committed to source control."),
    ("IT_Security_and_Access_Control_2026.pdf", 2, "Shared analytics notebooks must scrub PII columns before exporting CSV snapshots to local drives."),
    ("IT_Security_and_Access_Control_2026.pdf", 2, "Service accounts accessing warehouse tables require least-privilege read roles unless approved for ETL."),
    ("IT_Security_and_Access_Control_2026.pdf", 3, "External contractor VPN access expires automatically every 30 days pending manager recertification."),
    ("IT_Security_and_Access_Control_2026.pdf", 3, "Security incidents involving customer contact records must be logged within 4 hours of detection."),
    ("IT_Security_and_Access_Control_2026.pdf", 4, "Browser extensions that read page DOM on internal admin portals are restricted to the allowlist."),
    ("IT_Security_and_Access_Control_2026.pdf", 4, "API keys used in staging environments must be scoped per service and revoked upon project handoff."),
    ("IT_Security_and_Access_Control_2026.pdf", 5, "Quarterly access reviews require department leads to confirm active user permissions within 10 business days."),
    ("IT_Security_and_Access_Control_2026.pdf", 5, "Unattended workstations must lock automatically after 5 minutes of inactivity."),
    ("IT_Security_and_Access_Control_2026.pdf", 6, "Third-party SaaS integrations handling telemetry require a completed vendor security review."),
    ("IT_Security_and_Access_Control_2026.pdf", 6, "Audit logs for schema changes and data exports are retained for 365 days."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 1, "Monthly general ledger close tasks are due on the 5th business day following period end."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 1, "Capital expenditure items above $2,500 with useful life over one year require CapEx schedule tagging."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 2, "Accrued shipping liabilities at quarter-end are estimated from unbilled carrier manifests."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 2, "Intercompany chargebacks are reconciled monthly prior to consolidating regional operating statements."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 3, "Credit memos exceeding $500 require secondary sign-off from regional finance control."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 3, "Inventory write-downs for damaged warehouse stock are reviewed during monthly cycle counts."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 4, "Budget reallocations between departments above 10% require finance business partner review."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 4, "Foreign currency balances are revalued at period-end spot rates per accounting policy."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 5, "Purchase requisitions without an approved cost center code are held for validation."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 5, "Deferred revenue recognition follows milestone and delivery completion criteria."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 6, "Variance explanations exceeding 5% against quarterly budget are required in monthly packs."),
    ("Finance_Close_and_CapEx_Policy_2026.pdf", 6, "Fixed asset physical verification is performed annually across regional hubs."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 1, "Forklift operators must complete safety certification and pre-shift inspection checklists each day."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 1, "High-value electronics pallets are staged inside locked cage zones prior to carrier pickup."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 2, "Cycle counts prioritize fast-moving SKUs and items flagged during receiving discrepancies."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 2, "Fragile items require double-wall cartons and corner protection before manifest scanning."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 3, "Returns received at regional hubs are inspected and graded within 48 hours of arrival."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 3, "Aisle clearances must remain unobstructed for emergency egress and material handling equipment."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 4, "Lot and batch barcodes are scanned at inbound put-away and outbound pack stations."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 4, "Damaged outer packaging discovered at dock check-in is documented with photos before acceptance."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 5, "Seasonal peak staffing schedules are published two weeks ahead of promotional campaigns."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 5, "Quarantined stock is physically separated with hold tags until quality disposition."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 6, "End-of-shift dock doors are verified closed and sealed after final carrier departure."),
    ("Warehouse_Safety_and_Inventory_SOP.pdf", 6, "Pallet stack heights must not exceed rack load limits or stability guidelines."),
]


EVAL_COLLECTION = "enterprise_policies_eval"


def seed_distractors(collection_name: str = EVAL_COLLECTION) -> int:
    if collection_name == EVAL_COLLECTION:
        ingest_pdfs(DOCS_DIR, collection_name)
    collection = get_chroma_collection(collection_name)
    ids, docs, metas = [], [], []
    for idx, (src, page, text) in enumerate(DISTRACTOR_CHUNKS):
        digest = hashlib.sha1(f"{src}:{page}:{idx}:{text}".encode("utf-8")).hexdigest()[:12]
        ids.append(f"distractor_{digest}")
        docs.append(text)
        metas.append({"source": src, "page": page, "distractor": True})
    collection.upsert(ids=ids, documents=docs, metadatas=metas)
    bm25_cache = getattr(vs, "_BM25_CACHE", None)
    if isinstance(bm25_cache, dict):
        bm25_cache.clear()
    return len(docs)


if __name__ == "__main__":
    n = seed_distractors()
    print(f"Indexed {n} distractor chunks.")