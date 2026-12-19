"""PDF ingestion (incremental, hash-based) and hybrid retrieval (dense + BM25, fused with RRF)."""
import hashlib
import json
import os
import re
from functools import lru_cache

import chromadb
import docx
import pymupdf
from rank_bm25 import BM25Okapi

from app.config import CHROMA_DIR, DOCS_DIR
from app.db.session import get_active_source, workspace_docs_dir

DEFAULT_COLLECTION = "enterprise_policies"
SUPPORTED_DOC_EXTS = (".pdf", ".docx", ".txt")

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "with", "by", "from", "as",
    "and", "or", "but", "not", "our", "we", "my", "your", "their", "this",
    "that", "these", "those", "what", "which", "who", "whom", "whose",
    "when", "where", "why", "how", "do", "does", "did", "can", "could",
    "would", "should", "will", "shall", "may", "might", "must", "have",
    "has", "had", "any", "all", "some", "no", "if", "than", "then", "so",
    "there", "here", "about", "into", "over", "under", "above", "below",
    "between", "during", "beyond", "within", "without", "per", "each",
    "every", "more", "most", "other", "such", "only", "also", "very", "just",
    "me", "us",
}


# ----------------------------------------------------------------------------- embeddings
def _hash_embedding_function():
    """Deterministic offline embedder for tests/CI (EMBEDDINGS_BACKEND=hash). Not semantic."""
    import numpy as np
    from chromadb import EmbeddingFunction

    class HashEmbedding(EmbeddingFunction):
        def __init__(self):
            pass

        @staticmethod
        def name() -> str:
            return "hash-embedding"

        def get_config(self):
            return {}

        @staticmethod
        def build_from_config(config):
            return HashEmbedding()

        def __call__(self, input):
            out = []
            for doc in input:
                vec = np.zeros(256, dtype=np.float32)
                for tok in re.findall(r"[a-z0-9.]+", doc.lower()):
                    vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % 256] += 1.0
                n = np.linalg.norm(vec)
                out.append((vec / n if n else vec).tolist())
            return out

    return HashEmbedding()


@lru_cache(maxsize=1)
def _embedding_function():
    if os.getenv("EMBEDDINGS_BACKEND", "").lower() == "hash":
        return _hash_embedding_function()
    from chromadb.utils import embedding_functions
    return embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _client():
    return chromadb.PersistentClient(path=CHROMA_DIR)


def get_chroma_collection(collection_name: str | None = None):
    name = collection_name or get_active_source().get("collection", DEFAULT_COLLECTION)
    return _client().get_or_create_collection(
        name=name, embedding_function=_embedding_function(), metadata={"hnsw:space": "cosine"}
    )


def delete_collection(collection_name: str) -> None:
    try:
        _client().delete_collection(collection_name)
    except Exception:
        pass
    _BM25_CACHE.pop(collection_name, None)


def get_active_docs_dir() -> str:
    return workspace_docs_dir(get_active_source())


# ----------------------------------------------------------------------------- chunking
def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


_CLAUSE_SPLIT = re.compile(r"\n(?=(?:Section|Finding)\s+\d+|\d+\.\s|[-\u2022]\s+)")
_CLAUSE_START = re.compile(r"^(?:Section|Finding)\s+\d+|^\d+\.\s|^[-\u2022]\s+")


def _prefix_chunk(body: str, title: str | None = None, page: int | None = None) -> str:
    page_tag = f"[p. {page}] " if page is not None else ""
    return f"{title}\n{page_tag}{body}" if title else f"{page_tag}{body}"


def _merge_paragraphs(paragraphs: list[str], max_chars: int = 800, overlap: int = 100) -> list[str]:
    merged: list[str] = []
    cur = ""
    for p in paragraphs:
        p = p.strip()
        if not p:
            continue
        if len(p) > max_chars:
            if cur:
                merged.append(cur)
                cur = ""
            step = max(1, max_chars - overlap)
            merged.extend(p[i:i + max_chars].strip() for i in range(0, len(p), step) if p[i:i + max_chars].strip())
            continue
        candidate = f"{cur}\n\n{p}" if cur else p
        if len(candidate) <= max_chars:
            cur = candidate
        else:
            if cur:
                merged.append(cur)
                tail = cur[-overlap:].strip() if overlap > 0 and len(cur) > overlap else ""
                cur = f"{tail}\n\n{p}".strip() if (tail and len(tail) + len(p) + 2 <= max_chars) else p
            else:
                cur = p
    if cur:
        merged.append(cur)
    return merged


def _chunk_text_with_overlap(text: str, max_chars: int = 600, overlap: int = 60,
                             title: str | None = None, page: int | None = None) -> list[str]:
    """One chunk per clause when structured; falls back to blank-line paragraph merging (800 chars, 100 overlap)."""
    raw_text = (text or "").strip()
    if not raw_text:
        return []
    sections = [s.strip() for s in _CLAUSE_SPLIT.split(raw_text) if s.strip()]
    use_clauses = len(sections) >= 3
    body_text = raw_text
    if sections and not _CLAUSE_START.match(sections[0]) and len(sections[0]) < 120:
        title = title or sections[0]
        if "\n" in raw_text:
            body_text = raw_text.split("\n", 1)[1].strip()
        else:
            body_text = ""
        sections = sections[1:]

    chunks: list[str] = []
    if use_clauses and sections:
        for sec in sections:
            body_max = max(120, max_chars - (len(title) + 1 if title else 0) - (10 if page is not None else 0))
            pieces = [sec] if len(sec) <= body_max else [
                sec[i:i + body_max].strip() for i in range(0, len(sec), max(1, body_max - overlap))]
            chunks.extend(_prefix_chunk(p, title=title, page=page) for p in pieces if p)
    else:
        paras = [p.strip() for p in re.split(r"\n\s*\n+", body_text) if p.strip()]
        if not paras and body_text:
            paras = [body_text]
        body_max = max(160, 800 - (len(title) + 1 if title else 0) - (10 if page is not None else 0))
        for merged in _merge_paragraphs(paras, max_chars=body_max, overlap=100):
            chunks.append(_prefix_chunk(merged, title=title, page=page))
    return [c for c in chunks if len(c) > 20]


def _extract_docx_text(path: str) -> str:
    doc = docx.Document(path)
    blocks: list[str] = []
    for p in doc.paragraphs:
        t = (p.text or "").strip()
        if t:
            blocks.append(t)
    for tbl in doc.tables:
        rows = []
        for row in tbl.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            blocks.append("\n".join(rows))
    return "\n\n".join(blocks)


# ----------------------------------------------------------------------------- ingestion
def _add_in_batches(collection, documents, metadatas, ids, size=1000):
    for i in range(0, len(ids), size):
        collection.add(documents=documents[i:i + size], metadatas=metadatas[i:i + size], ids=ids[i:i + size])


def ingest_documents(folder_path: str | None = None, collection_name: str | None = None) -> dict:
    """Incremental SHA-256 ingestion for .pdf, .docx, and .txt files. Returns {"chunks": int, "needs_ocr": list[str], "failed": list[str]}."""
    folder = folder_path or get_active_docs_dir()
    os.makedirs(folder, exist_ok=True)
    collection = get_chroma_collection(collection_name)
    manifest_path = os.path.join(folder, ".index_manifest.json")
    manifest: dict = {}
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    current = {
        fn: _file_sha256(os.path.join(folder, fn))
        for fn in sorted(os.listdir(folder)) if fn.lower().endswith(SUPPORTED_DOC_EXTS)
    }

    stale = [fn for fn in manifest if fn not in current or manifest[fn] != current[fn]]
    for fn in stale:
        collection.delete(where={"source": fn})
        manifest.pop(fn, None)

    documents, metadatas, ids = [], [], []
    needs_ocr: list[str] = []
    failed: list[str] = []
    for fn, file_hash in current.items():
        if manifest.get(fn) == file_hash and collection.get(where={"source": fn}, limit=1)["ids"]:
            continue
        n0 = len(documents)
        pdf = None
        try:
            collection.delete(where={"source": fn})
            full_path = os.path.join(folder, fn)
            ext = os.path.splitext(fn)[1].lower()
            idx, doc_title = 0, None
            added_for_file = 0

            if ext == ".pdf":
                pdf = pymupdf.open(full_path)
                for page_num, page in enumerate(pdf, start=1):
                    blocks = [
                        b[4].strip()
                        for b in (page.get_text("blocks") or [])
                        if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()
                    ]
                    text = "\n\n".join(blocks) if blocks else page.get_text("text").strip()
                    if page_num == 1 and text:
                        first = text.split("\n", 1)[0].strip()
                        doc_title = first if not _CLAUSE_START.match(first) and len(first) < 120 else None
                    for chunk in _chunk_text_with_overlap(text, title=doc_title, page=page_num) if text else []:
                        documents.append(chunk)
                        metadatas.append({"source": fn, "page": page_num, "hash": file_hash[:12]})
                        ids.append(f"{fn}_p{page_num}_c{idx}")
                        idx += 1
                        added_for_file += 1
                    try:
                        finder = page.find_tables()
                        for tab in getattr(finder, "tables", finder) or []:
                            md = (tab.to_markdown() or "").strip()
                            if md:
                                t_chunk = _prefix_chunk(md, title=doc_title, page=page_num)
                                documents.append(t_chunk)
                                metadatas.append({"source": fn, "page": page_num, "hash": file_hash[:12], "kind": "table"})
                                ids.append(f"{fn}_p{page_num}_t{idx}")
                                idx += 1
                                added_for_file += 1
                    except Exception:
                        pass
                if added_for_file == 0:
                    needs_ocr.append(fn)
                    manifest.pop(fn, None)
                    continue
            elif ext == ".docx":
                text = _extract_docx_text(full_path)
                for chunk in _chunk_text_with_overlap(text, page=1) if text else []:
                    documents.append(chunk)
                    metadatas.append({"source": fn, "page": 1, "hash": file_hash[:12]})
                    ids.append(f"{fn}_p1_c{idx}")
                    idx += 1
                    added_for_file += 1
            elif ext == ".txt":
                with open(full_path, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read().strip()
                for chunk in _chunk_text_with_overlap(text, page=1) if text else []:
                    documents.append(chunk)
                    metadatas.append({"source": fn, "page": 1, "hash": file_hash[:12]})
                    ids.append(f"{fn}_p1_c{idx}")
                    idx += 1
                    added_for_file += 1

            manifest[fn] = file_hash
        except Exception:
            del documents[n0:]
            del metadatas[n0:]
            del ids[n0:]
            try:
                collection.delete(where={"source": fn})
            except Exception:
                pass
            manifest.pop(fn, None)
            failed.append(fn)
            continue
        finally:
            if pdf is not None:
                try:
                    pdf.close()
                except Exception:
                    pass

    if documents:
        _add_in_batches(collection, documents, metadatas, ids)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    _BM25_CACHE.pop(collection.name, None)
    return {"chunks": collection.count(), "needs_ocr": needs_ocr, "failed": failed}


ingest_pdfs = ingest_documents


def get_collection_stats(collection_name: str | None = None) -> dict:
    return {"count": get_chroma_collection(collection_name).count()}


def get_collection_chunks(collection_name: str | None = None) -> list[dict]:
    """All non-distractor chunks, ordered by (source, page, id) - used for per-document rule extraction."""
    rec = get_chroma_collection(collection_name).get(include=["documents", "metadatas"])
    rows = [
        {"id": i, "content": d, "source": (m or {}).get("source", "Unknown"), "page": (m or {}).get("page", 1)}
        for i, d, m in zip(rec["ids"], rec["documents"], rec["metadatas"])
        if not (m or {}).get("distractor")
    ]
    return sorted(rows, key=lambda r: (r["source"], r["page"], r["id"]))


def list_active_pdfs() -> dict:
    active = get_active_source()
    folder = get_active_docs_dir()
    os.makedirs(folder, exist_ok=True)
    collection = active.get("collection", DEFAULT_COLLECTION)
    col = get_chroma_collection(collection)
    if col.count() == 0 and any(f.lower().endswith(SUPPORTED_DOC_EXTS) for f in os.listdir(folder)):
        ingest_documents(folder, collection)
    rec = col.get(include=["metadatas"])
    indexed_chunks = sum(1 for m in (rec.get("metadatas") or []) if not (m or {}).get("distractor"))
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(SUPPORTED_DOC_EXTS))
    return {
        "workspace_id": active["id"],
        "workspace_name": active["name"],
        "files": files,
        "indexed_chunks": indexed_chunks,
    }


# ----------------------------------------------------------------------------- retrieval
_BM25_CACHE: dict = {}


def _tokenize(text: str) -> list[str]:
    raw = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", (text or "").lower())
    return [t for t in raw if t not in _STOPWORDS and (len(t) > 1 or t.isdigit())]


def _build_bm25_payload(collection) -> dict:
    rec = collection.get(include=["documents", "metadatas"])
    ids = rec.get("ids") or []
    docs = rec.get("documents") or []
    metas = rec.get("metadatas") or [{} for _ in ids]
    tokenized = [_tokenize(d) for d in docs]
    bm25 = BM25Okapi(tokenized) if tokenized else None
    return {
        "count": len(ids),
        "ids": ids,
        "documents": docs,
        "metadatas": metas,
        "token_sets": [set(toks) for toks in tokenized],
        "bm25": bm25,
    }


def _bm25_index(collection) -> dict:
    """Return the cached BM25 index, rebuilding it when the collection changes size."""
    name = collection.name
    count = collection.count()
    cached = _BM25_CACHE.get(name)
    if cached is None or cached.get("count") != count or "token_sets" not in cached:
        cached = _build_bm25_payload(collection)
        _BM25_CACHE[name] = cached
    return cached


def _passes_gate(best_sim: float, max_bm25: float, norm_bm25: float, max_overlap: int,
                 q_size: int, n_chunks: int, min_similarity: float = 0.44) -> bool:
    """Similarity gate. The third rule covers tiny corpora (a single uploaded document), where BM25 IDF
    values are compressed and the normalised thresholds cannot be reached: it needs a strong share of
    the question's distinctive words to appear in one chunk."""
    semantic = best_sim >= min_similarity and (max_overlap >= 1 or best_sim >= 0.50)
    lexical = max_overlap >= 2 and norm_bm25 >= 1.2 and max_bm25 >= 4.5
    small_corpus = (n_chunks <= 40 and max_overlap >= 2 and max_overlap >= 0.6 * q_size and max_bm25 >= 2.5)
    return semantic or lexical or small_corpus


def retrieve_policy_docs(
    query: str,
    collection_name: str | None = None,
    top_k: int = 4,
    min_similarity: float = 0.44,
) -> list[dict]:
    collection = get_chroma_collection(collection_name)
    count = collection.count()
    if count == 0:
        return []

    q_tokens = _tokenize(query)
    if not q_tokens:
        return []
    n_results = min(max(top_k * 2, 6), count)
    vec = collection.query(
        query_texts=[query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    vec_ids = (vec.get("ids") or [[]])[0]
    vec_dists = (vec.get("distances") or [[]])[0]
    vec_docs = (vec.get("documents") or [[]])[0]
    vec_metas = (vec.get("metadatas") or [[]])[0]

    if not vec_ids:
        return []

    best_sim = max((1.0 - float(d) for d in vec_dists), default=0.0)

    idx = _bm25_index(collection)
    if "metadatas" not in idx:
        idx = _build_bm25_payload(collection)

    scores = idx["bm25"].get_scores(q_tokens) if (q_tokens and idx.get("bm25")) else [0.0] * len(idx["ids"])
    max_bm25 = float(max(scores)) if len(scores) else 0.0
    norm_bm25 = max_bm25 / max(1, len(q_tokens))
    q_set = set(q_tokens)
    max_overlap = max((len(q_set & ds) for ds in idx.get("token_sets", [])), default=0)

    if os.getenv("EMBEDDINGS_BACKEND", "").lower() == "hash":
        if max_bm25 < 1.5 or max_overlap == 0:
            return []
    else:
        if not _passes_gate(best_sim, max_bm25, norm_bm25, max_overlap, len(q_set), len(idx["ids"]), min_similarity):
            return []

    k, fused = 60, {}
    doc_lookup: dict[str, dict] = {}

    for rank, (cid, doc, meta, dist) in enumerate(zip(vec_ids, vec_docs, vec_metas, vec_dists), start=1):
        fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
        doc_lookup[cid] = {
            "id": cid,
            "content": doc,
            "source": (meta or {}).get("source", "unknown"),
            "page": (meta or {}).get("page"),
            "similarity": round(1.0 - float(dist), 4),
        }

    if q_tokens and idx.get("bm25"):
        scored_pairs = sorted(
            zip(idx["ids"], scores),
            key=lambda x: float(x[1]),
            reverse=True,
        )[:n_results]
        for rank, (cid, bscore) in enumerate(scored_pairs, start=1):
            if float(bscore) <= 0.0:
                continue
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (k + rank)
            if cid not in doc_lookup:
                pos = idx["ids"].index(cid)
                metas = idx.get("metadatas") or []
                meta = metas[pos] if pos < len(metas) and metas[pos] else {}
                doc_lookup[cid] = {
                    "id": cid,
                    "content": idx["documents"][pos],
                    "source": meta.get("source", "unknown"),
                    "page": meta.get("page"),
                    "similarity": 0.0,
                }

    ranked_ids = sorted(fused.keys(), key=lambda cid: fused[cid], reverse=True)[:top_k]
    results = []
    for cid in ranked_ids:
        item = dict(doc_lookup[cid])
        item["rrf_score"] = round(fused[cid], 6)
        results.append(item)
    return results


def search_policies(query: str, top_k: int = 4, min_similarity: float = 0.44, collection_name: str | None = None) -> list[dict]:
    return retrieve_policy_docs(query, collection_name=collection_name, top_k=top_k, min_similarity=min_similarity)