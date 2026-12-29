"""Phase 3: Fast local FAISS RAG retriever over indexed fraud investigation SOPs."""
from __future__ import annotations

import json
from pathlib import Path

import faiss
import joblib
import numpy as np
from sklearn.preprocessing import normalize

from src.rag.index_kb import (
    CHUNKS_PATH,
    EMBEDDER_PATH,
    FAISS_INDEX_PATH,
    build_index,
)

_CACHE: dict = {}


def _load() -> tuple[faiss.Index, list[dict], dict]:
    if not FAISS_INDEX_PATH.exists() or not CHUNKS_PATH.exists() or not EMBEDDER_PATH.exists():
        build_index()
    if "index" not in _CACHE:
        _CACHE["index"] = faiss.read_index(str(FAISS_INDEX_PATH))
        _CACHE["chunks"] = json.loads(CHUNKS_PATH.read_text(encoding="utf-8"))
        _CACHE["embedder"] = joblib.load(EMBEDDER_PATH)
    return _CACHE["index"], _CACHE["chunks"], _CACHE["embedder"]


def search_sop(query: str, top_k: int = 3) -> list[dict]:
    """Retrieve top-k SOP chunks matching `query` with cosine similarity scores."""
    if not query or not query.strip():
        return []
    index, chunks, embedder = _load()
    q_tfidf = embedder["vectorizer"].transform([query])
    q_dense = embedder["svd"].transform(q_tfidf).astype(np.float32)
    q_dense = normalize(q_dense, norm="l2", axis=1).astype(np.float32)

    k = min(top_k, len(chunks))
    scores, idxs = index.search(q_dense, k)
    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx < 0:
            continue
        c = chunks[int(idx)]
        results.append({
            "chunk_id": c["chunk_id"],
            "source": c["source"],
            "doc_title": c["doc_title"],
            "section": c["section"],
            "score": round(float(score), 4),
            "snippet": c["text"][:450],
        })
    return results
