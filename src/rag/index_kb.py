"""Phase 3: Index fraud investigation markdown SOPs into a local FAISS vector store
using strictly $0, offline CPU-friendly embeddings (TF-IDF + TruncatedSVD L2-normalized
dense vectors by default so indexing is instant and reproducible).
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import faiss
import joblib
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

ROOT_DIR = Path(__file__).resolve().parents[2]
KB_DIR = ROOT_DIR / "knowledge_base"
INDEX_DIR = ROOT_DIR / "data" / "rag_index"

FAISS_INDEX_PATH = INDEX_DIR / "sop.index"
CHUNKS_PATH = INDEX_DIR / "chunks.json"
EMBEDDER_PATH = INDEX_DIR / "embedder.joblib"


def _chunk_markdown(md_path: Path) -> list[dict]:
    """Split a markdown SOP into clean section-level chunks preserving titles."""
    text = md_path.read_text(encoding="utf-8")
    doc_title = md_path.stem.replace("_", " ").title()
    for line in text.splitlines():
        if line.startswith("# "):
            doc_title = line[2:].strip()
            break

    sections = re.split(r"\n(?=##\s+)", text)
    chunks: list[dict] = []
    for idx, sec in enumerate(sections):
        sec = sec.strip()
        if not sec:
            continue
        lines = sec.splitlines()
        heading = doc_title
        body_lines = lines
        if lines[0].startswith("## "):
            heading = lines[0][3:].strip()
            body_lines = lines[1:]
        elif lines[0].startswith("# "):
            body_lines = lines[1:]

        body = "\n".join(body_lines).strip()
        if len(body) < 30:
            continue
        chunks.append({
            "chunk_id": f"{md_path.stem}:{idx}",
            "source": md_path.name,
            "doc_title": doc_title,
            "section": heading,
            "text": f"{doc_title} — {heading}\n{body}",
        })
    return chunks


def build_index() -> dict:
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    md_files = sorted(KB_DIR.glob("*.md"))
    if not md_files:
        raise FileNotFoundError(f"No markdown SOP files found in {KB_DIR}")

    chunks: list[dict] = []
    for p in md_files:
        chunks.extend(_chunk_markdown(p))

    texts = [c["text"] for c in chunks]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english",
        sublinear_tf=True,
        min_df=1,
    )
    X_tfidf = vectorizer.fit_transform(texts)

    # Dense projection for FAISS inner-product cosine search
    n_comp = min(64, X_tfidf.shape[0] - 1, X_tfidf.shape[1] - 1)
    svd = TruncatedSVD(n_components=n_comp, random_state=42)
    dense = svd.fit_transform(X_tfidf).astype(np.float32)
    dense = normalize(dense, norm="l2", axis=1).astype(np.float32)

    index = faiss.IndexFlatIP(dense.shape[1])
    index.add(dense)

    faiss.write_index(index, str(FAISS_INDEX_PATH))
    CHUNKS_PATH.write_text(json.dumps(chunks, indent=2), encoding="utf-8")
    joblib.dump({"vectorizer": vectorizer, "svd": svd}, EMBEDDER_PATH)

    summary = {
        "num_docs": len(md_files),
        "num_chunks": len(chunks),
        "embedding_dim": int(dense.shape[1]),
        "index_path": str(FAISS_INDEX_PATH),
        "backend": "faiss_indexflatip_tfidf_svd",
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    build_index()
