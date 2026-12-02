"""Embed the chunks and save a small vector index (numpy matrix + metadata).

A plain normalised matrix is enough for a few thousand chunks: search is one matrix
multiply. Swap in FAISS / Chroma / pgvector once the news archive is added.
"""
from __future__ import annotations

import json
import pickle

import numpy as np

from .config import EMBED_MODEL, EMBEDDER, INDEX, PROCESSED


class Embedder:
    """sentence-transformers by default; TF-IDF fallback for fully offline testing."""

    def __init__(self, kind: str = EMBEDDER, model_name: str = EMBED_MODEL):
        self.kind = kind
        self.model_name = model_name if kind == "st" else "tfidf"
        self._model = None
        if kind == "st":
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> None:
        if self.kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self._model = TfidfVectorizer(stop_words="english", sublinear_tf=True, min_df=1).fit(texts)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.kind == "st":
            return self._model.encode(texts, normalize_embeddings=True, batch_size=64,
                                      show_progress_bar=len(texts) > 200).astype(np.float32)
        v = self._model.transform(texts).toarray().astype(np.float32)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)

    def save(self, path) -> None:
        if self.kind == "tfidf":
            with open(path / "tfidf.pkl", "wb") as f:
                pickle.dump(self._model, f)

    @classmethod
    def load(cls, path, kind: str, model_name: str) -> "Embedder":
        if kind == "tfidf":
            e = cls.__new__(cls)
            e.kind, e.model_name = "tfidf", "tfidf"
            with open(path / "tfidf.pkl", "rb") as f:
                e._model = pickle.load(f)
            return e
        return cls("st", model_name)


def main() -> None:
    INDEX.mkdir(parents=True, exist_ok=True)
    chunks = [json.loads(line) for line in open(PROCESSED / "chunks.jsonl", encoding="utf-8")]
    texts = [c["text"] for c in chunks]
    emb = Embedder()
    emb.fit(texts)
    vectors = emb.encode(texts)
    np.save(INDEX / "vectors.npy", vectors)
    emb.save(INDEX)
    with open(INDEX / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    meta = {"embedder": emb.kind, "model": emb.model_name, "n": len(chunks), "dim": int(vectors.shape[1])}
    (INDEX / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"indexed {meta['n']} chunks with {meta['model']} ({meta['dim']} dims)")


if __name__ == "__main__":
    main()
