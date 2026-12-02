"""Top-k retrieval over the saved index, with optional filters."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np

from .config import INDEX, PROCESSED, TOP_K
from .index import Embedder


@dataclass
class Hit:
    score: float
    chunk: dict


class Retriever:
    def __init__(self):
        meta = json.loads((INDEX / "meta.json").read_text())
        self.vectors = np.load(INDEX / "vectors.npy")
        self.chunks = [json.loads(line) for line in open(INDEX / "chunks.jsonl", encoding="utf-8")]
        self.embedder = Embedder.load(INDEX, meta["embedder"], meta["model"])
        self.places = {p["id"]: p for p in map(json.loads, open(PROCESSED / "places.jsonl", encoding="utf-8"))}

    def search(self, query: str, k: int = TOP_K, kind: str | None = None,
               place_id: str | None = None, per_place: int = 2) -> list[Hit]:
        """Cosine top-k. `per_place` caps chunks from one page so results stay diverse."""
        q = self.embedder.encode([query])[0]
        scores = self.vectors @ q
        order = np.argsort(-scores)
        hits, counts = [], {}
        for i in order:
            c = self.chunks[i]
            if kind and c["kind"] != kind:
                continue
            if place_id and c["place_id"] != place_id:
                continue
            if counts.get(c["place_id"], 0) >= per_place:
                continue
            counts[c["place_id"]] = counts.get(c["place_id"], 0) + 1
            hits.append(Hit(float(scores[i]), c))
            if len(hits) == k:
                break
        return hits

    def rank_places(self, interests: str, k: int = 5, kind: str | None = "landmark") -> list[dict]:
        """Rank whole places for a user's interests: best chunk score per place."""
        hits = self.search(interests, k=k * 4, kind=kind, per_place=1)
        out = []
        for h in hits[:k]:
            p = dict(self.places.get(h.chunk["place_id"], {}))
            p["score"] = round(h.score, 3)
            p["evidence"] = h.chunk["text"][:300]
            out.append(p)
        return out
