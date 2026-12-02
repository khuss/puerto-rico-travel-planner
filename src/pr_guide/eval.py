"""Retrieval evaluation: recall@k of the right place for labelled traveller questions."""
from __future__ import annotations

import json

from .config import DATA
from .retrieve import Retriever


def main(ks=(1, 3, 5)) -> None:
    r = Retriever()
    rows = [json.loads(line) for line in open(DATA / "eval_questions.jsonl", encoding="utf-8")]
    rows = [x for x in rows if x["place_id"] in r.places]  # only places present in the index
    results = {k: 0 for k in ks}
    misses = []
    for x in rows:
        ranked = [h.chunk["place_id"] for h in r.search(x["q"], k=max(ks), per_place=1)]
        for k in ks:
            results[k] += x["place_id"] in ranked[:k]
        if x["place_id"] not in ranked[:1]:
            misses.append((x["q"], x["place_id"], ranked[:3]))
    print(f"{len(rows)} questions")
    for k in ks:
        print(f"recall@{k}: {results[k] / len(rows):.0%}")
    if misses:
        print("\nmisses at k=1:")
        for q, gold, got in misses:
            print(f"- {q}\n    expected {gold}, got {got}")


if __name__ == "__main__":
    main()
