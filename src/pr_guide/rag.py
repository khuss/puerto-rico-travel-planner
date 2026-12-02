"""Grounded answers: retrieve, build a cited prompt, generate (Claude or OpenAI), or fall back to sources only."""
from __future__ import annotations

from .config import ANTHROPIC_API_KEY, LLM_MODEL, LLM_PROVIDER, OPENAI_API_KEY, TOP_K
from .retrieve import Hit, Retriever

SYSTEM = (
    "You are a friendly, knowledgeable travel guide for Puerto Rico. "
    "Answer ONLY from the numbered sources provided. Cite sources inline like [1] or [2]. "
    "If the sources don't contain the answer, say so plainly and suggest what the traveller could ask instead. "
    "Keep answers short and practical."
)


def build_context(hits: list[Hit]) -> str:
    return "\n\n".join(f"[{i}] {h.chunk['name']} ({h.chunk['section']}): {h.chunk['text']}"
                       for i, h in enumerate(hits, 1))


def build_messages(question: str, hits: list[Hit], history: list[dict] | None = None) -> list[dict]:
    """Chat turns without the system prompt (each provider takes it differently)."""
    msgs = list((history or [])[-6:])
    msgs.append({"role": "user", "content": f"Sources:\n{build_context(hits)}\n\nQuestion: {question}"})
    return msgs


def generate(messages: list[dict]) -> str:
    if LLM_PROVIDER == "anthropic":
        from anthropic import Anthropic
        resp = Anthropic(api_key=ANTHROPIC_API_KEY).messages.create(
            model=LLM_MODEL, max_tokens=800, temperature=0.2, system=SYSTEM, messages=messages)
        return "".join(b.text for b in resp.content if b.type == "text")
    from openai import OpenAI
    resp = OpenAI(api_key=OPENAI_API_KEY).chat.completions.create(
        model=LLM_MODEL, temperature=0.2, messages=[{"role": "system", "content": SYSTEM}] + messages)
    return resp.choices[0].message.content


def answer(question: str, retriever: Retriever, k: int = TOP_K, history: list[dict] | None = None) -> dict:
    hits = retriever.search(question, k=k)
    result = {"question": question, "sources": hits, "answer": None, "model": None}
    if not LLM_PROVIDER:
        result["answer"] = "(No ANTHROPIC_API_KEY or OPENAI_API_KEY set: showing retrieved sources only.)"
        return result
    result["answer"] = generate(build_messages(question, hits, history))
    result["model"] = LLM_MODEL
    return result


if __name__ == "__main__":
    import sys
    r = Retriever()
    out = answer(" ".join(sys.argv[1:]) or "Where can I see bioluminescent bays?", r)
    print(out["answer"], "\n")
    for i, h in enumerate(out["sources"], 1):
        print(f"[{i}] {h.score:.2f}  {h.chunk['name']} / {h.chunk['section']}")
