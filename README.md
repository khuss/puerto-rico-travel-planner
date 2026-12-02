# 🌴 The Hitchhiker’s Guide to Puerto Rico

A travel-planning assistant for Puerto Rico built on **retrieval-augmented generation (RAG)** and a **tool-calling agent**. Ask grounded questions about 500+ landmarks and all 78 municipalities with cited sources, or let the agent plan a trip: it ranks places by your interests, checks the weather for weather-dependent spots, and builds a visit list on a map.

> Inspired by an Ironhack data science final-project brief. Code, design and evaluation are my own. Place data: Wikipedia, CC BY-SA 4.0.

| Ask: cited answer | Plan a trip: tool-calling agent |
|---|---|
| ![Ask mode](docs/ask-cited-answer.png) | ![Agent mode](docs/agent-plan.png) |

## What it does

| Mode | How it works |
|---|---|
| **Ask (RAG)** | Question → embed → cosine top-k over Wikipedia chunks → grounded prompt → answer with `[n]` citations (Claude, or OpenAI). Without an API key it still returns the retrieved sources. |
| **Plan a trip (agent)** | Tool calling (Claude tool use, or OpenAI function calling) over six tools: `rank_appropriate_locations`, `find_info_on_location`, `find_weather_forecast` (OpenWeather), `add_location_to_visit_list`, `compute_distance_to_list` (haversine), `get_visit_list`. A tool trace is shown in the UI. |

## Architecture

```
raw Wikipedia HTML ──► ingest.py ──► places.jsonl (name, coords, summary, tags)
                                 └─► chunks.jsonl (section-aware chunks, ~1,200 chars)
chunks ──► index.py (sentence-transformers, normalised vectors) ──► vectors.npy
question ──► retrieve.py (cosine top-k, per-place cap for diversity) ──► rag.py (cited answer)
                                                         └──► agent.py + tools.py (planner)
eval.py ──► recall@k on labelled traveller questions
```

Design choices:
- **Section-aware chunking.** Chunks never cross a Wikipedia section, and each one is prefixed with its place and section name, so a chunk stays meaningful on its own.
- **Diversity cap.** At most two chunks per place in the top-k, so one long page can’t crowd out the rest.
- **Retrieval is evaluated separately from generation.** `eval.py` measures whether the right place is retrieved (recall@k); answers must cite their sources, so faithfulness can be checked.

## Evaluation

17 paraphrased traveller questions (e.g. “Where does the governor of Puerto Rico live?” → La Fortaleza):

| Embedder | recall@1 | recall@3 | recall@5 |
|---|---|---|---|
| TF-IDF baseline (full index, 5,678 chunks) | 47% | 82% | 94% |
| all-MiniLM-L6-v2 (full index) | _[run eval]_ | _[run eval]_ | _[run eval]_ |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add ANTHROPIC_API_KEY (or OPENAI_API_KEY); OPENWEATHER_API_KEY optional
scripts/build.sh path/to/raw  # folder holding landmarks/ and municipalities/
streamlit run app.py
```

CLI: `python -m src.pr_guide.rag "Where can I see hot springs?"` · `python -m src.pr_guide.agent`

## Roadmap

- [ ] News RAG over 15 years of *El Mundo* front pages (multilingual embeddings for the Spanish originals)
- [ ] Faithfulness check: extract claims from each answer and verify them against the cited chunks
- [ ] Hybrid search (BM25 + embeddings) and a reranker
- [ ] Itinerary by day with route ordering
