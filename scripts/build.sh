#!/usr/bin/env bash
# Build the index from raw Wikipedia pages, then evaluate retrieval.
# Usage: scripts/build.sh [RAW_DIR]   (RAW_DIR holds landmarks/ and municipalities/, default data/raw)
set -euo pipefail
RAW_DIR="${1:-data/raw}"
python -m src.pr_guide.ingest --raw "$RAW_DIR"
python -m src.pr_guide.index
python -m src.pr_guide.eval
