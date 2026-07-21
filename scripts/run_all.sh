#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"; cd "$ROOT"
export XDG_CACHE_HOME=/localdisk/bowen/.cache HF_HOME=/localdisk/bowen/.cache/huggingface HF_DATASETS_CACHE=/localdisk/bowen/.cache/huggingface/datasets TORCH_HOME=/localdisk/bowen/.cache/torch PIP_CACHE_DIR=/localdisk/bowen/.cache/pip UV_CACHE_DIR=/localdisk/bowen/.cache/uv UV_LINK_MODE=copy TMPDIR=/localdisk/bowen/tmp
uv run python src/extract_features.py
uv run python src/zero_shot.py
uv run python src/make_splits.py
for method in linear_probe adapter; do for shots in 1 4 16; do for seed in 0 1 2; do uv run python src/train.py --method "$method" --shots "$shots" --seed "$seed" --overwrite; done; done; done
uv run python src/aggregate_results.py
uv run python src/make_figures.py
bash scripts/copy_final_artifacts.sh
