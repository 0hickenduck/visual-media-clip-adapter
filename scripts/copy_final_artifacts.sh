#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA=/localdisk/bowen/visual_media_clip_adapter
mkdir -p "$ROOT/results" "$ROOT/report_assets"
cp "$DATA/results"/*.csv "$DATA/results"/*.md "$ROOT/results/"
cp "$DATA/figures"/*.png "$DATA/galleries"/*.png "$ROOT/report_assets/"
