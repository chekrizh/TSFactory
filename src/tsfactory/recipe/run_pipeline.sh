#!/bin/bash
# Train + evaluate: validate.py cuts the last windows of history and runs forecast.py (trains from the recipe) on each.
# Usage (from the task folder): bash kit/run_pipeline.sh [RECIPE | SCRIPT.py]   (default kit/train_config.yaml; a branch
# passes its own recipes/<family>.yaml, a free branch its FOLDER/forecast.py, run instead of kit/forecast.py)
set -euo pipefail
case "${1:-}" in
  *.py) FORECAST="$1" python "$(dirname "$0")/validate.py" ;;
  *) RECIPE="${1:-kit/train_config.yaml}" python "$(dirname "$0")/validate.py" ;;
esac
