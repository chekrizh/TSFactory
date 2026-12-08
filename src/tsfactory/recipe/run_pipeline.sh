#!/bin/bash
# Train + evaluate: validate.py cuts the last windows of history and runs forecast.py (trains from the recipe) on each.
# Usage (from the task folder): bash kit/run_pipeline.sh [RECIPE]   (default kit/train_config.yaml; a branch passes its own recipes/<family>.yaml)
set -euo pipefail
RECIPE="${1:-kit/train_config.yaml}" python "$(dirname "$0")/validate.py"
