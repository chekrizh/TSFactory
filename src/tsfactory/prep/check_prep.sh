#!/bin/bash
# prep.py into a fresh folder, then the passport check. Exit 0 = passport OK. Run from the task folder:
# bash kit/check_prep.sh
set -euo pipefail
# AutoHelix gives each command a private scratch folder; without it a folder inside the task (gitignored): the prep
# agent's sandbox blocks mktemp
o=${AUTOHELIX_SCRATCH:-.check_prep}/task
rm -rf "$o" && mkdir -p "$(dirname "$o")"
python prep.py "$o"
python "$(dirname "$0")/check_passport.py" "$o" . --prep
