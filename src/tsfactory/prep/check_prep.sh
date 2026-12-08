#!/bin/bash
# prep.py into a fresh folder, then the passport check. Exit 0 = passport OK. Run from the task folder:
# bash kit/check_prep.sh
set -euo pipefail
o=${AUTOHELIX_SCRATCH:-$(mktemp -d)}/task   # AutoHelix gives each command a private scratch folder
python prep.py "$o"
python "$(dirname "$0")/check_passport.py" "$o"
