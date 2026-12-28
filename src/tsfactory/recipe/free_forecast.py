"""This free branch's forecasting code (TSFactory). The contract, as kit/forecast.py's: `python <this file> WINDOW_DIR`
reads past.csv, future.csv, static.csv (when there is one) and task.json in WINDOW_DIR and writes WINDOW_DIR/forecast.csv:
the id and timestamp columns, one column per target (and `<target>|<q>` quantile columns when the metric is WQL or SQL), one
row per series and future step of future.csv. kit/validate.py runs it on each window ($FORECAST).
As first written it runs the kit (kit/forecast.py) with recipe.yaml beside this file, so step 0 equals the start.
Everything in this folder may change: the recipe, this file, new files of your own."""
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# the task folder's kit/, wherever this folder sits (free_par/, pool/members/<name>/, champion/)
KIT = next(p / "kit" for p in HERE.parents if (p / "kit/forecast.py").exists())
sys.exit(subprocess.run([sys.executable, str(KIT / "forecast.py"), sys.argv[1]],
                        env={**os.environ, "RECIPE": str(HERE / "recipe.yaml")}, check=False).returncode)
