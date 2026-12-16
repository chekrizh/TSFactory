"""A custom baseline made by `tsf custom-baseline` from an earlier TSFactory task: that task's champion/, run as it
was delivered, with that task's own kit/ beside it (champion/forecast.py with champion/recipe.yaml; a free branch's
champion finds the kit/ beside champion/). The contract, as kit/forecast.py's: `python <this file> WINDOW_DIR`."""
import os
import subprocess
import sys
from pathlib import Path

CH = Path(__file__).resolve().parent / "champion"
sys.exit(subprocess.run([sys.executable, str(CH / "forecast.py"), sys.argv[1]],
                        env={**os.environ, "RECIPE": str(CH / "recipe.yaml")}, check=False).returncode)
