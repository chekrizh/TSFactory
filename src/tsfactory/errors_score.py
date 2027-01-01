"""A champion's score recomputed by the factory's own code from its pool.csv (tsf errors' check of the stated score).

  python errors_score.py KIT POOL.csv   (from the task folder, in the task's environment): prints the score

KIT is the task's kit/ (or the package's recipe/): its pool.py's Pool scores a pool.csv exactly as validate.py scores
the task (kit/metrics.py series_error per series and target, the mean over series per window, series where the metric
is undefined left out, then the mean over windows, weighted by window_weight when validate.py wrote it)."""
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[1])
import numpy as np  # after the kit is on the path: pool imports the kit's metrics
from pool import Pool

p = Pool(Path("."), [("champion", "", Path(sys.argv[2]), True)])
if not p.names:
    sys.exit("its forecasts are incomplete or not finite on the validation rows (kit/pool.py drops such a member)")
print(repr(p.mean(p.scores(np.ones(1)))))
