# Changelog

Versions are git tags `vX.Y.Z`; the same number is in `pyproject.toml`.

## Unreleased

- Zero run: when no model of a family is scored, the start recipe is the first model that ran (not one ruled out
  by the task's settings, which has no recipe).
- `tsf setup`: when installing the lock fails, the error names the lock's architecture and the Python's, so a lock
  for another machine (an x86_64 uv under Rosetta on an Apple Silicon Mac) is plain. `TSF_LOCK` points at a lock of
  your own.
- Blends: each member's forecast on a window is cached on disk (`~/.cache/tsfactory/blend`, `TSF_BLEND_CACHE` sets
  the folder, `off` turns it off), keyed by the member's recipe or script, the window's files, the task's settings and
  the kit's code. A step of the ensemble branch that only reweights or recombines the members refits nothing: on
  favorita a step's checks went from 2.5–3.5 h (a neural member refit on every window) to seconds, with the same
  scores.

## 0.2.1 (2026-12-12)

- `tsf train`: a family's branch starts as soon as its own zero run is done, while the other families' zero runs go
  on; free-par once every zero run is done. Every branch run lands manually and is merged when it ends. A second
  `tsf train` in the same task is refused, `--foreground` included.

## 0.2.0 (2026-12-11)

- Recipe stages: target, covariates, combine, post and tune as step lists, one card per option in `kit/tricks/`;
  a stage gate makes a family branch try every stage once before anything else.
- Gates: a step must change the forecasts (measured in MASE units) and improve the validation score by at least 0.5%.
- Free branch (`free_par/`): any installed model and its own code, beside the family branches (`--no-free`).
- Pool: every scored attempt is kept (`output/pool.csv`) and blended; D-wabi's weighted median of the pretrained
  models; an ensemble branch improves the better of the two (`--no-ensemble`).
- Attempts table: every branch agent sees all past attempts with their idea, score and decision.
- Zero run: calendar covariates by default, the target step level_scale for trees, RESULTS.md reports the best model
  with each default turned off; the agent judges slow models from the zero run's minutes and suggests `--exclude`.
- Task settings kept in `settings.yaml` (`--allow-slow`, `--allow-noncommercial`, `--exclude`, `--cores`,
  `--target-score`); `--zero-only`, `--parallel`; validation windows follow AutoGluon's default.
- Data prep: reworked instructions (known columns need a future source, closures and holidays, `future.csv` for
  computable known columns, as_of columns read off the target).
- `install.sh` installs the latest release tag.
- Docs: README, CONTRACTS.md and docs/pipeline-stages.md describe the current code; `docs/map.html`, an
  interactive map of the repository.

## 0.1.0 (2026-12-09)

First public state: `tsf init`, `prep`, `train`, `status`, `report`, `reproduce`, `forecast`, `batch`; the zero run
and one AutoHelix branch per model family; the agent skill.
