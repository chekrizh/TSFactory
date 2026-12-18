# Task folder

One task is one folder (for example `forecast/sales/`), its own git repository:
AutoHelix commits every iteration there, so the user's repository stays clean.
Nothing is deleted: every branch and iteration stays in its history.

```
forecast/sales/
  raw/                the files as given, never changed
  REQUEST.md          the request the preparation agent reads (answers from `tsf prep --redo -m` are added)
  prep.py, PREP.md    data preparation and one line per decision with its source
  data/               history.csv, future.csv, static.csv, task.json (the passport)
  zero/<family>/      zero run: every model of the family with defaults (zero/custom_baseline/: the custom baseline)
  recipes/<family>.yaml   each family's current recipe (recipes/pool.yaml: the pool's blend, pool/; recipes/dwabi_tsf.yaml:
                      D-wabi-TSF's median, pool/dwabi_tsf.json; recipes/ensemble.yaml: the ensemble branch, from the better)
  free_par/           the free branch's own forecasting code (forecast.py, recipe.yaml, anything they add)
  custom_baseline/    the custom baseline (`tsf custom-baseline`): an existing solution, the bar to beat; never edited
  custom_baseline_branch/   its branch's copy, which that branch improves
  champion/           recipe.yaml, forecast.py, score.json (from a free branch or the custom baseline: its folder;
                      NOT ACCEPTED: the best simple baseline's forecast.py or the custom baseline)
  RESULT.md           the report
  settings.yaml       the user's training choices: non-commercial and slow models, excluded ones, cores, target score, validation windows
                      (`tsf train` flags write it; licenses.yaml in tasks made before it); -n, --cost, --time,
                      --parallel are not kept: repeat them with every `tsf train`
  autohelix/          run configs (prep, one per family, free-par, ensemble); .autohelix/ holds the runs
  .tsf/               prep/train .json and .log: the background run, its exit code and output (not in git)
  README.md           which files are the user's, and what kit/ is
  kit/                the tool's own code and docs (forecast.py, validate.py, MENU.md, ...), copied in by `tsf init`; not edited
```

A folder is a task when it has `kit/zero_models.yaml` and `autohelix/`. Its state:

| State | Sign on disk | Next |
| --- | --- | --- |
| new | `prep.py` still the stub | `tsf prep DIR` |
| prepared | `data/task.json` | `tsf train DIR ...` |
| training | `.tsf/train.json` without `exit` (`tsf status` says RUNNING or STOPPED) | wait; if STOPPED, `tsf train` again |
| trained | `.tsf/train.json` with `exit` (`tsf status`: finished OK or FAILED, see the log) | `tsf report DIR` |
| reported | `champion/score.json` | `tsf reproduce DIR`, `tsf forecast DIR ...` |
