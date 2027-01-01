# TSFactory: time-series forecasting factory

Finds a forecasting recipe for your data with a coding agent. You give raw files and a sentence about what to
forecast; an agent prepares the data and writes the task passport, every model family runs with defaults (the zero
run), then one agent branch per family (foundation, trees, neural, statistical) improves its recipe on validation
windows; a step is kept only if it changes the forecasts and improves the validation score by at least 0.5%. A free
branch, with any model and its own code, runs beside the family branches; then every attempt is blended (the pool, and
D-wabi-TSF's weighted median of the pretrained models), and an ensemble branch improves the better of the two blends. The
result is the champion (the best recipe or code, from the zero run, a branch, the ensemble branch or the free branch)
with a report that says whether it beats the simple baselines, and one command that reproduces its score. An existing
solution (yours, a client's, an earlier run's) can be a custom baseline: a bar every result must beat, with a branch
of its own that improves it; when nothing beats the bars, the champion is the best of them and the report says so.
[docs/pipeline-stages.md](docs/pipeline-stages.md) describes the stages of a recipe and the order of a run.
[docs/map.html](docs/map.html) is an interactive map of how it works: parts, flows, a guided tour and the code
behind each step (one self-contained page: download it and open it in a browser; works offline).
Built on [AutoHelix](https://github.com/awslabs/AutoHelix) 0.2.0 (pinned in `src/tsfactory/AUTOHELIX_VERSION`)
and [Darts](https://github.com/unit8co/darts). It finds the recipe; it does not deploy it.

## How it works

The big picture, then the full map ([docs/map.html](docs/map.html), interactive: download it and open it in a browser):

![The big picture and the full map](docs/img/map-overview.gif)

`tsf train`: zero run, family and free branches, pool and D-wabi-TSF, ensemble branch:

![tsf train, step by step](docs/img/map-train.gif)

What keeps a branch from getting worse: a step the gates reject:

![A step the gates reject](docs/img/map-reject.gif)

## Requirements

- [uv](https://docs.astral.sh/uv/): installs `tsf` and builds its environment (Python 3.12 and the exact package
  versions of the lock files; uv fetches Python itself if needed).
- git 2.29 or newer; 2.41+ recommended (AutoHelix's --attr-source protection; Debian 12 ships 2.39).
- A C/C++ compiler: on a Mac the Xcode command line tools (`xcode-select --install`), on Linux `build-essential` or
  `g++`. Some models compile code at run time (TiRex-2 fails without a compiler).
- A coding agent CLI with your own login: Claude Code (`claude`, the default), Codex or OpenCode.

Tested on macOS (Apple silicon) and Linux (x86_64, arm64 in Docker).

## Install

One command (installs uv if missing, then the latest release of tsf, builds the shared environment, and installs the
agent skill for every coding agent CLI it finds):

    curl -LsSf https://raw.githubusercontent.com/chekrizh/TSFactory/main/install.sh | sh

Building the environment takes about 5 minutes and 2 GB on a Mac, up to 45 minutes and 7 GB on Linux (PyTorch's CUDA
libraries). By hand, the same steps:

    uv tool install git+https://github.com/chekrizh/TSFactory@v0.11.12  # a release tag; without @tag: main
    tsf setup        # the shared environment: Darts, torch, AutoHelix, exact versions from the lock
    tsf skill install --agent claude-code --scope user   # or codex / opencode: lets your agent drive tsf

Then in any folder with data open your agent and say "use TSFactory to forecast ...", or type `tsf` (it lists the
task folders and starts your agent with the skill). The agent asks what to forecast and how far ahead, how much of the
machine to use and when to stop, and says what stays off unless you turn it on.

## Use

One task = one folder (its own git repository, so AutoHelix's iteration commits stay out of your repo):

    tsf init forecast/sales data/*.csv -m "Daily sales per store, forecast 28 days ahead"
    tsf prep forecast/sales      # an agent writes prep.py and PREP.md; data/ and the passport are built from it
    tsf prep forecast/sales --redo -m "the stores are in Germany"   # answers to PREP.md's questions, prep again
    tsf custom-baseline forecast/sales our_model/   # optional: an existing solution as the bar to beat (below)
    tsf train forecast/sales     # zero run, family and free branches, pool, ensemble branch (-n, --time, --cost)
    tsf train forecast/sales --zero-only   # only the zero run: every model with defaults, no agent
    tsf status forecast/sales    # running / finished / stopped, the log, and the scores so far
    tsf report forecast/sales    # RESULT.md and champion/ (recipe.yaml, forecast.py, score.json; or the free branch's code),
                                 # then the error analysis in the background
    tsf errors forecast/sales    # error analysis: where each champion errs, hypotheses (errors/ERRORS.md)
    tsf reproduce forecast/sales # validation of the champion again: the same score
    tsf forecast forecast/sales new_raw/ out.csv   # the champion's forecast on fresh raw files (same names as raw/)
    tsf batch forecast/ -n 10    # train and report every prepared task under forecast/, then a summary

Options of `tsf train` (and `tsf batch`); the model choices are kept in the task's `settings.yaml`:

- When to stop: `-n` iterations per branch run (default 10 when nothing else is given; a family branch gets at least
  7, one try per recipe stage + 2), `--cost` USD and `--time` wall clock per branch run (with only these, no iteration
  cap), `--target-score` (stop once the validation score reaches it); whichever comes first.
- Family branches: each agent edits only `recipes/<family>.yaml`, with models of its family. A gate makes it try the
  recipe's stages in order (target, covariates, combine, post, tune), one try each, before anything else.
- Models: slow ones (every neural model, RandomForest) and pretrained weights not under a permissive
  licence (TimesFM-3) are off by default, so a first run stays short and commercially usable; `--allow-slow` and
  `--allow-noncommercial` turn them on, `--exclude MODEL` leaves out others. forecast.py refuses what is off, so an
  agent branch cannot bring it back.
- Context of the pretrained models: by default each sees as much history as it takes (its own stated
  limit, 8192 points where it states none) and the longest series has; the zero run steps down 8192 -> 4096 -> 2048 -> 512 when a model fails at a length, and keeps 512
  where one window with the long context takes more than 4 times as long as with 512 on this machine. Each model's
  context and why are in zero/foundation/RESULTS.md and RESULT.md. `--foundation-context long` drops the cost limit
  and goes up to the model's own limit, `short` keeps 512 (0.10 and earlier), `choose` scores both and keeps the better.
- Zero-run defaults: tree, foundation and neural models start with calendar covariates (datetime attributes the
  frequency holds; not the models that take no future covariates), trees also with static covariates (when there
  are any), a window of known-covariate lags and the target step level_scale; RESULTS.md shows the best model with
  the covariates off, with the calendar off and with level_scale off.
- Machine: `--cores N` per model (default all), `--parallel` runs the family branches (and `tsf report`/`errors` the analysts) at once instead of one after
  another. A family's branch starts as soon as its own zero run is done, without waiting for the other families'.
  Torch models on the GPU (neural, foundation) take turns on it across everything tsf runs on the machine (zero
  runs, checks, the agents' tries of every task): `TSF_GPU_SLOTS` (default 1) of them at once; CPU models never wait.
  `parallel_windows` in settings.yaml (or `TSF_PARALLEL_WINDOWS`; default from the machine: the first window alone, then as many as half the cores and half the free memory
  hold at its peak; 1 = one after another) forecasts that many validation windows at once, each with its share of the cores: 4 made a 13-window check
  about 2.5x faster, the same scores for statistical and tree models (a neural model on the CPU moves slightly).
- Free branch (on by default): free-par runs beside the family branches (at once with `--parallel`, else after
  them in the same sequence), starting from the best zero-run model of any family; its agent may change anything in
  the task's `free_par/` folder (any installed model, its own features and code, calling the kit or not; no package
  installs, the environment is shared). Its attempts join the pool. Outside data is allowed only if it
  was known before the history ends; RESULT.md lists every web address in `free_par/` for you to check.
  `--no-free` turns it off; `--family` runs no free branch.
- Ensemble branch (on by default): after the pool, one more agent run (same `-n`, `--cost`, `--time`) improves
  `recipes/ensemble.yaml`, which starts as the better (leaving one window out) of the pool's greedy blend and D-wabi-TSF's
  weighted median (`kit/dwabi_tsf.py`, after [D-wabi](https://github.com/AbishekSriramulu/dwabi), MIT); it only changes
  the combination (members, weights, mean or median, per step range), no new models. `--no-ensemble` turns it off;
  `--family` runs none.
- Custom baseline (`tsf custom-baseline DIR SRC [--note "what it is"]`, before `tsf train`): an existing solution in
  `custom_baseline/`. SRC is a folder whose `forecast.py` follows the free branch's contract (`python forecast.py
  WINDOW_DIR` reads past.csv, future.csv, task.json there and writes forecast.csv), or an earlier task folder: its
  `champion/` with that task's own `kit/`, run as it was delivered (e.g. an earlier tsf version's result). It must
  forecast the last validation window to be kept. The zero run scores it first (`zero/custom_baseline/`; for an
  earlier champion, whether it reproduces that task's score), the pool takes it, and its branch,
  `custom-baseline-branch`, improves a copy (`custom_baseline_branch/`): anything in it may change, the original
  stays as the bar. A result is accepted only if it beats it and the best simple baseline; RESULT.md shows the ladder
  simple baseline -> custom baseline -> best result. `--no-custom` turns its branch off; `--replace` changes it.
- When no result beats the best simple baseline and the custom baseline, champion/ is the better of those two (so
  `tsf forecast` delivers it), RESULT.md says NOT ACCEPTED: nothing better was found, and `tsf report` fails.

Error analysis (`tsf errors`, also after `tsf report` and in `tsf batch`): for each champion (each family's result,
the free and ensemble branches', the final one; settings.yaml `error_analysis` narrows them or turns it off) code runs
the [forecast-error-analysis](https://github.com/chekrizh/forecast-error-analysis) skill's report on its own
validation forecasts, checking that its score reproduces; an agent per champion (all at once) finds the zones where it errs and,
per zone, what the model does not know and three ways to give it; a summary agent sorts the zones into errors the
champions share and their own. `errors/ERRORS.md` is the report, `errors/hypotheses.json` the list of hypotheses.
The skill's version is pinned in `src/tsfactory/FEA_VERSION`.

`prep`, `train`, `batch` and `errors` take minutes to hours, so they return at once and run in the background (output in
`DIR/.tsf/<command>.log`): a closed terminal or an agent's command time limit does not stop them halfway. Add
`--foreground` to watch one in the terminal.

A Claude Code agent runs inside Claude Code's own sandbox: its commands run without asking, but they can write only
to its working copy of the task (and the temp folder), not to the shared environment, the model weights or anything
else; it reads them as before. A model whose weights are not cached yet is downloaded by the checks and the zero run,
not by the agent. The network stays open for
external data. That is why tsf works from a chat that checks permissions: AutoHelix starts the agent with
`--dangerously-skip-permissions`, which Claude Code does not grant to an agent started from such a chat. On Linux the
sandbox needs `bubblewrap` and `socat` (`tsf setup` warns when they are missing). A run whose agent is refused anyway
stops after that iteration, and `tsf status` and RESULT.md say so.

Options of `tsf init`: `-f FILE` (the request from a file instead of `-m`), `--agent claude-code|codex|opencode`,
`--model`, `--prep-model`, `--effort`, `--agent-timeout`, `--pipeline-timeout`.

Which model runs the agents: with Claude Code, every agent tsf starts runs on Sonnet (`claude-sonnet-5-5`) with
reasoning effort `high`, and the prep agent on Opus (`claude-opus-5-5`), whatever model your own session uses. Codex
and OpenCode use their own defaults. All of it is in one place, the task's settings.yaml `agents`: `default` for
every agent, then an entry for a role that differs, for example a free branch on Opus:

```yaml
agents:
  default: {model: claude-sonnet-5-5, effort: high}
  prep: {model: claude-opus-5-5}
  free-par: {model: claude-opus-5-5}
```

A role takes what its entry leaves out from `default`. `--model`, `--prep-model` and `--effort` write it at `tsf init`;
each run writes it into that role's `autohelix/<role>/config.yaml`, so an edit there by hand does not last. A task made
before 0.11.10 gets `agents` from its configs at its next `tsf prep` or `tsf train` (each config's model kept), and
effort `high`. Model weights go to the usual Hugging Face cache. `autohelix view` (from the shared
environment) shows the runs live.

## Not a production system

Failures are not hidden: a model that fails on part of the series counts as failed, with the reason and the share of
series.

Known limits:
- A task's own metric (`data/custom_metrics.py`) scores one series in one window, and tsf averages the series with
  equal weight. A metric over the whole forecast (pooled over series, weighted by volume or value) cannot be written
  yet; a per-series metric of any shape, an asymmetric cost included, can.

## Layout

- `src/tsfactory/cli.py`: the `tsf` command; `entry.py`: bare `tsf`; `skill.py` and `skills/tsfactory/`: the agent skill
- `src/tsfactory/recipe/`: the recipe kit (AutoHelix "Training a model", ml-recipe style): forecast.py and its
  stages (stages/), validate.py, metrics, zero run, stage gate, attempts table, pool and D-wabi-TSF, forecast on new data,
  the branch configs (*.tmpl), STRATEGY.md, MENU.md, tricks/ (one card per option), DARTS_REFERENCE.md, passport
  check, tests, lock files
- `src/tsfactory/prep/`: the data-preparation stage (PREP_TASK.md, check_prep.sh, the prep.py stub)
- `src/tsfactory/errors.py`, `errors_check.py`: the error-analysis step and its checks; `FEA_VERSION`: the skill's pin
- `src/tsfactory/CONTRACTS.md`: what the stages hand over
- `docs/pipeline-stages.md`: how a run and a recipe are built
- `docs/map.html`: the interactive map of the repository (generated with Interactive Map Builder)
- `tests/`: tests of the `tsf` command itself (`uv run --with pytest pytest tests`; with the kit's environment built
  by `tsf setup`, they run the kit's tests of the blends too)

In a task folder the kit sits in `kit/`; the top level holds what you read and own (REQUEST.md, PREP.md,
RESULT.md, raw/, prep.py, data/, recipes/, pool/, free_par/, champion/); the task's own README.md lists it.

## Versions

Releases are git tags `vX.Y.Z` with the same version in `pyproject.toml` (`tsf --version` prints it); CHANGELOG.md
says what changed. `install.sh` installs the latest tag; `TSF_SOURCE=git+https://github.com/chekrizh/TSFactory`
installs main instead.

## Licence

Apache-2.0 (LICENSE, NOTICE). Pretrained models are downloaded under their own licences; those that are
not permissive are off unless you allow them: THIRD_PARTY_MODELS.md.
