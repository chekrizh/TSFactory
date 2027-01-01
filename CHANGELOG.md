# Changelog

Versions are git tags `vX.Y.Z`; the same number is in `pyproject.toml`.

## 0.12.0 — Error analysis (2026-12-31)

- New step at the end of a run, error analysis: where each champion errs and what it may lack. `tsf report` starts
  it in the background (`--foreground` waits for it); `tsf batch` runs it after each report; `tsf errors DIR` runs it
  alone. It runs also when the report is NOT ACCEPTED (the report still fails). Output: `errors/ERRORS.md` (one
  line in RESULT.md points to it), `errors/hypotheses.json` (every hypothesis, with the champions it belongs to; the forms of an analysis
  that was not accepted too, each marked `not_accepted` with the reason; code checks the file) and
  `errors/<champion>/` (each champion's forecasts, the skill's report and its analyst's files).
- Champions: each family's result, the free branches' best accepted step, the ensemble branch's result and the final
  champion, without repeats, each on its own forecasts on the validation windows (never the task's output/pool.csv).
  The pool's and D-wabi-TSF's blends (the ensemble branch's start) now write their forecasts like any other result:
  kit/pool.py `pool/pool.pool.csv`, kit/dwabi_tsf.py `pool/dwabi_tsf.pool.csv`, in validate.py's pool.csv format, the
  rows their in-sample score is scored on (their other files unchanged, byte for byte). For a task trained before,
  `tsf errors` runs both scripts once more (they blend saved forecasts, no model runs) and keeps the new files only if
  every other file comes out the same; else that champion stops, and ERRORS.md says why. A simple baseline champion
  is validated once. settings.yaml
  `error_analysis: {champions: all}` (default), a list such as `{champions: [ensemble, trees]}`, or `false`.
- The skill is [forecast-error-analysis](https://github.com/chekrizh/forecast-error-analysis), pinned like AutoHelix:
  `src/tsfactory/FEA_VERSION` names its tag (v0.2.1) and the commit it names; `tsf setup` (or the first `tsf errors`)
  fetches exactly that commit by git into tsfactory's cache (a host that cannot be reached is said plainly). Updating
  it is one line and a release. The analyst's brief is the skill's own (docs/stage/ANALYST.md of that commit), filled
  in for the task.
- Per champion, code first recomputes the champion's score from its pool.csv with the factory's own scoring code
  (validate.py's averaging, window weights, 6 decimals); where the skill supports the metric, its report
  (fea_report.py, run with the history) checks it too. A score that does not reproduce stops that champion's
  analysis, and ERRORS.md says so. Then one analyst agent per champion
  (an AutoHelix run, `autohelix/error-analyst-<champion>/`; one after another,
  or at once with `--parallel`, as the branches) writes ANALYSIS.md, zones.csv
  and forms.json, which code checks (3 forms of 3 kinds per idea, the two null forms, oracle and not_checked_on on
  every form); a failed check gives the agent its text and one more turn, then the analysis is "not accepted" and the
  step goes on. A summary agent arranges the accepted zones into common errors and each champion's own; code checks
  that no zone is lost and builds ERRORS.md and hypotheses.json from that and the analysts' files: every number is
  copied, none computed by an agent. settings.yaml `agents` roles: `error-analyst`, `error-summary`.
- One of `tsf prep`, `tsf train`, `tsf report`, `tsf errors`, `tsf custom-baseline` at a time per task (the lock
  `tsf train` already took, .tsf/train.lock): another one refuses at once, naming the one that runs. A background
  job starts holding the lock and hands it to its job (and `tsf report` its own to the analysis it starts in the
  background), so no other command gets in between there; `tsf report --foreground` and `tsf batch` let go between
  the report and the analysis (a command that gets in then makes the analysis refuse; the report stands). RESULT.md's
  line of the step says `running` while it runs, then the result, or `failed (why)` with the previous analysis kept.
  A step that died half way (kill -9, out of memory, a restart): `tsf status` says so (without taking the lock), and
  the next command that takes the task lock (any of the five) puts its files back first, from the commit it began
  from; one killed after its last commit is left as it ended. `tsf batch`'s
  table says how each task's error analysis went.
- A `--foreground` run (prep, train, batch, errors) whose terminal closes (SIGHUP) stops as a `kill` does; one
  under `nohup` keeps running. The processes a stopped run started get SIGTERM, whatever signal stopped it.
- A step stopped by `kill` starts no new agent and puts the task back as a failed one does (pool/ and recipes/
  included); a second `kill` meanwhile changes nothing. The analysts' and the summary agent's shells cannot open any
  forecast.py, forecast_new.py, validate.py or zero_run.py of the task (a sandbox rule; their file tools still read
  them), nor git's objects; the step edits no model script. The analysts need Claude Code (its sandbox is the guard); another agent is refused plainly. A champion
  name in settings.yaml that is no champion is refused, the zone name NULL is reserved for the null forms, and the
  skill's cache folder names its commit. A blend's pool.csv holds only the columns it blended (no member's quantiles
  beside a blended point forecast). The step commits only its own files.
- Nothing that `tsf report` writes changes (RESULT.md gets one line at its end, its bytes kept). Nothing to analyse is
  said before the step goes to the background; a step that fails half way leaves the previous analysis and RESULT.md
  as they were. The analysts run no model (kit/forecast.py, validate.py, zero_run.py, forecast_new.py refuse to start
  under them) and cannot read the other champions' folders.

## 0.11.12 — AutoARIMA with copied known columns (2026-12-31)

- Known columns that on a series' history are a linear combination of others (a closed day and a planned closed
  day, equal there): statsforecast's AutoARIMA refused the series (`xreg is rank deficient`), which lost the model on
  the whole run, and its ARIMA fitted unidentified coefficients whose explosive forecast the guard replaced with the
  fallback. forecast.py now fits these two models on each series without such a column; of columns equal on the
  history it keeps the one with the more exact future (`known_dynamic_kind`: deterministic, then forecast, then
  `as_of`), then the task's order. A constant column stays (statsforecast drops it itself). Every other model is fitted
  as before, its forecasts byte-identical (ice cream, 14 models, with and without copied columns).

## 0.11.11 — Local models on every series (2026-12-30)

- AutoCES on a constant series: statsforecast fits it as Naive and returns that model from `fit`; Darts'
  `StatsForecastModel` dropped it and predicted with the unfitted AutoCES (`'AutoCES' object has no attribute
  'model_'`), which lost the forecast of every series of the run. forecast.py now has Darts predict with the model
  `fit` returned; on any other series `fit` returns the model itself and nothing changes.
- Theta and FourTheta on a series with a zero or negative value: Darts' default multiplicative seasonality refuses it,
  which lost the run's every forecast. Such a series takes the additive mode (as statsforecast's Theta and Darts' own
  FourTheta search do) unless the recipe sets `season_mode`; every other series keeps the multiplicative one.
- Forecasts of series that worked before are byte-identical (ice cream, 11 models).

## 0.11.10 — Agents set in one place (2026-12-30)

- Every agent tsf starts (prep, the family branches, the free branches, the ensemble branch) takes its model and
  reasoning effort from one place, settings.yaml `agents`: `default`, then an entry per role that differs (for
  example `free-par: {model: claude-opus-5-5}`); a role takes what its entry leaves out from `default`. Before, the
  model was written into each config at `tsf init`, and the free and ensemble branches copied a family's.
- Claude Code agents now run with reasoning effort `high` by default (before: the CLI's own default). Models are as
  before: Sonnet for the agents, Opus for prep. `tsf init --effort` sets another effort; `--model` and `--prep-model`
  now write settings.yaml `agents`. Codex and OpenCode keep their own defaults.
- Each AutoHelix run writes the role's model and effort from settings.yaml into its `autohelix/<role>/config.yaml`
  (committed), so a change there reaches a task made earlier; a hand edit of the config's model does not last.
- A task made before 0.11.10 gets `agents` once, at its next `tsf prep` or `tsf train`, from its configs: the first
  family's model as `default`, an entry for each role whose model differs (a hand-changed one kept), effort `high`.
- The README says which models and effort run the agents by default, and how to change them.

## 0.11.9 — Known columns: what arrives on the horizon (2026-12-30)

- The prep stage now finds out, for each known column, what will exist for the horizon's dates at forecast time and
  who supplies it, and writes one PREP.md line per column ("- known `temperature`: on the horizon: ...; from: ...;
  kind: forecast; source: naive"). `tsf prep` (and kit/check_prep.sh) runs `check_passport.py --prep`, which
  requires that line for every known column and its agreement with task.json's known_dynamic_kind and
  known_forecast_source. Without `--prep` (training, a forecast on new data) the passport check is unchanged.
- With nobody to ask, a quantity someone forecasts (weather, a plan, a forward price) is kind forecast, source naive;
  actual only when the person or the request says the real future arrives with each forecast. The default for a
  forecast column on validation is unchanged: its seasonal-naive forecast from the cut. The kit's docstring no longer
  gives a weather forecast as an as_of example.
- `tsf status` and the hand-off say, per known column, what each validation window gets for its horizon.
- Empty future values that would stop `tsf forecast` (forecast_new.py) are now an error at prep already: one shared
  rule (forecast_new.empty_future) in both places, with the same verdicts as before.
- settings.yaml `known_bounds` (default false): the zero run's second score of its best model with the other bound of
  the forecast columns' future (actual if the source is naive, else naive) runs only when it is true; before, it ran
  on every task with forecast columns (one more validation run). The choice never depended on it.

## 0.11.8 — A stopped zero run keeps its table (2026-12-29)

- A family's zero run stopped part way (Ctrl-C, a killed `tsf train`) no longer leaves nothing behind its finished
  models: after each model, zero/<family>/progress.json (the rows so far, done k of n zero_models.yaml entries) and
  RESULTS.md marked "In progress: k of n models done". The family is done only when all n are: results.json is still
  written last, so a partial family gets no best model and no branch, gives the pool and D-wabi no members, and a
  restart runs every model again, as before. `tsf status` says how far it got ("zero run not done (2 of 5 models
  done)"). A complete run writes the same files as before; progress.json is removed when results.json is written.

## 0.11.7 — Short history for zero-shot models (2026-12-29)

- A foundation model is not trained on the task, so a series needs only the model's shortest context
  (darts' min_input_chunk_length), not darts' min_train_series_length (context + horizon, which is for training).
  Trained models keep the old rule. Before, a series of 29 weekly points with horizon 13 fell back to seasonal naive
  for all 12 foundation models (Chronos-2 needs 16 + 13); now none does (recipe/test_forecast.py).

## 0.11.6 — SQL metric (2026-12-28)

- SQL, fev's scaled quantile loss (mean over steps and levels of 2|(y - f_q)((y <= f_q) - q)|, scaled by the series'
  seasonal error like MASE), is a task metric next to WQL. Both are quantile metrics (metrics.QUANTILE_METRICS): they need
  quantile_levels in task.json (the passport check and metrics stop otherwise), validate.py scores the quantile columns,
  the pool combines them. Checked against fev's own SQL on a small example (recipe/test_metrics.py).
- Trees and statistical models still emit a point, so their quantiles are that point repeated.

## 0.11.5 — Chronos-3 on GPU (2026-12-27)

- Chronos-3 runs on Apple's GPU (mps): its one in-forward float64 step (an observation count in chronos3
  text_layers.py context_scale_features) runs in float32 there, applied only if that function's source hash matches,
  else loading fails naming the file; the model is built under a CPU default device (its float64 buffer setup), weights
  on mps. 32 series x 8192 points, horizon 168, through Chronos3Model: 54 s CPU (2 threads) -> 22 s mps, max abs diff 2.4e-4.

## 0.11.4 — ci-proto 0.4.1 (2026-12-27)

- ci-proto: continuousintelligence 0.3.0 -> 0.4.1, its fused Mamba-3 CPU kernel on macOS arm64 (needs the Xcode
  Command Line Tools, else the PyTorch path as before): one Rohlik window 185 s -> 70 s on 2 threads, MASE 1.2088 ->
  1.2060, forecasts within 0.3% (bfloat16), the same on a second run. Same dependencies; the Linux lock resolves the same.

## 0.11.3 — TimesFM flip (2026-12-24)

- `model.flip` (zero-shot foundation models; the zero run sets it for TimesFM-2.5): forecast.py also forecasts the
  negated target and takes (f(x) - f(-x)) / 2, each quantile level k paired with the flipped forecast's level 1 - k, as
  Google's timesfm does by default and Darts does not (MASE 0.214/0.195 against 0.244/0.215 on two hourly tasks).

## 0.11.2 — Model calls (2026-12-23)

- Zero run: a foundation model's context cap is its own stated limit (TimesFM-3 15360, Chronos-3 and Simons 32768, the
  ladder then 8192 -> 4096 -> 2048 -> 512), 8192 only where none is stated; TimesFM-2.5 uses its short head
  (output_chunk_length at most 128, Darts steps 128 at a time past it), its long head only when the task wants
  quantiles and the horizon is over 128 (Darts gives the head's quantiles only in one pass); PatchTST-FM's output_chunk_length is rounded
  up to whole patches of 16 (`patch` in kit/zero_models.yaml, the context shrinks by as much) and the forecast is cut
  to the horizon.

## 0.11.1 — Context cost (2026-12-23)

- foundation_context auto: a long context that costs more than `foundation_context_cost` times 512 now still passes
  when it is at most `foundation_context_cheap_seconds` (new, 60) longer on one window; one that is too expensive steps
  down 8192 -> 4096 -> 2048 before 512, and the one-window probe is measured again only near the limit.

## 0.11.0 — Long context (2026-12-22)

- Pretrained (foundation) models see as much history as they take and the longest series has, up to 8192 points,
  instead of 512 for all: the zero run sets each model's context to the least of its own limit (now `context` in
  kit/zero_models.yaml, from its weights' config: Chronos-2 8192, TimesFM-2.5 16384 with the horizon, TimesFM-3 15360,
  TiRex-2 2048, PatchTST-FM 8192 with the horizon, Chronos-3 and Simons 32768; none stated for T0, Toto-2, iAmTime,
  ci-proto, Timestral), 8192 (the longest tested) and the longest series. A model that fails at a length (refused,
  out of memory) steps down 8192 -> 4096 -> 2048 -> 512, on one window first and again if the full run fails. Where one
  window with the long context takes more than `foundation_context_cost` (4) times as long as with 512 on this machine,
  the model keeps 512. zero/foundation/RESULTS.md, results.json and RESULT.md say each model's context and why. Tasks
  whose series are at most 512 points long get byte-identical recipes and forecasts.
- settings.yaml `foundation_context` (`tsf train --foundation-context`): auto (the default, above), long (no cost limit,
  up to the model's own limit), short (512, as 0.10 and earlier), choose (512 and the long context on every validation
  window, the better score keeps the model's name; sound only when the validation scores as the forecast is judged).
- The foundation branch's agent may set the context up to the model's limit (kit/MENU.md); the skill's starting
  questions say what 512 points are in the task's units and offer long or short.
- On a synthetic hourly task (3 series of 3000 points, 3 windows) the long context scored 2-5% lower MASE than 512 for
  Chronos-2, TimesFM-2.5 and TiRex-2; the two one-window probes added about 20 seconds per model.

## 0.10.2 — Missing actuals in D-wabi-TSF (2026-12-18)

- kit/dwabi_tsf.py runs when a validation window has rows without an actual (weeks with no observation): those rows
  weigh nothing in the share fit and its leave-one-window-out refits, as `metrics.series_error` and kit/pool.py leave
  them out of the scores, and a series' weight is its metric over its known rows. Before, one missing actual made the
  window's loss NaN and the fit stopped with an IndexError, so no `recipes/dwabi_tsf.yaml` was written. Tasks without
  missing actuals get byte-identical shares and scores.

## 0.10.1 — One value in tune (2026-12-18)

- `tune.space` takes a single value written without a list, as `model.params.trend: null` or `damped: false`: it is a
  grid of that one value. Before, the forecast stopped with a TypeError (grid; ExponentialSmoothing's `trend: null`)
  or an AttributeError (optuna), and a string such as `additive` was split into letters. Lists, and optuna's
  `{low, high}` ranges, are searched as before.

## 0.10.0 — New foundation models (2026-12-18)

- New pretrained models in the zero run, through their own packages (kit/foundation_models.py): Chronos-3, Toto-2,
  iAmTime, ci-proto, Simons; Timestral and TimesFM-3 too, off unless `--allow-noncommercial` (non-commercial weights).
  On a Mac, Chronos-3, Timestral, ci-proto and Simons run on the CPU (no float64 on Apple's GPU) and take no GPU slot.
- D-wabi becomes D-wabi-TSF (kit/dwabi_tsf.py, recipes/dwabi_tsf.yaml, pool/dwabi_tsf.json): D-wabi's weighted-median
  rule over our roster of seven whose weights are all free for commercial use: T0, ci-proto, Simons, TiRex-2,
  TimesFM-2.5, Chronos-3, Toto-2. On 4 fev-bench tasks its test MASE is 10.8% below D-wabi's roster (geometric mean),
  lower on each task.
- Validation windows run side by side by default, sized from the machine: the first window alone, then as many at
  once as half the cores and half the free memory hold at that window's peak (settings.yaml `parallel_windows` or
  TSF_PARALLEL_WINDOWS fixes the number).
- kit/forecast.py exits when the process that started it dies, so a crashed caller leaves no forecasts running.

## 0.9.11 — Lock by architecture (2026-12-18)

- `tsf setup` (and any command that builds the shared environment) checks the machine against the lock before
  building. The Mac lock is for arm64 only. On an x86_64 Python on a Mac it now stops at once with what to do (issue #1):
  under Rosetta on Apple Silicon (an x86_64 uv or Homebrew), how to reinstall tsf on an arm64 uv and Python; on an
  Intel Mac, that tsf has no lock for it. Both mention TSF_LOCK. Before, uv failed after a while with a resolver error
  about numba. TSF_LOCK still overrides the check, an environment already built is used as it is, and Linux is
  unchanged.

## 0.9.10 — Forecast as validated (2026-12-18)

- `tsf forecast` (kit/forecast_new.py) accepts empty cells in a known column's future when that column has empty
  cells in the history too: validation hands forecast.py such windows as they are and forecast.py fills them
  (`series.fill`, the column's median), so the recipe was chosen on exactly that kind of input. It prints a note
  with the columns and the number of cells. Before, it refused them ("supply them in the raw files"), so a recipe
  validated on a promo column that is sometimes unknown could not forecast new data of the same shape (issue #3).
- Still refused, as before: empty future cells in a column never empty in the history (likely an accident, e.g. a
  broken join) and in estimate columns (`as_of`, `forecast`: validation replaces them, so it never saw such gaps).

## 0.9.9 — Stop takes its children (2026-12-17)

- Stopping a run with `kill <pid>` (the pid `tsf status` shows) stops what it started too. Before, only the tsf
  process ended: its zero run went on training models (validate.py, forecast.py) and kept the cores busy. Now
  `tsf train`, `tsf prep` and `tsf batch` pass the signal to every process they started, at any depth, and kill those
  still there 10 s later; `tsf status` still says STOPPED. A `kill -9` of the run cannot be caught and leaves them
  as before.

## 0.9.8 — Notes from a subfolder (2026-12-17)

- A Claude Code agent whose shell went into a subfolder of its working copy (`cd features`) can still write files at
  the copy's root, its own notes (`.autohelix-iteration/notes`) and `commit_summary.txt` included. Before, the only
  edit rule was `Edit(./**)`, which Claude Code resolves against the shell's current folder: those writes were refused
  and the branch stopped as "agent was denied permissions" (issue #14). The settings `tsf init` writes now also allow
  edits by the absolute path of this task's agent copies; files outside them stay refused. Tasks made before keep
  their old configs.

## 0.9.7 — Early windows for neural models (2026-12-17)

- A validation window where no series is as long as the model needs (input_chunk_length + output_chunk_length of a
  neural net, e.g. DLinear with 60 months of input on the oldest windows of a 16-year monthly task) gives every series
  the fallback (seasonal naive) forecast, as the trees do. Before, the target steps (the Scaler the zero run gives
  neural models) ran on an empty training list, Darts raised IndexError and the model got no score at all.
## 0.9.6 — Branch start without a race (2026-12-17)

- `tsf train` after `--zero-only` (every zero run already done): a branch starts only once the free branches' folders
  and configs are committed. custom-baseline-branch used to start first, and the free-par commit landed while
  AutoHelix was still setting the run up, so the run stopped at once with "Baseline checkout moved since this run
  started" and 0 iterations. A branch ready during the zero runs still starts before the next zero run computes.
## 0.9.5 — Near tie in the zero run (2026-12-17)

- Zero run: when the family's leaders are within 5% of the best score (at most 3), RESULTS.md and results.json
  (`near_tie`) give them places and say their order is within noise, so the branch's agent knows a runner-up is as
  fair a start (one may be easier to improve); STRATEGY.md points to it. On fev tasks two models less than 5% apart
  get the same winner from the last 5 and the last 13 windows only 60-70% of the time.
- `tsf train --zero-only` exits 1 and names the families whose zero run scored no model (it exited 0 even then).

## 0.9.4 — Foundation-model quantiles in one pass (2026-12-17)

- A foundation model with QuantileRegression predicts its quantiles in one forward pass
  (predict_likelihood_parameters); they become 201 deterministic samples at equal probability steps (linear between its
  levels, held at the outer ones), so the median point, ensemble quantiles, guard and post steps work as before.
  Sampling repeated the forward pass once per sample. fev Chronos-2: epf_de, 20 windows 397 -> 127 s, WQL
  0.2803 -> 0.2784; favorita, 205 -> 7.6 s per window.
- On a task that scores quantiles (quantile_levels in task.json) the zero run asks each foundation model for its own
  pretrained levels (zero_models.yaml `quantiles`). Before, they gave no spread: every quantile column equalled the
  point, so WQL equalled WAPE. epf_de: Chronos-2 WQL 0.336 -> 0.278, TiRex-2 0.292 -> 0.238, TimesFM-2.5
  0.640 -> 0.545; point forecasts unchanged.
- README: git 2.41+ recommended (AutoHelix's --attr-source protection; Debian 12 ships 2.39).

## 0.9.3 — A zero baseline (2026-12-17)

- A sixth simple baseline, zero (0 at every step). On intermittent series (mostly zero sales) the MAE-based metrics
  (MASE, MAE, WAPE) reward it, since their optimum is the median, often 0 there; as a bar it keeps a near-zero
  forecast from passing as a result, and when nothing beats it RESULT.md says so. Measured on m5 (3000 random series,
  3 windows of 14 days): under MASE zeros beat every model tried (1.104 against 1.136 for the best), under RMSSE they
  come last (0.964 against 0.771); a second check over 12 windows across a year: zeros win MASE in 11 of them.
  On ordinary series it is far behind (two monthly sales series: MASE 13.5 against 1.58 for seasonal naive).

## 0.9.2 — CatBoost fewer known-column lags (2026-12-16)

- CatBoost gets fewer known-column lags (its training time grows with their number; other models keep every lag):
  the window around each step's own day and one season before it stay in full, the days from the forecast date up to
  that at doubling gaps. Target and past-column lags stay in full; lag lists a recipe writes are kept. On fev: gfc17
  0.649 -> 0.650 with CatBoost training ~4x faster; favorita and rohlik within noise; a horizon of one season unchanged.

## 0.9.1 — Linux agents on all cores (2026-12-16)

- Checked on Linux (Ubuntu 24.04 in Docker, x86_64 and arm64): install, `tsf setup` (the Linux lock), the bwrap/socat
  warning, Claude Code's sandbox, and a statistical zero run.
- `JOBLIB_MULTIPROCESSING=0` goes into the agents' sandbox settings on macOS only. It works around the macOS sandbox,
  which refuses joblib's worker processes; Linux's sandbox (bubblewrap) runs them, and with the flag joblib ran an
  agent's own tries there in one process (LightGBM's own threads were not affected). Scoring was never affected. Tasks made before keep the flag in their configs: `tsf init`
  writes it.
- The sandbox settings no longer carry a `Write(./**)` rule: Claude Code ignores Write rules (Edit covers them) and
  warned at every agent start.

## 0.9.0 — Custom baseline (2026-12-16)

- `tsf custom-baseline DIR SRC [--note ...] [--replace]`: an existing solution as the task's custom baseline,
  `custom_baseline/`: a folder whose `forecast.py` follows the free branch's contract, or an earlier task folder (its
  `champion/` with that task's own `kit/`, run as it was delivered; e.g. a run of an older tsf version). Kept only if
  it forecasts the last validation window; `SOURCE.md` says where it came from.
- The zero run scores it first, on the same validation windows (`zero/custom_baseline/`), and for an earlier task's
  champion says whether it reproduces that task's score (only comparable on the same windows and metric). The pool
  takes it as a member.
- Its branch, `custom-baseline-branch`, a free branch, starts from a copy (`custom_baseline_branch/`) right after its
  zero run; `custom_baseline/` is never edited. `--no-custom` turns the branch off; `--family` runs none.
- A result is accepted only if it beats the best simple baseline and the custom baseline. The report has a custom
  baseline row and the ladder simple baseline -> custom baseline -> best result.
- NOT ACCEPTED now delivers the honest answer: champion/ is the better of the best simple baseline (its forecast,
  `kit/baseline_forecast.py`) and the custom baseline, so `tsf forecast` and `tsf reproduce` use it; RESULT.md says
  nothing better was found and names the best result; `tsf report` still fails. score.json: `accepted`,
  `custom_baseline`, `best_result`.
- The simple baselines moved to `kit/baselines.py` (validate.py imports them); tasks made before keep their kit.

## 0.8.1 — Validation windows checked (2026-12-16)

- The passport check reads the task's settings.yaml: a fresh prep output lies outside the task, so `tsf prep`, the
  prep check and `tsf forecast` checked the default windows, not the task's.
- `tsf train` checks the windows every result is scored on before the zero runs (settings.yaml validation may change
  after prep); a task whose kit predates 0.8.1 skips it.
- An own window function (`scheme: function`) is held to the built-in schemes' limits: windows inside the history,
  no repeated cut, weights 0 or more and not all 0, no excluded period touched, a series of median length keeps
  max(2h+1, 10) points before the first cut. Refused with the reason.
- validate.py with windows side by side prints both the windows' summed forecast.py time and the clock time
  (valid_results.json `forecast_seconds_clock`); the zero run's RESULTS.md column is "minutes (clock)".

## 0.8.0 — Forecast columns (2026-12-16)

- Known columns of a third kind, `forecast` (`known_dynamic_kind`): the history holds what happened, the horizon only
  someone's forecast of it (weather, a plan, a forward price). `deterministic` and `as_of` are unchanged.
- Where a forecast column's future comes from in validation is the passport's `known_forecast_source` per column:
  `naive` (default: its seasonal repeat from the cut, the lower bound), `archive` (its past forecasts from
  vintages.csv, the latest issue at each cut) or `actual` (the real future: the person's explicit choice, e.g. a
  benchmark that gives it; the reports say such scores are optimistic). The inner checks do the same.
- The zero run chooses on the task's source and also reports its best model with the other bound
  (`TSF_KNOWN_FUTURE`); RESULTS.md and the report show both. PREP_TASK asks the person which source applies.
- check_passport accepts `forecast` and `known_forecast_source`; CONTRACTS explains the three kinds (weather is
  `forecast`). Tasks without `forecast` columns are unchanged (favorita: statistical and LightGBM byte-identical).

## 0.7.0 — Agent reads its own folder (2026-12-16)

- An agent reads only its own copy of the task, the shared environment (and uv's Python), the model caches, this
  task's AutoHelix run folders (the summary agent reads them) and the task's git objects (its copy's git borrows
  them). Both its file tools (`permissions.blockReadsOutsideWorkingDirectories`, `additionalDirectories`) and its
  sandboxed shell (`sandbox.filesystem.denyRead` of the home folder, `allowRead` of those) are held to it.
- Credentials are denied in the sandbox wherever they are on the machine: `~/.ssh`, `~/.aws`, `~/.config/gh`, Kaggle,
  OpenRouter, `~/.claude` and others (files), and token variables (`ANTHROPIC_API_KEY`, `GH_TOKEN`, `HF_TOKEN`, ...).
- No sandbox on the machine: Claude Code refuses to start the agent (`sandbox.failIfUnavailable`), never runs it
  unconfined. git in the sandbox skips the person's global config. The network is unchanged (open).
- Checked with a probe agent (before: keys, other tasks and other files readable; after: refused; its own folder, the
  environment and `import darts` work) and an end-to-end ice cream run (prep, zero runs, four branches, ensemble,
  summaries, report).
- Reads the copies folder AutoHelix names (autohelix runs.project_key): a test checks it against AutoHelix itself.

## 0.6.1 (2026-12-15)

- Known future covariates are held the horizon plus the longest own-end gap of the window past it, not one horizon:
  a global model forecasts every series as far as the one that ends earliest, and a series ending more than a horizon
  before the cut made every model with known covariates fail on the window. Tasks whose series all end at the cut are
  unchanged (favorita: every forecast file identical).
- README names a known limit: a task's own metric is per series; one over the whole forecast is not possible yet.

## 0.6.0 — Parallel validation windows (2026-12-15)

- Validation windows side by side: `parallel_windows` in settings.yaml (or `$TSF_PARALLEL_WINDOWS`; default 1, one
  after another as before). validate.py runs up to that many forecast.py at once, each with its share of the cores
  (`cores`, or all, divided by it; `$TSF_CORES`), shows and scores them in date order; a failed window stops the
  others. The checks, the zero run, the champion and the agent's tries (the `score` tool) all use it.
- On favorita (13 windows, a free 10-core Mac): statistical 265 s -> 148 s (2 at once) -> 107 s (4); LightGBM 167 ->
  102 -> 94 s; LightGBM by step groups 607 -> 358 -> 244 s; scores and every forecast file identical.
- A torch model on the CPU depends on its thread count: with a smaller core share its numbers move slightly (TiDE,
  3 windows: 0.6700 on 10 cores, 0.6523 on 5, the same with one window at a time on 5 cores). The windows side by
  side change nothing else.

## 0.5.0 — Known days aligned (2026-12-15)

- Known columns on their own day: in a lag model (LightGBM, XGBoost, CatBoost, RandomForest, LinearRegression) the
  recipe's `lags_future_covariates` is a window of days around the day each step forecasts; forecast.py turns it into
  Darts' lags. Before, Darts read them up to a horizon early: a holiday counted on the wrong day.
- `model.horizon_models`: `one` (one model for the whole horizon) or `groups` (one model per group of steps 1, 2-3,
  4-7, ...). The trees zero run runs its first lag model both ways on the validation windows; the lower score picks
  the way for the family's lag models (RESULTS.md says which); a branch keeps it.
- Tree scores may change on any task: calendar features go through the same window, and the step-groups way sees
  fresher target history; the other families are unchanged.
- Known cost: CatBoost is much slower with the wider window (validation of its zero-run model: Nordic electricity
  1.2 -> 30.8 min, FRED 1.1 -> 23.9 min); a later patch version thins the far days.

## 0.4.0 — Validation windows as a setting (2026-12-15)

- Where the validation windows lie is one setting, `validation` in the task's settings.yaml, read by one module
  (`kit/validation_windows.py`): the checks after each iteration, the zero run, the champion and the pool's weights
  use `checks`; the agent's own tries (the `score` tool, `validate.py --inner`) use `agent`. Schemes: the last
  windows, spread over the last year, every window the history allows, or a function of the task's own; optional
  step, weights (equal or decaying) and dates to leave out. `python kit/validation_windows.py` prints both sets.
- New default: the checks judge on the last 13 windows (before: AutoGluon's 5/3/2 by the number of series); on 12
  fev tasks they ordered models as their future did more often. The agent keeps AutoGluon's few windows for its
  tries, now the last ones of the same 13. A check costs more time than before (13 windows instead of 2 to 5).
  The old behaviour: `validation: {checks: {scheme: last, windows: auto}, agent: {scheme: before_checks}}`.
- `tsf train` writes the version into its log, so a result says what made it.

## 0.3.1 — Baselines visible (2026-12-15)

- A fifth simple baseline, the moving average: the mean of the last season (with no season, of the last horizon),
  which evens out the weekly or yearly pattern. Like the other four (last value, seasonal naive, drift, mean) it is
  scored on the same validation windows as every model and costs no training.
- RESULT.md's table shows how far each result is below the best simple baseline, and the baseline as its own row:
  the bar every result must beat, never the champion. `tsf status` names it too. Scores and forecasts are unchanged.

## 0.3.0 — Fast agent tries (2026-12-15)

Each version on `stage` has a short name; `tsf --version` and `tsf`'s start screen show it.


- The agents' tries run outside their sandbox. A Claude Code agent scores a recipe or a free folder with the `score`
  tool (MCP server `kit/score_server.py`, started by Claude Code outside the sandbox) instead of running
  `kit/validate.py` in its shell, where the sandbox allows no worker processes and no GPU; `validate.py` refuses to
  run in the agent's shell and names the tool. On favorita a foundation try took 8 s per window, against 61 s in the
  sandbox, with the same scores (the same recipe through the tool and through the shell gives identical numbers and
  byte-identical forecasts).
- Every try has a deadline the agent sets (`deadline_s`, required); each answer lists the run's earlier tries with
  their times. A try stopped at its deadline is told what it used: seconds, CPU time, GPU load, whether it waited for
  the GPU. Nothing is scored for it.
- GPU turns: a neural or foundation model takes one of `TSF_GPU_SLOTS` (default 1) machine-wide slots while it fits
  and forecasts on MPS or CUDA, so two tries, or a try and a zero run, no longer fight over one GPU; trees and
  statistics never wait.
- Claude Code agents write only to their working copy (no extra sandbox write paths; file tools limited to `./**`),
  except AutoHelix's run summary draft; they start with `--strict-mcp-config`, so the person's own MCP servers stay
  out.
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
