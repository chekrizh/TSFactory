---
name: tsfactory
description: "Forecasts time series with TSFactory (`tsf`): turns raw data files and a short request ('use TSFactory to forecast X', 'сделай прогноз через tsf', 'обучи задачи в forecast/') into a prepared forecasting task, asks the task, horizon, machine load and stop condition, hands off a training command with its limits and the models left off (slow, non-commercial), trains when asked (one task or a batch), and explains results (champion, score against baselines, licence of its weights). Not for deploying or scheduling forecasts, general forecasting advice without tsf, reviewing ML designs, or spreadsheets and charts."
---

# TSFactory

TSFactory turns raw time-series files and a short request into a champion
forecasting recipe with a report. One task is one folder, its own git
repository. A preparation agent writes `prep.py` and the task passport, a zero
run tries every model of each family (foundation, trees, neural, statistical)
with defaults, then one agent branch per family improves its recipe on
validation windows. Each agent step is an AutoHelix run. What the user takes
away: `champion/` (recipe, `forecast.py`, score), `prep.py` with `PREP.md`,
`RESULT.md`, and `tsf reproduce`, which reruns the champion's validation and
must give the same score. [task folder](references/task-folder.md) has the
layout and how to tell a task's state.

TSFactory stops at the champion: it finds the recipe, it does not deploy or
schedule it. For a forecast on fresh data there is `tsf forecast`; wiring that
into a schedule is the user's own job.

Use the `tsf` the session's first prompt names, else the one on `PATH`. The
usage below is a summary; `tsf <command> --help` is the reference. The README
path in the first prompt has install and usage notes.

## How the work goes

The user says what to forecast and decides how much to spend; the agent does
everything in between. Modelling choices (metric, validation windows,
seasonality) have defaults in the preparation stage, and every decision is
written to `PREP.md` with where it came from, so the user doesn't need to answer
questions about models or validation to get a sound first result. They can
change a default after reading why it was chosen.

Preparing a task (`tsf init`, `tsf prep`) is part of setting it up: the user
needs the passport to decide whether training is worth its cost. Training
(`tsf train`) runs agents across the model families and is the expensive step, so it
starts when the user asks for it.

## Starting a session

Look before asking: the README, the data files and any task folders (the first
prompt may list them). `tsf status DIR` shows one task's state and scores
without changing anything.

Then a short message the user can react to:

- With tasks: what isn't obvious from the list. A finished task's champion and
  score against the baselines; a task whose training failed and why; a task
  prepared but not trained. Then what could come next, with two or three options.
- Without tasks: what data you found (files, how many series, frequency at a
  glance) and two or three things it could forecast, so the user can pick one.

## Setting up a task

### Understand the data and the request

Get a first picture from the files: what is to be forecast, how many series,
the frequency, which other columns or files could help. The preparation agent
reads only the raw files and the request, so whatever the user tells you about
the data has to end up in the request.

### The starting questions

Ask once, in one message, before `tsf init`, the three things only the user can
decide, each with the default you will use if they don't say:

1. **The task and the horizon**: what to forecast and how far ahead (a business
   decision; prep has no default for the horizon). Offer your best guess from
   the files so the user can just confirm.
2. **How much of the machine** training may take: all CPU cores (the default),
   a number of cores (`--cores N`, per model), and whether the family branches
   run one after another (the default) or at once (`--parallel`: faster, but
   each branch takes its cores, so the machine is busy for everything else).
3. **When to stop**: by default each family's branch runs 10 iterations, with no
   money or time cap. The user may instead give iterations (`-n`), money per
   family's run (`--cost`), wall clock per run (`--time`), a validation score to
   reach (`--target-score`), or several (whichever comes first). With only
   `--time` or `--cost` there is no iteration cap ("run it overnight").

In the same message, below the questions, say what will happen unless the user
says otherwise, so nothing needs remembering:

- the families and how many models the zero run tries (count
  `kit/zero_models.yaml` after `tsf init`, or the packaged one before);
- slow models are off: every neural model and RandomForest (marked
  `slow` in `kit/zero_models.yaml`); `--allow-slow` turns them on (the neural
  family then runs too);
- pretrained models whose weights are not under a permissive licence (such as
  TimesFM-3) are off, because a forecast made with them may not be usable
  commercially; `--allow-noncommercial` turns them on, only when the user says
  their use is non-commercial;
- `--exclude MODEL` leaves out any other model by name;
- a free branch, free-par, runs too (no model family, no recipe menu; the
  agent may write its own forecasting code in the task's `free_par/`): beside
  the family branches, with as many iterations as a family; `--no-free` turns
  it off. It may use outside data known before the history ends; RESULT.md lists any web
  address in their code for the user to check;
- after the pool, an ensemble branch improves the better blend (the pool or
  D-wabi's median of the pretrained models): same iterations, no new models;
  `--no-ensemble` turns it off;
- the iterations are run by this session's agent CLI with its default model
  (Claude Code: Sonnet for the branches, Opus for prep); Codex (`codex`) or
  OpenCode (`opencode`, also with a local model) can run them instead
  (`tsf init --agent`, `--model`).

Ask about anything else only if the files can't answer it and it changes the
task: the country if public holidays matter and it isn't evident, or what an
unclear column means. When the user answers only part, go on with the defaults
for the rest and say which you used.

### Prepare

1. `tsf init DIR RAW... -m "request"`: copies the raw files into `DIR/raw/`
   unchanged (so a result can be traced back to its input), writes the request,
   the kit (in `kit/`) and the AutoHelix configs, and makes the folder its own git
   repository (AutoHelix commits every iteration there, keeping the user's
   repository clean). Put the request in the user's terms plus what you learned:
   target, horizon, what the other files are. Pass `--agent` for the CLI this
   session runs in, since the user is logged in to it.
2. `tsf prep DIR`: the preparation agent writes `prep.py` and `PREP.md`, then
   `prep.py` builds `data/` and the passport is checked against the data. The
   first `prep` or `train` on a machine builds the shared environment (about 5
   minutes and 2 GB on a Mac, up to 45 minutes and 7 GB on Linux, where it
   includes PyTorch's CUDA libraries); say so before it starts so a long wait
   isn't a surprise.
   `prep`, `train` and `batch` return at once and run in the background, because
   they take minutes to hours and a shell tool's time limit would kill them
   halfway. `tsf status DIR` says whether one is running, finished or stopped,
   with its log; check it every few minutes rather than in a tight loop, and
   don't start the command again while it runs (tsf refuses anyway).
   Running them from this chat is fine: tsf starts each Claude Code agent in
   Claude Code's sandbox (writes only in its copy of the task and the caches,
   network open), so your session's permission checks don't refuse it. If
   `tsf status` says an agent was denied permissions, the run has stopped:
   tell the user (on Linux, bubblewrap and socat must be installed).

### Explain the passport

Read `data/task.json` and `PREP.md` and tell the user in a few lines what the
task now is: target, horizon, frequency, metric, validation windows, and what
was assumed, each with the reason `PREP.md` gives. Pass on its "Questions for
the person". When the user answers, `tsf prep DIR --redo -m "the answers"`
adds them to the request and runs the preparation agent again; it keeps the
earlier decisions the answers don't change. The answers are the user's: don't
fill them in with your own guesses, because a guess run through `--redo` reads
later as something the user decided. Explain the new passport the same way, so
the user sees what the answers changed, and end with the hand-off below: the
task is now ready to train.

### Hand off

End with the training command, every flag written out, and what it limits:
the flags from the starting answers, the models that stay off and how to turn
them on. `--cost` and `--time` apply to each run (runs = families + the free
branch + the ensemble branch), so the total money is up to the number of runs
times `--cost`; say that total. For example:

> `tsf train forecast/sales -n 10 --cost 3`: the zero run, then three family
> branches (neural is off: all its models are slow) and free-par of up to 10
> iterations and $3 each, then the pool and the ensemble branch (also $3), so at
> most about $15. Off: RandomForest (slow),
> TimesFM-3 (non-commercial). Afterwards `tsf report forecast/sales` builds the
> champion and RESULT.md.

Fewer than 7 iterations is raised to 7 for a family branch (one try per recipe
stage, plus two).
Propose more iterations when the user wants the most out of a task and the last
run was still improving near its end; `tsf train` again continues from where
the branches stopped. The choices are kept in the task's `settings.yaml`, so a
later `tsf train` keeps them without the flags.

The spending limit is the user's decision. If a limit looks too small for all
families, say so rather than dropping families with `--family` to fit it: a
result without them looks complete while being weaker than it could be.
For several prepared tasks, `tsf batch ROOT` with the same flags trains and
reports every prepared task under ROOT one after another (in parallel they
would compete for memory) and prints a summary. The limits apply per task, so
the total is up to tasks x runs x `--cost`; say that total, since it is the
number the user's budget is compared with.

## Training

When the user asks: `tsf train DIR` with the agreed flags. If there was no
hand-off in this session, give it first, in a line or two (limits, total,
licence): without `--cost` or `--time` a run has no spending cap. When the user
already gave a budget and wants no questions, turn it into flags yourself, start,
and state the flags and the models left off in the reply. It runs without
stopping for questions, in the background: follow it with `tsf status DIR`
until it says finished (`autohelix view` in the task folder shows the runs in
detail). "STOPPED" means the process was killed or the machine restarted: say
so and run the same command again, which keeps the finished zero runs. If you
stop following it, say so, so the user doesn't assume it finished.

When it ends, `tsf report DIR`. Lead with the champion's score and how it
compares with the simple baselines in `RESULT.md`: that is the answer to "did it
work". Details follow. Say where the champion comes from (RESULT.md names the
zero run's model, a branch iteration, the ensemble branch: a blend of earlier
forecasts (pool/POOL.md, pool/dwabi.json; its start scored leaving one window
out, an accepted step on the validation windows, optimistic), or a free branch:
its folder of code) and which branches ran
idle: an idle
branch spent its budget without improving on the zero run, which tells the user
whether more iterations are likely to help. If RESULT.md says NOT ACCEPTED, no
model beat the best simple baseline: lead with that and with the baseline it
names, since forecasting with that baseline is then the better choice.

When the user asks whether a result is good or usable, answer that in the first
sentence, from the score against the simple baselines and the licence line;
they asked a yes/no question. A champion from the zero run alone (branches idle
or not run) is still a validated result: more training is an option that may
improve it, not a reason to hold it back. Open PREP.md questions are worth
passing on as things that could change the forecast, not as blockers, unless
an answer would change what the forecast means.

### Comparing agent models (a plan, not tested yet)

When the user wants to compare which agent model improves a task most (models
of different families take different steps), this is the intended setup; it
has not been checked on a real task yet, so say so. Prepare the task once
(`tsf prep`), run only the zero run (`tsf train DIR --zero-only`: no agent,
deterministic, the same for every model), then copy the folder per model before
any branch runs: `git clone DIR DIR-modelX`, and in the copy set `agent.cli`
and `agent.model` in `autohelix/<family>/config.yaml` and commit that change
(OpenCode reaches any provider's model as `provider/model`). Why a copy and not `tsf init` per model:
preparation is done by an agent too, so each model would write a different
passport and the scores would no longer be comparable. Why not extra branches
in one folder: the branches of a family all land in `recipes/<family>.yaml`.
Give every copy the same `-n` and `--cost`, and at least two copies per model:
one run is one random attempt, and repeats of one model already differ by a
few percent. Compare the champions' scores, and if the user can, check them on
data that came after the task's history, since the gate chose them on the
validation windows. The cost is models x repeats x 4 families x `--cost`.

## Explaining results

Everything is in files, so answer from them and change nothing:

- `RESULT.md`: champion, its score and where it comes from, the best simple
  baseline and whether the champion beats it, the licence of any pretrained
  weights the champion uses, and per family the zero run's best model, the
  branch score and what the branch did (iterations, accepted, idle, within noise).
- `champion/`: `recipe.yaml`, `forecast.py`, `score.json`: what the user takes away (from a free branch: that
  branch's folder, its own `forecast.py`, run from the task folder).
- `PREP.md`, `data/task.json`: how the data was prepared, and the passport.
- `python kit/attempts.py FAMILY` (from the task folder): every attempt of that branch over all its runs, with
  the idea (what changed and the expected effect), the score, the decision and the agent's verdict on it; the same
  table the branch agent reads. `python kit/attempts.py --knowledge`: the kept steps of all branches, with their
  gain (output/knowledge.md, also read by every branch agent).
- `zero/`, `recipes/`, `.autohelix/runs/`: the zero run, each family's recipe
  and the branch iterations; `autohelix view --once` lists runs, `autohelix view
  ID --json` gives one run's iterations and why any were rejected.

## Reproducing and forecasting

`tsf reproduce DIR` reruns the champion's validation. Use it when the user asks
whether a result holds, or after the folder moved to another computer. "the
same" means reproducible; "DIFFERENT" is a defect to report with both numbers,
not something to explain away: the recipe is fixed and seeded, so a different
score means something in the code, data or environment changed.

`tsf forecast DIR NEW_RAW OUT` produces the champion's forecast on fresh raw
files with the same names and columns as in `raw/` (prep.py reads them by name;
a missing name is refused, new or missing series are warned about): OUT is a `.csv` file, or a folder that gets
`forecast.csv` with the inputs it was made from.
