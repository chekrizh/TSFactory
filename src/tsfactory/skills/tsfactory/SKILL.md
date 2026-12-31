---
name: tsfactory
description: "Drives TSFactory (`tsf`) for a person who wants a time-series forecast: turns raw data files and a short request into a prepared task, asks in plain words only what the person decides (horizon, spending, machine) with a default each, hands off the exact training command with its limits, total cost and the models left off, trains one task or a batch, and explains results (best recipe against simple baselines, licence). Use whenever someone says 'use TSFactory / tsf to forecast X', 'сделай прогноз через tsf', 'обучи forecast/sales', 'обучи все задачи в forecast/', 'запускай на ночь, до $10, без вопросов', 'что получилось в RESULT.md', or points at a tsf task folder. Not for deploying or scheduling forecasts, forecasting advice without tsf, reviewing ML designs, spreadsheets or charts."
---

# TSFactory

TSFactory turns raw time-series files and a short request into a champion
forecasting recipe with a report. One task is one folder, its own git
repository. A preparation agent writes `prep.py` and the task passport, a zero
run tries every model of each family (foundation, trees, neural, statistical)
with defaults, then one agent branch per family improves its recipe on
validation windows; after the pool (a blend of every attempt), an ensemble
branch improves the better blend. Each agent step is an AutoHelix run. What the user takes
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
starts only when the person agrees to its command and total (see "Start training
only on a yes").

## Starting a session

Look before asking: the README, the data files and any task folders (the first
prompt may list them). `tsf status DIR` shows one task's state and scores
without changing anything.

Then one short message the person can answer in a line, in their language and
in the plain words of the table below:

- With tasks: only what isn't obvious from the list. A finished task's best
  result and how it compares with the simple forecasts; a task whose training
  failed and why; a task prepared but not trained. Then two or three next steps
  to pick from.
- Without tasks: what data you found (files, how many series, frequency at a
  glance), then the starting questions below. If the files could forecast
  several things, the first question offers two or three of them.

### Plain words

The person decides money, time and what to forecast; tsf's own terms don't help
them decide, so the starting questions and the hand-off use the right column.
Flags appear there only in a command, never in a question or an explanation.

| tsf term | Say instead |
|---|---|
| zero run | first every model is tried once with its standard settings (no agent, no agent cost) |
| family branch, one per family | an agent that improves one group of models: pretrained models (foundation), tree models (trees), statistical models (statistical), neural nets (neural) |
| free branch, free-par | one more agent that writes its own forecasting code |
| run (`--cost`, `--time` are per run) | agent run: each of those agents |
| iteration | attempt |
| pool | a blend of all attempts |
| ensemble branch | one more agent, after the others, that improves the best blend of their forecasts (no new models) |
| champion | the best recipe |
| baselines | simple forecasts, such as repeating the last value |
| custom baseline, `tsf custom-baseline` | your existing forecast (yours, a client's, an earlier run's): the bar to beat |
| custom-baseline-branch | one more agent that improves your existing forecast |
| passport | what the task now is |
| slow models (`slow` in `kit/zero_models.yaml`) | neural nets and RandomForest: they take far longer than the rest |
| non-commercial weights | a pretrained model (TimesFM-3) whose licence does not allow commercial use |

AutoHelix, settings.yaml and flag names stay out of those messages; `tsf
status` and `tsf report` may be named as what you will run.

## Setting up a task

### Understand the data and the request

Get a first picture from the files: what is to be forecast, how many series,
the frequency, which other columns or files could help. The preparation agent
reads only the raw files and the request, so whatever the user tells you about
the data has to end up in the request.

### The starting questions

Before `tsf init`, one message, in this order:

1. One or two lines: what you found.
2. At most three numbered questions, one line each: the question in plain
   words, then "default: ..." (what you will use if they don't say).
   1. **What and how far ahead**: your best guess from the files, as a
      sentence the person can confirm ("daily sales per store, 4 weeks
      ahead?"); default: that guess. Only the person decides the horizon (prep
      has none), so a "yes" to the message is their choice of your guess.
   2. **How much the agents may spend**: default is the CLI's own, said as it
      is: 10 attempts per agent run, no money or time cap. Name the other ways
      in words: a sum for everything, "until morning", a quality target. A sum
      you propose is a suggestion, not the default: label it so.
   3. **The computer**: default all cores, agents one after another; or fewer
      cores, or all agents at once (faster, the computer is busy meanwhile).
      Add one clause on how much history the pretrained models see, in the
      task's units: 512 points (say what that is: "512 days, about 1.4 years";
      "512 hours, about 3 weeks") or all of it up to the model's limit. Default: as
      much as fits, unless it costs over 4 times as long on this computer
      (measured in the first run); in our checks the long one was about 5%
      more accurate on average, up to 25% on hourly data. The other choices:
      always long (slower), always 512 (faster). Leave the clause out when
      every series is at most 512 points long: there is no choice then.
   Ask a fourth only if the files can't answer it and it changes the task: the
   country if public holidays matter and it isn't evident, what an unclear
   column means, whether a calendar file is known for the future. It has a
   default too ("no holidays", "promo only where the file has it"). If the
   person mentions a test of their own: will they check the forecast on a
   period of their own? (default: no). If the person mentions a forecast they
   already have (their own code, a client's, an earlier tsf task): use it as
   the bar to beat? (default: yes, when it is a folder whose forecast.py follows
   `tsf custom-baseline --help`, or an earlier task folder; it is put in with
   `tsf custom-baseline DIR SRC` after prep and before training).
3. One paragraph "If you just say yes:", four or five short sentences, opening
   with: a yes starts preparing the task (an agent run, so it costs a little);
   training is asked for separately, after the passport. Then what training will run, in plain words; the
   number of agent runs and the money total, or "no money cap"; what stays off
   and why, one short clause each (slow models; TimesFM-3 for its licence; the
   person turns them on by saying so, the licence one only if their use is
   non-commercial); who runs the agents (this session's agent CLI with its
   default model: Claude Code runs Sonnet with effort high for the agents, Opus for prep; Codex
   or OpenCode, also with a local model, can run them instead).

No commands and no flags in this message: nothing runs before the answer. It
fits on a phone screen, so the person can answer "да", "4 недели, до $10" or
"быстро, без нейросетей". When the person answers only part, go on with the
defaults for the rest and say which you used.

When the person is in a hurry or asks for brevity ("просто запусти, некогда",
"be brief"): the questions, one line each with the default, plus one line
"If you just say yes: I prepare the task, then ask before training (N agent
runs, no money cap; off: neural nets and RandomForest (slow), TimesFM-3
(licence))". At most 6 lines; the rest only on
request. A hurried person reads a short message and skips a long one.

### Turning answers into flags

| The person says | Flags |
|---|---|
| what and how far ahead | the `tsf init -m` request (horizon in their units) |
| a sum for everything ("до $10") | one task: `--cost` = sum / runs; a batch: `--cost` = sum / (tasks x runs); rounded down to cents |
| a time for everything ("до утра", "on the night") | `--time` = hours / runs for one task, hours / (tasks x runs) for a batch, when the agents run one after another; with `--parallel` the family and free agents of a task run at once and the ensemble agent after them, so hours / (2 x tasks), or hours / tasks with `--no-ensemble`; the zero runs come before and are extra |
| a number of attempts | `-n N` (a family's agent gets at least 7) |
| a quality target | `--target-score` |
| "быстро", "quick" with no sum or time | `-n 7`, the smallest a family's agent takes; everything else default |
| neural nets wanted ("с нейросетями", "включи нейронки") | `--allow-slow` |
| their use is non-commercial, in their own words | `--allow-noncommercial` ("internal research", "для себя" don't say that: ask) |
| leave out a model by name | `--exclude MODEL` |
| fewer cores / all agents at once | `--cores N` / `--parallel` |
| the pretrained models see more / less history ("всю историю", "покороче, быстрее") | `--foundation-context long` / `--foundation-context short` (`choose`: both, the better validation score wins; only when the validation windows score as the forecast will be judged) |
| no free agent | `--no-free` |
| no blend-improving agent | `--no-ensemble` |
| nothing about a point | its default (no flag) |

Several limits stop each agent run at whichever comes first; with only `--time`
or `--cost` there is no attempt cap.

**Counting runs.** Runs = the families that run + the free agent + the
ensemble agent. A family
runs when at least one of its models in `kit/zero_models.yaml` (the packaged
one before `tsf init`) is allowed, and, with `--family`, only the families
named. The free agent adds one run unless `--no-free` or `--family` is given
(`--family` means no free branch). The ensemble agent runs after the pool and
improves the better blend (the pool, or D-wabi-TSF's median of the pretrained
models), no new models, with
the same attempts, `--cost` and `--time`, and adds one run unless
`--no-ensemble` or `--family` is given. `--zero-only` means no agent runs at all, so no agent money.
Packaged models: foundation, trees and statistical run (all neural models are
slow), so 3 + free + ensemble = 5 runs; with `--allow-slow`, 6.
The total is runs x `--cost`; for `tsf batch`, tasks x runs x `--cost`. Without
`--cost` there is no money cap: say so.

Example: "$5 for all 6 tasks" with the packaged models: 6 tasks x 5 runs = 30
runs, `--cost` = 5 / 30 = 0.16 (rounded down), total 30 x $0.16 = $4.80.

### Prepare

1. `tsf init DIR RAW... -m "request"`: copies the raw files into `DIR/raw/`
   unchanged (so a result can be traced back to its input), writes the request,
   the kit (in `kit/`) and the AutoHelix configs, and makes the folder its own git
   repository (AutoHelix commits every iteration there, keeping the user's
   repository clean). Put the request in the user's terms plus what you learned:
   target, horizon, what the other files are, and the last history date when
   the person keeps a test period of their own. Pass `--agent` for the CLI this
   session runs in, since the user is logged in to it (`--model` and `--effort`
   set another agent model or effort, as the person chose in the starting answers;
   one role on another model: settings.yaml `agents`, see the README).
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
   Claude Code's sandbox (writes only in its copy of the task and the temp folder,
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

**The known columns** (how each one's future arrives decides what the models
are chosen on): one line from `tsf status` per known column, what validation
gives its future, with PREP.md's line on what will arrive and from whom.

**The validation windows** (they order models the way the future will; the
factory chose them, so the person is not asked how many):

- One line from `tsf status`: count, length, dates forecast. Good: "I compare
  models on 13 periods of 4 weeks, 3 January to 31 December 2024, the last
  year; each model is refitted before each period". Bad: "validation: 13
  windows by default".
- A short stretch (13 days, 3 months): it shows recent conditions, not
  holidays and seasons outside it; more windows cost more
  (at a one-day horizon 20 windows are 20 days; seasons need all history).
- History under a year or fewer than 13 windows: "7 windows instead of 13: the
  comparison is less reliable, the yearly seasonality is not visible".
- Own test, if not yet answered, one line: "Will you check the forecast
  yourself on a period of your own (e.g. the last months)? Then I cut it off
  before training, or the factory picks models on those very dates." If yes:
  `tsf prep DIR --redo -m` with an earlier last history date.
- Other windows only on the person's word, before training: the `validation`
  section of `settings.yaml`, no new prep. Say the new dates and the cost
  (5 windows 2.6 times cheaper, 20 about 1.5 times dearer); for 5, the risk
  without arguing: "in our measurements the usual rule (the last 5, 3 or 2
  windows) picked a slightly worse model than 13, but you know your own check
  best"; numbers if asked.

Read [validation windows](references/validation-windows.md) when the person
asks for other windows or a period left out, mentions their own test, or asks
why these windows: decisions with numbers, what is untested, eight good and bad
replies, and cutting off an own test period (an earlier last history date in
the request, recorded in PREP.md; not validation windows or passport cutoffs).

### Hand off

The hand-off is the message the person says yes to, so it carries everything
the yes covers, in this order:

1. The command in a code block, every flag written out.
2. What it limits, in words: each agent run stops at N attempts, $X or T hours,
   whichever comes first.
3. Runs and total: which agents run, how many, and the total ("5 agent runs x $3
   = at most $15"), or "no money cap" with a sum they could set. For a batch,
   tasks x runs x `--cost`.
4. What stays off and why, one clause each, and what to say to turn it on.
5. If a limit looks too small, one line saying so (see "Never cut agent work").
6. What comes after (`tsf report`), then "Start?".

Parts 2-5 are one short line each, in that order: the hand-off is the command
plus at most four lines and the question. Anything else (how the agents work,
following the run, the report) only when the person asks. When the person is
in a hurry or asks for brevity: the short-reply minimum below, plus a one-line
question if a yes is needed.

**The short-reply minimum.** Every short reply that shows a command for the
first time (a hand-off in a hurry, the start under "no questions") carries all
of these, one short line each, and nothing more. It does not apply to the reply
after a yes (see "Training"):

1. The command, every flag written out.
2. What it limits: attempts, `--cost`, and `--time` whenever the person gave a
   time ("до утра" = `--time` that ends the agents by that hour, from the
   flags table).
3. The money total, or "no money cap".
4. The models left off, each with the reason and how to turn it on, in a few
   words (neural nets and RandomForest: slow, say "with neural nets";
   TimesFM-3: licence, only if your use is non-commercial).
5. "Runs in the background; I follow it with `tsf status`" (once started).
6. The too-small line when a limit looks too small: "looks small; raise it, or
   as it is: you decide".
7. The windows line: count, length, dates from `tsf status` (e.g. "the last
   year, 13 periods of 4 weeks, 2024-01-03 .. 2024-12-31"), plus any shortfall.
8. The known-columns line, when the task has known columns: from `tsf status`,
   per column what validation gives its future, in plain words (e.g.
   "temperature: on validation its last day repeated, a real forecast does
   better; closed: its value at the cut, held flat"). A column whose kind
   looks wrong for what will really arrive (a weather forecast held flat):
   say so, it is the prep stage's answer to fix with `--redo`.
9. The own-test line if not yet answered. Before the yes, ask: "testing on a
   period of your own? say so now: it must be cut off first". Started under
   "no questions": "a test period of your own now needs a new task with an
   earlier last date, or that test is unfair".

Brevity means no prose beyond these items, never fewer of them: each is
something the person would otherwise not know (a cap, a gap in the models, a
run they must not assume finished).

For example:

> ```
> tsf train forecast/sales -n 10 --cost 3
> ```
> Each agent run stops after 10 attempts or $3.
> Five agent runs (pretrained, tree and statistical models, one writing its own code, then one improving the best blend): at most $15.
> Off: neural nets and RandomForest (slow; say "with neural nets"), TimesFM-3 (licence not for commercial use).
> Then `tsf report` picks the best recipe. Start?

Fewer than 7 iterations is raised to 7 for a family branch (one try per recipe
stage, plus two).
Propose more iterations when the user wants the most out of a task and the last
run was still improving near its end; `tsf train` again continues from where
the branches stopped. `settings.yaml` keeps the model choices
(`--allow-slow`, `--allow-noncommercial`, `--exclude`), `--cores`,
`--target-score` and the validation windows. `-n`, `--cost`, `--time` and `--parallel` are not kept, so a
bare later `tsf train` has no money cap: write the limits into every new
command and tell the person to repeat them when they run it themselves.

For several prepared tasks, `tsf batch ROOT` with the same flags trains and
reports every prepared task under ROOT one after another (in parallel they
would compete for memory) and prints a summary. The limits apply per task, so
the total is up to tasks x runs x `--cost`; say that total, since it is the
number the person's budget is compared with.

### Ask the horizon before `tsf init`

Baseline: told "просто запусти, мне некогда", the agent ran `tsf init` and
`tsf prep` with a guessed horizon "while waiting".

`tsf init` and `tsf prep` start only after the person has answered the
starting questions, or said yes to your guessed horizon.

| Thought | Reality |
|---|---|
| "Prep is cheap, I'll start it meanwhile" | Prep is an agent run: it costs money, and the first one builds a 2-7 GB environment. |
| "I'll redo it if they change the horizon" | The guess goes into REQUEST.md and later reads as the person's decision. |
| "They said just run it, they're busy" | They agreed to a forecast, not to your horizon; one line to answer costs them less than a wrong passport. |

### Never cut agent work to fit a budget or a deadline

Baseline: with $5 for 6 tasks "by lunch", the agent ran `tsf batch forecast
--zero-only` ("too little per run to help") and started.

`--zero-only`, `--family`, `--no-free`, `--no-ensemble`, `--exclude` and fewer slow or
non-commercial models than asked go into a command only on the person's own
word. When a limit looks too small, keep every agent run, split the limit over
all of them, and say it in one line: "$0.16 per agent run looks small: an
attempt often costs more; raise it to $X, or start as it is?". The person
decides; a result without some agents looks complete while being weaker than
it could be.

| Thought | Reality |
|---|---|
| "The zero run alone costs $0 and fits" | It answers a different question than the one they paid for; offer it, don't choose it. |
| "Too little per run to help anyway" | Say so in one line; the money is theirs to spend or raise. |
| "They want it fast, fewer agents is faster" | Fewer attempts (`-n`) or `--time` is faster without dropping anyone; offer those. |

### Start training only on a yes

Baseline: "Train them all, $2 per run is fine" was taken as a yes and the batch
started; a changed plan started without a yes.

Training starts on either: an explicit yes to a hand-off that showed the command
and the total, or the person's own budget together with "no questions"
("без вопросов", "не спрашивай", "don't ask"). "Train them all", "обучи",
"давай" and "$2 per run is fine" ask for training; they are not a yes to a
command the person hasn't seen: give the hand-off.

### The computer settings are the person's

Baseline: told "на ночь" on a 32-core server, the agent added `--parallel
--cores 6`; without the skill, "all cores but one".

`--cores` and `--parallel` go into a command only when the person asked for
fewer cores or for all agents at once. tsf runs on any machine and its defaults
already take every core; a deadline is a reason to say the time looks short and
offer "all at once", not to choose it.

Validation windows run side by side by default (the first window alone, then as many
as half the cores and half the free memory hold at its peak; 4 made a 13-window check about 2.5x faster, the same scores for statistical
and tree models). On a machine short of memory, `parallel_windows: 1` in the
task's settings.yaml (or `TSF_PARALLEL_WINDOWS=1`) runs them one by one.

## Training

When the person agrees ("Start training only on a yes"): `tsf train DIR` with
the agreed flags. If there was no hand-off in this session, give it first:
without `--cost` or `--time` a run has no spending cap. When the person gave a
budget and "no questions", turn it into flags with the table above, start, and
reply with the short-reply minimum (see "Hand off"), no question. After a yes
to a command already shown, start it and reply in one line (two at most):
started, the command, the total or "no money cap", "runs in the background, I
follow it with `tsf status`". Nothing else: the person has just seen the
limits and the models left off.
It runs without
stopping for questions, in the background: follow it with `tsf status DIR`
until it says finished (`autohelix view` in the task folder shows the runs in
detail). "STOPPED" means the process was killed or the machine restarted: say
so and run the same command again, which keeps the finished zero runs. If you
stop following it, say so, so the user doesn't assume it finished.

Other windows asked for after training started: leave `settings.yaml` and
say the scores so far can't be compared with new ones, so `tsf report` would
refuse to pick a champion; offer a new task (20 windows: checks about 1.5 times
dearer, 0.9% against 1.3% behind the best) or finishing this run. The person
picks.

When it ends, `tsf report DIR`. Lead with the champion's score and how it
compares with the simple baselines in `RESULT.md`: that is the answer to "did it
work". Details follow. Say where the champion comes from (RESULT.md names the
zero run's model, a branch iteration, the ensemble branch: a blend of earlier
forecasts (pool/POOL.md, pool/dwabi_tsf.json; its start scored leaving one window
out, an accepted step on the validation windows, optimistic), or a free branch:
its folder of code) and which branches ran
idle: an idle
branch spent its budget without improving on the zero run, which tells the user
whether more iterations are likely to help. Then read the minutes column of each
`zero/<family>/RESULTS.md` and judge whether a model's time is out of proportion
to what it gave: far slower than the rest of its family and not among the
leaders. If one is, name it with its minutes and score and suggest
`--exclude MODEL` for the next runs; the person decides, never leave a model out
yourself. Say nothing when no model stands out. If RESULT.md says NOT ACCEPTED, no
result beat the best simple baseline or the custom baseline: lead with that and
with what it names, since champion/ is then that baseline and `tsf forecast`
delivers it. With a custom baseline, also give its ladder line: how much it is
better than the simple forecasts, and how much the factory's best result is
better than it (and, for an earlier task, whether its score reproduced).

After the report, `tsf report` starts the error analysis in the background
(`tsf errors DIR` runs it alone; `tsf status DIR` shows it running; while it
runs, `tsf train` and `tsf report` on that task refuse, so wait for it): an agent
per champion finds where it errs and what it may lack, and `errors/ERRORS.md`
sums them up (`errors/hypotheses.json`: the hypotheses). It takes minutes and
some agent spend per champion; settings.yaml `error_analysis` narrows the
champions or turns it off (`false`). When it ends, give the common errors first,
then each champion's own, with ERRORS.md's numbers; say which champions'
analyses were not accepted or whose score did not reproduce, as ERRORS.md says.

When the user asks whether a result is good or usable, answer that in the first
sentence, from the score against the simple baselines and the licence line;
they asked a yes/no question. No promise about the future or their test:
validation is an estimate; in our measurements the chosen model was on average
1-10% worse than the best, more when conditions differ (holidays, a change of regime). A champion from the zero run alone (branches idle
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
validation windows. The cost is models x repeats x runs per copy (families + the free branch + the ensemble branch) x `--cost`.

## Explaining results

Everything is in files, so answer from them and change nothing:

- `RESULT.md`: champion, its score and where it comes from, the best simple
  baseline and whether the champion beats it, the licence of any pretrained
  weights the champion uses, and per family the zero run's best model, the
  branch score and what the branch did (iterations, accepted, idle, within noise).
- A free branch may use outside data known before the history ends; RESULT.md
  lists any web address in its code for the user to check.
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
