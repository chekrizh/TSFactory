# Validation windows: decisions, numbers, conversation, own test

Read when you explain or change where a task's models are compared (the
validation windows), when the person mentions a test or backtest of their own,
asks whether the model will be good, or asks for other windows. Source: the
user's approved decision document (2026-12-15). Numbers are quoted exactly;
an option marked "not tested" is never presented as tested.

Contents
1. What validation is for
2. Decisions and why (with numbers)
3. What we don't know
4. Changing the windows: settings.yaml and cost
5. In the conversation: steps 1-7
6. Good and bad replies (8 examples)
7. The person's own test period (holdout)

## 1. What validation is for

Validation has one job: to order the models the way the future will order
them. The order matters, not the error level. All numbers below come from
refitting every model in every window and comparing the choice made on the
windows with the future, on 12 fev tasks from hourly to quarterly (the
whole-history comparison on 7 of them, not all 12;
our internal study, 2026-12-15, not published).

## 2. Decisions and why (with numbers)

| Decision | Why | Tested? |
|---|---|---|
| Default: the last 13 windows one after another, one horizon apart | A model is used over many horizons. Compared with AutoGluon's default rule: the last 5 windows with fewer than 20 series, 3 with fewer than 100, else 2. The fev tasks differ in kind: hourly energy and electricity prices (Europe, Germany, proenfo load), ERCOT daily and weekly, daily retail (favorita, hierarchical sales, M5, Rohlik), US consumption monthly and quarterly. Choosing on the last 13 windows, the chosen model was on average 1.3% worse than the best; choosing by AutoGluon's rule, 3.5%. Of 11 tasks (the per-task comparison covers 11 of the 12; the source does not say which is left out), 13 windows were better on 8, equal on one (US consumption quarterly, 0 and 0), worse on two: M5 (1.4% against 0.6%) and Rohlik (4.9% against 0.3%; short history, 2.3 years, with growth, where old windows mislead). Agreement of the models' order with the future: 0.83 against 0.79, worse also on M5 and Rohlik. For the next horizon: 10.1% against 12.1% | Yes, 12 tasks. The difference is significant |
| The windows lie one after another, not spread over the year | At 13 windows no difference (+0.2 percentage points, the interval includes zero). "One after another" is simpler to explain and better for the next horizon. At 8 windows, spreading over the year is better | Yes |
| Not the whole history | On average the whole history is best of all, but fragile: with the original LightGBM on favorita it is the worst (7.5% against 3.2%). And about 6 times more expensive | Yes, on 7 tasks (not the 12) |
| 20 windows give a little more but cost more | 0.9% against 1.3%, 1.5 times more expensive. An option for a person with a budget | Yes |
| The agent scores its tries on the last 5/3/2 windows; its step is accepted on the 13 | A compromise between speed and quality (the owner's decision, 15 Dec). The agent's windows are the last of the same 13 | The window sets themselves are tested. The pairing "agent on 5, acceptance on 13" was not measured on the agents' work |
| The same 13 windows for accepting a step, the zero run, the champion and the pool's weights | One criterion: an order like the future's. Fitting to validation is no harm when validation matches the test | The agreement is tested. Not tested: how much pool weights fitted on the same windows overstate their own score |
| The result over the windows is the mean, not the median or ranks | The mean chose better | Yes |
| The person is not asked how often they will re-choose the model | 13 one after another is no worse than AutoGluon's rule (the last 5/3/2) both for long use and when re-choosing at every horizon. People often don't know the answer | Yes |
| With a short history there are fewer windows, and this is said aloud | A silent substitute would hide that the choice of models is less reliable | A rule, not a measurement |

## 3. What we don't know

- **Rohlik** (2.3 years of history with growth): there 3 windows beat any 13
  (0.3% against 2-5%). On M5 the order is also worse (0.82 -> 0.71). One task
  cannot tell why.
- **Not tested:** horizons longer than a quarter (there is one monthly task
  with a one-year horizon), history shorter than a year, decaying window
  weights, excluded periods. These are options turned on only at the person's
  request, never by default.
- **Acceptance noise:** when two models are close (less than 5% apart), 5
  windows and 13 name the same winner in only 60-70% of cases. A noise rule for
  accepting a step is a separate open topic: don't offer one of your own (such
  as "within a few percent is a tie"; this caution is our extension).

## 4. Changing the windows: settings.yaml and cost

The agent does not choose windows itself and does not ask "how many windows?".
It explains what the factory chose and changes it only on the person's word,
before the first training, in the `validation` section of the task's
`settings.yaml` (no new preparation run; kit/ is not edited). `checks` are the
windows of the checks after each iteration, the zero run, the champion and the
pool; `agent` are the windows the agent scores its own tries on (default
`windows: auto`, AutoGluon's 5/3/2, the last of the same windows).

| The person asks for | In `validation: checks:` | Tested? |
|---|---|---|
| the last N windows one after another | `scheme: last`, `windows: N` | 13, 20 and AutoGluon's 5/3/2 tested |
| windows spread over the last year | `scheme: spread_year` | yes: no difference at 13, better at 8 |
| every window the history allows ("the whole history") | `scheme: all` | yes: fragile, about 6 times more expensive |
| leave out a period ("exclude spring 2020") | `exclude: [[from, to]]` (no window whose forecast days touch these dates; the data stays for training) | not tested |
| recent windows weigh more | `weights: decay`, `half_life: H` | not tested |
| their own rule in a file | `scheme: function`, `function: FILE` | not tested |

`window_length`, `data_delay`, `held_back` and `fit_once` are not supported;
tsf refuses them. After the edit, `tsf status DIR` (or `python
kit/validation_windows.py` in the task folder) prints the new windows; give the
person that line in plain words, and say if fewer fit than asked.

**Cost.** Every window is one more refit of every model, so the checks cost
about (new count / 13) of the default: 20 windows about 1.5 times more, 5
windows about 2.6 times less, the whole history about 6 times more. Say the
factor with the change. (The 1.5 and 6 are measured; 2.6 is 13 / 5, as in the source's
example; count / 13 for other counts is our extension, an estimate.)

**After training has started** the windows of that task stay. Scores on
different windows are not comparable, and `tsf report` refuses to pick a
champion when scores were computed on different windows. Other windows mean a
new task: `tsf init` a new folder with the same raw files and request, `tsf
prep`, set the windows in its settings.yaml, then the usual hand-off (these
steps are our extension; the source says only that a new task is needed). Offer that
or letting the current run finish; the person decides.

## 5. In the conversation: steps 1-7

1. **After the passport, name the windows in plain words:** how many, how long,
   which dates they forecast (`tsf status` prints both lines). For example:
   "I compare models on 13 periods of 4 weeks, from 3 January to 31 December
   2024, that is the last year". For hourly data with a one-day horizon: "on
   the last 13 days, 1 to 13 December".
2. **Say what follows, if it isn't obvious:**
   - if the windows cover a short stretch (13 days, 3 months), the comparison
     speaks of recent conditions. It does not see holidays and seasons outside
     that stretch. If the person cares how the model behaves in another season,
     more windows can be taken (20 or "the whole history"); that costs more.
     (Arithmetic: with a one-day horizon, 20 windows are 20 days.)
   - if the history is shorter than a year or there are fewer than 13 windows,
     say it straight: the comparison of models is less reliable, and the yearly
     seasonality is not visible.
3. **Change the windows only at the person's request** and before the first
   training: the `validation` section of settings.yaml (section 4). Say what
   changed and how many times more or less the checks cost.
4. **Don't change the windows after training has started.** Scores on
   different windows are not comparable, and `tsf report` will refuse to pick
   a champion. If the person wants other windows, a new task is needed.
5. **Find out whether the person will have their own test.** If they will check
   the forecast later on a period of their own (the last months of the data,
   their own backtest), that period must not be given to the factory. Until the
   factory can cut it off itself, the agent cuts it off at preparation and says
   so (section 7).
6. **Promise nothing about the test.** Validation is an estimate, not a
   guarantee. In our measurements the chosen model was on average 1-10% worse
   than the best. If conditions on the test differ (holidays, a change of
   regime), the gap can be larger.
7. **In a hurry** ("just run it"), the windows fit in one line, but are not
   skipped.

## 6. Good and bad replies (8 examples)

Each: the person's words or the situation, the reply needed, the typical wrong
reply. Russian as in the source, with an English gloss; the dates of example 1 are
corrected from 8 to 3 January (13 x 4 weeks ending 31 December 2024).

1. **Daily sales, 3 years of history, horizon 4 weeks, nothing special.**
   - Good: «Модели сравниваю на 13 периодах по 4 недели: с 3 января по 31 декабря 2024, то есть на последнем годе. Каждая модель заново учится перед каждым периодом, как будет в работе» (I compare models on 13 periods of 4 weeks, 3 Jan - 31 Dec 2024, the last year; each model is refitted before each period, as in use).
   - Bad: «Валидация: 13 окон по умолчанию» ("Validation: 13 windows by default": the person doesn't know what it is or which time it covers). Or asking «Сколько окон взять?» ("How many windows?").
2. **Hourly prices, horizon one day, 2 years of history.**
   - Good: «Сравниваю на последних 13 сутках, с 1 по 13 декабря. Это говорит о текущих условиях; праздники и лето туда не попадают. Если важна работа и в другие сезоны, можно взять больше окон, проверка станет дороже» (I compare on the last 13 days, 1-13 Dec; this speaks of current conditions, holidays and summer are not in it; if other seasons matter, more windows can be taken, the checks get more expensive).
   - Bad: staying silent that 13 windows are two weeks. Or switching to "the whole year" yourself "because it's more reliable".
3. **«На работе у меня хорошо работают последние 5 окон»** (the last 5 windows work well at my job).
   - Good: set 5 check windows and say: «так дешевле в 2,6 раза; в наших замерах обычное правило (последние 5, 3 или 2 окна) выбирало модель чуть хуже, чем 13, но ваша проверка вам виднее» (2.6 times cheaper; in our measurements the usual rule, the last 5, 3 or 2 windows, chose a slightly worse model than 13, but you know your own check best; more precise than the source's "5 windows", since the rule was measured). The numbers, if asked: 3.5% behind the best against 1.3% for 13.
   - Bad: arguing and keeping 13. Or setting 5 silently.
4. **History 9 months, weekly data, horizon 4 weeks.**
   - Good: «Поместилось 7 окон вместо 13; сравнение моделей менее надёжное, годовая сезонность не видна» (only 7 windows fit instead of 13; the comparison is less reliable, the yearly seasonality is not visible), with the length and dates of the 7.
   - Bad: not saying there are fewer windows than usual.
5. **«Исключи весну 2020, это локдаун»** (exclude spring 2020, it was the lockdown).
   - Good: add the period to the windows' excluded periods: «окна, чей прогноз задевает март–июнь 2020, не берутся; данные остаются для обучения» (windows whose forecast touches March-June 2020 are not used; the data stays for training), and say how many windows remain. Excluded periods are not tested: say so.
   - Bad: deleting the rows from the data. Or excluding and not saying how many windows remain.
6. **«Потом проверю прогноз на последних 3 месяцах»** (I'll check the forecast on the last 3 months later).
   - Good: cut these 3 months off at preparation and say: «фабрика их не увидит, иначе ваш тест будет на данных, которые модель уже видела» (the factory won't see them, otherwise your test would be on data the model has already seen).
   - Bad: giving the factory all the data: its windows land exactly on the test period, and the test becomes unfair.
7. **Training is already running; the person: «давай на 20 окнах»** (let's use 20 windows).
   - Good: «Старые результаты посчитаны на 13 окнах, их нельзя сравнить с новыми. Нужна новая задача с 20 окнами» (the results so far are on 13 windows and can't be compared with new ones; a new task with 20 windows is needed), with its cost: checks about 1.5 times more, 0.9% against 1.3%.
   - Bad: changing the setting in the same task: the report will then refuse to pick a champion.
8. **«Просто запусти, некогда»** (just run it, no time).
   - Good: one line in the message: «модели сравниваю на последнем годе, 13 периодов по 4 недели» (I compare models on the last year, 13 periods of 4 weeks), with the dates from `tsf status` (e.g. 2024-01-03 .. 2024-12-31), as SKILL.md asks; the source's line has none.
   - Bad: leaving the windows out altogether.

## 7. The person's own test period (holdout)

The factory cannot yet set the end of the history aside for the person's test
(backlog item 65, an optional feature added 15 Dec). Its windows always end at
the last date of the data. If the person gives all the data and then computes a
test on the last months, the test runs on the same dates the factory chose the
models by. The result is overstated, and the person learns it only on real new
data.

**Ask** once per task, in one line, before training: "Will you check the
forecast yourself on a period of your own (e.g. the last months)? Then that
period has to be cut off from the data the factory sees." Default: no own test.

**When they will, cut it at preparation:**
1. Make the last history date the day before their test period, in the request:
   before preparing, `tsf init DIR RAW... -m "... Use the history only up to
   2024-09-30; 2024-10-01 .. 2024-12-31 is the person's own test and is kept out
   of the data."`; after preparing (before training), `tsf prep DIR --redo -m
   "..."` with the same sentence.
2. Say it to the person in plain words: what the factory will not see and why.
3. After prep, check that PREP.md records the cut (last history date and why)
   and that `tsf status` shows windows ending at the new last date (this check
   is our extension of the source's procedure).

The cut is only an earlier last history date. It is not turned into validation
windows, passport `validation.cutoffs` or an `exclude` period: those would make
the factory choose models on the test dates. A different case: when the person
wants the factory itself to validate on dates they give (their backtest dates as
the factory's windows, no separate test after), the preparation agent writes
them as `validation.cutoffs`; that is not a holdout.

**If they want to give all the data anyway**, do it and warn in one line: their
test on those dates will be unfair, because the factory's windows lie on them.

**Will the model be good on the test?** No guarantee: validation is an estimate.
In our measurements the chosen model was on average 1-10% worse than the best;
under other conditions (holidays, a change of regime) the gap can be larger.
Don't offer forecasts or procedures for their test that the factory does not
have.
