# Feature engineering

> Written with Claude. Use it to understand the feature work, then rewrite it in your own words before it counts as project documentation.

This document covers the feature-engineering task: the feature framework (`src/features/`), the masking of DB's forecasts, the checks that compare training with val, and the feature groups built so far. The model and evaluation framework belong to other cards (see [`framework.md`](framework.md)).

## What was done

### Overview

```
questions (+ label, weight)
        │
        ▼
features/build.py ── for each group and each `now`: one SQL query
        │                 ├─ known_sql: the masked view (plan, chg, msg)
        │                 └─ groups.py: one SQL function per feature group
        ▼
data/features/<group>_<hash>/<split>/<now>.parquet   (cache, one folder per group)
        │
        ▼
feature table: one row per question, all groups merged
```

| File | What it does |
|---|---|
| `src/features/build.py` | Builds the feature table of a split. Holds `known_sql`, the only place features get their data from, and the per-group cache. |
| `src/features/groups.py` | The feature groups. Each is a function `now -> SQL` returning `question_id` plus its feature columns. |
| `src/features/checks.py` | Compares training and val: null share, quantiles and horizon mix per feature. |
| `src/features/adversarial.py` | Adversarial validation: can a model tell training rows from val rows using only the features? |
| `src/questions/generate_v2.py` | Question rules, the masking rule, `masked_known_sql` and the leak check. |
| `src/questions/labels_v2.py` | Training questions and labels, plus the leak check output. |

### Masking DB's forecasts

In val and test the course deleted DB's forecasts for the trains it asks about (see [`train-val-mismatch.md`](train-val-mismatch.md)). Training still had them: in 99.5% of the training questions DB had already published a time for the target stop before `now`.

- **The rule found on val** (summed over all 8 val cut-offs, stops of asked trains with an update recorded before `now`):

  | Group of stops | Stops | With an update | With a message |
  |---|---|---|---|
  | Upcoming (after last stop, planned after `now`) | 28,587 | 0.0% | 0.0% |
  | Late (after last stop, planned before `now`) | 1,998 | 3.3% | 2.0% |
  | Early (reached, planned after `now`) | 0 | - | - |
  | Past (reached, planned before `now`) | 22,251 | 100.0% | 33.4% |

  Val has no early-train stops, so it can't separate "hide stops after the last reached stop" from "hide stops planned after `now`". We use `both` (hide the union), which can't leak. Messages are hidden too.
- **Implementation:** `masked_known_sql` in `generate_v2.py` builds the CTEs `plan`, `chg` and `msg`. `build.py` wraps it in `known_sql`. Only the trains asked about at that `now` are masked, so DB's forecasts for other trains stay available.
- **The masked set** comes from all generated questions (`training_labels_all_v2.parquet`), including cancelled ones, as in val.
- **Leak check:** `labels_v2.py` runs the masked view on 5 training and all 8 val cut-offs. `n_leak_chg` and `n_leak_msg` are 0 everywhere, and every last stop has its update (share 1.0).

### Data staleness: the 10-minute lag

In val the newest `changes` snapshot is exactly 10.0 minutes old at every `now` (each val `now` is followed by a gap in the fchg snapshots). In training it was about 0 minutes. `known_until` in `generate_v2.py` now cuts training the same way, in two places: the features and the choice of the last stop (question version `q3`). The labels are untouched, because they are the answer.

### Feature groups

| Group | Columns | Reads | Why it is leak-free |
|---|---|---|---|
| `last_stop` | `last_delay` | last stop's latest update | The last stop is reached, so its update is not masked. |
| `trip_so_far` (8) | `delay_prev1`, `delay_prev2`, `delay_change_1`, `delay_change_2`, `stops_to_target`, `planned_min_last_to_target`, `planned_min_now_to_target`, `min_since_last_arrival` | last stop, stops before it, the public timetable | Upcoming stops of the asked train are masked in `chg`. |
| `schedule` (8) | `now_hour`, `is_weekend`, `train_category`, `target_stop_idx`, `trip_n_stops`, `min_since_trip_start`, `target_station_cat`, `last_station_cat` | timetable and `main.stations` only | Does not read `chg` or `msg`. |
| `network` (4) | `net_last_station_delay`, `net_last_station_n`, `net_target_station_delay`, `net_target_station_n` | other trains' stops planned in the last 30 minutes at the last and target stations | Excludes the asked trip. Reads `chg` only through the masked view. |

`horizon` is a question column that counts as a feature. `train_group` is not a feature, because test questions don't carry it.

### Checks and tooling

- **Cache per group:** the folder name is `<group>_<hash>`, where the hash covers the group's SQL and the masked view. Editing a group, the masking rule or the lag gives a new folder, so no manual version bump is needed. A build can be interrupted and restarted.
- **`checks.py`:** null shares, quantiles (10/50/90%) and horizon mix for training and val.
- **`adversarial.py`:** a gradient-boosting classifier tries to tell training rows from val rows. It reports the AUC with all features, per single feature, and with each feature left out. Folds are grouped by `now`, and the AUC is computed per fold.
- **How to add a group:**
  1. Write the function `now -> SQL` in `groups.py` and add it to `GROUPS`.
  2. Build: `python -m src.features.build training val`.
  3. Run `python -m src.features.checks` and `python -m src.features.adversarial`.
  4. Measure usefulness with an ablation (see Results), then document the group here.

### Changes to shared code

- `generate_v2.py`: the lag cut-off `known_until`, `QUESTIONS_VERSION = "q3"`, and the `asked_from` parameter of `masked_known_sql`.
- `labels_v2.py`: the diagnostics use the same lag window as the features.
- `build.py`: reads only the masked view, and caches per group.

## Decisions and why

- **Features read only the masked view.** Nobody can leak by accident, and a change to the masking applies to every group.
- **Mask every asked train, not only the usable questions.** In val the course masked every asked train. If a training question was dropped because its target was cancelled, its forecasts would otherwise stay visible.
- **Rule `both`.** Val can't separate the two candidate rules, and `both` hides a superset of either, so it can't leak. This is "undetermined", not "identified".
- **The lag applies to the questions as well as the features.** Otherwise the last stop is chosen from fresher data than val has.
- **The labels stay unchanged.** They are the answer and may use data after `now`.
- **No imitation of the val gaps (yet).** The 6-hour holes in val come from how the course spaced eight cut-offs. We don't know whether test uses the same layout, and copying eight specific val patterns would tune training to val. Revisit it if val ends up clearly worse than the hold-out.
- **Calendar features are excluded from the adversarial run.** Training and val cover different days, so `now_hour` and the weekday separate the splits trivially and say nothing about a mismatch.
- **The adversarial AUC is computed per fold.** Pooled predictions were biased: `horizon only` scored 0.414 instead of about 0.5, because folds that hold out val rows have fewer val rows to train on. Earlier AUCs (0.51 with `last_delay` only, 0.70 and 0.67 around the lag fix) used the pooled method, so read them as indicative.
- **`is_weekend` instead of the weekday.** Training contains each weekday exactly once, so the weekday works as a day ID that the model can memorise.
- **A group stays only if it lowers MAE.** The adversarial AUC measures mismatch, not accuracy.
- **Cache keyed by a hash.** It closes the old "cache is not invalidated automatically" issue for features.
- **Features are merged on `(now, target_s_id, horizon)`, not `question_id`.** Training ids are renumbered when the labels are rebuilt.

## Results

### Questions and labels

98,795 training questions were generated; 3,397 have cancelled targets and 46 have no label, which leaves 95,352 usable ones (90.7% have a confirmed label). On val the generator reproduces the course's questions: 6,945 in both, 0 only in the course, and 232 extra ones that the course doesn't ask.

### Training and val: null shares and quantiles

Null shares are within about 2 to 3 points between training and val, except `net_last_station_delay` (26.5% in training, 33.2% in val). Examples: `last_delay` 11.2% vs 11.8%, `delay_prev1` 21.8% vs 23.6%, `delay_prev2` 34.0% vs 36.3%. The horizon mix is 40/33/27% against 41/33/27%. The one clear quantile difference is `min_since_last_arrival`: median 6 minutes in training, 9 in val.

### Adversarial validation

| Step | AUC (all features) | Note |
|---|---|---|
| `last_stop` only | 0.513 | pooled method |
| `trip_so_far` added | 0.701 | pooled method, before the lag fix |
| After the 10-minute lag fix | 0.668 | pooled method |
| Per-fold method, with `schedule` | 0.696 | `horizon only`: 0.491 |
| With `network` | 0.725 | |

No single feature explains the AUC. The strongest alone are `min_since_last_arrival` (0.602) and `planned_min_last_to_target` (0.579), and removing the strongest only lowers the AUC to 0.664 with `schedule`.

### Cause of the remaining mismatch: gaps in val

Val's fchg snapshots have seven gaps of about 6 h 10 min and end 3.5 hours early (on 7 Nov at 20:20); training has none. Past stops of asked trains that have an update row:

| Planned | With an update |
|---|---|
| Outside a gap | 18,418 of 18,978 (97.1%) |
| Inside a gap | 3,887 of 5,271 (73.7%) |

About 22% of val's past stops lie inside a gap. The last stop with data is therefore often older in val, which shifts `min_since_last_arrival`, `stops_to_target` and `planned_min_last_to_target` together.

### Ablation (MAE in minutes)

Run with a local script (gradient boosting with absolute-error loss and small, untuned settings), not the team's `src.evaluate`. CV is leave-one-day-out on training; val is fit on all of training.

| Features | CV | Val |
|---|---|---|
| Baseline: delay at the last stop | 5.62 | 5.65 |
| Median per horizon | 8.21 | 7.72 |
| All four groups | 5.35 | 5.41 |
| Without `network` | 5.29 | 5.39 |
| Without `schedule` | 5.44 | 5.50 |
| Without `trip_so_far` | 5.41 | 5.46 |

- `schedule` and `trip_so_far` help (about 0.09 and 0.05 minutes). `network` does not, and it also raises the AUC from 0.696 to 0.725.
- The largest gain is on long-distance trains (CV 9.21 → 8.82 against the baseline).
- The CV baseline rose from 5.52 to 5.62 after the lag fix and now matches val (5.65), so training is as hard as val.
- CV (5.35) and val (5.41) are close, so the val gaps cost little so far.
- Each configuration was run once. Per-day MAE ranges from 4.2 to 6.7, so differences of a few hundredths may be noise.

## Open issues

1. **Val gaps and the unknown test structure.** The AUC stays near 0.70. Ask the course staff or the project leader whether the test cut-offs also sit after fchg gaps. If val ends up clearly worse than the hold-out, build the hole imitation (a second cut in `known_until`).
2. **`network`.** It adds no accuracy and some mismatch. Decide whether to drop it from the default set or rework it, and record the decision.
3. **Parser gaps.**
   - Withdrawn messages (`del=1`) still look active.
   - Stops that exist only in fchg (added trips) have no `planned_stops` row. `upcoming_sql` treats them as upcoming, but val does not mask them (about 2% of the rows in the check on one cut-off).
4. **Cache and labels.** The hash covers the group's SQL and the masked view, but not the training labels. After rebuilding the labels, delete `data/features/`.
5. **Evaluation.** The ablation used a local script. Rerun it with the team's `src.evaluate` once a model that uses the features exists, ideally with repeated runs.
6. **Smaller points.** `is_weekend` rests on two training days. The difference between training and val in the share of past stops with an update (96.8% against 91.8%) is explained by the gaps for val, but training moved from 95.4% to 96.8% after the lag fix and we did not find out why.
7. **Not yet built.** Candidate groups: `messages` (delay-cause and quality messages at the last stops and station-wide), `weather` (at the target station, via `main.station_weather`), `history` (average delay per line, station and hour, from data before `now`), a target-station profile, and cancellations nearby. Selection steps still to do: correlation filter, permutation importance.
