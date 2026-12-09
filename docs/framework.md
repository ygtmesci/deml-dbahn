# Framework: features, models, evaluation

> Written with Claude. Use it to understand the framework, then rewrite it in your own words before it counts as project documentation.

## What was done

A shared structure so everyone can add features and models in parallel and compare results fairly. It has four parts:

```
questions (+ label, weight)  ──►  features/build.py  ──►  models.py  ──►  evaluate.py  ──►  results/runs.csv
                                   │                                       │
                                   ├─ known_sql: the data at `now`        └─ data/predictions/*.csv
                                   └─ groups.py: the feature groups
```

| File | What it does |
|---|---|
| `src/features/build.py` | Builds the feature table of a split: one row per question, same code for training, val and test. Holds `known_sql`, the only place features get their data from. |
| `src/features/groups.py` | The feature groups. Each group is one SQL query that returns `question_id` plus its feature columns. |
| `src/models.py` | The models. Each one has `fit(X, y, weight)`, `predict(X)` and a `params` dict. |
| `src/evaluate.py` | Trains a model, predicts, scores with the course's metrics, writes the predictions and logs the run. |

### Where the questions come from

| Split | Source | Weight |
|---|---|---|
| training | `data/training_labels.parquet`, from `python -m src.questions.labels` | `label_confidence` (1.0 confirmed, 0.5 not) |
| val, test | `<split>.questions` in the team database | 1 |

### How a feature table is built

For each `now` in the split, `build.py` sends one SQL query to the database. The query contains:

1. `known_sql`: the CTEs `plan` (latest timetable per stop), `chg` (changes recorded by `now`) and `msg` (messages recorded by `now`).
2. `q`: the questions at this `now` (`question_id`, `trip_id`, `last_stop_s_id`, `target_s_id`, `horizon`).
3. One CTE per feature group, joined on `question_id`.

The result is saved to `data/features/<FEATURE_VERSION>/<split>/<now>.parquet`. A build can be stopped and restarted, and later runs read the cache instead of querying again.

### How to use it

```
python -m src.questions.labels                                   # once: build the training questions
python -m src.evaluate <model> --eval holdout                    # compare and tune
python -m src.evaluate <model>                                   # score on val (milestones only)
python -m src.evaluate <model> --train training,val --eval test  # final test predictions
python -m src.evaluate <model> --params '{"some_param": 31}'     # model parameters as JSON
```

**Add a feature group:** write a function `now -> SQL` in `groups.py`, add it to `GROUPS`, and bump `FEATURE_VERSION` in `build.py`.

**Add a model:** write a class with `fit`, `predict` and `params` in `models.py` and add it to `MODELS`.

### Included examples

- Feature group `last_stop`: `last_delay`, the delay at the last reached stop from its latest known update.
- Model `horizon_median`: the median training delay per horizon.

They show the pattern. They are not meant as real baselines.

## Decisions and why

- **One feature function for all splits.** Training, val and test features come from the same code, so a feature can't behave differently on test than on what the model was trained on.
- **Features only read `known_sql`.** Never `changes` or `messages` directly. In val and test the course hides DB's forecasts for running trains (see [`train-val-mismatch.md`](train-val-mismatch.md)). With one entry point, that hiding only has to be added in one place and then applies to every feature.
- **Feature groups are separate CTEs.** Different people can build different groups (train history, network state, messages, weather) without touching each other's code.
- **Features are merged on `(now, target_s_id, horizon)`, not `question_id`.** Training ids are renumbered whenever the labels are rebuilt. Merging on the question's content means a stale cache can't silently attach features to the wrong question.
- **`train_group` is not a feature.** The test questions don't include it. `horizon` is a feature, because every question has it.
- **Hold-out for tuning, val for milestones.** `--eval holdout` trains on training before 2 Nov and scores on 2–3 Nov. Val has only 8 cut-offs. If every idea is checked on it, it stops being an honest test.
- **A split can't be trained and evaluated on at the same time.** `evaluate.py` refuses, e.g. `--train training,val --eval val`.
- **Scores use the course's own `metrics()`** from `scoring/score.py`, so our numbers match the official ones.
- **Every scored run goes into `results/runs.csv`** with the model, its parameters, the feature version, the train/eval splits and the git commit. The commit ends in `-dirty` if there were uncommitted changes. The file is committed, so the whole team sees all results.
- **Only compare runs with the same `features` and `eval`.** To judge a feature group, run the same model before and after adding it.

## Results

- The feature SQL, the example model and the scoring were checked on one val cut-off (4 Nov 08:00, 907 questions).
- No full run yet: the training questions haven't been built, and `results/runs.csv` doesn't exist yet.

## Open issues

1. **Forecast hiding is not in `known_sql` yet.** Until it is, training features can see DB's forecasts that val and test don't have, and hold-out scores will look better than they are. See [`train-val-mismatch.md`](train-val-mismatch.md).
2. **No real baselines yet.** Next: predict 0, the delay at the last stop, and the median per train group and horizon.
3. **Test data:** when it arrives, rerun `python -m src.etl.build_db`, which also loads `test.questions`. `--eval test` then works unchanged, but it hasn't been tried yet.
4. **The cache is not invalidated automatically.** If you change a feature group without bumping `FEATURE_VERSION`, old cached features are reused.
5. **Parallel edits to `results/runs.csv`** can conflict in git. Keep the rows when merging; the order doesn't matter.
