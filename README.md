# deml-dbahn

Group project for DEML 2026 at TU Berlin (WildMLBench track).

**Goal:** build an end-to-end ML pipeline that predicts Deutsche Bahn train delays from raw data, with our own ETL and feature engineering, and get the best performing model we can.

## Getting started

1. Clone the repo and install the requirements: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
   For the notebooks, register the venv as a Jupyter kernel: `.venv/bin/python -m ipykernel install --user --name deml-dbahn --display-name "Python (deml-dbahn)"`.
2. Put the `DATABASE_URL` line from our team chat into a file `.env` in the repo root.
3. Put the course's `scoring/` folder in the repo root.

All data is in the team database, so you do not need the raw course data. To read it:

```python
from src.db import query
df = query("select * from val.questions limit 5")
```

The database is DuckDB behind a Postgres endpoint, so write DuckDB SQL. Filter and aggregate in SQL and only fetch what you need: downloads are slow.

`.env` and `scoring/` are git-ignored. Never commit the database URL or course data: this repo is public.

### Repo layout

| Path | Content |
|---|---|
| `src/db.py` | `query(sql)`: run SQL on the team database, get a DataFrame |
| `src/schema.py` | column names and types of every table |
| `src/etl/` | `parse.py` reads the raw XML snapshots, `build_db.py` builds and uploads the database |
| `src/questions/` | `generate.py` builds questions for any `now` (same rules as the course), `labels.py` builds labelled training questions |
| `src/features/` | `build.py` the feature table of a split and the only allowed view of the data at `now`, `groups.py` the feature groups |
| `src/models.py` | models, all with `fit(X, y, weight)` / `predict(X)` |
| `src/evaluate.py` | train, predict, score and log a run |
| `results/runs.csv` | every scored run: model, parameters, feature version, commit, scores |
| `notebooks/` | exploration notebooks; start with `01_task_data_questions.ipynb` |
| `docs/` | one file per task (see below) |

Run modules from the repo root with `python -m`, e.g. `python -m src.questions.labels`.

### Tables

All column names and types are fixed in [`src/schema.py`](src/schema.py). To change a column, open a pull request to `src/schema.py` so everyone sees it.

| Table | Content |
|---|---|
| `training.planned_stops`, `val.planned_stops` | planned stops from `plan/` |
| `training.changes`, `val.changes` | changed times, cancellations and platforms from `fchg/` |
| `training.messages`, `val.messages` | messages from `fchg/` |
| `val.questions` | the val questions with their labels |
| `main.stations` | stations with coordinates, from `stations.json` |
| `main.weather` | DWD 10-minute temperature, precipitation and wind, in local time |
| `main.station_weather` | nearest weather station for each station |

How the tables connect, shown for one val question (`val_001111`). Each arrow is labelled with the column that links the two tables. From [`notebooks/01_task_data_questions.ipynb`](notebooks/01_task_data_questions.ipynb), section 2.1.

```mermaid
flowchart LR
    Q["<b>questions</b><br/>val_001111"]
    T["<b>planned_stops</b><br/>train ...-2611041510<br/>RE3, 42 stops"]
    L["<b>planned_stops</b><br/>stop 20: Angermünde"]
    G["<b>planned_stops</b><br/>stop 25: Berlin Gesundbrunnen"]
    C["<b>changes</b><br/>updates of stop 20"]
    M["<b>messages</b><br/>messages of stop 20"]
    S["<b>stations</b><br/>eva 8010004"]
    SW["<b>station_weather</b><br/>eva 8010004 → dwd_id 00164"]
    W["<b>weather</b><br/>readings of 00164"]
    Q -- "last_stop_s_id" --> L
    Q -- "target_s_id" --> G
    L -- "trip_id" --> T
    G -- "trip_id" --> T
    L -- "s_id" --> C
    L -- "s_id" --> M
    L -- "eva" --> S
    S -- "eva" --> SW
    SW -- "dwd_id" --> W
```

`planned_stops`, `changes` and `messages` only hold a row when something is new or changed since the previous snapshot. To get the state at time `now`, take the latest row per stop with `snapshot_time <= now`.

[`src/etl/build_db.py`](src/etl/build_db.py) builds the database from the raw course data: `python -m src.etl.build_db`. Run it again only when new data arrives, such as the test split.

Predictions are a CSV with the columns `question_id` and `prediction` (arrival delay in minutes, early is negative), one row per question.

### Running experiments

1. `python -m src.questions.labels` once, to build the training questions (`data/training_labels.parquet`).
2. `python -m src.evaluate <model> --eval holdout` to compare and tune: trains on training before 2 Nov, scores on 2–3 Nov.
3. `python -m src.evaluate <model>` to score on val. Only for milestones, so val stays an honest test.
4. `python -m src.evaluate <model> --train training,val --eval test` for the final predictions.

Every scored run is added to `results/runs.csv`. Commit it with your change so everyone sees the result.

- **New feature:** add a function to `src/features/groups.py` and to `GROUPS`, then bump `FEATURE_VERSION` in `src/features/build.py`. Features read only the CTEs `q`, `plan`, `chg` and `msg` from `known_sql` in `build.py`, never `changes` or `messages` directly. That way the hiding of DB's forecasts (see [`docs/train-val-mismatch.md`](docs/train-val-mismatch.md)) only has to be added in one place, `known_sql`, and is still to do.
- **New model:** add a class with `fit` / `predict` and a `params` dict to `src/models.py` and to `MODELS`.
- **Comparing:** compare runs with the same `features` and `eval`. To judge a feature group, run the same model before and after it.

### Reporting your work

Each task has one file in [`docs/`](docs/) with four headings: what was done, decisions and why, results, open issues. Keep your task's file up to date as you go, in your own words: the course does not accept AI-generated documentation. Exploration notebooks go in `notebooks/` and are linked from the docs file.

## Deadlines

| Date | What |
|---|---|
| 18 Nov 2026 | Group formation and project selection |
| 25 Nov 2026 | Pitch presentation (5 min talk + 10 min questions) |
| 20 Jan 2027 | Final presentation (10 min talk + 12 min questions) |
| 3 Feb 2027 | Code and documentation |

Internal checkpoints: ETL done and a first model scored on val by **18 Dec**, feature freeze on **4 Jan**, tuning and error analysis done by **10 Jan**. 11–19 Jan is buffer and presentation prep.

## Timeline

```mermaid
gantt
    dateFormat YYYY-MM-DD
    axisFormat %d %b
    todayMarker off

    section Status
    Today (9 Dec)                              :active, milestone, 2026-12-09, 0d

    section Kickoff and pitch
    Form group, register, email topic          :2026-11-16, 3d
    Get task links and raw data                :2026-11-18, 7d
    Prepare the 3-slide pitch                  :2026-11-18, 8d
    Pitch                                      :crit, milestone, 2026-11-25, 0d

    section Data and ETL
    Explore raw data                           :2026-11-23, 12d
    Fix metric and split                       :2026-11-26, 9d
    ETL pipeline                               :2026-11-30, 19d
    Data validation and leakage checks         :2026-12-09, 10d
    ETL done, first model scored               :milestone, 2026-12-18, 0d

    section Features and modelling
    Winter break (light load)                  :done, 2026-12-21, 14d
    Feature engineering                        :2026-12-07, 28d
    Train and compare models                   :2026-12-14, 21d
    Feature freeze                             :milestone, 2027-01-04, 0d
    Tuning and ensembling                      :2026-12-28, 13d
    Error analysis and ablations               :2026-12-30, 12d
    Core work done                             :milestone, 2027-01-10, 0d

    section Wrap-up
    Final presentation prep                    :2027-01-11, 10d
    Final presentation                         :crit, milestone, 2027-01-20, 0d
    Act on feedback                            :2027-01-21, 7d
    Code cleanup, reproducible run             :2027-01-18, 17d
    Documentation                              :2026-11-26, 70d
    Code and docs due                          :crit, milestone, 2027-02-03, 0d
```

## Weekly plan

| Week | Dates | Focus |
|---|---|---|
| 1 | 16–22 Nov | Form the group, get data access, start the pitch |
| 2 | 23–29 Nov | Pitch; first pass over the raw data |
| 3 | 30 Nov–6 Dec | Finish data exploration; fix metric and time-based split; start ETL |
| 4 | 7–13 Dec | Core ETL: parse, clean, normalize stations and timestamps, join; first features |
| 5 | 14–20 Dec | Validation and leakage checks; first model scored on val |
| 6–7 | 21 Dec–3 Jan | Winter break, light load: finish features and training runs; start tuning and error analysis |
| 8 | 4–10 Jan | Feature freeze; finish tuning, ensembling, error analysis and ablations |
| 9 | 11–17 Jan | Buffer; prepare final presentation |
| 10 | 18–24 Jan | Final presentation; start cleanup and docs |
| 11 | 25–31 Jan | Act on feedback; reproducible pipeline; write docs |
| 12 | 1–7 Feb | Final run from a clean checkout; submit code and docs |
