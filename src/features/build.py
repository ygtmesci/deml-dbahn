"""Build the feature table of a split: one row per question, same code for training, val and test.

    from src.features.build import build, feature_columns
    df = build("val")              # question columns + label + weight + features
    X = df[feature_columns(df)]

Questions come from:
  training  data/training_labels.parquet (python -m src.questions.labels); weight = label_confidence
  val, test <split>.questions in the team database (the course's questions); weight = 1

Features are cached per `now` in data/features/<FEATURE_VERSION>/<split>/, so a build can be
interrupted and restarted. Bump FEATURE_VERSION whenever a feature group changes.

Run from the repo root:  python -m src.features.build training val
"""
import sys
import time
from pathlib import Path

import pandas as pd

from src.db import query
from src.features.groups import GROUPS

FEATURE_VERSION = "v0"

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "features"
TRAINING_LABELS = ROOT / "data" / "training_labels.parquet"

QUESTION_COLUMNS = ["question_id", "now", "trip_id", "last_stop_s_id", "horizon", "target_s_id",
                    "train_group", "delay_min", "weight"]
# Columns that are not model inputs: ids, the label, and train_group (not given for test questions)
NOT_FEATURES = [c for c in QUESTION_COLUMNS if c != "horizon"]


def feature_columns(df):
    return [c for c in df.columns if c not in NOT_FEATURES]


def load_questions(split):
    if split == "training":
        df = pd.read_parquet(TRAINING_LABELS)
        df["weight"] = df["label_confidence"]
    else:
        df = query(f"select * from {split}.questions")
        df["trip_id"] = df["target_s_id"].str.replace(r"-[0-9]+$", "", regex=True)
        df["weight"] = 1.0
    return df[QUESTION_COLUMNS]


def known_sql(split, now):
    """The CTEs plan, chg and msg (without the leading WITH): the data features may read at `now`.

    plan  latest timetable version per stop, for trips starting between now - 2 days and now + 1 day
          (all plan snapshots are allowed: the timetable is published in advance)
    chg   change rows recorded by now (last 24 h)
    msg   message rows recorded by now (last 24 h)

    TODO: in val and test the course hides DB's forecasts of running trains; training must hide them
    the same way, here, so every feature gets it (docs/train-val-mismatch.md). Until then chg and
    msg leak those forecasts into training.
    """
    now = f"timestamp '{now}'"
    # A snapshot taken at HH:MM:01 counts as HH:MM.
    return f"""
    plan as (
        select * exclude (rn)
        from (
            select *,
                   strptime(regexp_extract(trip_id, '([0-9]{{10}})$', 1), '%y%m%d%H%M') as trip_start,
                   row_number() over (partition by s_id order by snapshot_time desc) as rn
            from {split}.planned_stops
        )
        where rn = 1
          and trip_start between {now} - interval 2 day and {now} + interval 1 day
    ),
    chg as (
        select * from {split}.changes
        where snapshot_time < {now} + interval 1 minute and snapshot_time >= {now} - interval 1 day
    ),
    msg as (
        select * from {split}.messages
        where snapshot_time < {now} + interval 1 minute and snapshot_time >= {now} - interval 1 day
    )
    """


def sql_str(value):
    return "null" if pd.isna(value) else f"'{value}'"


def features_sql(split, now, questions):
    """SQL returning target_s_id, horizon and every group's features for the questions at one `now`."""
    rows = ",\n".join(
        f"({sql_str(r.question_id)}, {sql_str(r.trip_id)}, {sql_str(r.last_stop_s_id)}, "
        f"{sql_str(r.target_s_id)}, {int(r.horizon)})"
        for r in questions.itertuples())
    groups = ",".join(f"\n    g_{name} as ({group(now)})" for name, group in GROUPS.items())
    joins = "".join(f"\n    left join g_{name} using (question_id)" for name in GROUPS)
    return f"""
    with {known_sql(split, now)},
    q as (
        select question_id, trip_id, last_stop_s_id::varchar as last_stop_s_id, target_s_id,
               horizon::integer as horizon
        from (values {rows}) v(question_id, trip_id, last_stop_s_id, target_s_id, horizon)
    ),{groups}
    select * exclude (question_id, trip_id, last_stop_s_id)
    from q{joins}
    """


def build(split):
    """Return the questions of `split` with their label, weight and features."""
    questions = load_questions(split)
    out_dir = CACHE / FEATURE_VERSION / split
    out_dir.mkdir(parents=True, exist_ok=True)

    nows = sorted(questions["now"].unique())
    parts = []
    for i, now in enumerate(nows, 1):
        now = pd.Timestamp(now)
        path = out_dir / f"{now:%Y%m%d_%H%M}.parquet"
        if not path.exists():
            started = time.time()
            at_now = questions[questions["now"] == now]
            df = query(features_sql(split, now, at_now))
            df.insert(0, "now", now)
            df.to_parquet(path, index=False)
            print(f"[{split} {i}/{len(nows)}] {now}: {len(df)} rows, {time.time() - started:.0f} s", flush=True)
        parts.append(pd.read_parquet(path))

    # Merge on the question's content, not on question_id: training ids change when the labels
    # are rebuilt, and a stale cache must not attach features to the wrong question.
    features = pd.concat(parts, ignore_index=True)
    features["now"] = features["now"].astype(questions["now"].dtype)
    return questions.merge(features, on=["now", "target_s_id", "horizon"], how="left", validate="1:1")


def main():
    for split in sys.argv[1:] or ["training", "val"]:
        df = build(split)
        print(f"{split}: {len(df)} questions, features: {feature_columns(df)}")


if __name__ == "__main__":
    main()
