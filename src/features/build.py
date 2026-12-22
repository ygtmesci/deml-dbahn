"""Build the feature table of a split: one row per question, same code for training, val and test.

    from src.features.build import build, feature_columns
    df = build("val")              # question columns + label + weight + features
    X = df[feature_columns(df)]

Questions come from:
  training  data/training_labels_v2.parquet (python -m src.questions.labels_v2); weight = label_confidence
  val, test <split>.questions in the team database (the course's questions); weight = 1

Features used to be cached all together per `now` in data/features/<FEATURE_VERSION>/<split>/, so a build could 
be interrupted and restarted. Last FEATURE_VERSION was v6.
Now caching is done per group in data/features/<group>/<split>/.

Run from the repo root:  python -m src.features.build training val
"""
import sys
import time
import hashlib
from pathlib import Path

import pandas as pd

from src.db import query
from src.features.groups import GROUPS
from src.questions.generate_v2 import masked_known_sql, questions_values_sql

FEATURE_VERSION = "v6"   # not needed anymore as caching is done per group

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "features"
TRAINING_LABELS = ROOT / "data" / "training_labels_v2.parquet"
TRAINING_ALL = ROOT / "data" / "training_labels_all_v2.parquet"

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


def load_asked(split, now):
    """Every train asked about at `now`, including training questions dropped as unusable."""
    if split == "training":
        df = pd.read_parquet(TRAINING_ALL, columns=["now", "trip_id", "last_stop_s_id"])
        df = df[df["now"] == now]
    else:
        df = query(f"select target_s_id, last_stop_s_id from val.questions where now = timestamp '{now}'")
        df["trip_id"] = df["target_s_id"].str.replace(r"-[0-9]+$", "", regex=True)
    return df[["trip_id", "last_stop_s_id"]]


def known_sql(split, now):
    """The CTEs plan, chg, msg. Needs the CTEs q and asked_q before it (see features_sql)."""
    return masked_known_sql(split, now, asked_from="asked_q")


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
    asked = questions_values_sql(load_asked(split, now))
    return f"""
    with q as (
        select question_id, trip_id, last_stop_s_id::varchar as last_stop_s_id, target_s_id,
               horizon::integer as horizon
        from (values {rows}) v(question_id, trip_id, last_stop_s_id, target_s_id, horizon)
    ),
    asked_q as ({asked}),
    {known_sql(split, now)}, {groups}
    select * exclude (question_id, trip_id, last_stop_s_id)
    from q{joins}
    """


def group_dir(split, name, group):
    """Cache folder of one group; the key hashes its SQL plus the masked view."""
    probe = "2000-01-01 00:00:00"
    text = group(probe) + known_sql(split, probe)
    return CACHE / f"{name}_{hashlib.md5(text.encode()).hexdigest()[:8]}" / split


def group_sql(split, now, questions, group):
    rows = ",\n".join(
        f"({sql_str(r.question_id)}, {sql_str(r.trip_id)}, {sql_str(r.last_stop_s_id)}, "
        f"{sql_str(r.target_s_id)}, {int(r.horizon)})" for r in questions.itertuples())
    asked = questions_values_sql(load_asked(split, now))
    return f"""
    with q as (
        select question_id, trip_id, last_stop_s_id::varchar as last_stop_s_id, target_s_id,
               horizon::integer as horizon
        from (values {rows}) v(question_id, trip_id, last_stop_s_id, target_s_id, horizon)
    ),
    asked_q as ({asked}),
    {known_sql(split, now)},
    g as ({group(now)})
    select q.target_s_id, q.horizon, g.* exclude (question_id)
    from q left join g using (question_id)
    """


def build(split):
    """Return the questions of `split` with their label, weight and features."""
    questions = load_questions(split)
    nows = sorted(questions["now"].unique())
    out = questions
    for name, group in GROUPS.items():
        folder = group_dir(split, name, group)
        folder.mkdir(parents=True, exist_ok=True)
        parts = []
        for i, now in enumerate(nows, 1):
            now = pd.Timestamp(now)
            path = folder / f"{now:%Y%m%d_%H%M}.parquet"
            if not path.exists():
                started = time.time()
                df = query(group_sql(split, now, questions[questions["now"] == now], group))
                df.insert(0, "now", now)
                df.to_parquet(path, index=False)
                print(f"[{split} {name} {i}/{len(nows)}] {now}: {time.time() - started:.0f} s", flush=True)
            parts.append(pd.read_parquet(path))
        feats = pd.concat(parts, ignore_index=True)
        feats["now"] = feats["now"].astype(questions["now"].dtype)
        out = out.merge(feats, on=["now", "target_s_id", "horizon"], how="left", validate="1:1")
    return out


def main():
    for split in sys.argv[1:] or ["training", "val"]:
        df = build(split)
        print(f"{split}: {len(df)} questions, features: {feature_columns(df)}")


if __name__ == "__main__":
    main()
