"""Build training questions and labels for the WHOLE training week.

Questions: question_generator_v3.questions_sql (same rules as the course's val questions).
Labels:    method A = changed arrival in the latest fchg version of the target stop, plus:
  1. Confidence:
       confirmed_by_snapshot    = some version was recorded after the arrival time it reports
       confirmed_by_later_stop  = a later stop of the same trip received an update after that arrival
       label_confidence         = 1.0 if confirmed either way, else 0.5 (use as sample weight)
  2. Cancelled targets are dropped, as the course does (val has no question without `actual`).
  3. Plausibility flag `is_suspicious`: more than 5 min early, more than 180 min late,
     or departure before arrival at the target stop.
  4. last_update_after_arrival_min: minutes between the arrival and the last update
     (useful for studying the tail of the delay distribution).
  5. train_group (S / regional / long), mapped from category + filter_flag, learned from val.

Which `now`s: one every STEP_MIN minutes between HOUR_FROM and HOUR_TO each day (all val `now`s
fall between 06:00 and 21:00), and no later than 4 h before the end of the data, so every target
has had time to arrive.

Each `now` is written to data/training_labels/<now>.parquet as soon as it is finished, so the
script can be interrupted and restarted: `now`s that are already done are skipped.
data/ is git-ignored.

Output:
  data/training_labels_all.parquet    every question with all flags (for analysis)
  data/training_labels.parquet        usable rows only: not cancelled and with a label

Run from the repo root:  python notebooks/build_training_labels.py
"""
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))  # repo root, for src/
sys.path.insert(0, str(HERE))  # notebooks/, for question_generator_v3

import pandas as pd

from src.db import query
from question_generator_v3 import questions_sql

SPLIT = "training"
STEP_MIN = 60            # one `now` every 60 minutes
HOUR_FROM, HOUR_TO = 6, 21
END_MARGIN = pd.Timedelta(hours=4)

OUT_DIR = ROOT / "data" / "training_labels"
OUT_ALL = ROOT / "data" / "training_labels_all.parquet"
OUT_USABLE = ROOT / "data" / "training_labels.parquet"


def labels_sql(split, now):
    """Return the extra CTEs and the final SELECT, to be appended after questions_sql(split, now)."""
    return f"""
    , target_chg as (
        select s_id, snapshot_time, changed_ar, changed_dp, ar_status, ar_cancel_time
        from {split}.changes
        where s_id in (select target_s_id from mine)
    ),
    -- Method A: take the latest version, even if its changed_ar is empty (e.g. a cancellation)
    method_a as (
        select s_id,
               arg_max_null(changed_ar, snapshot_time)     as actual,
               arg_max_null(changed_dp, snapshot_time)     as actual_dp,
               arg_max_null(ar_status, snapshot_time)      as ar_status,
               arg_max_null(ar_cancel_time, snapshot_time) as ar_cancel_time,
               max(snapshot_time)                          as last_update_time,
               count(*)                                    as n_versions,
               -- Confirmation 1: some version was recorded after the arrival it reports
               -- (equivalent to method B having a value)
               bool_or(changed_ar is not null and snapshot_time >= changed_ar) as confirmed_by_snapshot
        from target_chg
        group by s_id
    ),
    -- Confirmation 2: latest update of a LATER stop of the same trip
    -- (trip = s_id without the trailing stop index)
    later_stops as (
        select m.target_s_id, max(c.snapshot_time) as last_later_stop_update
        from mine m
        join {split}.changes c
          on regexp_replace(c.s_id, '-[0-9]+$', '') = m.trip_id
         and cast(regexp_extract(c.s_id, '-([0-9]+)$', 1) as integer)
             > cast(regexp_extract(m.target_s_id, '-([0-9]+)$', 1) as integer)
        where c.snapshot_time >= timestamp '{now}'
          and c.snapshot_time <  timestamp '{now}' + interval 1 day
        group by m.target_s_id
    ),
    -- Category and filter_flag of the target stop, used to map train_group
    plan_target as (
        select s_id,
               arg_max(category, snapshot_time)    as category,
               arg_max(filter_flag, snapshot_time) as filter_flag
        from {split}.planned_stops
        where s_id in (select target_s_id from mine)
        group by s_id
    )
    select timestamp '{now}'         as now,
           m.trip_id,
           m.last_s_id               as last_stop_s_id,
           m.horizon,
           m.target_s_id,
           m.target_station,
           p.category,
           p.filter_flag,
           m.planned,
           a.actual,
           date_diff('minute', m.planned, a.actual)         as delay_min,
           a.actual_dp,
           a.ar_status,
           a.ar_cancel_time,
           a.n_versions,
           a.last_update_time,
           date_diff('minute', a.actual, a.last_update_time) as last_update_after_arrival_min,
           coalesce(a.confirmed_by_snapshot, false)            as confirmed_by_snapshot,
           coalesce(l.last_later_stop_update >= a.actual, false) as confirmed_by_later_stop
    from mine m
    left join method_a a    on a.s_id = m.target_s_id
    left join later_stops l on l.target_s_id = m.target_s_id
    left join plan_target p on p.s_id = m.target_s_id
    """


def train_group_map():
    """Map (category, filter_flag) to the most common train_group in the course's val questions.

    Uses only val metadata, never val delays. Returns two tables: an exact mapping on
    (category, filter_flag) and a fallback mapping on category alone.
    """
    df = query("""
        with plan_target as (
            select s_id,
                   arg_max(category, snapshot_time)    as category,
                   arg_max(filter_flag, snapshot_time) as filter_flag
            from val.planned_stops
            where s_id in (select target_s_id from val.questions)
            group by s_id
        )
        select p.category, p.filter_flag, q.train_group, count(*) as n
        from val.questions q
        join plan_target p on p.s_id = q.target_s_id
        group by all
    """)
    df = df.sort_values("n", ascending=False)
    exact = df.drop_duplicates(["category", "filter_flag"])
    # How clean is the mapping? Share of val questions whose group equals the mapped one
    print(f"train_group map: {len(exact)} (category, filter_flag) pairs, "
          f"covers {exact['n'].sum() / df['n'].sum():.1%} of val questions without conflict")
    by_category = (df.groupby(["category", "train_group"], dropna=False)["n"].sum().reset_index()
                     .sort_values("n", ascending=False).drop_duplicates("category"))
    return (exact[["category", "filter_flag", "train_group"]],
            by_category[["category", "train_group"]].rename(columns={"train_group": "train_group_by_category"}))


def list_nows():
    """Return all cut-off times `now` to generate questions for."""
    time_range = query(
        f"select min(snapshot_time) as first_snapshot, max(snapshot_time) as last_snapshot "
        f"from {SPLIT}.changes"
    )
    start = pd.Timestamp(time_range.loc[0, "first_snapshot"]).normalize()
    latest_allowed = pd.Timestamp(time_range.loc[0, "last_snapshot"]) - END_MARGIN
    nows = pd.date_range(start, latest_allowed, freq=f"{STEP_MIN}min")
    return [t for t in nows if HOUR_FROM <= t.hour + t.minute / 60 <= HOUR_TO]


def add_flags(df, exact_map, category_map):
    """Add train_group and the quality flags to one batch of questions."""
    df = df.merge(exact_map, on=["category", "filter_flag"], how="left")
    df = df.merge(category_map, on="category", how="left")
    df["train_group"] = df["train_group"].fillna(df.pop("train_group_by_category"))

    df["is_cancelled"] = (df["ar_status"] == "c") | df["ar_cancel_time"].notna()
    df["missing_label"] = df["actual"].isna()
    df["is_confirmed"] = df["confirmed_by_snapshot"] | df["confirmed_by_later_stop"]
    df["label_confidence"] = df["is_confirmed"].map({True: 1.0, False: 0.5})
    df["is_suspicious"] = ((df["delay_min"] < -5) | (df["delay_min"] > 180)
                           | (df["actual_dp"].notna() & (df["actual_dp"] < df["actual"])))
    df["is_usable"] = ~df["is_cancelled"] & ~df["missing_label"]
    return df


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    exact_map, category_map = train_group_map()
    nows = list_nows()
    print(f"{len(nows)} cut-offs, from {nows[0]} to {nows[-1]}")

    for i, now in enumerate(nows, 1):
        path = OUT_DIR / f"{now:%Y%m%d_%H%M}.parquet"
        if path.exists():
            continue
        started = time.time()
        df = query(questions_sql(SPLIT, str(now)) + labels_sql(SPLIT, str(now)))
        df = add_flags(df, exact_map, category_map)
        df.to_parquet(path, index=False)
        print(f"[{i}/{len(nows)}] {now}: {len(df)} questions, {time.time() - started:.0f} s", flush=True)

    all_questions = pd.concat([pd.read_parquet(p) for p in sorted(OUT_DIR.glob("*.parquet"))],
                              ignore_index=True)
    all_questions.insert(0, "question_id", [f"tr_{i}" for i in range(len(all_questions))])
    all_questions.to_parquet(OUT_ALL, index=False)
    usable = all_questions[all_questions["is_usable"]].reset_index(drop=True)
    usable.to_parquet(OUT_USABLE, index=False)

    # ---------------------------------------------------------------- summary
    print("\n=== SUMMARY ===")
    print("total questions:          ", len(all_questions))
    print("cancelled:                ", int(all_questions["is_cancelled"].sum()))
    print("missing label:            ",
          int((all_questions["missing_label"] & ~all_questions["is_cancelled"]).sum()))
    print("usable:                   ", len(usable))
    print("  confirmed (snapshot):   ", f"{usable['confirmed_by_snapshot'].mean():.1%}")
    print("  confirmed (later stop): ", f"{usable['confirmed_by_later_stop'].mean():.1%}")
    print("  confirmed (either):     ", f"{usable['is_confirmed'].mean():.1%}")
    print("  suspicious:             ", int(usable["is_suspicious"].sum()))
    print("  missing train_group:    ", int(usable["train_group"].isna().sum()))
    print("\nDelay by confirmation status (to see where the heavy tail is):")
    print(usable.groupby("is_confirmed")["delay_min"].describe(percentiles=[.5, .9, .99]).to_string())
    print("\nQuestions by horizon and train_group:")
    print(pd.crosstab(usable["train_group"], usable["horizon"], margins=True).to_string())
    print(f"\nSaved: {OUT_USABLE.relative_to(ROOT)} and {OUT_ALL.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
