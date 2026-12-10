"""Build training questions and labels for the WHOLE training week, version 2.

What is new compared to labels.py (see docs/train-val-mismatch.md):
  - The labels are UNCHANGED (Action 4: the label is the answer, it may use data after `now`).
    The questions come from generate_v2.questions_sql: the same rules as generate.py, except that
    the last stop must be planned at or before `now` (changes last_stop_s_id for about 0.7 %).
  - Each question gets columns that show how much of DB's forecast the course would hide for it:
       n_hidden_stops, n_hidden_chg_rows  upcoming stops of this train with an update before `now`,
                                          and how many update rows that is (hidden by the mask)
       target_forecast_known              DB had already published a time for the TARGET stop
                                          before `now`, i.e. the answer was almost in the data
       mask_rule                          the rule used (from data/mask_rule.json)
  - After building, a leak check (Action 5) runs the masked view of generate_v2.masked_known_sql on
    some training and val cut-offs: no asked train may keep an update of an upcoming stop, and the
    shares of stops with data are printed side by side for training and val.
  - Output goes to new files (*_v2), so labels.py's output is not overwritten.

Run `python -m src.questions.generate_v2` first, so the rule found on val is used.

Questions: src.questions.generate_v2.questions_sql (rules of the course's val questions).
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

Each `now` is written to data/training_labels_v2_<QUESTIONS_VERSION>/<now>.parquet as soon as it is finished, so the
script can be interrupted and restarted: `now`s that are already done are skipped.
data/ is git-ignored.

Output:
  data/training_labels_v2_q2/<now>.parquet  one file per cut-off (restartable)
  data/training_labels_all_v2.parquet    every question with all flags (for analysis)
  data/training_labels_v2.parquet        usable rows only: not cancelled and with a label
  data/mask_check_v2.csv                 the leak check results

Run from the repo root:  python -m src.questions.labels_v2
"""
import time
from pathlib import Path

import pandas as pd

from src.db import query
from src.questions.generate_v2 import (HISTORY, QUESTIONS_VERSION, idx_of, leak_check_sql, load_rule,
                                       questions_sql, questions_values_sql, trip_of, upcoming_sql)

ROOT = Path(__file__).resolve().parents[2]

SPLIT = "training"
STEP_MIN = 60            # one `now` every 60 minutes
HOUR_FROM, HOUR_TO = 6, 21
END_MARGIN = pd.Timedelta(hours=4)
CHECK_EVERY = 24         # leak check on every 24th training cut-off (and on every val cut-off)

# one cache folder per version of the question rules, so a rule change never reuses old questions
OUT_DIR = ROOT / "data" / f"training_labels_v2_{QUESTIONS_VERSION}"
OUT_ALL = ROOT / "data" / "training_labels_all_v2.parquet"
OUT_USABLE = ROOT / "data" / "training_labels_v2.parquet"
OUT_CHECK = ROOT / "data" / "mask_check_v2.csv"


def hidden_sql(split, now, rule):
    """Extra CTEs: what the mask would hide for each asked train (diagnostics only, not features).

    Uses the CTEs plan and mine from questions_sql.
    """
    upcoming = upcoming_sql(rule, now, idx_of("c.s_id"), idx_of("m.last_s_id"),
                            "coalesce(p.planned_ar, p.planned_dp)")
    window = (f"c.snapshot_time < timestamp '{now}' + interval 1 minute "
              f"and c.snapshot_time >= timestamp '{now}' - {HISTORY}")
    return f"""
    , asked_trains as (
        select distinct trip_id, last_s_id from mine
    ),
    -- update rows of upcoming stops that were recorded before `now`: DB's forecasts
    hidden as (
        select m.trip_id, count(*) as n_hidden_chg_rows, count(distinct c.s_id) as n_hidden_stops
        from asked_trains m
        join {split}.changes c on {trip_of("c.s_id")} = m.trip_id
        left join plan p on p.s_id = c.s_id
        where {window} and {upcoming}
        group by m.trip_id
    ),
    -- did DB already publish a time for the target stop before `now`?
    target_known as (
        select distinct c.s_id
        from {split}.changes c
        where c.s_id in (select target_s_id from mine) and {window}
    )
    """


def labels_sql(split, now, rule):
    """Return the extra CTEs and the final SELECT, to be appended after questions_sql(split, now)."""
    return hidden_sql(split, now, rule) + f"""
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
           coalesce(l.last_later_stop_update >= a.actual, false) as confirmed_by_later_stop,
           coalesce(h.n_hidden_stops, 0)                       as n_hidden_stops,
           coalesce(h.n_hidden_chg_rows, 0)                    as n_hidden_chg_rows,
           tk.s_id is not null                                 as target_forecast_known,
           '{rule}'                                            as mask_rule
    from mine m
    left join method_a a     on a.s_id = m.target_s_id
    left join later_stops l  on l.target_s_id = m.target_s_id
    left join plan_target p  on p.s_id = m.target_s_id
    left join hidden h       on h.trip_id = m.trip_id
    left join target_known tk on tk.s_id = m.target_s_id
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


def leak_check(all_questions, rule, mask_messages):
    """Action 5: run the masked view on some training cut-offs and on every val cut-off.

    Training uses ALL generated questions (also cancelled ones) as the asked trains, val uses the
    course's questions. Returns one row per cut-off; every n_leak_* must be 0.
    """
    rows = []
    training_nows = sorted(all_questions["now"].unique())[::CHECK_EVERY]
    for now in training_nows:
        at_now = all_questions[all_questions["now"] == now]
        sql = (f"with q as ({questions_values_sql(at_now)}),"
               + leak_check_sql(SPLIT, str(pd.Timestamp(now)), rule, mask_messages))
        rows.append(query(sql).assign(split=SPLIT, now=pd.Timestamp(now)))
    val_nows = query("select distinct now from val.questions order by now")["now"].tolist()
    for now in val_nows:
        q = (f"select {trip_of('target_s_id')} as trip_id, last_stop_s_id "
             f"from val.questions where now = timestamp '{now}'")
        sql = f"with q as ({q})," + leak_check_sql("val", str(now), rule, mask_messages)
        rows.append(query(sql).assign(split="val", now=pd.Timestamp(now)))
    check = pd.concat(rows, ignore_index=True)
    return check[["split", "now"] + [c for c in check.columns if c not in ("split", "now")]]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rule, mask_messages = load_rule()
    print(f"mask rule: {rule}, mask messages: {mask_messages}")
    exact_map, category_map = train_group_map()
    nows = list_nows()
    print(f"{len(nows)} cut-offs, from {nows[0]} to {nows[-1]}")

    for i, now in enumerate(nows, 1):
        path = OUT_DIR / f"{now:%Y%m%d_%H%M}.parquet"
        if path.exists():
            continue
        started = time.time()
        df = query(questions_sql(SPLIT, str(now)) + labels_sql(SPLIT, str(now), rule))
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

    # ---------------------------------------------------------------- what the mask hides
    print(f"\n=== DB FORECASTS (rule: {rule}) ===")
    print("questions whose train had hidden forecasts:",
          f"{(usable['n_hidden_stops'] > 0).mean():.1%}")
    print("questions where DB had already published a time for the target:",
          f"{usable['target_forecast_known'].mean():.1%}")
    print("hidden update rows per question (median / mean):",
          f"{usable['n_hidden_chg_rows'].median():.0f} / {usable['n_hidden_chg_rows'].mean():.1f}")

    # ---------------------------------------------------------------- leak check (Action 5)
    print("\n=== LEAK CHECK (masked view) ===")
    check = leak_check(all_questions, rule, mask_messages)
    check.to_csv(OUT_CHECK, index=False)
    print(check.to_string(index=False))
    print("\nMean per split (the shares should be similar for training and val):")
    print(check.drop(columns="now").groupby("split").mean().to_string())
    leaks = int(check["n_leak_chg"].sum() + check["n_leak_msg"].sum())
    print("\nLEAK CHECK:", "OK, no asked train keeps an upcoming update" if leaks == 0
          else f"FAILED, {leaks} upcoming stops still have data")

    print(f"\nSaved: {OUT_USABLE.relative_to(ROOT)}, {OUT_ALL.relative_to(ROOT)}, "
          f"{OUT_CHECK.relative_to(ROOT)}")


if __name__ == "__main__":
    main()