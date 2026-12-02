"""Question generator, version 3.

Builds the questions for every val `now` and compares them with the course's val questions.

Rules (validated on val, 04.11 08:00: 907/907 questions, last stop 907/907):
1. Last stop:     among the stops whose fchg time (actual or estimated) is <= now, the one that
                  comes LAST IN THE TIMETABLE (planned order, not the largest fchg time, because
                  cancelled stops can carry an earlier time than the stop before them).
                  The planned time is NOT used to decide whether a stop has been reached.
2. Target:        first stop with planned arrival >= now + horizon.
3. Shared target: if several horizons point to the same stop, keep only the largest horizon.
4. Data leakage:  every plan snapshot may be used (the timetable is published in advance);
                  fchg snapshots only up to `now`.
5. Snapshot time: a snapshot taken at HH:MM:01 counts as HH:MM.
6. Running train: trip start (last 10 digits of trip_id) <= now.
7. Excluded:      Bus, GV, HSB, SOE, DWE and SDG (the course never asks about them on val).
8. Full trips:    all stops of a running train are used, however far ahead they are
                  (night trains from abroad: up to 16 h to the next stop).

Run from the repo root:  python notebooks/question_generator_v3.py
"""
import sys
from pathlib import Path

# Make the repo root (and therefore src/) importable, since this file lives in notebooks/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd

from src.db import query

SPLIT = "val"

# Categories without val questions: Bus, GV and HSB appear in the val timetable but are never
# asked about; SOE, DWE and SDG only appear in the training split.
EXCLUDED_CATEGORIES = ("Bus", "GV", "HSB", "SOE", "DWE", "SDG")


def questions_sql(split, now):
    """Return the DuckDB SQL that builds our questions for a single `now`.

    The result is a WITH ... chain whose last CTE is `mine`. It works for any split
    (the training split has no questions table, so nothing here depends on it).
    """
    excluded = ", ".join(f"'{c}'" for c in EXCLUDED_CATEGORIES)
    return f"""
    with
    -- 1. Planned stops: all plan snapshots (the timetable is public in advance), latest version
    --    per stop. Keep ALL stops of trips that started within the last 2 days (trip start =
    --    last 10 digits of trip_id). A time window on the stops themselves would miss night
    --    trains from abroad, whose next stop in the data can be up to 16 h away.
    plan as (
        select * exclude (rn) from (
            select *, row_number() over (partition by s_id order by snapshot_time desc) as rn
            from {split}.planned_stops
            where strptime(regexp_extract(trip_id, '([0-9]{{10}})$', 1), '%y%m%d%H%M')
                  between timestamp '{now}' - interval 2 day and timestamp '{now}'
              and coalesce(category, '') not in ({excluded})
        ) where rn = 1
    ),
    -- 2. Changes: only what is known at `now` (a snapshot at HH:MM:01 counts as HH:MM).
    chg as (
        select * exclude (rn) from (
            select *, row_number() over (partition by s_id order by snapshot_time desc) as rn
            from {split}.changes
            where snapshot_time < timestamp '{now}' + interval 1 minute
        ) where rn = 1
    ),
    -- 3. One row per stop. reached_time comes from fchg only (rule 1).
    stops as (
        select p.trip_id, p.stop_idx, p.s_id, p.station, p.planned_ar,
               coalesce(p.planned_ar, p.planned_dp)  as planned_time,
               coalesce(c.changed_ar, c.changed_dp) as reached_time
        from plan p
        left join chg c using (s_id)
    ),
    -- 4. Running trains: trip start (last 10 digits of trip_id, YYMMDDHHmm) <= now.
    --    Last stop = the reached stop that comes last in the timetable (largest planned time).
    trips as (
        select trip_id,
               arg_max(s_id, planned_time) filter (where reached_time <= timestamp '{now}') as last_s_id
        from stops
        group by trip_id
        having strptime(regexp_extract(trip_id, '([0-9]{{10}})$', 1), '%y%m%d%H%M')
               <= timestamp '{now}'
    ),
    -- 5. For each horizon: the first stop with planned arrival >= now + horizon.
    cand as (
        select t.trip_id, t.last_s_id, h.horizon,
               s.s_id as target_s_id, s.station as target_station, s.planned_ar as planned,
               row_number() over (partition by t.trip_id, h.horizon
                                  order by s.planned_ar, s.stop_idx) as rn
        from trips t
        cross join (select unnest([10, 30, 60]) as horizon) h
        join stops s on s.trip_id = t.trip_id
        where s.planned_ar >= timestamp '{now}' + to_minutes(h.horizon)
    ),
    -- 6. If several horizons share the same target stop, keep the largest horizon.
    mine as (
        select trip_id, last_s_id, target_s_id, target_station, planned,
               max(horizon) as horizon
        from cand
        where rn = 1
        group by all
    )
    """


def course_sql(split, now):
    """Return an extra CTE holding the course's questions for one `now` (only val has them).

    Append it to the output of questions_sql.
    """
    return f"""
    , course as (
        select * from {split}.questions where now = timestamp '{now}'
    )
    """


JOINED = """
    from mine m
    full outer join course c on m.target_s_id = c.target_s_id and m.horizon = c.horizon
"""

SUMMARY = """
    select
        count(*) filter (where m.target_s_id is not null and c.target_s_id is not null) as in_both,
        count(*) filter (where c.target_s_id is null)                                     as only_ours,
        count(*) filter (where m.target_s_id is null)                                     as only_course,
        count(*) filter (where m.target_s_id is not null and c.target_s_id is not null
                         and coalesce(m.last_s_id, '') = coalesce(c.last_stop_s_id, '')) as last_stop_match,
        count(*) filter (where m.planned = c.planned)                                     as planned_match
""" + JOINED


def main():
    """Run the comparison for all val cut-offs and print the results."""
    nows = query(f"select distinct now from {SPLIT}.questions order by now")["now"].astype(str).tolist()

    summaries = []
    for now in nows:
        summary = query(questions_sql(SPLIT, now) + course_sql(SPLIT, now) + SUMMARY)
        summary.insert(0, "now", now)
        summaries.append(summary)
        print("done", now)  # progress

    result = pd.concat(summaries, ignore_index=True)
    print()
    print(result.to_string(index=False))
    print("\nTOTAL:")
    print(result.drop(columns="now").sum().to_string())


# Run only when this file is executed directly, not when it is imported by another module
if __name__ == "__main__":
    main()
