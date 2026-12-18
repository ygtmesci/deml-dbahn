"""Question generator, version 2: same questions as generate.py, plus hiding DB's forecasts.

Why (docs/train-val-mismatch.md): in val and test the course deleted DB's forecasts for the
upcoming stops of every train it asks about. Our training data still has them, so a model trained
on it learns to copy DB's forecast and fails on val/test. This file adds what is needed to hide
the same thing in training:

  1. Find the exact rule the course used (Actions 1 and 2), by looking at val:
       after_last_stop    hide updates of stops after the last reached stop
       planned_after_now  hide updates of stops whose planned time is after `now`
       both               hide both (the safe choice if val can't tell them apart)
     and whether messages of those stops are hidden too.
     The result is saved to data/mask_rule.json and read by labels_v2.py.
  2. masked_known_sql(): the shared "what was known at `now`" view (Action 3) that applies the
     rule to `changes` and `messages`. Features must read only this view.
  3. leak_check_sql(): a check that fails if an asked train still has an update of an upcoming
     stop (Action 5).

The question rules (Action 4) stay those of generate.py, validated on val, with one change: the
last stop must be planned at or before `now` (see questions_sql). DB's forecasts of OTHER trains
stay visible (Action 7): only the asked trains are masked.

Run from the repo root:
    python -m src.questions.generate_v2            # find the masking rule on val
    python -m src.questions.generate_v2 compare    # check the questions against the course's val questions
"""
import json
import sys
from pathlib import Path

import pandas as pd

from src.db import query
from src.questions.generate import EXCLUDED_CATEGORIES, SUMMARY, course_sql

ROOT = Path(__file__).resolve().parents[2]
RULE_FILE = ROOT / "data" / "mask_rule.json"

# Version of the question rules below. labels_v2 keeps its per-`now` cache in a folder with this
# name, so changing the rules never reuses old questions. Bump it whenever questions_sql changes.
QUESTIONS_VERSION = "q3"

MASK_RULES = ("after_last_stop", "planned_after_now", "both")
DEFAULT_RULE = "both"          # used until main() has been run: hides the most, so it can't leak
DEFAULT_MASK_MESSAGES = True
# A group counts as "hidden" if at most 10 % of its stops have data, and as "visible" if at least
# 50 % do (raw data: about 70 % of upcoming stops have an update). A few exceptions are normal:
# on val, 65 of 1,998 late stops (3.3 %) still had an update, although the rest was clearly hidden.
HIDDEN_SHARE = 0.10
VISIBLE_SHARE = 0.50
HISTORY = "interval 2 day"     # how far back updates are read (trains started within the last 2 days)
DATA_LAG_MIN = 10   # val: the newest snapshot at `now` is 10 min old (every val `now` starts a fchg gap)


def known_until(now):
    """SQL: snapshots strictly before this are visible at `now` (a snapshot at HH:MM:01 counts as HH:MM)."""
    return f"timestamp '{now}' - interval {DATA_LAG_MIN - 1} minute"

# ------------------------------------------------------------------ the questions

def questions_sql(split, now):
    """Return the DuckDB SQL that builds our questions for a single `now` (last CTE: `mine`).

    Same rules as generate.py (see its docstring), with ONE change to rule 1 (version q2):

    1. Last stop: among the stops whose fchg time is <= now AND whose PLANNED time is <= now, the
       one that comes last in the timetable.

    Why: a train running early can reach a stop before its planned time. In val such a stop is never
    the last stop (0 of 52,836 stops of asked trains), because the course hides every stop planned
    after `now`. Without this rule about 0.7 % of training questions had such a last stop, and the
    mask then hid its update (leak check: last stop with update 99.3 % in training, 100 % in val).
    """
    excluded = ", ".join(f"'{c}'" for c in EXCLUDED_CATEGORIES)
    return f"""
    with
    plan as (
        select * exclude (rn) from (
            select *, row_number() over (partition by s_id order by snapshot_time desc) as rn
            from {split}.planned_stops
            where strptime(regexp_extract(trip_id, '([0-9]{{10}})$', 1), '%y%m%d%H%M')
                  between timestamp '{now}' - interval 2 day and timestamp '{now}'
              and coalesce(category, '') not in ({excluded})
        ) where rn = 1
    ),
    chg as (
        select * exclude (rn) from (
            select *, row_number() over (partition by s_id order by snapshot_time desc) as rn
            from {split}.changes
            where snapshot_time < {known_until(now)}
        ) where rn = 1
    ),
    stops as (
        select p.trip_id, p.stop_idx, p.s_id, p.station, p.planned_ar,
               coalesce(p.planned_ar, p.planned_dp)  as planned_time,
               coalesce(c.changed_ar, c.changed_dp) as reached_time
        from plan p
        left join chg c using (s_id)
    ),
    -- Last stop: reached (fchg time <= now) AND planned at or before now (new in q2)
    trips as (
        select trip_id,
               arg_max(s_id, planned_time) filter (where reached_time <= timestamp '{now}'
                                                     and planned_time <= timestamp '{now}') as last_s_id
        from stops
        group by trip_id
        having strptime(regexp_extract(trip_id, '([0-9]{{10}})$', 1), '%y%m%d%H%M')
               <= timestamp '{now}'
    ),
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
    mine as (
        select trip_id, last_s_id, target_s_id, target_station, planned,
               max(horizon) as horizon
        from cand
        where rn = 1
        group by all
    )
    """


def compare_with_course():
    """Check that the q2 rules still give the course's val questions (like generate.py's main)."""
    split = "val"
    nows = query(f"select distinct now from {split}.questions order by now")["now"].astype(str).tolist()
    parts = []
    for now in nows:
        part = query(questions_sql(split, now) + course_sql(split, now) + SUMMARY)
        part.insert(0, "now", now)
        parts.append(part)
        print("done", now, flush=True)
    result = pd.concat(parts, ignore_index=True)
    print()
    print(result.to_string(index=False))
    print("\nTOTAL:")
    print(result.drop(columns="now").sum().to_string())


# ------------------------------------------------------------------ small SQL helpers

def trip_of(s_id):
    """SQL: the trip of a stop id (s_id without the trailing stop index)."""
    return f"regexp_replace({s_id}, '-[0-9]+$', '')"


def idx_of(s_id):
    """SQL: the stop index of a stop id (last number of s_id), NULL if there is none."""
    return f"try_cast(nullif(regexp_extract(coalesce({s_id}, ''), '-([0-9]+)$', 1), '') as integer)"


def upcoming_sql(rule, now, stop_idx, last_idx, planned_time):
    """SQL condition: TRUE if this stop of an asked train counts as 'upcoming' (so it is hidden).

    stop_idx      the stop's index in the trip
    last_idx      index of the train's last reached stop (NULL if it hasn't reached any stop yet)
    planned_time  the stop's planned time (NULL if the stop is not in the timetable, e.g. an added
                  stop; such stops are treated as upcoming, to be safe)
    """
    after_last = f"({stop_idx} > coalesce({last_idx}, -1))"
    after_now = f"({planned_time} is null or {planned_time} > timestamp '{now}')"
    if rule == "after_last_stop":
        return after_last
    if rule == "planned_after_now":
        return after_now
    if rule == "both":
        return f"({after_last} or {after_now})"
    raise ValueError(f"unknown rule {rule!r}, use one of {MASK_RULES}")


def load_rule():
    """Return (rule, mask_messages): from data/mask_rule.json if main() was run, else the defaults."""
    if RULE_FILE.exists():
        saved = json.loads(RULE_FILE.read_text())
        return saved["rule"], saved["mask_messages"]
    print(f"note: {RULE_FILE.relative_to(ROOT)} not found, using rule={DEFAULT_RULE!r}, "
          f"mask_messages={DEFAULT_MASK_MESSAGES} (run python -m src.questions.generate_v2)")
    return DEFAULT_RULE, DEFAULT_MASK_MESSAGES


# ------------------------------------------------------------------ the shared masked view

def masked_known_sql(split, now, rule=None, mask_messages=None, asked_from="q"):
    """CTEs plan, chg and msg (no leading WITH, no trailing comma): the data that may be used at `now`.

    Same as known_sql() in src/features/build.py, but DB's forecasts of the asked trains are hidden.
    It must come AFTER a CTE `q` with at least the columns trip_id and last_stop_s_id
    (one row per question at this `now`; several questions of one train are fine).

        with q as (...), {masked_known_sql(split, now)}, my_feature as (...) select ...

    plan  latest timetable version per stop (not masked: the timetable is public in advance)
    chg   change rows recorded by `now`, without the upcoming stops of the asked trains
    msg   message rows recorded by `now`, same (only if mask_messages); station-wide messages stay
    """
    if rule is None or mask_messages is None:
        saved_rule, saved_messages = load_rule()
        rule = rule or saved_rule
        mask_messages = saved_messages if mask_messages is None else mask_messages

    hide = upcoming_sql(rule, now, idx_of("x.s_id"), "a.last_idx",
                        "coalesce(p.planned_ar, p.planned_dp)")
    window = (f"x.snapshot_time < {known_until(now)} "
              f"and x.snapshot_time >= timestamp '{now}' - {HISTORY}")
    msg_hide = f"a.trip_id is not null and {hide}" if mask_messages else "false"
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
          and trip_start between timestamp '{now}' - interval 2 day and timestamp '{now}' + interval 1 day
    ),
    -- the trains that are asked about at `now`, with the index of their last reached stop
    asked as (
        select trip_id, max({idx_of("last_stop_s_id")}) as last_idx
        from {asked_from}
        group by trip_id
    ),
    chg as (
        select x.*
        from {split}.changes x
        left join asked a on a.trip_id = {trip_of("x.s_id")}
        left join plan p  on p.s_id = x.s_id
        where {window}
          and not coalesce(a.trip_id is not null and {hide}, false)
    ),
    msg as (
        select x.*
        from {split}.messages x
        left join asked a on a.trip_id = {trip_of("x.s_id")} and coalesce(x.s_id, '') <> ''
        left join plan p  on p.s_id = x.s_id
        where {window}
          and not coalesce({msg_hide}, false)
    )
    """


def questions_values_sql(df):
    """CTE body for `q` from a DataFrame with the columns trip_id and last_stop_s_id."""
    def lit(v):
        return "null" if pd.isna(v) else "'" + str(v).replace("'", "''") + "'"
    rows = ",\n".join(f"({lit(r.trip_id)}, {lit(r.last_stop_s_id)})"
                      for r in df[["trip_id", "last_stop_s_id"]].drop_duplicates().itertuples())
    return f"select * from (values {rows}) v(trip_id, last_stop_s_id)"


def leak_check_sql(split, now, rule=None, mask_messages=None):
    """Count, per check, the asked trains' upcoming stops that still have data in the masked view.

    Needs a CTE `q` before it, like masked_known_sql. Every n_leak_* must be 0. The other columns
    let you compare training with val (Action 5): big differences point to another mismatch.
    'planned after now' is used for the comparison because it does not depend on the rule.
    """
    if rule is None:
        rule, _ = load_rule()
    upcoming = upcoming_sql(rule, now, "s.stop_idx", "s.last_idx",
                            "coalesce(s.planned_ar, s.planned_dp)")
    return masked_known_sql(split, now, rule, mask_messages) + f"""
    , s as (
        select p.*, a.last_idx
        from plan p join asked a using (trip_id)
    ),
    stop_flags as (
        select s.s_id, s.trip_id,
               {upcoming}                                                        as is_upcoming,
               coalesce(s.planned_ar, s.planned_dp) > timestamp '{now}'         as planned_after_now,
               s.stop_idx = s.last_idx                                           as is_last_stop,
               exists (select 1 from chg c where c.s_id = s.s_id)                as has_chg,
               exists (select 1 from msg m where m.s_id = s.s_id)                as has_msg
        from s
    )
    select count(distinct trip_id)                                            as n_asked_trains,
           count(*) filter (where is_upcoming and has_chg)                    as n_leak_chg,
           count(*) filter (where is_upcoming and has_msg)                    as n_leak_msg,
           avg(has_chg::int) filter (where planned_after_now)                 as share_future_with_chg,
           avg(has_chg::int) filter (where is_last_stop)                      as share_last_stop_with_chg,
           avg(has_chg::int) filter (where not planned_after_now)             as share_past_with_chg
    from stop_flags
    """


# ------------------------------------------------------------------ Actions 1 and 2: find the rule on val

def rule_evidence_sql(split, now):
    """For one val `now`: how many stops of each kind have an update / a message recorded before `now`.

    Asked trains (with a question at `now`) are split into four kinds of stops, using the course's
    own last_stop_s_id:
        after_last  planned_after_now
        True        True       upcoming in both rules       -> should be empty (doc: 0 of 26,913)
        True        False      late train, not reached yet  -> empty only under after_last_stop
        False       True       early train, already reached -> empty only under planned_after_now
        False       False      past stops                   -> should have data
    Running trains without a question are counted too, as a comparison (asked = False).
    """
    now_ts = f"timestamp '{now}'"
    window = (f"snapshot_time < {now_ts} + interval 1 minute "
              f"and snapshot_time >= {now_ts} - {HISTORY}")
    return f"""
    with
    q as (
        select {trip_of("target_s_id")} as trip_id, max({idx_of("last_stop_s_id")}) as last_idx
        from {split}.questions
        where now = {now_ts}
        group by all
    ),
    plan as (
        select * from (
            select *, row_number() over (partition by s_id order by snapshot_time desc) as rn
            from {split}.planned_stops
            where strptime(regexp_extract(trip_id, '([0-9]{{10}})$', 1), '%y%m%d%H%M')
                  between {now_ts} - interval 2 day and {now_ts}
        ) where rn = 1
    ),
    stops as (
        select p.s_id,
               q.trip_id is not null                                     as asked,
               case when q.trip_id is not null
                    then p.stop_idx > coalesce(q.last_idx, -1) end       as after_last,
               coalesce(p.planned_ar, p.planned_dp) > {now_ts}           as planned_after_now
        from plan p
        left join q using (trip_id)
    ),
    with_chg as (select distinct s_id from {split}.changes  where {window}),
    with_msg as (select distinct s_id from {split}.messages where {window})
    select s.asked, s.after_last, s.planned_after_now,
           count(*)       as n_stops,
           count(c.s_id)  as n_with_chg,
           count(m.s_id)  as n_with_msg
    from stops s
    left join with_chg c on c.s_id = s.s_id
    left join with_msg m on m.s_id = s.s_id
    where s.planned_after_now is not null
    group by all
    """


def decide(evidence):
    """Pick the rule from the summed evidence table. Returns a dict that is saved as JSON."""
    def group(asked, after_last, after_now):
        rows = evidence[(evidence["asked"] == asked)
                        & (evidence["planned_after_now"] == after_now)
                        & ((evidence["after_last"] == after_last) if after_last is not None
                           else evidence["after_last"].isna())]
        n = int(rows["n_stops"].sum())
        return {"n_stops": n,
                "share_chg": float(rows["n_with_chg"].sum() / n) if n else None,
                "share_msg": float(rows["n_with_msg"].sum() / n) if n else None}

    groups = {
        "upcoming (after last stop, planned after now)": group(True, True, True),
        "late (after last stop, planned before now)":    group(True, True, False),
        "early (reached, planned after now)":            group(True, False, True),
        "past (reached, planned before now)":            group(True, False, False),
        "not asked, planned after now":                  group(False, None, True),
    }
    up, late, early = (groups[k] for k in list(groups)[:3])

    def hidden(g, key="share_chg"):
        return g["n_stops"] > 0 and g[key] <= HIDDEN_SHARE

    def visible(g, key="share_chg"):
        return g["n_stops"] > 0 and g[key] >= VISIBLE_SHARE

    # Late stops with data rule out after_last_stop; early stops with data rule out planned_after_now.
    not_a, not_b = visible(late), visible(early)
    if not_a and not_b:
        rule, why = DEFAULT_RULE, "neither rule fits val, hiding both to be safe: look at the data"
    elif not_a:
        rule, why = "planned_after_now", "late trains keep updates of stops not reached yet"
    elif not_b:
        rule, why = "after_last_stop", "early trains keep updates of stops reached before their planned time"
    elif hidden(late) and hidden(early):
        rule, why = "both", "late and early stops are both hidden"
    elif hidden(late):
        rule, why = "both", ("late trains' unreached stops are hidden (so not planned_after_now), and val has "
                             "no early-train stops to tell after_last_stop from both: hiding both to be safe")
    else:
        rule, why = DEFAULT_RULE, "val can't tell the rules apart (too few late or early stops), hiding both to be safe"
    if not hidden(up):
        why += f" | WARNING: upcoming stops are not empty in val ({up['share_chg']:.1%}), check the data"

    # Messages: hide them unless val shows asked trains keeping messages on upcoming stops
    mask_messages = not visible(up, "share_msg")
    return {"rule": rule, "why": why, "mask_messages": mask_messages, "groups": groups}


def main():
    """Find the masking rule on val, save it to data/mask_rule.json and print the evidence."""
    split = "val"
    nows = query(f"select distinct now from {split}.questions order by now")["now"].astype(str).tolist()
    parts = []
    for now in nows:
        part = query(rule_evidence_sql(split, now))
        part.insert(0, "now", now)
        parts.append(part)
        print("done", now, flush=True)
    evidence = pd.concat(parts, ignore_index=True)

    print("\nStops with data recorded before `now`, summed over all val cut-offs:")
    total = (evidence.groupby(["asked", "after_last", "planned_after_now"], dropna=False)
             [["n_stops", "n_with_chg", "n_with_msg"]].sum().reset_index())
    print(total.to_string(index=False))

    result = decide(evidence)
    print("\nGroups:")
    for name, g in result["groups"].items():
        chg = "-" if g["share_chg"] is None else f"{g['share_chg']:.1%}"
        msg = "-" if g["share_msg"] is None else f"{g['share_msg']:.1%}"
        print(f"  {name:48s} stops {g['n_stops']:7d}   with update {chg:>6s}   with message {msg:>6s}")
    print(f"\nRULE: {result['rule']}  ({result['why']})")
    print(f"MASK MESSAGES: {result['mask_messages']}")

    RULE_FILE.parent.mkdir(parents=True, exist_ok=True)
    RULE_FILE.write_text(json.dumps(result, indent=2))
    print(f"Saved to {RULE_FILE.relative_to(ROOT)}")


if __name__ == "__main__":
    if sys.argv[1:] == ["compare"]:
        compare_with_course()
    else:
        main()