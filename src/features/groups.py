"""Feature groups.

Each group is a function `now -> SQL` returning one row per question_id plus its feature columns.
It may read these CTEs (see known_sql in build.py):
  q     the questions at this `now`: question_id, trip_id, last_stop_s_id, target_s_id, horizon
  plan  latest timetable version per stop
  chg   change rows known at `now`
  msg   message rows known at `now`
Never read <split>.changes or <split>.messages directly: everything must go through known_sql.
Do not repeat question columns (horizon is already a feature).

To add a group: write the function, add it to GROUPS, and bump FEATURE_VERSION in build.py.
"""


def last_stop(now):
    """Example group: delay at the last reached stop, from its latest known update."""
    return f"""
    select q.question_id,
           coalesce(date_diff('minute', l.planned_dp, c.changed_dp),
                    date_diff('minute', l.planned_ar, c.changed_ar)) as last_delay
    from q
    left join plan l on l.s_id = q.last_stop_s_id
    left join (
        select * from chg
        where s_id in (select last_stop_s_id from q)
        qualify row_number() over (partition by s_id order by snapshot_time desc) = 1
    ) c on c.s_id = q.last_stop_s_id
    """


GROUPS = {"last_stop": last_stop}
