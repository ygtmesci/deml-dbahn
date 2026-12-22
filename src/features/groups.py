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


# Delay of every stop of the trips, from its latest known update (shared by the groups below).
# Delay = arrival delay, or departure delay if there is no arrival time. Minutes, early is negative.
STOP_DELAY = """
    select p.s_id, p.trip_id, p.stop_idx, p.eva,
           coalesce(p.planned_ar, p.planned_dp) as planned_time,
           c.changed_ar, c.changed_dp,
           coalesce(date_diff('minute', p.planned_ar, c.changed_ar),
                    date_diff('minute', p.planned_dp, c.changed_dp)) as delay
    from plan p
    join (select * from chg
          qualify row_number() over (partition by s_id order by snapshot_time desc) = 1) c
      using (s_id)
"""


def trip_so_far(now):
    """The train's progress so far and the way ahead.

    delay_prev1, delay_prev2   delay at the 1st / 2nd stop before the last stop (with a known delay)
    delay_change_1, _2         delay at the last stop minus delay_prev1 / delay_prev2 (the trend)
    stops_to_target            stops between the last stop and the target (index difference)
    planned_min_last_to_target planned minutes from the last stop's planned time to the target's
    planned_min_now_to_target  planned minutes from `now` to the target's planned arrival
    min_since_last_arrival     minutes between the last stop's arrival and `now`

    Reads only the last stop, stops before it, and the public timetable. The asked train's upcoming
    stops are masked in chg, so nothing here can see DB's forecast for them.
    """
    return f"""
    select q.question_id,
           pv.delay_prev1,
           pv.delay_prev2,
           cur.delay - pv.delay_prev1 as delay_change_1,
           cur.delay - pv.delay_prev2 as delay_change_2,
           t.stop_idx - l.stop_idx    as stops_to_target,
           date_diff('minute', coalesce(l.planned_dp, l.planned_ar), t.planned_ar)
                                      as planned_min_last_to_target,
           date_diff('minute', timestamp '{now}', t.planned_ar) as planned_min_now_to_target,
           date_diff('minute', coalesce(cur.changed_ar, cur.changed_dp), timestamp '{now}')
                                      as min_since_last_arrival
    from q
    left join plan l on l.s_id = q.last_stop_s_id
    left join plan t on t.s_id = q.target_s_id
    left join ({STOP_DELAY}) cur on cur.s_id = q.last_stop_s_id
    left join (
        select question_id,
               max(delay) filter (where rk = 1) as delay_prev1,
               max(delay) filter (where rk = 2) as delay_prev2
        from (
            select q2.question_id, d.delay,
                   row_number() over (partition by q2.question_id order by d.stop_idx desc) as rk
            from q q2
            join plan l2 on l2.s_id = q2.last_stop_s_id
            join ({STOP_DELAY}) d on d.trip_id = l2.trip_id and d.stop_idx < l2.stop_idx
            where d.delay is not null
        )
        where rk <= 2
        group by question_id
    ) pv on pv.question_id = q.question_id
    """


def schedule(now):
    """Time, train type and position in the trip. Reads only q, plan and main.stations (no leak risk)."""
    return f"""
    select q.question_id,
           hour(timestamp '{now}') + minute(timestamp '{now}') / 60.0 as now_hour,
           (dayofweek(timestamp '{now}') in (0, 6))::int              as is_weekend,      -- 0 = Sunday
           t.category                                                 as train_category,
           t.stop_idx                                                 as target_stop_idx,
           tc.n_stops                                                 as trip_n_stops,
           date_diff('minute', t.trip_start, timestamp '{now}')       as min_since_trip_start,
           st.category                                                as target_station_cat,
           sl.category                                                as last_station_cat
    from q
    left join plan t on t.s_id = q.target_s_id
    left join plan l on l.s_id = q.last_stop_s_id
    left join (select trip_id, count(*) as n_stops from plan group by trip_id) tc on tc.trip_id = t.trip_id
    left join main.stations st on st.eva = t.eva
    left join main.stations sl on sl.eva = l.eva
    """


def network(now):
    """How other trains are doing around the last stop and the target, in the last 30 minutes.

    Uses the latest known delay of other trips' stops planned in [now - 30 min, now]. The asked
    trip is excluded. Its own upcoming stops are masked anyway.
    """
    return f"""
    select q.question_id,
           avg(d.delay)   filter (where d.eva = l.eva) as net_last_station_delay,
           count(d.delay) filter (where d.eva = l.eva) as net_last_station_n,
           avg(d.delay)   filter (where d.eva = t.eva) as net_target_station_delay,
           count(d.delay) filter (where d.eva = t.eva) as net_target_station_n
    from q
    left join plan l on l.s_id = q.last_stop_s_id
    left join plan t on t.s_id = q.target_s_id
    left join ({STOP_DELAY}) d
           on d.eva in (l.eva, t.eva)
          and d.trip_id <> q.trip_id
          and d.planned_time between timestamp '{now}' - interval 30 minute and timestamp '{now}'
    group by q.question_id
    """


GROUPS = {"last_stop": last_stop, "trip_so_far": trip_so_far, "schedule": schedule, "network": network}
