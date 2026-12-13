# Training questions and labels: how we build our own practice exam

> Written with Claude. Use it to understand the process, then rewrite it in your own words before it counts as project documentation.

## Why we need this

The course gives us questions only for val (and later test). Each question says: "It's `now`. This train has last been seen at stop A. **How late will it arrive at stop B** in about 10, 30 or 60 minutes?"

For the training week there are no questions. So we build them ourselves, in the same way the course does, and look up the real answers. This is done by `src/questions/generate.py` (the questions) and `src/questions/labels.py` (the whole training week, with the answers).

## How a question is built

It's 8:00. An RE train runs towards Berlin. It has already passed Angermünde and Eberswalde. Bernau, Gesundbrunnen (planned 8:32) and Berlin Hbf (planned 8:40) are still ahead.

- **Is the train running?** Its trip has started before `now` (the start time is the last 10 digits of `trip_id`).
- **Where is it now?** The last stop is the one that comes **last in the timetable** among the stops DB has a time for at or before `now`. Here, that's Eberswalde.
- **Which stop do we ask about?** For each horizon, the first stop planned at or after `now` + horizon. Horizon 10 → Gesundbrunnen (≥ 8:10). Horizon 30 → also Gesundbrunnen (≥ 8:30). Horizon 60 → nothing planned after 9:00, so no question.
- **Two horizons, same stop?** Keep only the larger one. This train gives one question: Gesundbrunnen, horizon 30.

## The question rules

These are the rules the example follows, written out one by one:

1. **Last stop:** among the stops whose DB time (`fchg`, actual or estimated) is at or before `now`, take the one that comes **last in the timetable**. Don't take the stop with the latest DB time: a cancelled stop can carry an earlier time than the stop before it. The planned time is not used to decide whether a stop has been reached.
2. **Target:** the first stop with planned arrival at or after `now` + horizon (10, 30 or 60 minutes).
3. **Shared target:** if several horizons point to the same stop, keep only the largest horizon.
4. **No peeking:** the timetable (`plan`) may be used in full, because it's published in advance. DB's live updates (`changes`) may only be used up to `now`.
5. **Snapshot time:** a snapshot taken at 08:00:01 counts as 08:00.
6. **Running train:** the trip has started at or before `now`. The start time is the last 10 digits of `trip_id` (`YYMMDDHHmm`).
7. **Left out:** Bus, GV, HSB, SOE, DWE and SDG. The course never asks about them in val.
8. **Full trips:** all stops of a running train are kept, however far ahead they are. Night trains from abroad can be 16 h from their next stop.

These rules were checked against the course's val questions:

| Val, 4 Nov 08:00 | Matches |
|---|---|
| Questions (same target and horizon) | **907 of 907** |
| Last stop | **907 of 907** |

## Which times we use as `now`

The course only asks between 06:00 and 21:00. So for the training week, we take one `now` every hour from 06:00 to 21:00, each day. We stop 4 hours before the end of the data, so every train we ask about has had time to arrive.

## How the answer (label) is found

DB keeps updating its time for Gesundbrunnen:

| Snapshot | DB's arrival at Gesundbrunnen |
|---|---|
| 8:00 | 8:39 |
| 8:30 | 8:41 |
| 8:50 | 8:41 |

We take **the latest version**: the train arrived at 8:41, so it was 9 minutes late (`delay_min`). The label is allowed to use data after `now`, because it is the answer.

## Can we trust the label?

Sometimes DB stops updating before the train arrives. Then the latest version is still a forecast. So we check two things:

- **Recorded after arrival:** some version was written after the arrival time it reports. In the example, the 8:50 snapshot still says 8:41, so the train had already arrived.
- **A later stop got an update:** the train later showed up at Berlin Hbf, so it must have passed Gesundbrunnen.

If either is true, the label counts as confirmed and gets `label_confidence` = 1.0. If not, it gets 0.5. Use this as a sample weight, so unsure labels count half.

## What we throw away and what we only mark

- **Thrown away:** cancelled targets and questions with no arrival time. Val has no questions like these either.
- **Only marked (`is_suspicious`):** more than 5 min early, more than 180 min late, or leaving before arriving. These may be data errors, or real extreme delays, so we keep them and decide later.

Each question also gets a `train_group` (S / regional / long), like the course's val questions. We learn which category belongs to which group from val. Only val's train types are used, never val's delays.

## The labeling rules

The rules from the last few sections, written out one by one:

1. **Times (`now`):** one every 60 minutes, from 06:00 to 21:00 each day, and no later than 4 hours before the end of the data.
2. **Questions:** built with the question rules above, for every `now`.
3. **Label (method A):** the arrival in the **latest** DB version of the target stop. `delay_min` = that arrival minus the planned arrival, in minutes. The latest version is taken even if its arrival is empty, because an empty arrival can mean a cancellation.
4. **Data after `now` is allowed:** the label is the answer, so it may use updates from after `now`.
5. **Confirmed by snapshot:** some version was recorded after the arrival time it reports.
6. **Confirmed by a later stop:** a later stop of the same trip got an update after the arrival. Only updates within 1 day after `now` are checked.
7. **Confidence:** `label_confidence` = 1.0 if rule 5 or 6 holds, else 0.5. Use it as a sample weight.
8. **Cancelled:** the target has status `c` or a cancel time. These questions are dropped.
9. **Missing label:** no arrival time at all. These questions are dropped too.
10. **Suspicious:** more than 5 min early, more than 180 min late, or departure before arrival. These are only marked (`is_suspicious`), not dropped.
11. **Late updates:** `last_update_after_arrival_min` = minutes between the arrival and DB's last update. It's kept for studying very large delays.
12. **Train group:** the most common `train_group` in val for the same (`category`, `filter_flag`). If that pair never appears in val, use the most common group for the `category` alone. Only val's train types are used, never val's delays.

## What comes out

| File | Content |
|---|---|
| `data/training_labels.parquet` | The usable questions: not cancelled, with a label. Use this for training. |
| `data/training_labels_all.parquet` | Every question with all flags, for analysis |

Each `now` is saved on its own in `data/training_labels/`. If the script stops halfway, run it again and it continues where it stopped.

```bash
python -m src.questions.generate   # compare our questions with the course's (val)
python -m src.questions.labels     # build the training questions and labels
```

## Watch out

1. **These questions still contain DB's forecasts.** In val, the course deleted DB's forecasts for the upcoming stops of the trains it asks about. Our training data still has them. See [train-val-mismatch.md](train-val-mismatch.md). `generate_v2.py` and `labels_v2.py` fix this, so build features from those.
2. **The labels themselves are fine.** v2 keeps the same labels. Only the questions change slightly: the last stop must also be planned at or before `now` (about 0.7 % of questions).
3. **If a question rule changes,** run `python -m src.questions.generate` again and check that our questions still match the course's in val.
