# Train/val mismatch: DB's forecasts are hidden in val

> Written with Claude. Use it to understand the problem, then rewrite it in your own words before it counts as project documentation.

## What we're predicting

It's 8:00. A train is somewhere between Angermünde and Berlin. The question is: **how late will it arrive in Berlin?**

## What Deutsche Bahn's data shows

Every 10 minutes the data has a new snapshot of DB's live updates (`changes`, from `fchg/`). Each snapshot says two kinds of things:

- **What already happened:** "This train left Angermünde 7 minutes late."
- **What DB expects to happen:** "This train will reach Berlin about 8 minutes late."

The second kind is DB's own forecast. It's almost exactly the answer we're asked to predict.

## What the course did

If we could read DB's forecast, the task would be trivial: copy it and you're done. So in the val data (and the test data later), **the course deleted DB's forecasts for the trains they ask about.** You only see what already happened at stations the train has passed.

In our training data, nothing was deleted, because we created the training questions ourselves from the full raw data (`src/questions/labels.py`).

Evidence (stops planned after `now`, and whether DB had an update for them before `now`):

| Stops planned after `now` | Have an update recorded before `now` |
|---|---|
| val, trains with a question | **0 of 26,913** |
| val, trains without a question (4 Nov 08:00) | 874 of 2,508 |
| training, raw (30 Oct 12:00) | 3,423 of 4,770 (72%) |

## Why that's a problem

It's like studying for an exam with an answer key printed next to every practice question, then sitting the real exam without it.

- **While practicing (training),** the model sees DB's forecast and learns "just copy the forecast." It scores great.
- **In the real exam (val/test),** the forecast is gone. The model never learned to work it out from the other clues, so it does badly.

And we wouldn't notice until val, because every practice score looks fine, including a hold-out taken from the training days.

The leak doesn't need an obvious "forecast" column. Any feature that looks at the asked train's upcoming stops carries it: "delay at the next stop", "max delay along the trip", "time of the trip's latest update".

## The fix

When we build training questions, **delete the same thing the course deleted**: DB's forecasts for upcoming stops of the train being asked about. Then practice matches the exam. The model has to learn the real skill: "this train was 7 minutes late at the last stop, it's rush hour, it's raining… so it'll probably be about 8 minutes late."

## What we can still use

The course only deleted forecasts for **the train in the question**. DB's forecasts for **other** trains are still there. So we're still allowed to use things like "most trains heading into Berlin right now are running 5 minutes late." That's real information we'd also have at test time.

## Actions

1. **Pin down the exact rule the course used.** Two candidates:
   - drop updates of stops *after the last reached stop*, or
   - drop updates of stops *planned after `now`*.

   They differ for late trains, whose next stop can be planned before `now` but not reached yet. Check on val which one matches.
2. **Check `messages` too.** Find out whether messages of the asked train's upcoming stops are also deleted in val. If yes, delete them in training the same way.
3. **Build one shared "what was known at `now`" query** that applies this rule. Every feature reads `changes` and `messages` through it, never from the raw tables directly, so nobody can leak by accident.
4. **Leave the labels alone.** The labels (`actual`, `delay_min`) are allowed to use data after `now`: they are the answer. Question generation in `src/questions/generate.py` is also fine, because the last stop only uses stops whose time has already passed.
5. **Add a check** that fails if a training question still has an update for an upcoming stop of its own train before `now`. Also compare the share of empty features between training and val: big differences point to another mismatch.
6. **Use the masked data for every evaluation,** including any hold-out from the training days. Otherwise the hold-out score is as misleading as the training score.
7. **Use other trains' forecasts on purpose.** Network-wide features (e.g. average forecast delay into Berlin, or at the target station, right now) are allowed, as long as they exclude the asked train.
