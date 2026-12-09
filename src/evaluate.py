"""Train a model, predict, score with the course's metrics, and log the run.

    python -m src.evaluate <model> --eval holdout       # tune here: train on training before HOLDOUT_FROM, score on the rest
    python -m src.evaluate <model>                      # train on training, score on val (milestones only)
    python -m src.evaluate <model> --train training,val --eval test   # final: write test predictions
    python -m src.evaluate <model> --params '{"some_param": 31}'

Each scored run is appended to results/runs.csv (committed, so the team sees every result).
Predictions go to data/predictions/, in the submission format (question_id, prediction).
Needs the course's scoring/ folder in the repo root.
"""
import argparse
import json
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from scoring.score import metrics
from src.features.build import FEATURE_VERSION, build, feature_columns
from src.models import MODELS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "results" / "runs.csv"
PREDICTIONS = ROOT / "data" / "predictions"

# The last two training days are the tuning hold-out, so val is only looked at for milestones.
HOLDOUT_FROM = pd.Timestamp("2026-11-02")


def datasets(train_splits, eval_name):
    if eval_name == "holdout":
        df = build("training")
        return df[df["now"] < HOLDOUT_FROM], df[df["now"] >= HOLDOUT_FROM]
    if eval_name in train_splits:
        raise SystemExit(f"{eval_name} cannot be both trained and evaluated on")
    return pd.concat([build(s) for s in train_splits], ignore_index=True), build(eval_name)


def score(df, prediction):
    """Course metrics overall, per horizon and per train group, as one flat dict."""
    error = pd.Series(prediction, index=df.index) - df["delay_min"]
    result = metrics(error.tolist())
    print(f"{'all':<9}{result}")
    for name, by in [("h", df["horizon"]), ("", df["train_group"])]:
        for value, part in error.groupby(by):
            m = metrics(part.tolist())
            print(f"{name + str(value):<9}{m}")
            result[f"MAE_{name}{value}"] = m["MAE"]
    return result


def git_version():
    return subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT,
                          capture_output=True, text=True).stdout.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--train", default="training", help="comma-separated splits to train on")
    parser.add_argument("--eval", default="val", help="holdout, val or test")
    parser.add_argument("--params", default="{}", help="JSON model parameters")
    args = parser.parse_args()
    train_splits = args.train.split(",")

    train, evaluate = datasets(train_splits, args.eval)
    model = MODELS[args.model](**json.loads(args.params))
    model.fit(train[feature_columns(train)], train["delay_min"], train["weight"])
    prediction = model.predict(evaluate[feature_columns(evaluate)])

    started = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    path = PREDICTIONS / f"{args.eval}_{args.model}_{started.replace(' ', '_').replace(':', '')}.csv"
    pd.DataFrame({"question_id": evaluate["question_id"], "prediction": prediction}).to_csv(path, index=False)
    print(f"{len(evaluate)} predictions: {path.relative_to(ROOT)}")

    if evaluate["delay_min"].isna().all():  # test: no labels
        return
    run = {"time": started, "model": args.model, "params": json.dumps(model.params),
           "features": FEATURE_VERSION, "train": args.train, "eval": args.eval,
           "n_train": len(train), "commit": git_version(), **score(evaluate, prediction)}
    RUNS.parent.mkdir(exist_ok=True)
    # Rewrite the whole file so the columns stay aligned when a run has a metric the others lack
    runs = pd.read_csv(RUNS) if RUNS.exists() else pd.DataFrame()
    pd.concat([runs, pd.DataFrame([run])], ignore_index=True).to_csv(RUNS, index=False)
    print(f"logged to {RUNS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
