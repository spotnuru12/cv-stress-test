"""Recompute scores from the saved model outputs after a scoring-rule change.

The models are not run again: results/frames.csv keeps every raw answer.
"""

import pandas as pd

import config
from scoring import score, summarize

frames = pd.read_csv("results/frames.csv")
sheet = pd.read_csv(config.RUN_SHEET).sort_values("run")

for i, row in frames.iterrows():
    raw = "" if pd.isna(row["raw_output"]) else str(row["raw_output"])
    names = [n.strip(" .").lower() for n in raw.replace("\n", ",").split(",")]
    correct, false_objects = score([n for n in names if n], exact=row["recognizer"] == "yolo")
    frames.loc[i, ["correct", "false_objects"]] = [correct, false_objects]

run_rows = []
for run in sheet.to_dict("records"):
    rows = frames[frames["run"] == run["run"]].to_dict("records")
    run_rows.append({**run, **summarize(rows)})

frames.to_csv("results/frames.csv", index=False)
pd.DataFrame(run_rows).to_csv("results/runs.csv", index=False)
print(pd.DataFrame(run_rows)[["run", "recognizer", "mean_correct", "sd_correct", "mean_false"]].to_string(index=False))
