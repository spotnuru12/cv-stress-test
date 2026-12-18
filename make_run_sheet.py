"""Build the run sheet: 2^4 factorial, 2 replicates, 32 runs.

Clutter is slow to change, so runs are grouped into four sessions
(clear, cluttered, cluttered, clear). The other three factors are
fully randomized within each session.
"""

import itertools
import os
import random

import pandas as pd

SEED = 424

LABELS = {
    "A": {-1: "lights on", 1: "dim lamp"},
    "B": {-1: "targets only", 1: "cluttered"},
    "C": {-1: "still", 1: "slow pan"},
    "D": {-1: "yolo", 1: "vlm"},
}

# (session, replicate, clutter level). The clear-cluttered-cluttered-clear
# order balances any slow drift over the recording session.
SESSIONS = [(1, 1, -1), (2, 1, 1), (3, 2, 1), (4, 2, -1)]

rng = random.Random(SEED)
rows = []
for session, replicate, b in SESSIONS:
    runs = [
        {"session": session, "replicate": replicate, "A": a, "B": b, "C": c, "D": d}
        for a, c, d in itertools.product([-1, 1], repeat=3)
    ]
    rng.shuffle(runs)
    rows += runs

sheet = pd.DataFrame(rows)
sheet.insert(0, "run", list(range(1, len(sheet) + 1)))
sheet["file"] = sheet["run"].map(lambda r: f"run{r:02d}.mov")
sheet["lighting"] = sheet["A"].map(LABELS["A"])
sheet["clutter"] = sheet["B"].map(LABELS["B"])
sheet["motion"] = sheet["C"].map(LABELS["C"])
sheet["recognizer"] = sheet["D"].map(LABELS["D"])

os.makedirs("data", exist_ok=True)
sheet.to_csv("data/run_sheet.csv", index=False)
print(sheet[["run", "session", "clutter", "lighting", "motion", "recognizer"]].to_string(index=False))
