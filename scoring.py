"""Scoring rules shared by the pipeline and the rescoring script."""

import re
import statistics

import config


def mentions(name, words):
    """True if any word appears in name as a whole word ("book" matches "books", not "notebook")."""
    return any(re.search(rf"\b{re.escape(w)}s?\b", name) for w in words)


def score(names, exact):
    """Count targets found (0 to len(TARGETS)) and objects that are not really there."""
    found, false_objects = set(), 0
    for name in set(names):
        if exact:  # detector output is a fixed class name
            target = name if name in config.TARGETS else None
        else:      # free text: accept any listed synonym
            target = next(
                (t for t, words in config.TARGETS.items() if mentions(name, words)),
                None,
            )
        if target:
            found.add(target)
        elif not mentions(name, config.OTHER_REAL_ITEMS):
            false_objects += 1
    return len(found), false_objects


def summarize(frame_rows):
    """Collapse a video's frames into one observation.

    Frames from the same video are repeated measures, not replicates,
    so the analysis uses these per-run summaries.
    """
    correct = [r["correct"] for r in frame_rows]
    return {
        "mean_correct": statistics.mean(correct),
        "sd_correct": statistics.stdev(correct),
        "mean_false": statistics.mean(r["false_objects"] for r in frame_rows),
        "mean_latency_s": statistics.mean(r["latency_s"] for r in frame_rows),
    }
