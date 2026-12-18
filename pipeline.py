"""Run a recognizer on each video's frames and score the results.

    python pipeline.py                      # full experiment, follows the run sheet
    python pipeline.py --pilot a.mov b.mov  # both recognizers on a few test videos
"""

import argparse
import os
import time

import cv2
import pandas as pd

import config
from scoring import score, summarize


def extract_frames(video_file):
    """Save one frame per sampled second and return the image paths."""
    os.makedirs(config.FRAME_DIR, exist_ok=True)
    cap = cv2.VideoCapture(os.path.join(config.VIDEO_DIR, video_file))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_file}")

    stem = os.path.splitext(video_file)[0]
    paths = []
    for second in config.FRAME_SECONDS:
        cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"{video_file} is shorter than {second} seconds")
        path = os.path.join(config.FRAME_DIR, f"{stem}_s{second:02d}.jpg")
        cv2.imwrite(path, frame)
        paths.append(path)
    cap.release()
    return paths


class YoloRecognizer:
    name = "yolo"

    def __init__(self):
        from ultralytics import YOLO
        self.model = YOLO(config.YOLO_MODEL)

    def recognize(self, image_path):
        """Return (object names, raw output text)."""
        result = self.model.predict(image_path, conf=config.YOLO_CONF, verbose=False)[0]
        names = [result.names[int(c)] for c in result.boxes.cls]
        return names, ", ".join(names)


class VlmRecognizer:
    name = "vlm"

    def __init__(self):
        from mlx_vlm import load
        from mlx_vlm.prompt_utils import apply_chat_template
        from mlx_vlm.utils import load_config

        self.model, self.processor = load(config.VLM_MODEL)
        self.prompt = apply_chat_template(
            self.processor, load_config(config.VLM_MODEL), config.VLM_PROMPT, num_images=1
        )

    def recognize(self, image_path):
        from mlx_vlm import generate

        # temperature 0 makes the answer deterministic for a given image
        out = generate(
            self.model, self.processor, self.prompt, image=[image_path],
            max_tokens=config.VLM_MAX_TOKENS, temperature=0.0, verbose=False,
        )
        text = out.text if hasattr(out, "text") else str(out)
        names = [n.strip(" .").lower() for n in text.replace("\n", ",").split(",")]
        return [n for n in names if n], text


def process_video(video_file, recognizer):
    """Score every sampled frame of one video. Returns one row per frame."""
    rows = []
    for path in extract_frames(video_file):
        start = time.perf_counter()
        names, raw = recognizer.recognize(path)
        latency = time.perf_counter() - start
        correct, false_objects = score(names, exact=recognizer.name == "yolo")
        rows.append({
            "file": video_file,
            "frame": os.path.basename(path),
            "recognizer": recognizer.name,
            "correct": correct,
            "false_objects": false_objects,
            "latency_s": round(latency, 3),
            "raw_output": raw,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", nargs="+", help="video files to run through both recognizers")
    args = parser.parse_args()

    recognizers = {}

    def get(name):  # load each model only once, and only if needed
        if name not in recognizers:
            recognizers[name] = YoloRecognizer() if name == "yolo" else VlmRecognizer()
        return recognizers[name]

    frame_rows, run_rows = [], []

    if args.pilot:
        prefix = "pilot_"
        for video_file in args.pilot:
            for name in ("yolo", "vlm"):
                rows = process_video(video_file, get(name))
                frame_rows += rows
                run_rows.append({"file": video_file, "recognizer": name, **summarize(rows)})
    else:
        prefix = ""
        sheet = pd.read_csv(config.RUN_SHEET).sort_values("run")
        for run in sheet.to_dict("records"):
            rows = process_video(run["file"], get(run["recognizer"]))
            frame_rows += [{"run": run["run"], **r} for r in rows]
            run_rows.append({**run, **summarize(rows)})
            print(f"run {run['run']:>2} done ({run['recognizer']})")

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(frame_rows).to_csv(f"{config.RESULTS_DIR}/{prefix}frames.csv", index=False)
    pd.DataFrame(run_rows).to_csv(f"{config.RESULTS_DIR}/{prefix}runs.csv", index=False)
    print(f"Saved {config.RESULTS_DIR}/{prefix}frames.csv and {prefix}runs.csv")


if __name__ == "__main__":
    main()
