# cv-stress-test

**Status: in progress.** Data collection has not started yet.

How low light, clutter and camera motion affect everyday-object recognition:
a designed experiment comparing an object detector (YOLO26x) with a
vision-language model (Gemma 4 31B). These are the conditions that matter for
mixed reality and assistive technology.

## Question

When an assistive system looks at a scene through a moving camera, what breaks
recognition first, and does a detector or a vision-language model hold up better?

## Design

A 2^4 full factorial with 2 replicates (32 videos). Clutter is slow to change, so runs are grouped into four sessions (clear, cluttered, cluttered, clear) and the other factors are randomized within each session.

| Factor | Low | High |
|---|---|---|
| Lighting | Room lights on | One dim lamp |
| Clutter | Targets only | Targets plus about 10 extra items |
| Camera motion | Held still | Slow pan |
| Recognizer | YOLO26x | Gemma 4 31B |

Each run is a 12-second iPhone video. One frame per second is sampled
(10 frames) and scored for:

- targets correctly identified
- objects reported that are not there
- frame-to-frame consistency
- latency

## Recording protocol

All videos are recorded on an iPhone 18 Pro with the built-in Camera app,
1x lens, no zoom, from a fixed spot about 1.5 m from the table.

Camera settings, fixed for every run so that only the experimental factors
change the video:

| Setting | Value | Reason |
|---|---|---|
| Formats | Most Compatible (H.264) | Readable by OpenCV |
| Record Video | 1080p at 30 fps | Fixed resolution and frame rate |
| HDR Video | Off | Avoids color shifts in extracted frames |
| Auto FPS | Off | Otherwise the frame rate drops in dim light |
| Enhanced Stabilization | Off | Otherwise it smooths out the camera-motion factor |
| Lock Camera | On | No lens switching mid-video |
| Lock White Balance | On | No color drift during a recording |
| Exposure | Automatic | Normal camera behavior; locking it would make dim runs unusable |

## Pipeline

```
iPhone video -> frame extraction (OpenCV) -> YOLO26x or Gemma 4 31B (MLX) -> scoring -> CSV -> analysis (R)
```

Both models run locally on an Apple Silicon Mac. Nothing is sent to the cloud.

## Why these models

Each is the largest current model in a leading open family of its type, so
differences reflect the two approaches and not a weak model. Open weights and
fixed settings (temperature 0, default confidence threshold) keep the
experiment reproducible.

## Run it

```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python make_run_sheet.py
python pipeline.py --pilot run01.mov
python pipeline.py
```

## Results

Coming after data collection.

## Limitations

To be written with the results.
