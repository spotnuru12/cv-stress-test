"""Experiment settings. Everything here is fixed before data collection."""

# Paths
RUN_SHEET = "data/run_sheet.csv"
VIDEO_DIR = "videos"
FRAME_DIR = "frames"
RESULTS_DIR = "results"

# Sampling: one frame per second, skipping second 0 (the shaky start)
FRAME_SECONDS = list(range(1, 11))

# Detector
YOLO_MODEL = "yolo26x.pt"
YOLO_CONF = 0.25  # Ultralytics default

# Vision-language model
VLM_MODEL = "mlx-community/gemma-4-31b-it-4bit"
VLM_PROMPT = (
    "List every object you can see on the table. "
    "Reply with a comma-separated list of object names only."
)
VLM_MAX_TOKENS = 150

# Target objects: detector class name -> words accepted in a VLM answer
TARGETS = {
    "cup": ["cup", "mug", "glass", "tumbler"],
    "bottle": ["bottle"],
    "book": ["book"],
    "cell phone": ["phone", "iphone", "smartphone", "cellphone", "mobile"],
    "scissors": ["scissors"],
    "toothbrush": ["toothbrush"],
}

# Things that really are in the scene but are not targets.
# Naming one of these is not counted as a false object.
OTHER_REAL_ITEMS = [
    # clutter items
    "tissue", "kleenex", "box", "pen", "pencil", "candle", "lip balm", "chapstick",
    "wallet", "key", "keychain", "key fob", "fob", "id badge", "badge", "hair tie",
    "scrunchie", "earbud", "earphone", "airpod", "headphone", "cable", "cord", "jar",
    "sunglasses", "glasses", "sticky note", "note",
    # the room
    "table", "desk", "wall", "chair", "floor", "lamp",
]
