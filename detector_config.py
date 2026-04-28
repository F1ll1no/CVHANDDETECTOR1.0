from pathlib import Path


INPUT_SIZE = 416
GRID_SIZE = 26
BOXES_PER_CELL = 1
CHANNELS_PER_BOX = 5
CONF_THRESHOLD = 0.85
NMS_IOU_THRESHOLD = 0.05
NMS_METHOD = "diou"  # "iou", "diou", or "soft"
NMS_SCORE_THRESHOLD = 0.25
NMS_MAX_OUTPUT = 20

MODEL_DIR = Path("models") / "best_models"
MODEL_PATH = MODEL_DIR / "detector.keras"


def resolve_model_path():
    if MODEL_PATH.exists():
        return str(MODEL_PATH)

    matches = sorted(Path(".").glob("*detector.keras*"))
    if matches:
        return str(matches[0])

    raise FileNotFoundError(
        "Не удалось найти файл модели detector.keras ни в canonical path, ни среди старых артефактов."
    )
