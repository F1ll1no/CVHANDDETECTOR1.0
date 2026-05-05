from anyio import Path


DETECT_EVERY_N = 5              # раз в сколько кадров запускать detector
BOX_EXPAND = 1.5                # во сколько раз расширять bbox
CLS_CONF_THR = 0.85             # порог уверенности классификатора
GESTURE_WINDOW = 7              # размер окна истории
GESTURE_MIN_COUNT = 5           # сколько раз жест должен встретиться в окне
TRACK_MAX_MISSES = 5            # сколько кадров можно терпеть плохой ROI
COMMAND_COOLDOWN = 0.7          # задержка после выполненной команды
INPUT_SIZE = 224
MODEL_DIR = Path("models") / "best_models"
CLASSIFIER_PATH = MODEL_DIR / "95_classifier.keras"