import time
from collections import deque

import cv2
import numpy as np
import streamlit as st
import tensorflow as tf

import os

from detector_config import (
    BOXES_PER_CELL,
    CONF_THRESHOLD,
    GRID_SIZE,
    INPUT_SIZE as DET_INPUT_SIZE,
    NMS_IOU_THRESHOLD,
    NMS_METHOD,
    NMS_SCORE_THRESHOLD,
    NMS_MAX_OUTPUT,
    resolve_model_path,
)
from classificator_frames_config import (
    CLASSIFIER_PATH,
    INPUT_SIZE as CLS_INPUT_SIZE,
)
from nms_utils import hard_nms, soft_nms


# Настройки пайплайна
CAMERA_INDEX = 0

DETECT_EVERY_N = 15            # detector запускаем раз в N кадров
BOX_EXPAND = 1.5                # расширение bbox
DET_MIN_CONF = CONF_THRESHOLD   # порог detector
CLS_MIN_CONF = 0.90             # порог classifier
TRACK_MAX_MISSES = 5            # сколько кадров терпим слабую классификацию
GESTURE_WINDOW = 7              # размер окна истории
GESTURE_MIN_COUNT = 5           # сколько раз жест должен встретиться в окне
COMMAND_COOLDOWN = 0.7          # задержка между командами

S = GRID_SIZE
B = BOXES_PER_CELL


SAVE_DIR = "saved_roi"
os.makedirs(SAVE_DIR, exist_ok=True)

# Пропиши свои имена классов классификатора
CLASS_NAMES = ["0", "1", "2", "3", "4", "5", "unknown"]  
from datetime import datetime



# Загрузка моделей
@st.cache_resource
def load_detector():
    return tf.keras.models.load_model(
        resolve_model_path(),
        compile=False
    )


@st.cache_resource
def load_classifier():
    return tf.keras.models.load_model(
        str(CLASSIFIER_PATH),
        compile=False
    )


detector_model = load_detector()
classifier_model = load_classifier()


# Detector helpers
def decode_box(cell_y, cell_x, pred, frame_w, frame_h):
    center_x, center_y, box_w, box_h, conf = pred

    global_x = (cell_x + center_x) / S
    global_y = (cell_y + center_y) / S

    x1 = (global_x - box_w / 2) * frame_w
    y1 = (global_y - box_h / 2) * frame_h
    x2 = (global_x + box_w / 2) * frame_w
    y2 = (global_y + box_h / 2) * frame_h

    x1 = max(0, min(int(x1), frame_w - 1))
    y1 = max(0, min(int(y1), frame_h - 1))
    x2 = max(0, min(int(x2), frame_w - 1))
    y2 = max(0, min(int(y2), frame_h - 1))

    return [x1, y1, x2, y2], float(conf)


def apply_nms(boxes, scores):
    if not boxes:
        return []

    if NMS_METHOD == "soft":
        return soft_nms(
            boxes,
            scores,
            iou_threshold=NMS_IOU_THRESHOLD,
            score_threshold=NMS_SCORE_THRESHOLD,
            sigma=0.5,
            max_output=NMS_MAX_OUTPUT,
        )

    return hard_nms(
        boxes,
        scores,
        iou_threshold=NMS_IOU_THRESHOLD,
        max_output=NMS_MAX_OUTPUT,
        method=NMS_METHOD,
    )


def run_detector(frame_bgr):
    frame_h, frame_w = frame_bgr.shape[:2]

    det_img = cv2.resize(frame_bgr, (DET_INPUT_SIZE, DET_INPUT_SIZE))
    det_img = cv2.cvtColor(det_img, cv2.COLOR_BGR2RGB)
    det_input = np.expand_dims(det_img.astype(np.float32) / 255.0, axis=0)

    pred = detector_model.predict(det_input, verbose=0)

    # multi-head detector -> {"bbox": ..., "conf": ...}
    if isinstance(pred, dict):
        bbox_pred = pred["bbox"]   # (1, S, S, B, 4)
        conf_pred = pred["conf"]   # (1, S, S, B, 1)
    else:
        bbox_pred, conf_pred = pred

    pred = np.concatenate([bbox_pred, conf_pred], axis=-1)[0]  # (S, S, B, 5)

    # fallback на случай B=1 и shape (S,S,5)
    if pred.ndim == 3:
        pred = pred.reshape(S, S, B, 5)

    boxes = []
    scores = []

    for i in range(S):
        for j in range(S):
            for b in range(B):
                _, _, _, _, conf = pred[i, j, b]
                if conf < DET_MIN_CONF:
                    continue

                box, score = decode_box(i, j, pred[i, j, b], frame_w, frame_h)
                boxes.append(box)
                scores.append(score)

    keep = apply_nms(boxes, scores)

    final_boxes = [boxes[idx] for idx in keep]
    final_scores = [scores[idx] for idx in keep]

    return final_boxes, final_scores


# ROI / box helpers
def box_area(box):
    x1, y1, x2, y2 = box
    return max(0, x2 - x1) * max(0, y2 - y1)


def expand_square_box(box, frame_w, frame_h, scale=1.5):
    x1, y1, x2, y2 = box

    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    w = x2 - x1
    h = y2 - y1

    side = max(w, h) * scale

    nx1 = int(cx - side / 2.0)
    ny1 = int(cy - side / 2.0)
    nx2 = int(cx + side / 2.0)
    ny2 = int(cy + side / 2.0)

    nx1 = max(0, nx1)
    ny1 = max(0, ny1)
    nx2 = min(frame_w - 1, nx2)
    ny2 = min(frame_h - 1, ny2)

    return [nx1, ny1, nx2, ny2]


def crop_roi(frame_bgr, box):
    x1, y1, x2, y2 = box
    if x2 <= x1 or y2 <= y1:
        return None
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return None
    if roi.size > 0:
        filename = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".jpg"
        # path = os.path.join(SAVE_DIR, filename)
        # cv2.imwrite(path, roi)
    return roi


def rank_candidates(boxes, scores, frame_w, frame_h):
    ranked = []

    for box, score in zip(boxes, scores):
        area = box_area(box)

        # Небольшой бонус за крупный и уверенный бокс
        priority = area * score

        ranked.append((priority, box, score))

    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


# Classifier helpers
def preprocess_classifier_roi(roi_bgr):
    roi = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
    roi = cv2.resize(roi, (CLS_INPUT_SIZE, CLS_INPUT_SIZE))
    roi = roi.astype(np.float32) / 255.0
    roi = np.expand_dims(roi, axis=0)
    return roi


def predict_gesture(roi_bgr):
    roi_input = preprocess_classifier_roi(roi_bgr)
    pred = classifier_model.predict(roi_input, verbose=0)[0]

    # если вдруг это logits, приводим к вероятностям
    if np.any(pred < 0.0) or np.any(pred > 1.0) or not np.isclose(np.sum(pred), 1.0, atol=1e-3):
        pred = tf.nn.softmax(pred).numpy()

    cls_idx = int(np.argmax(pred))
    cls_conf = float(np.max(pred))

    return cls_idx, cls_conf, pred



# Gesture confirmation
def push_gesture(history, gesture_idx):
    history.append(gesture_idx)


def get_confirmed_gesture(history, min_count):
    if len(history) == 0:
        return None

    values, counts = np.unique(np.array(history), return_counts=True)
    best_idx = int(values[np.argmax(counts)])
    best_count = int(np.max(counts))

    if best_count >= min_count:
        return best_idx

    return None



# Command executor
def execute_command(gesture_idx):
    gesture_name = CLASS_NAMES[gesture_idx]
    st.session_state["last_command"] = f"COMMAND: {gesture_name}"

    # Здесь позже вставишь реальные действия:
    # pyautogui.press(...)
    # keyboard.send(...)
    # mouse event
    # hotkey
    # os call



# Streamlit UI
st.title("Hand Control System")

run = st.checkbox("RUN", value=False)

status_placeholder = st.empty()
frame_placeholder = st.empty()

if "last_command" not in st.session_state:
    st.session_state["last_command"] = "COMMAND: none"

cap = cv2.VideoCapture(CAMERA_INDEX)

state = "SEARCH"
frame_idx = 0
active_bbox = None
miss_count = 0
gesture_history = deque(maxlen=GESTURE_WINDOW)
last_command_time = -1e9

if run:
    while True:
        ret, frame = cap.read()
        if not ret:
            status_placeholder.write("Ошибка камеры")
            break

        frame_idx += 1
        frame_h, frame_w = frame.shape[:2]

        best_gesture = None
        best_gesture_conf = 0.0
        selected_indices = []
        boxes = []
        scores = []

        # SEARCH: ищем руку detector'ом
        if state == "SEARCH":
            if frame_idx % DETECT_EVERY_N == 0:
                boxes, scores = run_detector(frame)
                selected_indices = list(range(len(boxes)))

                ranked = rank_candidates(boxes, scores, frame_w, frame_h)

                found = False

                for _, det_box, det_score in ranked:
                    expanded_box = expand_square_box(det_box, frame_w, frame_h, scale=BOX_EXPAND)
                    roi = crop_roi(frame, expanded_box)
                    if roi is None:
                        continue

                    cls_idx, cls_conf, probs = predict_gesture(roi)

                    if cls_conf >= CLS_MIN_CONF:
                        active_bbox = expanded_box
                        state = "TRACK"
                        miss_count = 0

                        push_gesture(gesture_history, cls_idx)
                        best_gesture = cls_idx
                        best_gesture_conf = cls_conf
                        found = True
                        break

                if not found:
                    active_bbox = None

        # TRACK: detector не гоняем каждый кадр
        elif state == "TRACK":
            roi = crop_roi(frame, active_bbox)

            if roi is None:
                miss_count += 1
            else:
                cls_idx, cls_conf, probs = predict_gesture(roi)

                if cls_conf >= CLS_MIN_CONF:
                    miss_count = 0
                    push_gesture(gesture_history, cls_idx)
                    best_gesture = cls_idx
                    best_gesture_conf = cls_conf
                else:
                    miss_count += 1

            # периодический refresh detector'ом
            if frame_idx % DETECT_EVERY_N == 0:
                boxes, scores = run_detector(frame)
                selected_indices = list(range(len(boxes)))

                ranked = rank_candidates(boxes, scores, frame_w, frame_h)

                if len(ranked) > 0:
                    _, det_box, det_score = ranked[0]
                    active_bbox = expand_square_box(det_box, frame_w, frame_h, scale=BOX_EXPAND)

            if miss_count > TRACK_MAX_MISSES:
                state = "SEARCH"
                active_bbox = None
                gesture_history.clear()
                miss_count = 0

        # Подтверждение жеста и команда
        confirmed = get_confirmed_gesture(gesture_history, GESTURE_MIN_COUNT)

        if confirmed is not None:
            now_ts = time.time()
            if now_ts - last_command_time >= COMMAND_COOLDOWN:
                execute_command(confirmed)
                last_command_time = now_ts
                gesture_history.clear()

        # Отрисовка detector boxes
        for box, score in zip(boxes, scores):
            x1, y1, x2, y2 = box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 0), 2)
            cv2.putText(
                frame,
                f"d:{score:.2f}",
                (x1, max(15, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 180, 0),
                1,
                cv2.LINE_AA,
            )

        # Отрисовка active bbox
        if active_bbox is not None:
            x1, y1, x2, y2 = active_bbox
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 180, 0), 2)
            cv2.putText(
                frame,
                "ACTIVE ROI",
                (x1, min(frame_h - 5, y2 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 180, 0),
                1,
                cv2.LINE_AA,
            )

        # Текстовый статус
        status_lines = [
            f"state: {state}",
            f"frame_idx: {frame_idx}",
            f"miss_count: {miss_count}",
            f"history: {list(gesture_history)}",
            f"last_command: {st.session_state['last_command']}",
        ]

        if best_gesture is not None:
            status_lines.append(
                f"current_gesture: {CLASS_NAMES[best_gesture]} ({best_gesture_conf:.2f})"
            )

        status_placeholder.text("\n".join(status_lines))
        frame_placeholder.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), channels="RGB")

    cap.release()
else:
    cap.release()