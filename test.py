from data.yolo_data_encode_data_pipline import val_dataset
import tensorflow as tf
import numpy as np
from detector_config import BOXES_PER_CELL, GRID_SIZE, resolve_model_path

S = GRID_SIZE
B = BOXES_PER_CELL


def load_model():
    return tf.keras.models.load_model(
        resolve_model_path(),
        compile=False
    )


def to_numpy(x):
    if isinstance(x, tf.Tensor):
        return x.numpy()
    return np.asarray(x)


def ensure_bbox_shape(arr):
    """
    Приводим bbox к форме:
    (batch, S, S, B, 4)
    """
    arr = to_numpy(arr)

    if arr.ndim == 5:
        # уже (batch, S, S, B, 4)
        return arr

    if arr.ndim == 4:
        # может быть:
        # (batch, S, S, 4) при B=1
        # или (batch, S, S, B*4)
        if B == 1 and arr.shape[-1] == 4:
            return arr[..., None, :]
        if arr.shape[-1] == B * 4:
            return arr.reshape((-1, S, S, B, 4))

    raise ValueError(f"Неожиданная форма bbox: {arr.shape}")


def ensure_conf_shape(arr):
    """
    Приводим conf к форме:
    (batch, S, S, B, 1)
    """
    arr = to_numpy(arr)

    if arr.ndim == 5:
        # уже (batch, S, S, B, 1)
        return arr

    if arr.ndim == 4:
        # варианты:
        # (batch, S, S, 1) при B=1
        # (batch, S, S, B)
        if B == 1 and arr.shape[-1] == 1:
            return arr[..., None, :]
        if arr.shape[-1] == B:
            return arr[..., None]

    raise ValueError(f"Неожиданная форма conf: {arr.shape}")


def merge_predictions(predictions):
    """
    Склеиваем multi-head output модели в старый формат:
    (batch, S, S, B, 5)
    """
    if isinstance(predictions, dict):
        bbox_pred = predictions["bbox"]
        conf_pred = predictions["conf"]
    elif isinstance(predictions, (list, tuple)) and len(predictions) == 2:
        bbox_pred, conf_pred = predictions
    else:
        raise ValueError(
            "Ожидается dict {'bbox','conf'} или список/кортеж из двух выходов."
        )

    bbox_pred = ensure_bbox_shape(bbox_pred)
    conf_pred = ensure_conf_shape(conf_pred)

    merged = np.concatenate([bbox_pred, conf_pred], axis=-1)
    return merged


def merge_targets(targets):
    """
    Приводим target к старому формату:
    (batch, S, S, B, 5)

    Поддерживаются варианты:
    1) старый target одним тензором
    2) dict {'bbox': ..., 'conf': ...}
    """
    if not isinstance(targets, dict):
        arr = to_numpy(targets)

        if arr.ndim == 5:
            return arr  # уже (batch, S, S, B, 5)

        if arr.ndim == 4:
            if B == 1 and arr.shape[-1] == 5:
                return arr[..., None, :]
            if arr.shape[-1] == B * 5:
                return arr.reshape((-1, S, S, B, 5))

        raise ValueError(f"Неожиданная форма общего target: {arr.shape}")

    bbox_true = to_numpy(targets["bbox"])
    conf_true = to_numpy(targets["conf"])

    # ===== СЛУЧАЙ 1: обе ветки получили старый target =====
    if B == 1 and bbox_true.ndim == 4 and bbox_true.shape[-1] == 5:
        # bbox_true уже содержит [x,y,w,h,conf]
        merged = bbox_true[..., None, :].copy()

        # conf может быть либо (batch,S,S,1), либо тоже (batch,S,S,5)
        if conf_true.ndim == 4 and conf_true.shape[-1] == 5:
            conf_only = conf_true[..., 4:5]          # взять только conf
        elif conf_true.ndim == 4 and conf_true.shape[-1] == 1:
            conf_only = conf_true
        else:
            raise ValueError(f"Неожиданная форма conf target: {conf_true.shape}")

        merged[..., 4:5] = conf_only[..., None, :]
        return merged

    # ===== СЛУЧАЙ 2: bbox уже (batch,S,S,B,5) =====
    if bbox_true.ndim == 5 and bbox_true.shape[-1] == 5:
        merged = bbox_true.copy()

        if conf_true.ndim == 5 and conf_true.shape[-1] == 5:
            conf_only = conf_true[..., 4:5]
        elif conf_true.ndim == 5 and conf_true.shape[-1] == 1:
            conf_only = conf_true
        elif conf_true.ndim == 4 and conf_true.shape[-1] == B:
            conf_only = conf_true[..., None]
        else:
            raise ValueError(f"Неожиданная форма conf target: {conf_true.shape}")

        merged[..., 4:5] = conf_only
        return merged

    # ===== СЛУЧАЙ 3: bbox и conf действительно раздельные =====
    bbox_true = ensure_bbox_shape(bbox_true)

    if conf_true.ndim == 4 and conf_true.shape[-1] == 5 and B == 1:
        conf_true = conf_true[..., 4:5]

    conf_true = ensure_conf_shape(conf_true)

    return np.concatenate([bbox_true, conf_true], axis=-1)


def decode_global(box, cell_y, cell_x, S):
    """
    box: [x_cell, y_cell, w, h, conf]
    -> [x_global, y_global, w, h, conf]
    """
    center_x, center_y, box_w, box_h, conf = box
    global_x = (cell_x + center_x) / S
    global_y = (cell_y + center_y) / S
    return np.array([global_x, global_y, box_w, box_h, conf], dtype=np.float32)


model = load_model()

# ===== 1. Shapes и один пример =====
for images, targets in val_dataset.take(1):
    raw_predictions = model.predict(images, verbose=0)

    merged_targets = merge_targets(targets)
    merged_predictions = merge_predictions(raw_predictions)

    print("images shape:", images.shape)

    if isinstance(raw_predictions, dict):
        print("bbox prediction shape:", raw_predictions["bbox"].shape)
        print("conf prediction shape:", raw_predictions["conf"].shape)
    else:
        print("bbox prediction shape:", raw_predictions[0].shape)
        print("conf prediction shape:", raw_predictions[1].shape)

    if isinstance(targets, dict):
        print("bbox target shape:", to_numpy(targets["bbox"]).shape)
        print("conf target shape:", to_numpy(targets["conf"]).shape)
    else:
        print("targets shape:", to_numpy(targets).shape)

    print("merged targets shape:", merged_targets.shape)
    print("merged predictions shape:", merged_predictions.shape)

    print("\nПример пустой ячейки:")
    print("pred  :", merged_predictions[0, 0, 0, 0])
    print("target:", merged_targets[0, 0, 0, 0])

# ===== 2. Ячейки с объектами =====
for images, targets in val_dataset.take(2):
    raw_predictions = model.predict(images, verbose=0)

    merged_targets = merge_targets(targets)
    merged_predictions = merge_predictions(raw_predictions)

    target0 = merged_targets[0]
    pred0 = merged_predictions[0]

    obj_indices = np.argwhere(target0[..., 4] > 0.5)

    print("\nЯчейки с объектами:")
    for i, j, b in obj_indices:
        decoded_target = decode_global(target0[i, j, b], i, j, S)
        decoded_pred = decode_global(pred0[i, j, b], i, j, S)

        print(f"\ncell=({i},{j}), box={b}")
        print("target local :", target0[i, j, b])
        print("pred local   :", pred0[i, j, b])
        print("target global:", decoded_target)
        print("pred global  :", decoded_pred)

# ===== 3. Статистика confidence =====
all_obj_conf = []
all_noobj_conf = []

for images, targets in val_dataset.take(5):
    raw_predictions = model.predict(images, verbose=0)

    merged_targets = merge_targets(targets)
    merged_predictions = merge_predictions(raw_predictions)

    true_conf = merged_targets[..., 4]
    pred_conf = merged_predictions[..., 4]

    obj_conf = pred_conf[true_conf > 0.5]
    noobj_conf = pred_conf[true_conf < 0.5]

    if len(obj_conf) > 0:
        all_obj_conf.append(obj_conf)

    if len(noobj_conf) > 0:
        all_noobj_conf.append(noobj_conf)

if all_obj_conf:
    all_obj_conf = np.concatenate(all_obj_conf)
    print("\nСредний conf на объектах:", all_obj_conf.mean())

if all_noobj_conf:
    all_noobj_conf = np.concatenate(all_noobj_conf)
    print("Средний conf на пустых ячейках:", all_noobj_conf.mean())
    print("Макс conf на пустых ячейках:", all_noobj_conf.max())
    print("95 перцентиль conf на пустых ячейках:", np.quantile(all_noobj_conf, 0.95))