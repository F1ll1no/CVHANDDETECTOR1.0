"""import tensorflow as tf

def yolo_loss(y_true, y_pred, S=13, B=1):
    lambda_coord = 5.0    # вклад локализации (xy, wh)
    lambda_obj = 1.0      # вклад объектных ячеек (conf когда объект есть)
    lambda_noobj = 0.3    # вклад пустых ячеек (conf когда объекта нет)

    y_true = tf.reshape(y_true, (-1, S, S, B, 5))
    y_pred = tf.reshape(y_pred, (-1, S, S, B, 5))

    true_xy = y_true[..., 0:2]
    true_wh = y_true[..., 2:4]
    true_conf = y_true[..., 4]

    # Model output уже имеет sigmoid на выходе - используем как есть
    pred_xy = y_pred[..., 0:2]
    pred_wh = y_pred[..., 2:4]
    pred_conf = y_pred[..., 4]

    obj_mask_xy = tf.expand_dims(true_conf, axis=-1)
    obj_mask_conf = true_conf
    noobj_mask_conf = 1.0 - true_conf

    # === Coordinate Loss ===
    xy_loss = tf.reduce_sum(obj_mask_xy * tf.square(true_xy - pred_xy))
    wh_loss = tf.reduce_sum(obj_mask_xy * tf.square(true_wh - pred_wh))
    coord_loss = lambda_coord * (xy_loss + wh_loss)

    # === Confidence Loss ===
    # Ячейки С объектами: pred_conf должна быть близка к 1.0
    obj_loss = tf.reduce_sum(obj_mask_conf * tf.square(true_conf - pred_conf))
    obj_loss = lambda_obj * obj_loss
    
    # Ячейки БЕЗ объектов: pred_conf должна быть близка к 0.0
    # Нормализуем по количеству пустых ячеек чтобы не доминировала
    noobj_loss_sum = tf.reduce_sum(noobj_mask_conf * tf.square(pred_conf))
    num_noobj = tf.reduce_sum(noobj_mask_conf) + 1e-5  # +eps для stable division
    noobj_loss = lambda_noobj * (noobj_loss_sum / num_noobj)

    conf_loss = obj_loss + noobj_loss

    # Normalize by batch size to keep loss values manageable
    batch_size = tf.cast(tf.shape(y_true)[0], tf.float32)
    total_loss = (coord_loss + conf_loss) / batch_size

    return total_loss"""

"""import tensorflow as tf
from detector_config import BOXES_PER_CELL, GRID_SIZE


def yolo_loss(y_true, y_pred, S=GRID_SIZE, B=BOXES_PER_CELL):
    lambda_coord = 5.0
    lambda_obj = 2.0
    lambda_noobj = 3.5
    noobj_focal_gamma = 3.0
    eps = 1e-6

    y_true = tf.reshape(y_true, (-1, S, S, B, 5))
    y_pred = tf.reshape(y_pred, (-1, S, S, B, 5))

    true_xy = y_true[..., 0:2]
    true_wh = y_true[..., 2:4]
    true_conf = y_true[..., 4]

    pred_xy = y_pred[..., 0:2]
    pred_wh = y_pred[..., 2:4]
    pred_conf = tf.clip_by_value(y_pred[..., 4], eps, 1.0 - eps)

    obj_mask = true_conf
    noobj_mask = 1.0 - true_conf
    obj_mask_xy = tf.expand_dims(obj_mask, axis=-1)

    num_obj = tf.reduce_sum(obj_mask) + eps
    num_noobj = tf.reduce_sum(noobj_mask) + eps

    # bbox regression
    xy_loss = tf.reduce_sum(obj_mask_xy * tf.square(true_xy - pred_xy)) / num_obj
    wh_loss = tf.reduce_sum(obj_mask_xy * tf.square(true_wh - pred_wh)) / num_obj
    coord_loss = lambda_coord * (xy_loss + wh_loss)

    # confidence via BCE
    bce = -(true_conf * tf.math.log(pred_conf) +
            (1.0 - true_conf) * tf.math.log(1.0 - pred_conf))

    obj_loss = tf.reduce_sum(obj_mask * bce) / num_obj
    noobj_focal = tf.pow(pred_conf, noobj_focal_gamma)
    noobj_loss = tf.reduce_sum(noobj_mask * noobj_focal * bce) / num_noobj

    conf_loss = lambda_obj * obj_loss + lambda_noobj * noobj_loss

    return coord_loss + conf_loss
"""

import tensorflow as tf
from detector_config import BOXES_PER_CELL, GRID_SIZE


def bbox_loss(y_true, y_pred, S=GRID_SIZE, B=BOXES_PER_CELL):
    lambda_coord = 5.0
    eps = 1e-6

    # y_true: (batch, S, S, B*5) -> [x, y, w, h, mask]
    # y_pred: (batch, S, S, B*4) -> [x, y, w, h]

    y_true = tf.reshape(y_true, (-1, S, S, B, 5))
    y_pred = tf.reshape(y_pred, (-1, S, S, B, 4))

    true_xy = y_true[..., 0:2]
    true_wh = y_true[..., 2:4]
    obj_mask = y_true[..., 4]              # это бывший true_conf
    obj_mask_xy = tf.expand_dims(obj_mask, axis=-1)

    pred_xy = y_pred[..., 0:2]
    pred_wh = y_pred[..., 2:4]

    num_obj = tf.reduce_sum(obj_mask) + eps

    xy_loss = tf.reduce_sum(obj_mask_xy * tf.square(true_xy - pred_xy)) / num_obj
    wh_loss = tf.reduce_sum(obj_mask_xy * tf.square(true_wh - pred_wh)) / num_obj

    return lambda_coord * (xy_loss + wh_loss)


def confidence_loss(y_true, y_pred, S=GRID_SIZE, B=BOXES_PER_CELL):
    lambda_obj = 2.0
    lambda_noobj = 3.5
    noobj_focal_gamma = 3.0
    eps = 1e-6

    # y_true: старый target
    # для B=1 обычно (batch, S, S, 5)
    # для B>1 лучше сначала reshape в (batch, S, S, B, 5)

    if B == 1:
        # берём conf и оставляем ось размера 1
        true_conf = y_true[..., 4:5]          # (batch, S, S, 1)
    else:
        y_true = tf.reshape(y_true, (-1, S, S, B, 5))
        true_conf = y_true[..., 4:5]          # (batch, S, S, B, 1)

    pred_conf = tf.clip_by_value(y_pred, eps, 1.0 - eps)

    obj_mask = true_conf
    noobj_mask = 1.0 - true_conf

    num_obj = tf.reduce_sum(obj_mask) + eps
    num_noobj = tf.reduce_sum(noobj_mask) + eps

    bce = -(true_conf * tf.math.log(pred_conf) +
            (1.0 - true_conf) * tf.math.log(1.0 - pred_conf))

    obj_loss = tf.reduce_sum(obj_mask * bce) / num_obj
    noobj_focal = tf.pow(pred_conf, noobj_focal_gamma)
    noobj_loss = tf.reduce_sum(noobj_mask * noobj_focal * bce) / num_noobj

    return lambda_obj * obj_loss + lambda_noobj * noobj_loss