import numpy as np


def _area(boxes):
    w = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    h = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    return w * h


def _iou(box, boxes, areas):
    xx1 = np.maximum(box[0], boxes[:, 0])
    yy1 = np.maximum(box[1], boxes[:, 1])
    xx2 = np.minimum(box[2], boxes[:, 2])
    yy2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
    union = areas + _area(box[None, :]) - inter
    return inter / np.maximum(union, 1e-9)


def _diou(box, boxes, areas):
    iou = _iou(box, boxes, areas)
    x1 = np.minimum(box[0], boxes[:, 0])
    y1 = np.minimum(box[1], boxes[:, 1])
    x2 = np.maximum(box[2], boxes[:, 2])
    y2 = np.maximum(box[3], boxes[:, 3])
    c2 = np.maximum(1e-9, (x2 - x1) ** 2 + (y2 - y1) ** 2)
    bx = (box[0] + box[2]) * 0.5
    by = (box[1] + box[3]) * 0.5
    bxs = (boxes[:, 0] + boxes[:, 2]) * 0.5
    bys = (boxes[:, 1] + boxes[:, 3]) * 0.5
    d2 = (bx - bxs) ** 2 + (by - bys) ** 2
    return iou - d2 / c2


def hard_nms(boxes, scores, iou_threshold=0.5, max_output=200, method="iou"):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    order = scores.argsort()[::-1]
    areas = _area(boxes)
    keep = []
    while order.size > 0 and len(keep) < max_output:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        if method == "diou":
            metric = _diou(boxes[i], boxes[rest], areas[rest])
        else:
            metric = _iou(boxes[i], boxes[rest], areas[rest])
        order = rest[metric <= iou_threshold]
    return keep


def soft_nms(
    boxes,
    scores,
    iou_threshold=0.5,
    score_threshold=0.001,
    sigma=0.5,
    max_output=200,
):
    if len(boxes) == 0:
        return []
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    areas = _area(boxes)
    idxs = np.arange(len(boxes))
    keep = []
    while idxs.size > 0 and len(keep) < max_output:
        i = idxs[np.argmax(scores[idxs])]
        keep.append(i)
        idxs = idxs[idxs != i]
        if idxs.size == 0:
            break
        iou = _iou(boxes[i], boxes[idxs], areas[idxs])
        decay = np.exp(-(iou ** 2) / sigma)
        scores[idxs] = scores[idxs] * decay
        idxs = idxs[scores[idxs] >= score_threshold]
    return keep
