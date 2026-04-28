import tensorflow as tf
import numpy as np

# Поменяй импорт на свой модуль с val_dataset классификатора
from data.classifier_data_encoder import val_dataset

# Поменяй путь/резолвер на свой
CLASSIFIER_MODEL_PATH = "models/best_models/classifier.keras"

# Если знаешь названия классов — пропиши
CLASS_NAMES = ["0", "1", "2", "3", "4", "5", "unknown"]


def load_model():
    return tf.keras.models.load_model(
        CLASSIFIER_MODEL_PATH,
        compile=False
    )


def to_numpy(x):
    if isinstance(x, tf.Tensor):
        return x.numpy()
    return np.asarray(x)


def to_probs(logits_or_probs):
    """
    Приводим выход модели к вероятностям.
    Если модель уже заканчивается softmax, просто возвращаем как есть.
    Если нет — применяем softmax.
    """
    x = to_numpy(logits_or_probs)

    # эвристика: если значения не в [0,1] или суммы по классам не ~1,
    # считаем, что это logits
    sums = np.sum(x, axis=-1)
    if np.any(x < 0.0) or np.any(x > 1.0) or not np.allclose(sums, 1.0, atol=1e-3):
        x = tf.nn.softmax(x, axis=-1).numpy()

    return x


model = load_model()

# ===== 1. Shapes и один пример =====
for images, labels in val_dataset.take(1):
    raw_predictions = model.predict(images, verbose=0)
    probs = to_probs(raw_predictions)

    print("images shape:", images.shape)
    print("labels shape:", labels.shape)
    print("predictions shape:", raw_predictions.shape)
    print("probabilities shape:", probs.shape)

    pred_classes = np.argmax(probs, axis=-1)
    pred_conf = np.max(probs, axis=-1)

    print("\nПримеры предсказаний из первого батча:")
    for i in range(min(5, len(pred_classes))):
        true_cls = int(labels[i].numpy())
        pred_cls = int(pred_classes[i])
        conf = float(pred_conf[i])

        true_name = CLASS_NAMES[true_cls] if true_cls < len(CLASS_NAMES) else str(true_cls)
        pred_name = CLASS_NAMES[pred_cls] if pred_cls < len(CLASS_NAMES) else str(pred_cls)

        print(f"\nexample {i}")
        print("true class:", true_cls, f"({true_name})")
        print("pred class:", pred_cls, f"({pred_name})")
        print("confidence:", conf)
        print("probs:", probs[i])

# ===== 2. Полная статистика по val_dataset =====
all_true = []
all_pred = []
all_conf = []

for images, labels in val_dataset:
    raw_predictions = model.predict(images, verbose=0)
    probs = to_probs(raw_predictions)

    pred_classes = np.argmax(probs, axis=-1)
    pred_conf = np.max(probs, axis=-1)

    all_true.append(to_numpy(labels))
    all_pred.append(pred_classes)
    all_conf.append(pred_conf)

all_true = np.concatenate(all_true)
all_pred = np.concatenate(all_pred)
all_conf = np.concatenate(all_conf)

accuracy = np.mean(all_true == all_pred)

print("\n===== Общая статистика =====")
print("Всего примеров:", len(all_true))
print("Accuracy:", accuracy)

correct_conf = all_conf[all_true == all_pred]
wrong_conf = all_conf[all_true != all_pred]

if len(correct_conf) > 0:
    print("Средняя confidence на правильных предсказаниях:", correct_conf.mean())
    print("Медианная confidence на правильных предсказаниях:", np.median(correct_conf))

if len(wrong_conf) > 0:
    print("Средняя confidence на ошибках:", wrong_conf.mean())
    print("Макс confidence на ошибках:", wrong_conf.max())

# ===== 3. Accuracy по классам =====
num_classes = len(CLASS_NAMES)

print("\n===== Accuracy по классам =====")
for cls in range(num_classes):
    mask = all_true == cls
    if np.sum(mask) == 0:
        print(f"class {cls} ({CLASS_NAMES[cls]}): нет примеров")
        continue

    cls_acc = np.mean(all_pred[mask] == cls)
    print(f"class {cls} ({CLASS_NAMES[cls]}): {cls_acc:.4f} | samples={np.sum(mask)}")

# ===== 4. Confusion Matrix =====
conf_matrix = np.zeros((num_classes, num_classes), dtype=np.int32)

for t, p in zip(all_true, all_pred):
    conf_matrix[int(t), int(p)] += 1

print("\n===== Confusion Matrix =====")
print("rows = true class, cols = predicted class")
print(conf_matrix)

# Красивый вывод confusion matrix по строкам
print("\n===== Подробно по confusion matrix =====")
for i in range(num_classes):
    row_sum = conf_matrix[i].sum()
    row_name = CLASS_NAMES[i]
    print(f"\nTrue class {i} ({row_name}), total={row_sum}")
    for j in range(num_classes):
        print(f"  -> pred {j} ({CLASS_NAMES[j]}): {conf_matrix[i, j]}")