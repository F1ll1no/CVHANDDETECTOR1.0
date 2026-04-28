from models.detector import model
from losses.detector_yolo_loss import bbox_loss, confidence_loss
from data.yolo_data_encode_data_pipline import train_dataset, val_dataset, train_size, dataset_size
from detector_config import MODEL_DIR, MODEL_PATH
import tensorflow as tf

def build_callbacks():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_PATH),
            monitor='val_loss',
            save_best_only=True,
            mode='min'
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=4,
            mode='min',
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=2,
            min_lr=1e-7
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir='logs',
        ),
    ]


def main():
    print("GPUs:", tf.config.list_physical_devices('GPU'))

    val_size = dataset_size - train_size

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss={
            "bbox": bbox_loss,
            "conf": confidence_loss,
        },
        loss_weights={
            "bbox": 1.0,
            "conf": 3.0,
        }
    )

    return model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=15,
        steps_per_epoch=max(1, train_size // 16),
        validation_steps=max(1, val_size // 16),
        callbacks=build_callbacks()
    )


if __name__ == "__main__":
    history = main()
