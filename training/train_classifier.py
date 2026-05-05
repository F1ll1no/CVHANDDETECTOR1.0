from models.classifier import model
from data.classifier_data_encoder import train_dataset, val_dataset, train_size, dataset_size
from classificator_frames_config import MODEL_DIR, CLASSIFIER_PATH
import tensorflow as tf

def build_callbacks():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(CLASSIFIER_PATH),
            monitor='val_loss',
            save_best_only=True,
            mode='min'
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=6,
            mode='min',
            restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=4,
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
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    return model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=100,
        callbacks=build_callbacks()
    )


if __name__ == "__main__":
    history = main()
