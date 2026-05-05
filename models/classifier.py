from tensorflow import keras
from tensorflow.keras import layers, Model
from classificator_frames_config import INPUT_SIZE

data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.03), # ослабил аугментации
    layers.RandomZoom(0.05),
])

def conv_block(x, filters, kernel=3, stride=1):
    x = layers.Conv2D(filters, kernel, stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def residual_conv_block(x, filters, kernel=3, stride=1, downsample=False):

    if downsample:
        stride = 2
    
    shortrcut = x

    x = layers.Conv2D(filters, kernel, stride, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(filters, kernel, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)

    if downsample or shortrcut.shape[-1] != filters:
        shortcut = layers.Conv2D(filters, 1, stride, padding="same")(shortrcut)
        shortcut = layers.BatchNormalization()(shortcut)

    x = layers.Add()([x, shortcut])
    x = layers.ReLU()(x)
    return x

def build_classifier(num_classes):
    inputs = layers.Input(shape=(INPUT_SIZE, INPUT_SIZE, 3))
    x = data_augmentation(inputs)

    x = conv_block(x, 32)
    # x = layers.MaxPooling2D(2)(x)

    x = residual_conv_block(x, 64, downsample=True)
    x = layers.SpatialDropout2D(0.1)(x)
    # x = layers.MaxPooling2D(2)(x)

    x = residual_conv_block(x, 128, downsample=True)
    x = layers.SpatialDropout2D(0.2)(x)
    # x = layers.MaxPooling2D(2)(x)

    x = residual_conv_block(x, 256, downsample=True)
    # x = layers.MaxPooling2D(2)(x)

    x = layers.GlobalAveragePooling2D()(x)

    outputs = layers.Dense(num_classes, activation="softmax")(x)
    model = Model(inputs, outputs)
    return model


model = build_classifier(num_classes=7)
model.summary()