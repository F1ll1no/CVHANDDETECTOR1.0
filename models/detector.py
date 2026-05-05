import tensorflow as tf
from tensorflow import keras
from keras import layers, Model
from detector_config import BOXES_PER_CELL, GRID_SIZE, INPUT_SIZE

def conv_block(x, filters, kernel=3, stride=1):
    x = layers.Conv2D(filters, kernel, stride, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(0.1)(x)
    return x



def build_yolo(S=GRID_SIZE, B=BOXES_PER_CELL):


    base = tf.keras.applications.MobileNetV2(
        input_shape=(INPUT_SIZE, INPUT_SIZE, 3),
        include_top=False,
        weights='imagenet'
    )

    inputs = base.input
    x = base.get_layer("block_13_expand_relu").output

    x = conv_block(x, 256)
    shared = conv_block(x, 256)

    # bbox head
    bbox = conv_block(shared, 128)
    bbox = layers.Conv2D(B * 4, 1, padding="same")(bbox)
    bbox = layers.Reshape((S, S, B, 4))(bbox)

    xy = layers.Activation('sigmoid')(bbox[..., 0:2])
    wh = layers.Activation('sigmoid')(bbox[..., 2:4])
    bbox_outputs = layers.Concatenate(axis=-1, name="bbox")([xy, wh])

    # conf head
    conf = conv_block(shared, 64)
    conf = layers.Conv2D(B, 1, padding="same")(conf)
    conf = layers.Reshape((S, S, B, 1))(conf)
    conf_outputs = layers.Activation('sigmoid', name="conf")(conf)

    model = Model(inputs, {"bbox": bbox_outputs, "conf": conf_outputs})

    return model


    # x = conv_block(x, 32)
    # x = layers.MaxPooling2D(2)(x) # 208

    # x = conv_block(x, 64)
    # x = layers.MaxPooling2D(2)(x) # 104

    # x = conv_block(x, 128)
    # x = layers.MaxPooling2D(2)(x) # 52

    # x = conv_block(x, 256)
    # x = layers.MaxPooling2D(2)(x) # 26

    # shared = conv_block(x, 512)

    # #bbox head
    # bbox = conv_block(shared, 256)
    # bbox = layers.Conv2D(B*4,1,1,padding="same", name="bbox")(bbox)
    # bbox = layers.Reshape((S, S, B, 4))(bbox)
    # xy = layers.Activation('sigmoid')(bbox[..., 0:2])
    # wh = layers.Activation('sigmoid')(bbox[..., 2:4])
    # bbox_outputs = layers.Concatenate(axis=-1)([xy, wh])

    # #conf_head
    # conf = conv_block(shared, 128)
    # conf = layers.Conv2D(B,1,1,padding="same", name="conf")(conf)
    # conf = layers.Reshape((S, S, B, 1))(conf)
    # conf = layers.Activation('sigmoid')(conf[..., 0:1])
    # conf_outputs = conf

    # """outputs = layers.Conv2D(B*5, 1, 1, padding="same")(x)
    # outputs = layers.Reshape((S, S, B, 5))(outputs)

    # xy = layers.Activation('sigmoid')(outputs[..., 0:2])
    # wh = layers.Activation('sigmoid')(outputs[..., 2:4])
    # conf = layers.Activation('sigmoid')(outputs[..., 4:5])

    # outputs = layers.Concatenate(axis=-1)([xy, wh, conf])"""
    # return Model(inputs, {"bbox": bbox_outputs, "conf": conf_outputs})

model = build_yolo()
model.summary()
