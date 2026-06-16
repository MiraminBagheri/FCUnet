"""Verbatim FCUNet model builders (from the user's Model.ipynb) for the three
ablation variants + standard & author metrics. Used to load the A3/A4/A9/A10/A11
weights and evaluate with standard Dice for the paper."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2"); os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras import backend as K
import numpy as np


class IReLU(layers.Layer):
    def __init__(self, alpha_initializer="ones", **kwargs):
        super().__init__(**kwargs); self.alpha_initializer = tf.keras.initializers.get(alpha_initializer)
    def build(self, s): self.alpha = self.add_weight(shape=(1,), initializer=self.alpha_initializer, trainable=True, name="alpha")
    def call(self, x): return tf.where(x >= 0, x, self.alpha * x)


def _act(activation):
    m = {"ReLU": lambda: tf.keras.layers.Activation("relu"),
         "PReLU": lambda: tf.keras.layers.PReLU(),
         "ELU": lambda: tf.keras.layers.ELU(alpha=1.0)}
    return m[activation]


def _encoder(inputs, activation_, dropout_):
    c1 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_1_1")(inputs)
    c1 = layers.BatchNormalization(name="Batch_1_1")(c1)
    c1 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_1_2")(c1)
    c1 = layers.BatchNormalization(name="Batch_1_2")(c1)
    c1_ = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_1_3", strides=(2, 2))(c1)
    c1_ = layers.Dropout(dropout_, name="Dropout_1")(c1_)
    c2 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_2_1")(c1_)
    c2 = layers.BatchNormalization(name="Batch_2_1")(c2)
    c2 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_2_2")(c2)
    c2 = layers.BatchNormalization(name="Batch_2_2")(c2)
    c2_ = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_2_3", strides=(2, 2))(c2)
    c2_ = layers.Dropout(dropout_, name="Dropout_2")(c2_)
    c3 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_3_1")(c2_)
    c3 = layers.BatchNormalization(name="Batch_3_1")(c3)
    c3 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_3_2")(c3)
    c3 = layers.BatchNormalization(name="Batch_3_2")(c3)
    c3_ = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_3_3", strides=(2, 2))(c3)
    c3_ = layers.Dropout(dropout_, name="Dropout_3")(c3_)
    c4 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_4_1")(c3_)
    c4 = layers.BatchNormalization(name="Batch_4_1")(c4)
    c4 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_4_2")(c4)
    c4 = layers.BatchNormalization(name="Batch_4_2")(c4)
    c4_ = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_4_3", strides=(2, 2))(c4)
    c4_ = layers.Dropout(dropout_, name="Dropout_4")(c4_)
    c5 = layers.Conv2D(1024, 3, activation=activation_(), padding="same", name="Conv_5_1")(c4_)
    c5 = layers.BatchNormalization(name="Batch_5_1")(c5)
    c5 = layers.Conv2D(1024, 3, activation=activation_(), padding="same", name="Conv_5_2")(c5)
    c5 = layers.BatchNormalization(name="Batch_5_2")(c5)
    c5 = layers.Conv2D(1024, 3, activation=activation_(), padding="same", name="Conv_5_3")(c5)
    c5 = layers.BatchNormalization(name="Batch_5_3")(c5)
    c5 = layers.Dropout(dropout_, name="Dropout_5")(c5)
    return c1, c2, c3, c4, c5


def _fc_block(c5, activation_, n_dense):
    fc = layers.Conv2D(16, (1, 1), padding="same")(c5)
    fc = layers.BatchNormalization()(fc); fc = activation_()(fc)
    fc = layers.Flatten(name="FC_flatten")(fc)
    for k in range(n_dense):
        fc = layers.Dense(4096)(fc)
        fc = layers.BatchNormalization()(fc); fc = activation_()(fc)
        if k < n_dense - 1 or n_dense == 2:   # FC(2): dropout after both? match verbatim below
            pass
    return fc  # placeholder, real builds are verbatim below


def _decoder(c1, c2, c3, c4, c5, fc, activation_, dropout_):
    up6 = layers.Conv2DTranspose(512, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_1")(c5)
    merge6 = layers.concatenate([c4, up6] + ([fc] if fc is not None else []), axis=3, name="Merge_1")
    c6 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_6_1")(merge6)
    c6 = layers.BatchNormalization(name="Batch_6_1")(c6)
    c6 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_6_2")(c6)
    c6 = layers.BatchNormalization(name="Batch_6_2")(c6); c6 = layers.Dropout(dropout_, name="Dropout_6")(c6)
    up7 = layers.Conv2DTranspose(256, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_2")(c6)
    merge7 = layers.concatenate([c3, up7], axis=3, name="Merge_2")
    c7 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_7_1")(merge7)
    c7 = layers.BatchNormalization(name="Batch_7_1")(c7)
    c7 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_7_2")(c7)
    c7 = layers.BatchNormalization(name="Batch_7_2")(c7); c7 = layers.Dropout(dropout_, name="Dropout_7")(c7)
    up8 = layers.Conv2DTranspose(128, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_3")(c7)
    merge8 = layers.concatenate([c2, up8], axis=3, name="Merge_3")
    c8 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_8_1")(merge8)
    c8 = layers.BatchNormalization(name="Batch_8_1")(c8)
    c8 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_8_2")(c8)
    c8 = layers.BatchNormalization(name="Batch_8_2")(c8); c8 = layers.Dropout(dropout_, name="Dropout_8")(c8)
    up9 = layers.Conv2DTranspose(64, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_4")(c8)
    merge9 = layers.concatenate([c1, up9], axis=3, name="Merge_4")
    c9 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_9_1")(merge9)
    c9 = layers.BatchNormalization(name="Batch_9_1")(c9)
    c9 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_9_2")(c9)
    c9 = layers.BatchNormalization(name="Batch_9_2")(c9); c9 = layers.Dropout(dropout_, name="Dropout_9")(c9)
    return layers.Conv2D(1, 1, activation="sigmoid", name="mask")(c9)


def _label_head(src, activation_):
    r1 = layers.Conv2D(32, 4, activation=activation_(), padding="same", strides=(3, 3), name="Conv_10_reduce_1")(src)
    r2 = layers.Conv2D(16, 4, activation=activation_(), padding="same", strides=(3, 3), name="Conv_10_reduce_2")(r1)
    r3 = layers.Conv2D(8, 4, activation=activation_(), padding="same", strides=(3, 3), name="Conv_10_reduce_3")(r2)
    flat = layers.Flatten(name="Flatten")(r3)
    return layers.Dense(1, activation="sigmoid", name="label")(flat)


def make_model(version, activation="PReLU", dropout_=0.2, input_size=(256, 256, 1)):
    activation_ = _act(activation)
    inputs = layers.Input(input_size, name="Inputs")
    c1, c2, c3, c4, c5 = _encoder(inputs, activation_, dropout_)
    if version == "My_Unet_Model_middle_conv":          # NO FC (A2, A3, A11)
        out_mask = _decoder(c1, c2, c3, c4, c5, None, activation_, dropout_)
        out_label = _label_head(c5, activation_)
    elif version in ("My_Unet_Model_middle_conv_FC", "My_Unet_Model_middle_conv_FC2"):
        n = 2 if version.endswith("_FC") else 4
        fc = layers.Conv2D(16, (1, 1), padding="same")(c5)
        fc = layers.BatchNormalization()(fc); fc = activation_()(fc)
        fc = layers.Flatten(name="FC_flatten")(fc)
        for k in range(n):
            fc = layers.Dense(4096)(fc)
            fc = layers.BatchNormalization()(fc); fc = activation_()(fc)
            # verbatim: FC(2) has dropout after BOTH blocks; FC2(4) has dropout after first 3 only
            if n == 2 or (n == 4 and k < 3):
                fc = layers.Dropout(0.2)(fc)
        fc = layers.Reshape((16, 16, 16))(fc)
        fc = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding="same")(fc)
        out_mask = _decoder(c1, c2, c3, c4, c5, fc, activation_, dropout_)
        out_label = _label_head(fc, activation_)
    else:
        raise ValueError(version)
    return models.Model(inputs=[inputs], outputs=[out_mask, out_label])


# ---- metrics ----
imbalance_dataset_ratio = 967.14
def weighted_dice(y_true, y_pred, weight=imbalance_dataset_ratio):  # the author's metric
    smooth = 1e-6
    inter = K.sum(weight * y_true * y_pred); union = K.sum(weight * y_true + y_pred)
    return float((2. * inter + smooth) / (union + smooth))


def std_metrics(yt, yp_prob, thr=0.5):
    """Standard per-image segmentation metrics (binary mask vs pred>thr). yt,yp 2D-stacked (N,H,W)."""
    yp = (yp_prob > thr).astype(np.float32)
    tp = (yt * yp).sum(axis=(1, 2)); fp = ((1 - yt) * yp).sum(axis=(1, 2)); fn = (yt * (1 - yp)).sum(axis=(1, 2))
    dice = np.where(2 * tp + fp + fn == 0, 1.0, 2 * tp / (2 * tp + fp + fn + 1e-8))
    iou = np.where(tp + fp + fn == 0, 1.0, tp / (tp + fp + fn + 1e-8))
    prec = np.where(tp + fp == 0, np.nan, tp / (tp + fp + 1e-8))
    rec = np.where(tp + fn == 0, np.nan, tp / (tp + fn + 1e-8))
    return dict(dice=dice, iou=iou, precision=prec, recall=rec)
