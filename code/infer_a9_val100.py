"""
Faithful CPU inference of the A9 / FCUNet-FC2 model on the val_100 set.
- Architecture (My_Unet_Model_middle_conv_FC2) copied VERBATIM from the user's
  Model.ipynb so the topology matches the weights-only .h5 exactly.
- Preprocessing mirrors build_generator_for_Unet (rescale 1/255, target 256,
  grayscale, shuffle=False, batch 4).
- Reports BOTH the user's weighted dice_coefficient (the metric in training.csv)
  and a standard thresholded Dice/IoU for an honest comparison.
"""
import os, sys, glob
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # force CPU
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras import backend as K

import keras as _k
print("TF:", tf.__version__, "| Keras:", getattr(_k, "__version__", "?"))

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"
WEIGHTS = os.path.join(THESIS, "Runs",
    "A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT",
    "The_Weights.h5")
VAL = os.path.join(THESIS, "Validation_Processed_Data_100")
IMG_DIR = os.path.join(VAL, "images", "images")
MASK_DIR = os.path.join(VAL, "masks", "masks")
XLSX = os.path.join(VAL, "labels", "labels", "labels.xlsx")
SIZE, BATCH = 256, 4


# ---- IReLU (verbatim, for completeness) ----
class IReLU(layers.Layer):
    def __init__(self, alpha_initializer="ones", **kwargs):
        super(IReLU, self).__init__(**kwargs)
        self.alpha_initializer = tf.keras.initializers.get(alpha_initializer)

    def build(self, input_shape):
        self.alpha = self.add_weight(shape=(1,), initializer=self.alpha_initializer,
                                     trainable=True, name="alpha")

    def call(self, inputs):
        return tf.where(inputs >= 0, inputs, self.alpha * inputs)


# ---- FC2 architecture: VERBATIM from Model.ipynb (branch My_Unet_Model_middle_conv_FC2) ----
def make_fc2(activation="PReLU", dropout_=0.2, input_size=(256, 256, 1)):
    if activation == "PReLU":
        def activation_():
            return tf.keras.layers.PReLU()
    elif activation == "ReLU":
        def activation_():
            return tf.keras.layers.Activation("relu")
    else:
        raise ValueError("activation not wired in this minimal script")

    inputs = layers.Input(input_size, name="Inputs")
    conv1 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_1_1")(inputs)
    conv1 = layers.BatchNormalization(name="Batch_1_1")(conv1)
    conv1 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_1_2")(conv1)
    conv1 = layers.BatchNormalization(name="Batch_1_2")(conv1)
    conv1_ = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_1_3", strides=(2, 2))(conv1)
    conv1_ = layers.Dropout(dropout_, name="Dropout_1")(conv1_)

    conv2 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_2_1")(conv1_)
    conv2 = layers.BatchNormalization(name="Batch_2_1")(conv2)
    conv2 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_2_2")(conv2)
    conv2 = layers.BatchNormalization(name="Batch_2_2")(conv2)
    conv2_ = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_2_3", strides=(2, 2))(conv2)
    conv2_ = layers.Dropout(dropout_, name="Dropout_2")(conv2_)

    conv3 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_3_1")(conv2_)
    conv3 = layers.BatchNormalization(name="Batch_3_1")(conv3)
    conv3 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_3_2")(conv3)
    conv3 = layers.BatchNormalization(name="Batch_3_2")(conv3)
    conv3_ = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_3_3", strides=(2, 2))(conv3)
    conv3_ = layers.Dropout(dropout_, name="Dropout_3")(conv3_)

    conv4 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_4_1")(conv3_)
    conv4 = layers.BatchNormalization(name="Batch_4_1")(conv4)
    conv4 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_4_2")(conv4)
    conv4 = layers.BatchNormalization(name="Batch_4_2")(conv4)
    conv4_ = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_4_3", strides=(2, 2))(conv4)
    conv4_ = layers.Dropout(dropout_, name="Dropout_4")(conv4_)

    conv5 = layers.Conv2D(1024, 3, activation=activation_(), padding="same", name="Conv_5_1")(conv4_)
    conv5 = layers.BatchNormalization(name="Batch_5_1")(conv5)
    conv5 = layers.Conv2D(1024, 3, activation=activation_(), padding="same", name="Conv_5_2")(conv5)
    conv5 = layers.BatchNormalization(name="Batch_5_2")(conv5)
    conv5 = layers.Conv2D(1024, 3, activation=activation_(), padding="same", name="Conv_5_3")(conv5)
    conv5 = layers.BatchNormalization(name="Batch_5_3")(conv5)
    conv5 = layers.Dropout(dropout_, name="Dropout_5")(conv5)

    fc = layers.Conv2D(16, (1, 1), padding="same")(conv5)
    fc = layers.BatchNormalization()(fc)
    fc = activation_()(fc)
    fc = layers.Flatten(name="FC_flatten")(fc)
    fc = layers.Dense(4096)(fc)
    fc = layers.BatchNormalization()(fc)
    fc = activation_()(fc)
    fc = layers.Dropout(0.2)(fc)
    fc = layers.Dense(4096)(fc)
    fc = layers.BatchNormalization()(fc)
    fc = activation_()(fc)
    fc = layers.Dropout(0.2)(fc)
    fc = layers.Dense(4096)(fc)
    fc = layers.BatchNormalization()(fc)
    fc = activation_()(fc)
    fc = layers.Dropout(0.2)(fc)
    fc = layers.Dense(4096)(fc)
    fc = layers.BatchNormalization()(fc)
    fc = activation_()(fc)
    fc = layers.Reshape((16, 16, 16))(fc)
    fc = layers.Conv2DTranspose(512, (2, 2), strides=(2, 2), padding="same")(fc)

    up6 = layers.Conv2DTranspose(512, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_1")(conv5)
    merge6 = layers.concatenate([conv4, up6, fc], axis=3, name="Merge_1")
    conv6 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_6_1")(merge6)
    conv6 = layers.BatchNormalization(name="Batch_6_1")(conv6)
    conv6 = layers.Conv2D(512, 3, activation=activation_(), padding="same", name="Conv_6_2")(conv6)
    conv6 = layers.BatchNormalization(name="Batch_6_2")(conv6)
    conv6 = layers.Dropout(dropout_, name="Dropout_6")(conv6)

    up7 = layers.Conv2DTranspose(256, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_2")(conv6)
    merge7 = layers.concatenate([conv3, up7], axis=3, name="Merge_2")
    conv7 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_7_1")(merge7)
    conv7 = layers.BatchNormalization(name="Batch_7_1")(conv7)
    conv7 = layers.Conv2D(256, 3, activation=activation_(), padding="same", name="Conv_7_2")(conv7)
    conv7 = layers.BatchNormalization(name="Batch_7_2")(conv7)
    conv7 = layers.Dropout(dropout_, name="Dropout_7")(conv7)

    up8 = layers.Conv2DTranspose(128, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_3")(conv7)
    merge8 = layers.concatenate([conv2, up8], axis=3, name="Merge_3")
    conv8 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_8_1")(merge8)
    conv8 = layers.BatchNormalization(name="Batch_8_1")(conv8)
    conv8 = layers.Conv2D(128, 3, activation=activation_(), padding="same", name="Conv_8_2")(conv8)
    conv8 = layers.BatchNormalization(name="Batch_8_2")(conv8)
    conv8 = layers.Dropout(dropout_, name="Dropout_8")(conv8)

    up9 = layers.Conv2DTranspose(64, 2, strides=(2, 2), padding="same", name="Conv2DTranspose_4")(conv8)
    merge9 = layers.concatenate([conv1, up9], axis=3, name="Merge_4")
    conv9 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_9_1")(merge9)
    conv9 = layers.BatchNormalization(name="Batch_9_1")(conv9)
    conv9 = layers.Conv2D(64, 3, activation=activation_(), padding="same", name="Conv_9_2")(conv9)
    conv9 = layers.BatchNormalization(name="Batch_9_2")(conv9)
    conv9 = layers.Dropout(dropout_, name="Dropout_9")(conv9)

    output_mask = layers.Conv2D(1, 1, activation="sigmoid", name="mask")(conv9)

    reduce_1 = layers.Conv2D(32, 4, activation=activation_(), padding="same", strides=(3, 3), name="Conv_10_reduce_1")(fc)
    reduce_2 = layers.Conv2D(16, 4, activation=activation_(), padding="same", strides=(3, 3), name="Conv_10_reduce_2")(reduce_1)
    reduce_3 = layers.Conv2D(8, 4, activation=activation_(), padding="same", strides=(3, 3), name="Conv_10_reduce_3")(reduce_2)
    flat = layers.Flatten(name="Flatten")(reduce_3)
    output_label = layers.Dense(1, activation="sigmoid", name="label")(flat)

    return models.Model(inputs=[inputs], outputs=[output_mask, output_label])


# ---- the user's exact weighted dice + iou ----
imbalance_dataset_ratio = 967.14
def dice_coefficient(y_true, y_pred, weight=imbalance_dataset_ratio):
    smooth = 1e-6
    intersection = K.sum(weight * y_true * y_pred)
    union = K.sum(weight * y_true + y_pred)
    return (2. * intersection + smooth) / (union + smooth)

def iou_metric(y_true, y_pred):
    intersection = tf.reduce_sum(y_true * y_pred)
    union = tf.reduce_sum(tf.clip_by_value(y_true + y_pred, 0, 1))
    return (intersection + 1e-5) / (union + 1e-5)


def load_gray(path, size):
    im = Image.open(path).convert("L").resize((size, size), Image.NEAREST)
    return np.asarray(im, dtype="float32") / 255.0


def main():
    print("Building model + loading weights ...")
    model = make_fc2()
    print("params:", model.count_params())
    model.load_weights(WEIGHTS)
    print("weights loaded OK from:", os.path.basename(WEIGHTS))

    df = pd.read_excel(XLSX)
    fn_col = "File Names" if "File Names" in df.columns else df.columns[0]
    lab_col = "Class Label" if "Class Label" in df.columns else df.columns[1]
    mask_files = df[fn_col].astype(str).tolist()
    _lab = df[lab_col].astype(str).str.strip().str.lower()
    labels = (_lab == "yes").astype("float32").values  # flow_from_dataframe binary: No=0, Yes=1

    img_files = sorted(os.listdir(IMG_DIR))  # flow_from_directory order
    print(f"images={len(img_files)} masks(df)={len(mask_files)}")

    # alignment check: image base vs mask base
    def base(s):
        s = os.path.splitext(s)[0]
        return s.split("_mask_")[0]
    aligned = sum(1 for i, m in zip(img_files, mask_files) if base(i) == base(m))
    print(f"index-aligned image/mask base names: {aligned}/{len(img_files)}")

    X = np.stack([load_gray(os.path.join(IMG_DIR, f), SIZE) for f in img_files])[..., None]
    Y = np.stack([load_gray(os.path.join(MASK_DIR, f), SIZE) for f in mask_files])[..., None]
    print("X", X.shape, "Y", Y.shape, "Y uniques", np.unique(Y)[:5])

    preds = model.predict(X, batch_size=BATCH, verbose=1)
    mask_pred = preds[0]
    label_pred = preds[1].ravel()

    # --- their weighted dice, batch-averaged exactly like model.evaluate (batch=4) ---
    n = len(X); nb = n // BATCH
    wdice, wiou = [], []
    for b in range(nb):
        yt = tf.convert_to_tensor(Y[b*BATCH:(b+1)*BATCH])
        yp = tf.convert_to_tensor(mask_pred[b*BATCH:(b+1)*BATCH])
        wdice.append(float(dice_coefficient(yt, yp)))
        wiou.append(float(iou_metric(yt, yp)))
    weighted_dice = float(np.mean(wdice))
    weighted_iou = float(np.mean(wiou))

    # --- standard, honest per-image metrics (threshold 0.5) ---
    yt = Y[..., 0]; yp = (mask_pred[..., 0] > 0.5).astype("float32")
    empty = np.array([m.sum() == 0 for m in yt])
    def per_img_dice(a, b):
        inter = (a*b).sum(axis=(1, 2)); s = a.sum(axis=(1, 2)) + b.sum(axis=(1, 2))
        return np.where(s == 0, 1.0, (2*inter) / np.maximum(s, 1e-6))
    pid = per_img_dice(yt, yp)
    # micro (pooled over all pixels), lesion-only subset
    inter = (yt*yp).sum(); micro = (2*inter) / (yt.sum()+yp.sum()+1e-6)
    lesion_mask = ~empty
    std_dice_all = float(pid.mean())
    std_dice_lesion = float(pid[lesion_mask].mean()) if lesion_mask.any() else float("nan")

    # label-head accuracy (slice-level lesion presence)
    lab_acc = float(((label_pred > 0.5).astype("float32") == labels).mean())

    print("\n================  RESULTS — A9 / FCUNet-FC2 on val_100 (100 slices)  ================")
    print(f"empty (no-lesion) masks in val_100      : {int(empty.sum())} / {n}")
    print(f"[author metric] weighted dice_coefficient: {weighted_dice:.4f}   (training.csv A9 final val ~0.879)")
    print(f"[author metric] iou                      : {weighted_iou:.4f}")
    print(f"[standard] mean per-image Dice @0.5      : {std_dice_all:.4f}  (empty masks scored 1.0)")
    print(f"[standard] mean Dice on lesion slices    : {std_dice_lesion:.4f}  (n_lesion={int(lesion_mask.sum())})")
    print(f"[standard] micro Dice (pooled pixels)    : {float(micro):.4f}")
    print(f"label-head accuracy (lesion presence)    : {lab_acc:.4f}")
    print("====================================================================================")


if __name__ == "__main__":
    main()
