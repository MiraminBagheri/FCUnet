"""Decisive faithful reproduction: build the EXACT Keras val generator from
build_generator_for_Unet (same ImageDataGenerator/flow_from_directory code path
the training used) and run model.evaluate with the user's loss+metrics.
If this yields ~0.879, the manual-PIL gap was just resize interpolation."""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras import backend as K
from infer_a9_val100 import make_fc2, dice_coefficient, iou_metric, SIZE, BATCH

VAL = r"c:\Users\miram\Desktop\Python\Paper\Thesis\Validation_Processed_Data_100"
A9 = r"c:\Users\miram\Desktop\Python\Paper\Thesis\Runs\A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT"
image_folder = os.path.join(VAL, "images") + os.sep
mask_folder = os.path.join(VAL, "masks") + os.sep
xlsx = os.path.join(VAL, "labels", "labels", "labels.xlsx")


def bce_dice_loss(y_true, y_pred):
    return 0.5 * tf.keras.losses.binary_crossentropy(y_true, y_pred) - dice_coefficient(y_true, y_pred) + 1


def build_val_generator(interpolation):
    datagen = ImageDataGenerator(rescale=1. / 255)
    image_generator = datagen.flow_from_directory(
        image_folder, class_mode=None, target_size=(SIZE, SIZE),
        color_mode="grayscale", batch_size=BATCH, seed=1, shuffle=False,
        interpolation=interpolation)
    df = pd.read_excel(xlsx)
    target_generator = datagen.flow_from_dataframe(
        dataframe=df, directory=mask_folder + "masks" + os.sep,
        x_col="File Names", y_col="Class Label", class_mode="binary",
        target_size=(SIZE, SIZE), color_mode="grayscale", batch_size=BATCH,
        seed=1, shuffle=False, interpolation=interpolation)
    while True:
        img = next(image_generator)
        mask, lab = next(target_generator)
        yield img, (mask, lab)


model = make_fc2()
model.load_weights(os.path.join(A9, "The_Weights.h5"))
model.compile(
    optimizer="adam",
    loss={"mask": bce_dice_loss, "label": tf.keras.losses.BinaryCrossentropy()},
    loss_weights={"mask": 4.0, "label": 1.0},
    metrics={"mask": [dice_coefficient, iou_metric], "label": ["accuracy"]},
)

for interp in ["bilinear", "bicubic", "lanczos", "hamming"]:
    print(f"\n===== model.evaluate on val_100, image resize interpolation = '{interp}' =====")
    gen = build_val_generator(interp)
    res = model.evaluate(gen, steps=100 // BATCH, verbose=0, return_dict=True)
    for k, v in res.items():
        print(f"  {k:28s} = {v:.4f}")
print("\n(training.csv A9 epoch172: val_mask_dice=0.879, val_label_acc=0.69)")
