"""Evaluate ALL A9 checkpoints on val_100 to find which reproduces the
training.csv val_mask_dice (0.879 @ epoch 172). Reuses the verbatim model
+ exact weighted-dice from infer_a9_val100.py."""
import os, glob
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, tensorflow as tf
from infer_a9_val100 import (make_fc2, dice_coefficient, iou_metric, load_gray,
                             IMG_DIR, MASK_DIR, XLSX, SIZE, BATCH)

A9 = os.path.dirname(XLSX).replace("Validation_Processed_Data_100\\labels\\labels",
    "Runs\\A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT")
A9 = r"c:\Users\miram\Desktop\Python\Paper\Thesis\Runs\A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT"

# load data once
df = pd.read_excel(XLSX)
fn = "File Names" if "File Names" in df.columns else df.columns[0]
lc = "Class Label" if "Class Label" in df.columns else df.columns[1]
mask_files = df[fn].astype(str).tolist()
labels = (df[lc].astype(str).str.strip().str.lower() == "yes").astype("float32").values
img_files = sorted(os.listdir(IMG_DIR))
X = np.stack([load_gray(os.path.join(IMG_DIR, f), SIZE) for f in img_files])[..., None]
Y = np.stack([load_gray(os.path.join(MASK_DIR, f), SIZE) for f in mask_files])[..., None]
print("data:", X.shape, "| empty masks:", int(sum(m.sum() == 0 for m in Y[..., 0])), "/", len(Y))

model = make_fc2()
ckpts = sorted(glob.glob(os.path.join(A9, "*.h5")))
print(f"\n{'checkpoint':45s} {'wDice':>8s} {'stdDice@.5':>11s} {'DiceLesion':>11s} {'labelAcc':>9s}")
print("-" * 90)
for cp in ckpts:
    model.load_weights(cp)
    pr = model.predict(X, batch_size=BATCH, verbose=0)
    mp, lp = pr[0], pr[1].ravel()
    nb = len(X) // BATCH
    wd = float(np.mean([float(dice_coefficient(tf.convert_to_tensor(Y[b*BATCH:(b+1)*BATCH]),
                                               tf.convert_to_tensor(mp[b*BATCH:(b+1)*BATCH]))) for b in range(nb)]))
    yt = Y[..., 0]; yp = (mp[..., 0] > 0.5).astype("float32")
    inter = (yt*yp).sum(axis=(1, 2)); s = yt.sum(axis=(1, 2))+yp.sum(axis=(1, 2))
    pid = np.where(s == 0, 1.0, (2*inter)/np.maximum(s, 1e-6))
    empty = np.array([m.sum() == 0 for m in yt])
    std_all = float(pid.mean()); std_les = float(pid[~empty].mean())
    lab = float(((lp > 0.5).astype("float32") == labels).mean())
    print(f"{os.path.basename(cp):45s} {wd:8.4f} {std_all:11.4f} {std_les:11.4f} {lab:9.4f}")
print("\n(training.csv A9: final epoch172 val_mask_dice=0.879, label_acc=0.69 ; best val=0.9523@ep62)")
