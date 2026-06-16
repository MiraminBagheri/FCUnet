"""Final clean report: A9/FCUNet-FC2 on val_100, bilinear resize (the setting
that reproduces training.csv). Reports the author's weighted dice AND standard
thresholded Dice/IoU, split by lesion vs empty slices."""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, tensorflow as tf
from PIL import Image
from infer_a9_val100 import (make_fc2, dice_coefficient, iou_metric,
                             IMG_DIR, MASK_DIR, XLSX, SIZE, BATCH)

A9 = r"c:\Users\miram\Desktop\Python\Paper\Thesis\Runs\A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT"

def load_bilinear(path):
    im = Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype="float32") / 255.0

df = pd.read_excel(XLSX)
fn = "File Names" if "File Names" in df.columns else df.columns[0]
lc = "Class Label" if "Class Label" in df.columns else df.columns[1]
mask_files = df[fn].astype(str).tolist()
labels = (df[lc].astype(str).str.strip().str.lower() == "yes").astype("float32").values
img_files = sorted(os.listdir(IMG_DIR))

X = np.stack([load_bilinear(os.path.join(IMG_DIR, f)) for f in img_files])[..., None]
Ysoft = np.stack([load_bilinear(os.path.join(MASK_DIR, f)) for f in mask_files])[..., None]
Ybin = (Ysoft > 0.5).astype("float32")

model = make_fc2(); model.load_weights(os.path.join(A9, "The_Weights.h5"))
pr = model.predict(X, batch_size=BATCH, verbose=0)
mp, lp = pr[0], pr[1].ravel()

# author weighted dice (soft masks, per-batch mean, exactly like model.evaluate)
nb = len(X) // BATCH
wd = float(np.mean([float(dice_coefficient(tf.convert_to_tensor(Ysoft[b*BATCH:(b+1)*BATCH]),
                                           tf.convert_to_tensor(mp[b*BATCH:(b+1)*BATCH]))) for b in range(nb)]))

# standard thresholded metrics (binary masks vs pred>0.5)
yt = Ybin[..., 0]; yp = (mp[..., 0] > 0.5).astype("float32")
empty = np.array([m.sum() == 0 for m in yt]); les = ~empty
inter = (yt*yp).sum(axis=(1, 2)); s = yt.sum(axis=(1, 2)) + yp.sum(axis=(1, 2))
pid = np.where(s == 0, 1.0, (2*inter)/np.maximum(s, 1e-6))
iou_i = np.where(s-inter == 0, 1.0, inter/np.maximum(s-inter, 1e-6))
micro = float((2*(yt*yp).sum())/(yt.sum()+yp.sum()+1e-6))
lab = float(((lp > 0.5).astype("float32") == labels).mean())

print("\n========  A9 / FCUNet-FC2  —  val_100 reproduction (bilinear resize)  ========")
print(f"slices: {len(X)}  (lesion={int(les.sum())}, empty/no-lesion={int(empty.sum())})")
print(f"model params: {model.count_params():,}")
print("-- AUTHOR metric (weighted dice, soft masks) --")
print(f"  weighted dice_coefficient : {wd:.4f}   [training.csv A9 ep172 = 0.879]")
print("-- STANDARD metrics (binary mask, pred>0.5) --")
print(f"  mean per-image Dice       : {float(pid.mean()):.4f}   (empty slices scored 1.0)")
print(f"  mean Dice on lesion slices: {float(pid[les].mean()):.4f}   (n={int(les.sum())})")
print(f"  micro Dice (pooled pixels): {micro:.4f}")
print(f"  mean per-image IoU        : {float(iou_i.mean()):.4f}")
print(f"  mean IoU on lesion slices : {float(iou_i[les].mean()):.4f}")
print(f"-- label head accuracy      : {lab:.4f}   [training.csv A9 ep172 = 0.69]")
print("=" * 78)
