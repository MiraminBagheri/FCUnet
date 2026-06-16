"""Does batch grouping of the weighted dice explain 0.848 (batch4) vs 0.879?
Predict val_100 (PIL bilinear) once, compute the author's weighted dice at
several batch sizes + whole-set micro."""
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, tensorflow as tf
from PIL import Image
from infer_a9_val100 import make_fc2, dice_coefficient, IMG_DIR, MASK_DIR, XLSX, SIZE
A9 = r"c:\Users\miram\Desktop\Python\Paper\Thesis\Runs\A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT"
R = open(os.path.join(os.path.dirname(__file__), "RESULTS_nail879.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); R.write(s+"\n"); R.flush()

def pil(path):
    return np.asarray(Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR), dtype="float32")/255.0

df = pd.read_excel(XLSX)
imgs = sorted(os.listdir(IMG_DIR)); masks = df["File Names"].astype(str).tolist()
X = np.stack([pil(os.path.join(IMG_DIR, f)) for f in imgs])[..., None]
Y = np.stack([pil(os.path.join(MASK_DIR, m)) for m in masks])[..., None]
model = make_fc2(); model.load_weights(os.path.join(A9, "The_Weights.h5"))
P = model.predict(X, batch_size=4, verbose=0)[0]
log("predicted", len(X), "val slices (PIL bilinear)")
log(f"{'batch':>6s} {'weighted_dice':>14s}")
for bs in [1, 2, 4, 8, 10, 20, 25, 50, 100]:
    nb = len(X) // bs
    vals = [float(dice_coefficient(tf.convert_to_tensor(Y[b*bs:(b+1)*bs]),
                                   tf.convert_to_tensor(P[b*bs:(b+1)*bs]))) for b in range(nb)]
    log(f"{bs:6d} {float(np.mean(vals)):14.4f}")
log("\n(target training.csv A9 ep172 val_mask_dice = 0.879)")
