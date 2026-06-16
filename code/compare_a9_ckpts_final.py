"""Definitive comparison of ALL A9 checkpoints on val_100 with the FINAL pipeline
(PIL bilinear), reporting per-patient (volumetric) Dice, per-slice lesion Dice,
and classification accuracy — to confirm which checkpoint The_Weights.h5 equals
and which is best."""
import os, glob, numpy as np, pandas as pd, hashlib
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from PIL import Image
from models_fcunet import make_model
THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"; SIZE = 256
A9 = os.path.join(THESIS, "Runs", "A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT")
def pil(p): return np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), "float32") / 255.
PATS = sorted([d for d in os.listdir(os.path.join(THESIS, "Dataset")) if os.path.isdir(os.path.join(THESIS, "Dataset", d))])
def patof(fn): s = os.path.splitext(fn)[0]; c = [p for p in PATS if s.startswith(p+"_")]; return max(c, key=len) if c else s
V = os.path.join(THESIS, "Validation_Processed_Data_100")
df = pd.read_excel(os.path.join(V, "labels", "labels", "labels.xlsx"))
imgs = sorted(os.listdir(os.path.join(V, "images", "images"))); masks = df["File Names"].astype(str).tolist()
lab = (df["Class Label"].astype(str).str.strip().str.lower() == "yes").astype("float32").values
X = np.stack([pil(os.path.join(V, "images", "images", f)) for f in imgs])[..., None]
Y = np.stack([(pil(os.path.join(V, "masks", "masks", m)) > .5).astype("float32") for m in masks])
P = np.array([patof(f) for f in imgs])
def dpool(a, b): i = (a*b).sum(); return float(2*i/(a.sum()+b.sum()+1e-8))

ckpts = sorted(glob.glob(os.path.join(A9, "*.h5")))
m = make_model("My_Unet_Model_middle_conv_FC2")
print(f"{'checkpoint':42s} {'md5(8)':10s} {'perPatDice':>10s} {'perSlice':>9s} {'clsAcc':>7s}")
print("-"*84)
rows = []
for cp in ckpts:
    h = hashlib.md5(open(cp, "rb").read()).hexdigest()[:8]
    m.load_weights(cp)
    pr = m.predict(X[..., None] if X.ndim == 3 else X, batch_size=4, verbose=0)
    mp = pr[0][..., 0]; lp = pr[1].ravel(); yp = (mp > .5).astype("float32")
    pp = float(np.mean([dpool(Y[P == q], yp[P == q]) for q in sorted(set(P))]))
    les = np.array([a.sum() > 0 for a in Y])
    ps = np.where(Y.reshape(len(Y), -1).sum(1)+yp.reshape(len(yp), -1).sum(1) == 0, 1.0,
                  2*(Y*yp).sum((1, 2))/(Y.sum((1, 2))+yp.sum((1, 2))+1e-8))
    acc = float(((lp > .5).astype("float32") == lab).mean())
    rows.append((os.path.basename(cp), h, pp, float(ps[les].mean()), acc))
    print(f"{os.path.basename(cp):42s} {h:10s} {pp:10.4f} {float(ps[les].mean()):9.4f} {acc:7.3f}")
print("\nBest per-patient Dice:", max(rows, key=lambda r: r[2])[0])
# group by md5 (identical files)
from collections import defaultdict
g = defaultdict(list)
for r in rows: g[r[1]].append(r[0])
print("\nIdentical-weight groups (same md5):")
for h, fs in g.items():
    if len(fs) > 1: print("  ", h, "->", fs)
