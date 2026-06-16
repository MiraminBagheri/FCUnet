"""Run FCUNet-FC2 (A9) on the unseen test, save inputs/GT/predictions to .npz,
and pick representative example slices (small/medium/large lesions) for figures."""
import os, glob, numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
from PIL import Image
from models_fcunet import make_model
THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"; RUNS = os.path.join(THESIS, "Runs"); SIZE = 256
OUT = r"c:\Users\miram\Desktop\Python\Paper\paper_assets\_pred_cache.npz"
def runw(p): return glob.glob(os.path.join(RUNS, p, "The_Weights.h5"))[0]
def pil(p): return np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), "float32") / 255.
V = os.path.join(THESIS, "Validation_Processed_Data_100")
df = pd.read_excel(os.path.join(V, "labels", "labels", "labels.xlsx"))
imgs = sorted(os.listdir(os.path.join(V, "images", "images"))); masks = df["File Names"].astype(str).tolist()
X = np.stack([pil(os.path.join(V, "images", "images", f)) for f in imgs])
Y = np.stack([(pil(os.path.join(V, "masks", "masks", m)) > .5).astype("float32") for m in masks])
m = make_model("My_Unet_Model_middle_conv_FC2"); m.load_weights(runw("A9_*"))
P = m.predict(X[..., None], batch_size=4, verbose=0)[0][..., 0]
def dice(a, b): b = (b > .5).astype("float32"); i = (a*b).sum(); return 2*i/(a.sum()+b.sum()+1e-8)
les = [i for i in range(len(X)) if Y[i].sum() > 0]
# lesion sizes + dice
info = [(i, int(Y[i].sum()), dice(Y[i], P[i])) for i in les]
info.sort(key=lambda t: t[1])  # by lesion area
n = len(info)
small = max(info[:n//3], key=lambda t: t[2])      # best-dice among small lesions
medium = max(info[n//3:2*n//3], key=lambda t: t[2])
large = max(info[2*n//3:], key=lambda t: t[2])
# also a strong all-rounder for the architecture thumbnail
best = max(info, key=lambda t: t[2])
picks = [small[0], medium[0], large[0]]
# a longer ordered list (by area) of decent examples for the GIF
gif_idx = [i for (i, a, d) in sorted(info, key=lambda t: t[1]) if d > 0.4][:14]
np.savez_compressed(OUT, X=X, Y=Y, P=P, imgs=np.array(imgs, dtype=object),
                    picks=np.array(picks), best=np.array([best[0]]), gif_idx=np.array(gif_idx))
print("saved", OUT)
print("picks (small/med/large) idx,area,dice:", small, medium, large)
print("best:", best, "| gif n:", len(gif_idx))
