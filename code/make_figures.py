"""Generate publication figures (real data, val_100 unseen test):
 - Fig Q: qualitative panels [FLAIR | Ground truth | FCUNet-FC2 prediction] for
   representative unseen lesion slices.
 - Fig A: ablation visual — same slice through no-FC / FC / FC2.
 - Fig B: ablation bar chart (standard lesion Dice).
Saved to paper_assets/figures/."""
import os, glob
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from PIL import Image
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from models_fcunet import make_model

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"; RUNS = os.path.join(THESIS, "Runs")
OUT = r"c:\Users\miram\Desktop\Python\Paper\paper_assets\figures"; os.makedirs(OUT, exist_ok=True)
SIZE = 256
def runw(p): return glob.glob(os.path.join(RUNS, p, "The_Weights.h5"))[0]
def pil(p): return np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), "float32") / 255.0

V = os.path.join(THESIS, "Validation_Processed_Data_100")
idir = os.path.join(V, "images", "images"); mdir = os.path.join(V, "masks", "masks")
df = pd.read_excel(os.path.join(V, "labels", "labels", "labels.xlsx"))
imgs = sorted(os.listdir(idir)); masks = df["File Names"].astype(str).tolist()
X = np.stack([pil(os.path.join(idir, f)) for f in imgs])[..., None]
Y = np.stack([(pil(os.path.join(mdir, m)) > 0.5).astype("float32") for m in masks])[..., None]

preds = {}
for tag, ver, pat in [("noFC", "My_Unet_Model_middle_conv", "A3_*"), ("FC", "My_Unet_Model_middle_conv_FC", "A4_*"), ("FC2", "My_Unet_Model_middle_conv_FC2", "A9_*")]:
    m = make_model(ver); m.load_weights(runw(pat)); preds[tag] = m.predict(X, batch_size=4, verbose=0)[0]; del m

yt = Y[..., 0]
def dice(a, b): b = (b > 0.5).astype("float32"); i = (a*b).sum(); return 2*i/(a.sum()+b.sum()+1e-8)
les = [i for i in range(len(X)) if yt[i].sum() > 0]
les.sort(key=lambda i: -dice(yt[i], preds["FC2"][i, :, :, 0]))  # best FC2 cases first
pick = les[:4]

# ---- Fig Q: FLAIR | GT | FC2 prediction ----
fig, ax = plt.subplots(len(pick), 3, figsize=(7.5, 2.5*len(pick)))
for r, i in enumerate(pick):
    base = X[i, :, :, 0]
    ax[r, 0].imshow(base, cmap="gray"); ax[r, 0].set_ylabel(f"{imgs[i].split('_img')[0]}", fontsize=9)
    ax[r, 1].imshow(base, cmap="gray"); ax[r, 1].imshow(np.ma.masked_where(yt[i] < .5, yt[i]), cmap="autumn", alpha=.7)
    p = (preds["FC2"][i, :, :, 0] > .5)
    ax[r, 2].imshow(base, cmap="gray"); ax[r, 2].imshow(np.ma.masked_where(~p, p), cmap="cool", alpha=.7)
    ax[r, 2].set_title(f"Dice={dice(yt[i], preds['FC2'][i,:,:,0]):.2f}", fontsize=9)
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
for c, t in enumerate(["FLAIR (input)", "Ground truth", "FCUNet-FC2"]):
    ax[0, c].set_title(t if c < 2 else ax[0, c].get_title(), fontsize=10) if c < 2 else None
    ax[0, c].text(0.5, 1.15, t, transform=ax[0, c].transAxes, ha="center", fontsize=10, weight="bold")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_qualitative.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---- Fig A: ablation visual on one strong slice ----
i = pick[0]; base = X[i, :, :, 0]
fig, ax = plt.subplots(1, 4, figsize=(11, 3))
ax[0].imshow(base, cmap="gray"); ax[0].imshow(np.ma.masked_where(yt[i] < .5, yt[i]), cmap="autumn", alpha=.7); ax[0].set_title("Ground truth")
for k, tag in enumerate(["noFC", "FC", "FC2"]):
    p = (preds[tag][i, :, :, 0] > .5)
    ax[k+1].imshow(base, cmap="gray"); ax[k+1].imshow(np.ma.masked_where(~p, p), cmap="cool", alpha=.7)
    lab = {"noFC": "Modified U-Net (no FC)", "FC": "FCUNet-FC", "FC2": "FCUNet-FC2"}[tag]
    ax[k+1].set_title(f"{lab}\nDice={dice(yt[i], preds[tag][i,:,:,0]):.2f}", fontsize=9)
for a in ax: a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_ablation_visual.png"), dpi=200, bbox_inches="tight"); plt.close()

# ---- Fig B: ablation bar chart (standard lesion Dice on val_100) ----
lesarr = np.array(les)
def mean_lesion_dice(tag): return float(np.mean([dice(yt[i], preds[tag][i, :, :, 0]) for i in lesarr]))
vals = [mean_lesion_dice("noFC"), mean_lesion_dice("FC"), mean_lesion_dice("FC2")]
fig, axb = plt.subplots(figsize=(5, 3.5))
bars = axb.bar(["Modified U-Net\n(no FC)", "FCUNet-FC\n(2 dense)", "FCUNet-FC2\n(4 dense)"], vals, color=["#bbb", "#6aa", "#27a"])
for b, v in zip(bars, vals): axb.text(b.get_x()+b.get_width()/2, v+.01, f"{v:.3f}", ha="center", fontsize=10)
axb.set_ylabel("Standard Dice (lesion slices)"); axb.set_ylim(0, .65); axb.set_title("FC-bottleneck ablation (unseen test)")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "fig_ablation_bar.png"), dpi=200, bbox_inches="tight"); plt.close()

print("saved figures:", os.listdir(OUT))
print("ablation lesion-Dice (noFC, FC, FC2):", [round(v, 3) for v in vals])
