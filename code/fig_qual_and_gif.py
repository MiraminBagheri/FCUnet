"""Qualitative figure (FLAIR | FLAIR+GT | FLAIR+prediction) for small/medium/large
lesions, and an animated GIF of the same triptych across unseen slices."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
A = r"c:\Users\miram\Desktop\Python\Paper\paper_assets"
FIG = os.path.join(A, "figures"); os.makedirs(FIG, exist_ok=True)
d = np.load(os.path.join(A, "_pred_cache.npz"), allow_pickle=True)
X, Y, P, picks, gif_idx = d["X"], d["Y"], d["P"], d["picks"], d["gif_idx"]

def overlay(base, mask, color, alpha=0.55, thr=0.5):
    rgb = np.stack([base]*3, -1).astype(np.float32)
    m = mask > thr
    for c in range(3):
        rgb[..., c] = np.where(m, (1-alpha)*rgb[..., c] + alpha*color[c], rgb[..., c])
    return np.clip(rgb, 0, 1)

GREEN = (0.13, 0.85, 0.20); RED = (0.95, 0.16, 0.16)
def dice(a, b): b = (b > .5).astype("float32"); i = (a*b).sum(); return 2*i/(a.sum()+b.sum()+1e-8)

# ---- Figure 2: 3 rows (small/med/large) x 3 cols ----
labels = ["Small lesion", "Medium lesion", "Large lesion"]
fig, ax = plt.subplots(3, 3, figsize=(8.2, 8.6))
for r, idx in enumerate(picks):
    base = X[idx]
    ax[r, 0].imshow(base, cmap="gray")
    ax[r, 1].imshow(overlay(base, Y[idx], GREEN))
    ax[r, 2].imshow(overlay(base, P[idx], RED))
    ax[r, 0].set_ylabel(labels[r], fontsize=11, weight="bold")
    ax[r, 2].text(0.97, 0.06, f"Dice {dice(Y[idx],P[idx]):.2f}", transform=ax[r, 2].transAxes,
                  ha="right", va="bottom", color="white", fontsize=10,
                  bbox=dict(boxstyle="round,pad=0.2", fc="black", alpha=0.6, ec="none"))
    for c in range(3): ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
for c, t in enumerate(["FLAIR (input)", "FLAIR + ground truth", "FLAIR + FCUNet prediction"]):
    ax[0, c].set_title(t, fontsize=11.5, weight="bold", pad=8)
plt.tight_layout()
plt.savefig(os.path.join(FIG, "fig2_qualitative.png"), dpi=220, bbox_inches="tight"); plt.close()
print("saved fig2_qualitative.png")

# ---- GIF: triptych across slices ----
def panel(idx, H=240):
    base = X[idx]
    cols = [np.stack([base]*3, -1), overlay(base, Y[idx], GREEN), overlay(base, P[idx], RED)]
    ims = []
    for k, c in enumerate(cols):
        im = Image.fromarray((c*255).astype(np.uint8)).resize((H, H), Image.BILINEAR)
        ims.append(im)
    # stitch horizontally with small gaps + label strip
    gap = 6; lab = 22
    W = H*3 + gap*2
    canvas = Image.new("RGB", (W, H+lab), "white")
    from PIL import ImageDraw
    for k, im in enumerate(ims): canvas.paste(im, (k*(H+gap), lab))
    dr = ImageDraw.Draw(canvas)
    for k, t in enumerate(["FLAIR", "+ Ground truth", "+ Prediction"]):
        dr.text((k*(H+gap)+6, 4), t, fill="black")
    return canvas

frames = [panel(int(i)) for i in gif_idx]
frames[0].save(os.path.join(FIG, "comparison.gif"), save_all=True, append_images=frames[1:],
               duration=700, loop=0, optimize=True)
print("saved comparison.gif | frames:", len(frames))
