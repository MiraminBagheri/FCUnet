"""Figure 1 — a polished FCUNet architecture diagram (classic U with a highlighted
fully-connected bottleneck branch, real FLAIR input + predicted-mask thumbnails)."""
import os, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon, Rectangle
A = r"c:\Users\miram\Desktop\Python\Paper\paper_assets"
d = np.load(os.path.join(A, "_pred_cache.npz"), allow_pickle=True)
X, P, best = d["X"], d["P"], int(d["best"][0])
flair = X[best]; pred = (P[best] > 0.5).astype(float)
# pred overlay thumbnail
ov = np.stack([flair]*3, -1).astype(float)
m = pred > .5
ov[..., 0] = np.where(m, 0.95, ov[..., 0]); ov[..., 1] = np.where(m, 0.16, ov[..., 1]); ov[..., 2] = np.where(m, 0.16, ov[..., 2])

fig, ax = plt.subplots(figsize=(15, 8.6)); ax.set_xlim(0, 18); ax.set_ylim(0, 10); ax.axis("off")
fig.patch.set_facecolor("white")

ENC = ["#dbeafe", "#bfdbfe", "#93c5fd", "#60a5fa"]
DEC = ["#bbf7d0", "#86efac", "#4ade80", "#22c55e"]
def slab(cx, cy, w, h, color, label, depth=0.28):
    # 3D-ish slab: shadow + back + front
    ax.add_patch(FancyBboxPatch((cx-w/2+0.05, cy-h/2-0.05), w, h, boxstyle="round,pad=0.01,rounding_size=0.05", fc="#0001", ec="none"))
    ax.add_patch(Polygon([(cx-w/2, cy+h/2), (cx-w/2+depth, cy+h/2+depth), (cx+w/2+depth, cy+h/2+depth), (cx+w/2, cy+h/2)], closed=True, fc=color, ec="#334155", lw=0.8, alpha=0.85))
    ax.add_patch(Polygon([(cx+w/2, cy-h/2), (cx+w/2+depth, cy-h/2+depth), (cx+w/2+depth, cy+h/2+depth), (cx+w/2, cy+h/2)], closed=True, fc=color, ec="#334155", lw=0.8, alpha=0.7))
    ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h, boxstyle="round,pad=0.005,rounding_size=0.04", fc=color, ec="#334155", lw=1.0))
    ax.text(cx, cy, label, ha="center", va="center", fontsize=8.2, weight="bold", color="#0f172a")
def arr(x1, y1, x2, y2, color="#475569", lw=1.6, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=14, color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2))

# input thumbnail
ax.imshow(flair, cmap="gray", extent=(0.2, 1.9, 7.2, 8.9), zorder=5, aspect="auto")
ax.add_patch(Rectangle((0.2, 7.2), 1.7, 1.7, fc="none", ec="#334155", lw=1.2, zorder=6))
ax.text(1.05, 7.0, "FLAIR\n256×256×1", ha="center", va="top", fontsize=8.5, weight="bold")

# encoder (down left)
encx = 3.6; enc = [("256²×64", 8.4, ENC[0], 1.5), ("128²×128", 6.9, ENC[1], 1.3), ("64²×256", 5.4, ENC[2], 1.1), ("32²×512", 3.9, ENC[3], 0.9)]
ecoords = []
for t, y, c, w in enc:
    slab(encx, y, w, 0.78, c, t); ecoords.append((encx, y, w))
arr(1.95, 8.05, encx-0.8, 8.4, "#1d4ed8")
for i in range(3): arr(encx, enc[i][1]-0.45, encx, enc[i+1][1]+0.45, "#1d4ed8")
ax.text(encx-1.45, 6.2, "Encoder\n(stride-2 conv ↓)", ha="center", va="center", fontsize=9, color="#1d4ed8", rotation=90, weight="bold")

# bottleneck
bx, by = 5.9, 2.4
slab(bx, by, 1.05, 0.85, "#fdba74", "16²×1024", depth=0.32)
ax.text(bx, by-0.75, "Bottleneck", ha="center", fontsize=8.5, color="#9a3412", weight="bold")
arr(encx+0.5, 3.9, bx-0.55, by+0.2, "#1d4ed8")

# ---- FC BOTTLENECK BRANCH (the star) ----
ax.add_patch(FancyBboxPatch((6.7, 0.3), 5.4, 3.1, boxstyle="round,pad=0.05,rounding_size=0.15", fc="#fdf2f8", ec="#db2777", lw=2.0, ls="--", zorder=1))
ax.text(9.4, 3.12, "Fully-Connected Bottleneck  (proposed)", ha="center", fontsize=10.5, color="#be185d", weight="bold")
ax.text(9.4, 0.55, "global feature interaction at 16×16  •  +7% latency  •  no self-attention", ha="center", fontsize=7.8, color="#9d174d", style="italic")
# Conv1x1 -> flatten -> 4 dense -> reshape -> convT
slab(7.25, 1.85, 0.7, 0.7, "#f9a8d4", "Conv\n1×1", depth=0.18)
arr(bx+0.2, by-0.45, 7.05, 2.1, "#db2777", lw=1.8)
ax.text(8.05, 1.85, "flatten\n4096", ha="center", va="center", fontsize=7.5, color="#9d174d")
arr(7.65, 1.85, 8.5, 1.85, "#db2777", lw=1.4)
# 4 dense bars
for k in range(4):
    x0 = 8.7 + k*0.45
    ax.add_patch(Rectangle((x0, 1.15), 0.26, 1.4, fc="#ec4899", ec="#9d174d", lw=0.8))
ax.text(9.6, 0.92, "4 × Dense(4096)", ha="center", fontsize=7.8, color="#9d174d", weight="bold")
arr(10.6, 1.85, 11.15, 1.85, "#db2777", lw=1.4)
slab(11.6, 1.85, 0.78, 0.7, "#f9a8d4", "reshape\n+ ConvT", depth=0.18)

# decoder (up right)
decx = 14.2; dec = [("32²×512", 3.9, DEC[3], 0.9), ("64²×256", 5.4, DEC[2], 1.1), ("128²×128", 6.9, DEC[1], 1.3), ("256²×64", 8.4, DEC[0], 1.5)]
for t, y, c, w in dec: slab(decx, y, w, 0.78, c, t)
arr(bx+0.55, by+0.2, decx-0.7, 3.9, "#16a34a")  # bottleneck -> first decoder
arr(11.95, 2.1, decx-0.55, 3.6, "#db2777", lw=1.8)  # FC branch -> first decoder
for i in range(3): arr(decx, dec[i][1]+0.45, decx, dec[i+1][1]-0.45, "#16a34a")
ax.text(decx+1.5, 6.2, "Decoder\n(ConvT ↑)", ha="center", va="center", fontsize=9, color="#16a34a", rotation=270, weight="bold")

# skip connections
for (ex, ey, ew), (t, dy, c, dw) in zip(ecoords, dec[::-1]):
    arr(ex+ew/2+0.35, ey, decx-dw/2-0.35, dy, "#94a3b8", lw=1.1, style="-|>", ls=(0, (5, 3)))
ax.text(9, 9.1, "skip connections", ha="center", fontsize=8.5, color="#64748b", style="italic")

# outputs
ax.imshow(ov, extent=(15.7, 17.4, 7.2, 8.9), zorder=5, aspect="auto")
ax.add_patch(Rectangle((15.7, 7.2), 1.7, 1.7, fc="none", ec="#16a34a", lw=1.4, zorder=6))
ax.text(16.55, 7.0, "Lesion mask\n256×256×1", ha="center", va="top", fontsize=8.5, weight="bold", color="#166534")
arr(decx+0.8, 8.4, 15.65, 8.05, "#16a34a")
slab(13.0, 9.0, 1.7, 0.62, "#e9d5ff", "aux. lesion-presence head", depth=0.0)
arr(11.7, 2.2, 12.5, 8.7, "#a855f7", lw=1.3, ls=(0, (4, 2)))

ax.set_title("FCUNet: single-channel FLAIR U-Net with a fully-connected bottleneck for global feature interaction",
             fontsize=12.5, weight="bold", pad=4, color="#0f172a")
plt.tight_layout()
plt.savefig(os.path.join(A, "figures", "fig1_architecture.png"), dpi=230, bbox_inches="tight", facecolor="white")
plt.close(); print("saved fig1_architecture.png (beautiful)")
