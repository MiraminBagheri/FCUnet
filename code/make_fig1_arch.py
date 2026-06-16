"""Figure 1 — FCUNet architecture schematic (encoder, FC bottleneck branch,
decoder, dual output). Matplotlib block diagram."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
OUT = r"c:\Users\miram\Desktop\Python\Paper\paper_assets\figures\fig1_architecture.png"

fig, ax = plt.subplots(figsize=(12, 6.5)); ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis("off")
def box(x, y, w, h, text, fc, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec="#333", lw=1.1))
    ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=fs)
def arr(x1, y1, x2, y2, color="#333", style="-|>"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=12, color=color, lw=1.3))

ENC = "#cfe8ff"; BN = "#ffd9a0"; FC = "#ffc0cb"; DEC = "#cfe8cf"; OUT_ = "#e6ccff"
# input
box(0.3, 4.2, 1.5, 1.0, "FLAIR\n256×256×1", "#eee")
# encoder (down)
enc = [("E1\n256²×64", 2.1, 6.6), ("E2\n128²×128", 3.7, 5.8), ("E3\n64²×256", 5.3, 5.0), ("E4\n32²×512", 6.9, 4.2)]
px, py = 1.8, 4.7
for t, x, y in enc:
    box(x, y-0.5, 1.4, 1.0, t, ENC); arr(px, py, x, y, "#06c"); px, py = x+1.4, y
# bottleneck
box(8.5, 3.5, 1.5, 1.1, "Bottleneck\nconv5\n16×16×1024", BN); arr(px, py, 8.5, 4.05, "#06c")
# FC branch (up from bottleneck)
box(8.4, 6.6, 1.7, 1.5, "FC bottleneck branch\nConv1×1→16×16×16\nFlatten=4096\n4×Dense(4096)\nReshape→ConvT(512)", FC, 7.5)
arr(9.25, 4.6, 9.25, 6.6, "#c06", "-|>")
# decoder (up)
dec = [("D4\n32²×512", 9.1, 2.0), ("D3\n64²×256", 10.9, 2.4), ("D2\n128²×128", 12.5, 3.0), ("D1\n256²×64", 14.0, 3.8)]
px, py = 10.0, 4.0
for t, x, y in dec:
    box(x, y-0.5, 1.4, 1.0, t, DEC); arr(px, py, x, y, "#0a0"); px, py = x+1.4, y
# FC -> first decoder merge
arr(9.25, 6.6, 9.7, 2.5, "#c06", "-|>")
ax.text(9.9, 5.2, "concat into\nfirst decoder merge", fontsize=7, color="#c06", ha="left")
# skip connections (encoder -> decoder, dashed)
for (te, xe, ye), (td, xd, yd) in zip(enc, dec[::-1]):
    ax.add_patch(FancyArrowPatch((xe+0.7, ye+0.5), (xd+0.7, yd+0.5), arrowstyle="-",
                                 linestyle=(0, (4, 3)), color="#999", lw=1.0, mutation_scale=8))
ax.text(8.2, 8.55, "skip connections (encoder→decoder)", fontsize=7.5, color="#777")
# outputs
box(14.2, 5.0, 1.5, 0.9, "Mask\n256×256×1\n(sigmoid)", OUT_)
arr(14.7, 3.8, 14.95, 5.0, "#0a0")
box(11.6, 7.0, 1.7, 0.9, "Lesion-presence\nclassification\n(aux. head)", OUT_, 7.5)
arr(9.6, 7.4, 11.6, 7.45, "#c06")
ax.text(8, 0.5, "FCUNet-FC2: modified U-Net (strided-conv down, transposed-conv up, PReLU, BN, dropout) + dense FC bottleneck branch (4 dense blocks) + dual output",
        ha="center", fontsize=8.5, style="italic")
plt.tight_layout(); plt.savefig(OUT, dpi=200, bbox_inches="tight"); plt.close()
print("saved", OUT)
