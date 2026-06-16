"""Regenerate val_100 images+masks FROM RAW using the EXACT generate_images_for_Unet
logic (cv2 imread grayscale + fillPoly from .plq), verify they match the on-disk
processed val_100, then evaluate the A9 model on them at 256 (nearest vs bilinear).
This honours 'use my Dataset_Generation' end-to-end and settles whether the
0.879 gap is a data-resolution issue."""
import os, glob
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd, scipy.io, cv2, tensorflow as tf
from infer_a9_val100 import make_fc2, dice_coefficient, IMG_DIR, MASK_DIR, XLSX, SIZE, BATCH

# power-loss-robust logging: every line flushed to disk immediately
_RES = open(os.path.join(os.path.dirname(__file__), "RESULTS_regen_val.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); _RES.write(s + "\n"); _RES.flush()

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"
DATASET = os.path.join(THESIS, "Dataset")
A9 = os.path.join(THESIS, "Runs", "A9_My_Unet_Model_middle_conv_FC2_PReLU_Adam_bce_dice_loss_b4_w4_1730_256_augT")
patients = sorted([d for d in os.listdir(DATASET) if os.path.isdir(os.path.join(DATASET, d))])


def parse_valname(stem):
    """'TZDE_1_img001' -> (patient, timepoint, rawbase) using known patient list."""
    cands = [p for p in patients if stem.startswith(p + "_")]
    p = max(cands, key=len)  # longest matching patient code
    rest = stem[len(p) + 1:]
    tp, rawbase = rest.split("_", 1)
    return p, tp, rawbase


def regen_one(patient, tp, rawbase):
    """EXACT generate_images_for_Unet logic for one slice -> (image_native, mask_native)."""
    sub = os.path.join(DATASET, patient, tp)
    raw = None
    for ext in (".bmp", ".TIF", ".tif"):
        cand = os.path.join(sub, rawbase + ext)
        if os.path.exists(cand):
            raw = cand; break
    if raw is None:
        return None, None
    img = cv2.imread(raw)
    if img is not None and img.ndim == 3 and np.all(img[:, :, 0] == img[:, :, 1]) and np.all(img[:, :, 1] == img[:, :, 2]):
        img = cv2.imread(raw, cv2.IMREAD_GRAYSCALE)
    elif img is not None and img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    plqs = [f for f in os.listdir(sub) if f.startswith(rawbase) and f.endswith(".plq")]
    # guard: only plq whose token after rawbase is empty or _<n> (avoid img00 matching img001)
    plqs = [f for f in plqs if f[len(rawbase):].split(".")[0] in ("",) or f[len(rawbase):].startswith("_")]
    for pq in plqs:
        d = scipy.io.loadmat(os.path.join(sub, pq))
        xi = d["xi"].flatten().astype(int); yi = d["yi"].flatten().astype(int)
        pts = np.array(list(zip(xi, yi)))
        cv2.fillPoly(mask, [pts], color=255)
    return img, mask


# ---- regenerate the exact 100 val slices from raw ----
disk_imgs = sorted(os.listdir(IMG_DIR))
df = pd.read_excel(XLSX)
labels = (df["Class Label"].astype(str).str.strip().str.lower() == "yes").astype("float32").values
mask_names = df["File Names"].astype(str).tolist()

regen_imgs, regen_masks, match_img, match_mask, sizes = [], [], 0, 0, []
for fn, mn in zip(disk_imgs, mask_names):
    p, tp, rb = parse_valname(os.path.splitext(fn)[0])
    img, mask = regen_one(p, tp, rb)
    assert img is not None, f"raw not found for {fn}"
    regen_imgs.append(img); regen_masks.append(mask); sizes.append(img.shape[:2])
    disk_i = cv2.imread(os.path.join(IMG_DIR, fn), cv2.IMREAD_GRAYSCALE)
    disk_m = cv2.imread(os.path.join(MASK_DIR, mn), cv2.IMREAD_GRAYSCALE)
    if disk_i.shape == img.shape and np.array_equal(disk_i, img):
        match_img += 1
    if disk_m.shape == mask.shape and np.array_equal(disk_m, mask):
        match_mask += 1

import collections
log("=== regenerated 100 val slices from RAW via generate_images_for_Unet logic ===")
log("native size distribution:", dict(collections.Counter(sizes)))
log(f"regen IMAGE == disk image : {match_img}/100")
log(f"regen MASK  == disk mask  : {match_mask}/100")

# ---- evaluate A9 on the regenerated slices, resized to 256 ----
model = make_fc2(); model.load_weights(os.path.join(A9, "The_Weights.h5"))

def resize_stack(arrs, interp):
    return np.stack([cv2.resize(a, (SIZE, SIZE), interpolation=interp).astype("float32") / 255.0 for a in arrs])[..., None]

def weighted_dice_batchavg(Y, P):
    nb = len(Y) // BATCH
    return float(np.mean([float(dice_coefficient(tf.convert_to_tensor(Y[b*BATCH:(b+1)*BATCH]),
                                                 tf.convert_to_tensor(P[b*BATCH:(b+1)*BATCH]))) for b in range(nb)]))

log("\n=== A9 on regenerated val (resized 378/512 -> 256) ===")
log(f"{'resize':14s} {'wDice':>8s} {'labelAcc':>9s}")
for name, interp in [("nearest", cv2.INTER_NEAREST), ("bilinear", cv2.INTER_LINEAR),
                     ("area", cv2.INTER_AREA)]:
    X = resize_stack(regen_imgs, interp); Y = resize_stack(regen_masks, interp)
    pr = model.predict(X, batch_size=BATCH, verbose=0); mp, lp = pr[0], pr[1].ravel()
    wd = weighted_dice_batchavg(Y, mp)
    lab = float(((lp > 0.5).astype("float32") == labels).mean())
    log(f"{name:14s} {wd:8.4f} {lab:9.4f}")
log("\n(target training.csv A9 ep172: val_mask_dice=0.879, label_acc=0.69)")
