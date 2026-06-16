"""RECHECK: recompute per-patient (volumetric) + per-slice Dice for the 3 ablation
configs on the unseen val_100, to confirm the manuscript's 0.173 / 0.597 / 0.654
and document the exact training-set each checkpoint used."""
import os, glob, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from PIL import Image
from models_fcunet import make_model

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"; RUNS = os.path.join(THESIS, "Runs"); SIZE = 256
def runw(p):
    g = glob.glob(os.path.join(RUNS, p, "The_Weights.h5")); return g[0] if g else None
def pil(p): return np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), "float32") / 255.0
PATS = sorted([d for d in os.listdir(os.path.join(THESIS, "Dataset")) if os.path.isdir(os.path.join(THESIS, "Dataset", d))])
def pat_of(fn): s = os.path.splitext(fn)[0]; c = [p for p in PATS if s.startswith(p + "_")]; return max(c, key=len) if c else s
def dice_pool(yt, yp): i = (yt * yp).sum(); return float(2 * i / (yt.sum() + yp.sum() + 1e-8))

folder = "Validation_Processed_Data_100"
idir = os.path.join(THESIS, folder, "images", "images"); mdir = os.path.join(THESIS, folder, "masks", "masks")
df = pd.read_excel(os.path.join(THESIS, folder, "labels", "labels", "labels.xlsx"))
imgs = sorted(os.listdir(idir)); masks = df["File Names"].astype(str).tolist()
X = np.stack([pil(os.path.join(idir, f)) for f in imgs])[..., None]
Y = np.stack([(pil(os.path.join(mdir, m)) > 0.5).astype("float32") for m in masks])
P = np.array([pat_of(f) for f in imgs])

CONFIGS = [
    ("no-FC (Modified U-Net)", "My_Unet_Model_middle_conv", "A3_*"),
    ("FC (2 dense)", "My_Unet_Model_middle_conv_FC", "A4_*"),
    ("FC2 (4 dense)", "My_Unet_Model_middle_conv_FC2", "A9_*"),
]
out = {}
print(f"{'config':26s} {'run folder (train set)':52s} {'perPat':>7s} {'perSlice':>9s} {'micro':>7s}")
print("-" * 110)
for name, ver, pat in CONFIGS:
    wp = runw(pat); run_folder = os.path.basename(os.path.dirname(wp))
    m = make_model(ver); m.load_weights(wp)
    pr = m.predict(X, batch_size=4, verbose=0)[0][..., 0]
    yt = Y; yp = (pr > 0.5).astype("float32"); les = np.array([a.sum() > 0 for a in yt])
    perslice = np.where(yt.reshape(len(yt), -1).sum(1) + yp.reshape(len(yp), -1).sum(1) == 0, 1.0,
                        2 * (yt * yp).sum((1, 2)) / (yt.sum((1, 2)) + yp.sum((1, 2)) + 1e-8))
    pv = {q: dice_pool(yt[P == q], yp[P == q]) for q in sorted(set(P))}
    ppm = float(np.mean(list(pv.values()))); ps = float(np.mean(perslice[les])); micro = dice_pool(yt, yp)
    out[name] = {"run": run_folder, "per_patient_volumetric_mean": ppm, "per_patient": pv,
                 "per_slice_lesion_mean": ps, "micro": micro}
    print(f"{name:26s} {run_folder[:52]:52s} {ppm:7.4f} {ps:9.4f} {micro:7.4f}")
print("\nMANUSCRIPT CLAIMS: per-patient 0.173 -> 0.597 -> 0.654 ; per-slice 0.109 -> 0.516 -> 0.547")
json.dump(out, open(os.path.join(os.path.dirname(__file__), "RESULTS_ablation_recheck.json"), "w"), indent=1)
print("saved RESULTS_ablation_recheck.json")
