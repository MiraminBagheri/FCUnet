"""Compute ALL standard Dice estimators for FCUNet-FC2 on the unseen patients,
so we can report the field-standard one (per-patient/volumetric) honestly.
Adds the 2 development patients (AT, CHEM) for a 4-patient view."""
import os, glob, json
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from PIL import Image
from models_fcunet import make_model

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"; RUNS = os.path.join(THESIS, "Runs")
SIZE = 256
def runw(p): return glob.glob(os.path.join(RUNS, p, "The_Weights.h5"))[0]
def pil(p): return np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), "float32") / 255.0
PATS = sorted([d for d in os.listdir(os.path.join(THESIS, "Dataset")) if os.path.isdir(os.path.join(THESIS, "Dataset", d))])
def pat_of(fn): s = os.path.splitext(fn)[0]; c = [p for p in PATS if s.startswith(p + "_")]; return max(c, key=len) if c else s

def load(folder):
    idir = os.path.join(THESIS, folder, "images", "images"); mdir = os.path.join(THESIS, folder, "masks", "masks")
    df = pd.read_excel(os.path.join(THESIS, folder, "labels", "labels", "labels.xlsx"))
    imgs = sorted(os.listdir(idir)); masks = df["File Names"].astype(str).tolist()
    X = np.stack([pil(os.path.join(idir, f)) for f in imgs])[..., None]
    Y = np.stack([(pil(os.path.join(mdir, m)) > 0.5).astype("float32") for m in masks])[..., None]
    return X, Y, np.array([pat_of(f) for f in imgs])

def dice_pool(yt, yp):  # one Dice over a pooled set of pixels
    i = (yt * yp).sum(); return float(2 * i / (yt.sum() + yp.sum() + 1e-8))

m = make_model("My_Unet_Model_middle_conv_FC2"); m.load_weights(runw("A9_*"))
out = {}
for tag, folder in [("unseen_test(TZDE,TZN)", "Validation_Processed_Data_100"),
                    ("dev_set(AT,CHEM)", "Validation_Processed_Data_98_KFold")]:
    X, Y, P = load(folder); pr = m.predict(X, batch_size=4, verbose=0)[0]
    yt = Y[..., 0]; yp = (pr[..., 0] > 0.5).astype("float32"); les = np.array([a.sum() > 0 for a in yt])
    perslice = np.where(yt.reshape(len(yt), -1).sum(1) + yp.reshape(len(yp), -1).sum(1) == 0, 1.0,
                        2 * (yt * yp).sum((1, 2)) / (yt.sum((1, 2)) + yp.sum((1, 2)) + 1e-8))
    # per-patient volumetric (pool each patient's pixels)
    pv = {p: dice_pool(yt[P == p], yp[P == p]) for p in sorted(set(P))}
    out[tag] = {
        "patients": sorted(set(P.tolist())), "n_slices": int(len(X)), "n_lesion_slices": int(les.sum()),
        "A_mean_perslice_lesion_only": float(np.mean(perslice[les])),
        "B_mean_perslice_all(empty=1)": float(np.mean(perslice)),
        "C_micro_pooled_all_pixels": dice_pool(yt, yp),
        "D_per_patient_volumetric_mean": float(np.mean(list(pv.values()))),
        "per_patient_volumetric": pv,
    }
# combined 4-patient
Xa, Ya, Pa = load("Validation_Processed_Data_100"); Xb, Yb, Pb = load("Validation_Processed_Data_98_KFold")
X = np.concatenate([Xa, Xb]); Y = np.concatenate([Ya, Yb]); P = np.concatenate([Pa, Pb])
pr = m.predict(X, batch_size=4, verbose=0)[0]; yt = Y[..., 0]; yp = (pr[..., 0] > 0.5).astype("float32")
pv = {p: dice_pool(yt[P == p], yp[P == p]) for p in sorted(set(P))}
out["combined_4_patients"] = {"per_patient_volumetric": pv, "mean_per_patient_volumetric": float(np.mean(list(pv.values()))),
                              "micro_pooled": dice_pool(yt, yp), "n_slices": int(len(X))}

print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(os.path.dirname(__file__), "RESULTS_dice_estimators.json"), "w"), indent=1)
print("\nKEY: A=conservative per-slice(0.547 prior); D=field-standard per-patient volumetric")
