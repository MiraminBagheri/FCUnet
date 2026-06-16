"""Comprehensive paper-ready metrics for FCUNet (all real, CPU inference).
Durable: writes RESULTS_paper_metrics.json + .txt section-by-section (flushed).
Covers: (1) final FCUNet-FC2 standard metrics on val_100 + per-patient + bootstrap
95% CI + classification metrics; (2) clean FC ablation in standard Dice
(no-FC/FC/FC2); (3) non-augmented TRAIN Dice (resolves unseen>train); (4) compute
complexity (params/size/CPU-latency); (5) dataset composition (Table 1)."""
import os, glob, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from PIL import Image
import tensorflow as tf
from models_fcunet import make_model, weighted_dice, std_metrics

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"
RUNS = os.path.join(THESIS, "Runs")
SIZE, BATCH = 256, 4
OUT_J = os.path.join(os.path.dirname(__file__), "RESULTS_paper_metrics.json")
OUT_T = os.path.join(os.path.dirname(__file__), "RESULTS_paper_metrics.txt")
R = open(OUT_T, "w", encoding="utf-8"); RES = {}
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); R.write(s + "\n"); R.flush()
def save(): json.dump(RES, open(OUT_J, "w", encoding="utf-8"), indent=1, default=float)

PATIENTS = sorted([d for d in os.listdir(os.path.join(THESIS, "Dataset")) if os.path.isdir(os.path.join(THESIS, "Dataset", d))])
def patient_of(fn):
    s = os.path.splitext(fn)[0]; c = [p for p in PATIENTS if s.startswith(p + "_")]
    return max(c, key=len) if c else s.split("_")[0]

def runw(pat):
    g = glob.glob(os.path.join(RUNS, pat, "The_Weights.h5")); return g[0] if g else None

def pil(path):
    return np.asarray(Image.open(path).convert("L").resize((SIZE, SIZE), Image.BILINEAR), dtype="float32") / 255.0

def load_split(folder):
    idir = os.path.join(THESIS, folder, "images", "images"); mdir = os.path.join(THESIS, folder, "masks", "masks")
    xls = os.path.join(THESIS, folder, "labels", "labels", "labels.xlsx")
    df = pd.read_excel(xls);
    imgs = sorted(os.listdir(idir)); masks = df["File Names"].astype(str).tolist()
    labels = (df["Class Label"].astype(str).str.strip().str.lower() == "yes").astype("float32").values
    X = np.stack([pil(os.path.join(idir, f)) for f in imgs])[..., None]
    Y = np.stack([(pil(os.path.join(mdir, m)) > 0.5).astype("float32") for m in masks])[..., None]
    pats = np.array([patient_of(f) for f in imgs])
    return X, Y, labels, pats, imgs

def eval_model(version, weights, X, Y):
    m = make_model(version); m.load_weights(weights)
    pr = m.predict(X, batch_size=BATCH, verbose=0); del m
    return pr[0], pr[1].ravel()

# ===================== (5) DATASET COMPOSITION (Table 1) =====================
log("\n##### (1) DATASET COMPOSITION (Table 1) #####")
comp = {}
for folder in ["Processed_Data", "Training_Processed_Data_1730", "Validation_Processed_Data_100", "Validation_Processed_Data_98_KFold"]:
    try:
        xls = os.path.join(THESIS, folder, "labels", "labels", "labels.xlsx"); df = pd.read_excel(xls)
        pos = int((df["Class Label"].astype(str).str.strip().str.lower() == "yes").sum())
        idir = os.path.join(THESIS, folder, "images", "images")
        files = os.listdir(idir); pats = sorted(set(patient_of(f) for f in files))
        comp[folder] = dict(slices=len(files), lesion_pos=pos, lesion_neg=len(df) - pos, patients=len(pats), patient_codes=pats)
        log(f"  {folder}: slices={len(files)} lesion+={pos} lesion-={len(df)-pos} patients={len(pats)} {pats}")
    except Exception as e:
        log(f"  {folder}: ERR {e}")
RES["dataset_composition"] = comp; save()

# load val_100 once
Xv, Yv, Lv, Pv, FNv = load_split("Validation_Processed_Data_100")
log(f"\nval_100 loaded: {len(Xv)} slices, {len(set(Pv))} patients {sorted(set(Pv))}")

# ===================== (1) FINAL MODEL standard metrics + per-patient + CI =====================
log("\n##### (2) FINAL FCUNet-FC2 (A9) on val_100 — standard metrics #####")
mp, lp = eval_model("My_Unet_Model_middle_conv_FC2", runw("A9_*"), Xv, Yv)
yt = Yv[..., 0]; sm = std_metrics(yt, mp[..., 0])
les = np.array([m.sum() > 0 for m in yt])
def micro(yt, ypp, thr=0.5):
    yp = (ypp > thr).astype("float32"); inter = (yt * yp).sum(); return float(2 * inter / (yt.sum() + yp.sum() + 1e-8))
res9 = {
  "n_slices": int(len(Xv)), "n_lesion_slices": int(les.sum()), "n_empty_slices": int((~les).sum()),
  "dice_lesion_slices_mean": float(np.nanmean(sm["dice"][les])),
  "dice_all_slices_mean(empty=1)": float(np.nanmean(sm["dice"])),
  "iou_lesion_slices_mean": float(np.nanmean(sm["iou"][les])),
  "micro_dice_pooled": micro(yt, mp[..., 0]),
  "precision_lesion_mean": float(np.nanmean(sm["precision"][les])),
  "recall_lesion_mean": float(np.nanmean(sm["recall"][les])),
  "weighted_dice_b4": float(np.mean([weighted_dice(tf.convert_to_tensor(Yv[b*BATCH:(b+1)*BATCH]), tf.convert_to_tensor(mp[b*BATCH:(b+1)*BATCH])) for b in range(len(Xv)//BATCH)])),
  "classification_accuracy": float(((lp > 0.5).astype("float32") == Lv).mean()),
}
# F1 from precision/recall (lesion slices)
pr_, rc_ = res9["precision_lesion_mean"], res9["recall_lesion_mean"]
res9["f1_lesion_mean"] = float(2 * pr_ * rc_ / (pr_ + rc_ + 1e-8))
# per-patient mean lesion-dice + patient-level bootstrap 95% CI
per_pat = {}
for p in sorted(set(Pv)):
    msk = (Pv == p) & les
    if msk.any(): per_pat[p] = float(np.nanmean(sm["dice"][msk]))
pp_vals = np.array(list(per_pat.values()))
rng = np.random.RandomState(2); boots = [np.mean(rng.choice(pp_vals, len(pp_vals), replace=True)) for _ in range(2000)]
res9["per_patient_lesion_dice"] = per_pat
res9["per_patient_mean"] = float(pp_vals.mean()); res9["per_patient_std"] = float(pp_vals.std())
res9["per_patient_ci95"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
for k, v in res9.items():
    if k not in ("per_patient_lesion_dice",): log(f"  {k}: {v}")
RES["final_model_val100"] = res9; save()

# ===================== (2) CLEAN FC ABLATION (standard Dice, val_100) =====================
log("\n##### (3) FC-BOTTLENECK ABLATION on val_100 (standard lesion Dice) #####")
abl = {}
for name, ver, pat in [("Modified U-Net (no FC, aug)", "My_Unet_Model_middle_conv", "A3_*"),
                       ("FCUNet-FC (2 dense, aug)", "My_Unet_Model_middle_conv_FC", "A4_*"),
                       ("FCUNet-FC2 (4 dense, aug)", "My_Unet_Model_middle_conv_FC2", "A9_*"),
                       ("Modified U-Net (no FC, full no-aug)", "My_Unet_Model_middle_conv", "A11_*"),
                       ("FCUNet-FC2 (full no-aug+KFold)", "My_Unet_Model_middle_conv_FC2", "A10_*")]:
    wp = runw(pat)
    if not wp: log(f"  {name}: weights not found ({pat})"); continue
    mpa, lpa = eval_model(ver, wp, Xv, Yv)
    sma = std_metrics(yt, mpa[..., 0]);
    wd = float(np.mean([weighted_dice(tf.convert_to_tensor(Yv[b*BATCH:(b+1)*BATCH]), tf.convert_to_tensor(mpa[b*BATCH:(b+1)*BATCH])) for b in range(len(Xv)//BATCH)]))
    d = dict(params=int(make_model(ver).count_params()), std_dice_lesion=float(np.nanmean(sma["dice"][les])),
             iou_lesion=float(np.nanmean(sma["iou"][les])), micro_dice=micro(yt, mpa[..., 0]), weighted_dice_b4=wd,
             class_acc=float(((lpa > 0.5).astype("float32") == Lv).mean()))
    abl[name] = d; log(f"  {name:38s} params={d['params']:>11,} stdDiceLesion={d['std_dice_lesion']:.3f} IoU={d['iou_lesion']:.3f} micro={d['micro_dice']:.3f} wDice={wd:.3f}")
RES["ablation_val100"] = abl; save()

# ===================== (3) NON-AUGMENTED TRAIN Dice (resolves unseen>train) =====================
log("\n##### (4) FCUNet-FC2 on NON-AUG training slices (subsample 300) #####")
Xt, Yt, Lt, Pt, FNt = load_split("Training_Processed_Data_1730")
idx = np.linspace(0, len(Xt) - 1, min(300, len(Xt))).astype(int)
mpt, _ = eval_model("My_Unet_Model_middle_conv_FC2", runw("A9_*"), Xt[idx], Yt[idx])
ytt = Yt[idx][..., 0]; smt = std_metrics(ytt, mpt[..., 0]); lest = np.array([m.sum() > 0 for m in ytt])
RES["train_nonaug_FC2"] = dict(n=int(len(idx)), n_lesion=int(lest.sum()),
    std_dice_lesion=float(np.nanmean(smt["dice"][lest])), micro_dice=micro(ytt, mpt[..., 0]),
    weighted_dice_b4=float(np.mean([weighted_dice(tf.convert_to_tensor(Yt[idx][b*BATCH:(b+1)*BATCH]), tf.convert_to_tensor(mpt[b*BATCH:(b+1)*BATCH])) for b in range(len(idx)//BATCH)])))
log(f"  train(non-aug): stdDiceLesion={RES['train_nonaug_FC2']['std_dice_lesion']:.3f} micro={RES['train_nonaug_FC2']['micro_dice']:.3f} wDice={RES['train_nonaug_FC2']['weighted_dice_b4']:.3f}")
log("  -> compare: this is TRAIN(non-aug); val_100(unseen) lesion Dice =", round(res9["dice_lesion_slices_mean"], 3))
save()

# ===================== (4) COMPUTE COMPLEXITY =====================
log("\n##### (5) COMPUTE COMPLEXITY #####")
comx = {}
for name, ver, pat in [("Modified U-Net", "My_Unet_Model_middle_conv", "A11_*"), ("FCUNet-FC", "My_Unet_Model_middle_conv_FC", "A4_*"), ("FCUNet-FC2", "My_Unet_Model_middle_conv_FC2", "A9_*")]:
    m = make_model(ver); params = int(m.count_params())
    wp = runw(pat); size_mb = round(os.path.getsize(wp) / 1e6, 1) if wp else None
    x = np.zeros((1, SIZE, SIZE, 1), np.float32); _ = m.predict(x, verbose=0)  # warmup
    t = time.time();
    for _ in range(10): m.predict(x, verbose=0)
    lat = round((time.time() - t) / 10 * 1000, 1)
    comx[name] = dict(params=params, weights_size_MB=size_mb, cpu_latency_ms_per_slice=lat); del m
    log(f"  {name:16s} params={params:>12,} size={size_mb}MB CPU_latency={lat}ms/slice")
RES["complexity"] = comx; save()
log("\nDONE — results in RESULTS_paper_metrics.json / .txt")
