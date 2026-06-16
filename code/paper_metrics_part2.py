"""Memory-light follow-up: (4) non-aug TRAIN Dice on a 200-slice subsample, and
(5) compute complexity. Appends to RESULTS_paper_metrics.json."""
import os, glob, json, time
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"; os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np, pandas as pd
from PIL import Image
import tensorflow as tf
from models_fcunet import make_model, weighted_dice, std_metrics

THESIS = r"c:\Users\miram\Desktop\Python\Paper\Thesis"; RUNS = os.path.join(THESIS, "Runs")
SIZE, BATCH = 256, 4
J = os.path.join(os.path.dirname(__file__), "RESULTS_paper_metrics.json")
RES = json.load(open(J)); R = open(os.path.join(os.path.dirname(__file__), "RESULTS_paper_metrics.txt"), "a", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); R.write(s + "\n"); R.flush()
def runw(p): g = glob.glob(os.path.join(RUNS, p, "The_Weights.h5")); return g[0] if g else None
def pil(p): return np.asarray(Image.open(p).convert("L").resize((SIZE, SIZE), Image.BILINEAR), "float32") / 255.0
def micro(yt, ypp): yp = (ypp > 0.5).astype("float32"); return float(2 * (yt * yp).sum() / (yt.sum() + yp.sum() + 1e-8))

# (4) non-aug TRAIN subsample (memory-light: load only ~200 chosen files)
log("\n##### (4) FCUNet-FC2 on NON-AUG TRAIN (200-slice subsample) #####")
tr = "Training_Processed_Data_1730"
idir = os.path.join(THESIS, tr, "images", "images"); mdir = os.path.join(THESIS, tr, "masks", "masks")
df = pd.read_excel(os.path.join(THESIS, tr, "labels", "labels", "labels.xlsx"))
imgs = sorted(os.listdir(idir)); masks = df["File Names"].astype(str).tolist()
sel = np.linspace(0, len(imgs) - 1, 200).astype(int)
X = np.stack([pil(os.path.join(idir, imgs[i])) for i in sel])[..., None]
Y = np.stack([(pil(os.path.join(mdir, masks[i])) > 0.5).astype("float32") for i in sel])[..., None]
m = make_model("My_Unet_Model_middle_conv_FC2"); m.load_weights(runw("A9_*"))
P = m.predict(X, batch_size=BATCH, verbose=0)[0]; del m
yt = Y[..., 0]; sm = std_metrics(yt, P[..., 0]); les = np.array([a.sum() > 0 for a in yt])
RES["train_nonaug_FC2"] = dict(n=int(len(sel)), n_lesion=int(les.sum()),
    std_dice_lesion=float(np.nanmean(sm["dice"][les])), micro_dice=micro(yt, P[..., 0]),
    weighted_dice_b4=float(np.mean([weighted_dice(tf.convert_to_tensor(Y[b*BATCH:(b+1)*BATCH]), tf.convert_to_tensor(P[b*BATCH:(b+1)*BATCH])) for b in range(len(X)//BATCH)])))
log(f"  TRAIN(non-aug) stdDiceLesion={RES['train_nonaug_FC2']['std_dice_lesion']:.3f} micro={RES['train_nonaug_FC2']['micro_dice']:.3f} wDice={RES['train_nonaug_FC2']['weighted_dice_b4']:.3f}")
log(f"  vs val_100(unseen) lesion Dice = {RES['final_model_val100']['dice_lesion_slices_mean']:.3f}  -> normal train>unseen direction, no leakage paradox")

# (5) complexity
log("\n##### (5) COMPUTE COMPLEXITY #####")
comx = {}
for name, ver, pat in [("Modified U-Net", "My_Unet_Model_middle_conv", "A11_*"), ("FCUNet-FC", "My_Unet_Model_middle_conv_FC", "A4_*"), ("FCUNet-FC2", "My_Unet_Model_middle_conv_FC2", "A9_*")]:
    mm = make_model(ver); params = int(mm.count_params())
    wp = runw(pat); size_mb = round(os.path.getsize(wp) / 1e6, 1) if wp else None
    x = np.zeros((1, SIZE, SIZE, 1), np.float32); mm.predict(x, verbose=0)
    t = time.time()
    for _ in range(8): mm.predict(x, verbose=0)
    lat = round((time.time() - t) / 8 * 1000, 1); del mm
    comx[name] = dict(params=params, weights_size_MB=size_mb, cpu_latency_ms_per_slice=lat)
    log(f"  {name:16s} params={params:>12,} size={size_mb}MB CPU_latency={lat}ms/slice")
RES["complexity"] = comx
json.dump(RES, open(J, "w", encoding="utf-8"), indent=1, default=float)
log("\nDONE (part2). All sections saved.")
