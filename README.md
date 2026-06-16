# FCUNet — A Fully Connected Bottleneck U‑Net for Single‑Channel FLAIR MS Lesion Segmentation

> Segmenting multiple‑sclerosis (MS) lesions from **a single FLAIR MRI channel**, with a U‑Net whose
> **fully‑connected (dense) bottleneck** adds *global* feature interaction without transformer
> self‑attention — evaluated **leakage‑free at the patient level**.

<p align="center">
  <img src="figures/comparison.gif" width="720" alt="FLAIR | ground truth | FCUNet prediction"/>
</p>
<p align="center"><em>Left → right: raw FLAIR · FLAIR + ground‑truth lesion · FLAIR + FCUNet prediction (unseen patients).</em></p>

---

## ✨ Highlights
- **Single‑channel FLAIR only** — no multi‑modal (T1/T2/PD) acquisition required.
- **Fully‑connected bottleneck** — global feature interaction at the compact 16×16 latent, at **+7 % latency** vs the conv‑only baseline, with **no self‑attention**.
- **Leakage‑free patient‑wise evaluation** — every slice of a patient stays in one split.
- **Honest, field‑standard metrics** — per‑patient (volumetric) Dice reported as primary, stricter per‑slice/micro Dice for transparency.

## 📊 Key results (unseen patients)
| Metric (FCUNet‑FC2, unseen test) | Value |
|---|---|
| **Per‑patient (volumetric) Dice** *(field‑standard, primary)* | **0.654** |
| Per‑slice lesion Dice / micro Dice *(stricter, transparency)* | 0.547 / 0.657 |
| IoU · Precision · Recall · F1 | 0.432 · 0.723 · 0.562 · 0.633 |
| Auxiliary lesion‑presence accuracy (baseline 0.53) | 0.68 |

**FC‑bottleneck ablation** (per‑patient Dice; same unseen test, same 36 training patients): no‑FC **0.173** → FC **0.597** → **FC2 0.654**.
The dense bottleneck is what lets the model learn lesions under aggressive augmentation.

## 🧠 Architecture
<p align="center"><img src="figures/fig1_architecture.png" width="860" alt="FCUNet architecture"/></p>

A modified U‑Net (strided‑conv downsampling, transposed‑conv upsampling, PReLU, BatchNorm, dropout) is
augmented with a **parallel dense bottleneck branch**: `Conv 1×1 → Flatten(4096) → 4 × Dense(4096) →
Reshape(16,16,16) → ConvT`, concatenated into the first decoder skip‑merge. A second head performs
auxiliary lesion‑presence classification.

## 🔬 Qualitative examples (unseen patients)
<p align="center"><img src="figures/fig2_qualitative.png" width="720" alt="qualitative results"/></p>
<p align="center"><em>Rows: small / medium / large lesions. Columns: FLAIR · FLAIR + ground truth · FLAIR + prediction.</em></p>

## 🧪 Bottleneck ablation
<p align="center"><img src="figures/fig_ablation_bar.png" width="420" alt="ablation per-patient Dice"/></p>

All three variants are tested on the **same two unseen patients** and trained on the **same 36 training
patients** (the two test patients are held out from every variant), so the comparison is leakage‑free and
isolates the bottleneck. Removing the dense branch collapses per‑patient Dice from 0.654 to 0.173.

## 🩺 Dataset & evaluation
- **eHealthLab MS MRI database** (University of Cyprus): 38 patients, 1,838 single‑channel FLAIR axial slices.
- **Patient‑wise split:** 36 patients (1,730 slices) for training; **2 unseen patients** (100 slices) for testing.
- Coordinate `.plq` annotations → binary masks; training‑only augmentation; input 256×256×1.
- **Honesty note:** results are from a single‑centre cohort with a small (2‑patient) unseen test set;
  patient‑wise cross‑validation and external multi‑centre validation are stated future work.

## ⚙️ Complexity
| Model | Params | CPU latency / slice |
|---|---|---|
| Modified U‑Net (no FC) | 78.4 M | 425 ms |
| FCUNet‑FC | 114.1 M | 442 ms |
| **FCUNet‑FC2** | **147.7 M** | **455 ms** |

> "Efficient" here = single‑channel input + no transformer self‑attention + marginal (+7 %) latency — **not** a low parameter count.

## 📁 Repository structure
```
.
├── code/                       # reproducible CPU inference + metrics + figure scripts
│   ├── models_fcunet.py        # FCUNet builders (no‑FC / FC / FC2) + metrics
│   ├── paper_metrics.py        # standard + per‑patient metrics, ablation, complexity
│   ├── field_standard_dice.py  # per‑patient (volumetric) Dice estimators
│   ├── verify_ablation_volumetric.py  # re‑computes the ablation numbers
│   ├── fig_qual_and_gif.py     # qualitative panel + comparison GIF
│   └── make_fig1_beautiful.py  # architecture diagram
├── notebooks/                  # original model / dataset / training notebooks
├── figures/                    # architecture, qualitative, ablation, comparison.gif
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## 🔁 Reproduce the numbers (CPU, no training)
```bash
pip install -r requirements.txt          # TensorFlow 2.15 (Keras 2) — required for the weights
cd code
python paper_metrics.py                  # standard + per‑patient metrics, ablation, complexity
python field_standard_dice.py            # per‑patient (volumetric) Dice estimators (0.654)
python verify_ablation_volumetric.py     # re‑computes 0.173 → 0.597 → 0.654
python fig_qual_and_gif.py               # qualitative panel + comparison GIF
python make_fig1_beautiful.py            # architecture diagram
```
- The model is **single‑channel FLAIR, 256×256**, TensorFlow/Keras **2.15** (weights are tf.keras‑2.15 format;
  TF ≥ 2.16 / Keras 3 will not load them).
- The scripts expect the **eHealthLab dataset** and the **trained weights** locally. The dataset is available
  from its original providers (see below); the trained weights (`FCUNet_FC2_A9_epoch172.h5`, ~564 MB) are **not** in this
  repo — download them from **Zenodo (https://doi.org/10.5281/zenodo.20714774)** and point the scripts at them.
- Some scripts contain absolute local paths from the development machine; adjust the dataset/weights paths near
  the top of each script to your environment.

## 📦 Trained weights & data
- **Weights:** `FCUNet_FC2_A9_epoch172.h5` (~564 MB) — archived at **Zenodo: https://doi.org/10.5281/zenodo.20714774**
  (too large for the git repo itself).
- **Data:** eHealthLab MS MRI database, University of Cyprus — obtain from the original providers
  (http://www.medinfo.cs.ucy.ac.cy/) and cite **Loizou et al., *IEEE TITB* 15(1):119–129 (2011)**.

## 📜 Citation
If you use this code or the trained model, please cite the **Zenodo archive (https://doi.org/10.5281/zenodo.20714774)**
and the paper once published (see `CITATION.cff`). A BibTeX entry will be added here on publication.

## 👤 Authors
- **Miramin Bagheri** (corresponding) — Faculty of Engineering, College of Farabi, University of Tehran — Miramin.bagheri@ut.ac.ir — ORCID [0009-0000-3205-7472](https://orcid.org/0009-0000-3205-7472)
- **Shahrokh Asadi** — Faculty of Engineering, College of Farabi, University of Tehran — shahrokh.asadi@ut.ac.ir

## 📄 License
Code: **MIT** (see `LICENSE`). The eHealthLab dataset remains under its original terms.
