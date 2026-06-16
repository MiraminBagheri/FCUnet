import re, os
P = r"c:\Users\miram\Desktop\Python\Paper\paper_assets"

ELS = os.path.join(P, "_body_elsevier.md")
SR = os.path.join(P, "FCUNet_manuscript_ScientificReports.md")

els_new = """**Background.** Automated multiple sclerosis (MS) lesion segmentation on MRI is hindered by reliance on multi-modal acquisitions and by evaluation protocols prone to slice-level data leakage, which can inflate reported performance and obscure patient-level generalization. Convolutional U-Nets aggregate context only locally, whereas transformer alternatives are computationally costly.

**Methods.** We propose FCUNet, a modified U-Net augmented with a fully connected (dense) bottleneck branch that provides global feature interaction at the compact 16x16 latent representation, avoiding self-attention over high-resolution maps. It operates on single-channel FLAIR input (256x256x1) with a dual-output design adding an auxiliary lesion-presence classification head. The model was trained on 36 patients (1,730 slices) and evaluated on a held-out 2-patient cohort (100 slices) from the eHealthLab MS MRI dataset (38 patients, 1,838 slices) under a strict patient-wise split. The final model, FCUNet-FC2, uses four dense bottleneck blocks.

**Results.** On the two unseen patients, FCUNet-FC2 attained a per-patient (volumetric) Dice of 0.654 - the field-standard per-subject metric - with IoU 0.432, precision 0.723, recall 0.562, and classification accuracy 0.68 (majority-class baseline 0.53); the stricter per-slice Dice was 0.547. Per-slice Dice on a non-augmented training sample was ~0.51, consistent with the absence of gross overfitting. Ablation showed the dense bottleneck is necessary to learn under aggressive augmentation (per-patient Dice 0.173 -> 0.597 -> 0.654).

**Conclusion.** FCUNet-FC2 provides a leakage-free, single-channel FLAIR operating point (per-patient Dice 0.654) within range of - though at the lower end of - the 0.76-0.77 multi-modal/3D field and the ~0.76 human ceiling; the small two-patient cohort warrants larger multi-center validation."""

sr_new = """Automated multiple sclerosis (MS) lesion segmentation on MRI is hindered by reliance on multi-modal acquisitions and by evaluation protocols prone to slice-level data leakage, which inflate reported performance and obscure patient-level generalization. We propose FCUNet, a modified U-Net augmented with a fully connected (dense) bottleneck branch that provides global feature interaction at the compact 16x16 latent representation, avoiding self-attention over high-resolution feature maps. The network operates on single-channel FLAIR input (256x256x1) with a dual-output design adding an auxiliary lesion-presence classification head. We trained the model on 36 patients (1,730 slices) and evaluated it on a held-out 2-patient cohort (100 slices) from the eHealthLab MS MRI dataset under a strict patient-wise split confining all slices of each patient to a single subset. The final model, FCUNet-FC2 (four dense blocks), attained a per-patient (volumetric) Dice of 0.654 - the field-standard per-subject metric - with IoU 0.432, precision 0.723, recall 0.562, and classification accuracy 0.68 (majority-class baseline 0.53); the stricter per-slice Dice was 0.547. Ablation showed the dense bottleneck is necessary to learn lesions under aggressive augmentation (per-patient Dice 0.173->0.597->0.654). FCUNet provides a leakage-free single-channel FLAIR operating point; the small cohort warrants larger study."""

def replace_block(path, start_marker, end_marker, new_text, keep_end=True):
    t = open(path, encoding="utf-8").read()
    s = t.index(start_marker)
    e = t.index(end_marker, s)
    t2 = t[:s] + new_text + ("\n\n" + t[e:] if keep_end else t[e:])
    open(path, "w", encoding="utf-8").write(t2)
    return len(new_text.split())

# Elsevier: abstract block from "**Background.**" to "---\n\n## Keywords"
w1 = replace_block(ELS, "**Background.**", "---\n\n## Keywords", els_new)
# SR: abstract from after "## Abstract\n\n" to "\n\n---" (the divider before Introduction) -- find the abstract paragraph
t = open(SR, encoding="utf-8").read()
s = t.index("## Abstract") + len("## Abstract")
# skip whitespace
body_start = s
# end at the next "---" or "## Introduction"
e = t.index("## Introduction") if "## Introduction" in t else t.index("# Introduction")
# back up to include only up to the divider before Introduction
seg = t[body_start:e]
import re as _re
divider = body_start + seg.rfind("---")
new_sr = "## Abstract\n\n" + sr_new + "\n\n---\n\n"
t2 = t[:t.index("## Abstract")] + new_sr + t[e:]
open(SR, "w", encoding="utf-8").write(t2)
w2 = len(sr_new.split())
print("Elsevier abstract words:", w1, "| SR abstract words:", w2)
