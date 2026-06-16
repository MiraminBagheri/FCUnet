"""Generate per-journal cover letters (.docx) and the Elsevier Highlights file."""
import os
from docx import Document
from docx.shared import Pt
BASE = r"c:\Users\miram\Desktop\Python\Paper\submission"

TITLE = ("FCUNet: A Fully Connected Bottleneck U-Net for Single-Channel FLAIR "
         "Multiple Sclerosis Lesion Segmentation with Patient-Level Evaluation on Unseen Patients")
# Scientific Reports uses its own (Nature-style) title; the SR cover letter must match it.
SR_TITLE = ("A fully connected bottleneck U-Net for single-channel FLAIR multiple sclerosis "
            "lesion segmentation evaluated patient-wise on unseen patients")
CORE = ("The manuscript proposes FCUNet, a U-Net augmented with a fully connected (dense) bottleneck "
        "that introduces global feature interaction at the compact 16x16 latent representation while "
        "avoiding the cost of transformer self-attention over high-resolution maps. Working from "
        "single-channel FLAIR alone, and evaluated under a strict patient-wise split that prevents "
        "slice-level leakage, the final model (FCUNet-FC2) attains a per-patient (volumetric) Dice of "
        "0.654 on unseen patients; an ablation shows the dense bottleneck is the component that enables "
        "learning under aggressive augmentation (per-patient Dice 0.173 -> 0.597 -> 0.654). We report "
        "the field-standard per-subject Dice as the primary metric and stricter per-slice/micro values "
        "for full transparency.")

FITS = {
 "Computerized Medical Imaging and Graphics":
   "We believe the work is well aligned with the journal's focus on computerized medical image analysis "
   "and segmentation methodology: it contributes a transferable architectural mechanism (the dense "
   "bottleneck) together with a rigorous, leakage-free patient-level evaluation protocol.",
 "Computers in Biology and Medicine":
   "We believe the work fits the journal's scope at the interface of computing and medicine: it offers a "
   "practical, single-modality deep-learning approach to a clinically important quantification task, with "
   "an emphasis on honest, reproducible evaluation.",
 "Scientific Reports":
   "We believe the study suits Scientific Reports' criterion of technically sound, rigorously reported "
   "research: the central methodological contribution is paired with transparent metric reporting and a "
   "leakage-free patient-wise evaluation, with all limitations stated explicitly.",
 "Biomedical Signal Processing and Control":
   "We believe the work fits the journal's scope in biomedical image processing: it presents an efficient "
   "architectural design for FLAIR MRI lesion analysis that models global context without transformer "
   "self-attention, suitable for modest single-centre hardware.",
}
FOLDER = {"Computerized Medical Imaging and Graphics": "1_CMIG",
          "Computers in Biology and Medicine": "2_CBM",
          "Scientific Reports": "3_Scientific_Reports",
          "Biomedical Signal Processing and Control": "4_BSPC"}

def cover(journal):
    d = Document(); d.styles["Normal"].font.name = "Times New Roman"; d.styles["Normal"].font.size = Pt(11)
    d.add_paragraph("16 June 2026")
    d.add_paragraph("To the Editor-in-Chief,")
    d.add_paragraph(journal)
    d.add_paragraph("")
    d.add_paragraph("Dear Editor,")
    ttl = SR_TITLE if journal == "Scientific Reports" else TITLE
    d.add_paragraph(f'Please find enclosed our manuscript entitled "{ttl}", which we submit for '
                    f'consideration as an original research article in {journal}.')
    d.add_paragraph(CORE)
    d.add_paragraph(FITS[journal])
    d.add_paragraph("We confirm that this manuscript is original, has not been published previously, and is "
                    "not under consideration for publication elsewhere. All authors have read and approved "
                    "the submission. The work used only the publicly available, fully anonymized eHealthLab "
                    "MS MRI database (University of Cyprus); as a secondary analysis of previously collected, "
                    "anonymized, publicly available data, no additional ethical approval was required. The "
                    "authors declare no competing interests, and this research received no specific grant "
                    "from any funding agency.")
    d.add_paragraph("In the interest of reproducibility, our training and evaluation code is openly available "
                    "at https://github.com/MiraminBagheri/FCUnet (release v1.0), and the trained model and derived "
                    "data are archived at Zenodo (https://doi.org/10.5281/zenodo.20714774).")
    d.add_paragraph("Thank you for considering our work. We look forward to your response.")
    d.add_paragraph("")
    d.add_paragraph("Sincerely,")
    d.add_paragraph("Miramin Bagheri (on behalf of all authors)")
    d.add_paragraph("Faculty of Engineering, College of Farabi, University of Tehran, Tehran, Iran")
    d.add_paragraph("E-mail: Miramin.bagheri@ut.ac.ir, Miraminb@gmail.com")
    out = os.path.join(BASE, FOLDER[journal], "cover_letter.docx"); d.save(out); return out

HL = ["FC bottleneck U-Net segments MS lesions from single-channel FLAIR MRI",
      "Strict patient-wise split prevents slice-level leakage in evaluation",
      "Per-patient Dice 0.65 on unseen patients from single-channel FLAIR",
      "Dense bottleneck enables learning under aggressive augmentation (0.17->0.65)",
      "Global feature interaction at bottleneck at +7% latency, no self-attention"]
def highlights(folder):
    d = Document(); d.styles["Normal"].font.name = "Times New Roman"; d.styles["Normal"].font.size = Pt(11)
    d.add_heading("Highlights", level=1)
    for h in HL: d.add_paragraph(h, style="List Bullet")
    out = os.path.join(BASE, folder, "highlights.docx"); d.save(out); return out

for j in FITS: print("cover:", cover(j))
for f in ["1_CMIG", "2_CBM", "4_BSPC"]: print("highlights:", highlights(f))  # Elsevier only
print("max highlight chars:", max(len(h) for h in HL))
