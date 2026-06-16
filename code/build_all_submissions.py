"""Rebuild ALL 4 journal packages (manuscript docx + cover letters + highlights)
from the filled source .md files, into submission/ and FCUNet_DELIVERABLE/submission/.
Run from inference_test/ so build_docx.py / gen_covers_highlights.py imports resolve."""
import os, subprocess, shutil, sys

ROOT = r"c:\Users\miram\Desktop\Python\Paper"
PA = os.path.join(ROOT, "paper_assets")
SUB = os.path.join(ROOT, "submission")
DELIV = os.path.join(ROOT, "FCUNet_DELIVERABLE", "submission")
HERE = os.path.join(ROOT, "inference_test")
PY = sys.executable

ELS = os.path.join(PA, "_body_elsevier.md")
SR = os.path.join(PA, "FCUNet_manuscript_ScientificReports.md")

# (source md, output docx, banner)
JOBS = [
    (ELS, os.path.join(SUB, "1_CMIG", "FCUNet_CMIG.docx"), "Computerized Medical Imaging and Graphics"),
    (ELS, os.path.join(SUB, "2_CBM", "FCUNet_CBM.docx"), "Computers in Biology and Medicine"),
    (SR,  os.path.join(SUB, "3_Scientific_Reports", "FCUNet_ScientificReports.docx"), "Scientific Reports"),
    (ELS, os.path.join(SUB, "4_BSPC", "FCUNet_BSPC.docx"), "Biomedical Signal Processing and Control"),
]

env = dict(os.environ, PYTHONIOENCODING="utf-8")
for src, out, banner in JOBS:
    r = subprocess.run([PY, os.path.join(HERE, "build_docx.py"), src, out, banner],
                       cwd=HERE, env=env, capture_output=True, text=True)
    print(r.stdout.strip() or r.stderr.strip())

# cover letters (4) + highlights (3 Elsevier)
r = subprocess.run([PY, os.path.join(HERE, "gen_covers_highlights.py")],
                   cwd=HERE, env=env, capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip())

# mirror the whole submission/ tree into the deliverable bundle
for folder in ["1_CMIG", "2_CBM", "3_Scientific_Reports", "4_BSPC"]:
    s = os.path.join(SUB, folder); d = os.path.join(DELIV, folder)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(s):
        if f.endswith(".docx"):
            shutil.copy2(os.path.join(s, f), os.path.join(d, f))
print("\nMirrored docx -> FCUNet_DELIVERABLE/submission/")
print("DONE")
