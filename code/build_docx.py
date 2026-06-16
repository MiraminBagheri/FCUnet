"""General Markdown->docx builder for the FCUNet manuscripts.
Usage: build_docx.py <input.md> <output.docx> ["Intended journal banner"]"""
import os, re, sys
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

INP, OUT = sys.argv[1], sys.argv[2]
BANNER = sys.argv[3] if len(sys.argv) > 3 else None
FIGDIR = r"c:\Users\miram\Desktop\Python\Paper\paper_assets\figures"
FIGS = {"Figure 1": "fig1_architecture.png", "Figure 2": "fig2_qualitative.png", "Figure 3": "fig_ablation_visual.png"}

doc = Document()
doc.styles["Normal"].font.name = "Times New Roman"; doc.styles["Normal"].font.size = Pt(11)
if BANNER:
    p = doc.add_paragraph(); r = p.add_run("Prepared for submission to: " + BANNER)
    r.italic = True; r.font.color.rgb = RGBColor(0x55, 0x55, 0x55); p.alignment = WD_ALIGN_PARAGRAPH.CENTER

def add_runs(p, text):
    text = text.replace("\\*", "*").replace("\\_", "_")  # render markdown-escaped chars cleanly
    for seg in re.split(r"(\*\*.+?\*\*)", text):
        if not seg: continue
        if seg.startswith("**") and seg.endswith("**"):
            p.add_run(seg[2:-2]).bold = True
        else:
            p.add_run(seg)

lines = open(INP, encoding="utf-8").read().splitlines()
i = 0; figdone = set()
while i < len(lines):
    ln = lines[i].rstrip()
    if not ln.strip() or ln.strip() == "---":
        i += 1; continue
    if ln.lstrip().startswith("|"):
        block = []
        while i < len(lines) and lines[i].lstrip().startswith("|"):
            block.append(lines[i]); i += 1
        rows = [[c.strip() for c in b.strip().strip("|").split("|")] for b in block
                if not re.match(r"^\s*\|[\s:|-]+\|\s*$", b)]
        if rows:
            nc = max(len(r) for r in rows); t = doc.add_table(rows=0, cols=nc); t.style = "Light Grid Accent 1"
            for ri, r in enumerate(rows):
                cells = t.add_row().cells
                for ci in range(nc):
                    cells[ci].text = r[ci] if ci < len(r) else ""
                    if ri == 0:
                        for par in cells[ci].paragraphs:
                            for run in par.runs: run.bold = True
        doc.add_paragraph(); continue
    m = re.match(r"^(#{1,4})\s+(.*)$", ln)
    if m:
        lvl = len(m.group(1)); txt = m.group(2).strip()
        doc.add_heading(txt, level=0 if (lvl == 1 and i < 14) else min(lvl, 4)); i += 1; continue
    if re.match(r"^\s*[-*]\s+", ln):
        add_runs(doc.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*]\s+", "", ln)); i += 1; continue
    if re.match(r"^\s*\d+\.\s+", ln):
        add_runs(doc.add_paragraph(style="List Number"), re.sub(r"^\s*\d+\.\s+", "", ln)); i += 1; continue
    for marker, img in FIGS.items():
        if (ln.strip().startswith("**" + marker) or ln.strip().startswith(marker)) and img not in figdone:
            ip = os.path.join(FIGDIR, img)
            if os.path.exists(ip):
                pic = doc.add_paragraph(); pic.alignment = WD_ALIGN_PARAGRAPH.CENTER
                pic.add_run().add_picture(ip, width=Inches(6.0)); figdone.add(img)
                if marker == "Figure 3":
                    bp = os.path.join(FIGDIR, "fig_ablation_bar.png")
                    if os.path.exists(bp):
                        p2 = doc.add_paragraph(); p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        p2.add_run().add_picture(bp, width=Inches(3.6))
    add_runs(doc.add_paragraph(), ln); i += 1

doc.save(OUT)
print("saved", OUT, "| tables", len(doc.tables), "| figs", figdone)
