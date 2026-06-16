import os, re, glob
from docx import Document
P = r"c:\Users\miram\Desktop\Python\Paper"
SUB = os.path.join(P, "submission")
els = open(os.path.join(P, "paper_assets", "_body_elsevier.md"), encoding="utf-8").read()
sr = open(os.path.join(P, "paper_assets", "FCUNet_manuscript_ScientificReports.md"), encoding="utf-8").read()

def wc_abstract(md, after, before):
    a = md.index(after); b = md.index(before, a); seg = md[a+len(after):b]
    seg = re.sub(r"\*\*|#", "", seg)
    return len(seg.split())

print("=== BODY CHECKS ===")
for name, md in [("ELSEVIER", els), ("SR", sr)]:
    leak = sum(md.count(x) for x in ["0.627", "four unseen", "AT, CHEM", "AT and CHEM", "development/monitoring"])
    refph = len(re.findall(r"\[REF:", md)); authcite = len(re.findall(r"\[AUTHOR:[^\]]*citation", md, re.I))
    auth_meta = len(re.findall(r"\[AUTHOR:", md))
    print(f"\n[{name}] chars={len(md)} | leakage_terms={leak} | [REF:]={refph} | [AUTHOR:citation]={authcite} | total[AUTHOR:]={auth_meta}")
    print(f"   has 0.654={'0.654' in md} | weighted-0.86-as-result={md.count('0.86')} | 'Highlights'={'## Highlights' in md or 'Highlights' in md[:1500]}")
    print(f"   stale 'Before submission' section={'Before submission' in md}")
    tables = md.count("\n|")  # rough
print("\nElsevier abstract words:", wc_abstract(els, "## Abstract", "## Keywords") if "## Keywords" in els else "?")
print("SR abstract words:", wc_abstract(sr, "## Abstract", "## Introduction"))

print("\n=== DOCX CHECKS ===")
for dx in sorted(glob.glob(os.path.join(SUB, "*", "FCUNet_*.docx"))):
    d = Document(dx)
    print(f"{os.path.relpath(dx, SUB):45s} paras={len(d.paragraphs):3d} tables={len(d.tables)} images={len(d.inline_shapes)}")
for dx in sorted(glob.glob(os.path.join(SUB, "*", "cover_letter.docx"))) + sorted(glob.glob(os.path.join(SUB, "*", "highlights.docx"))):
    d = Document(dx); print(f"{os.path.relpath(dx, SUB):45s} paras={len(d.paragraphs)}")

# SR display items
sr_tables = sr.count("| --- ") if "| --- " in sr else len(re.findall(r"\n\|[^\n]*\|\n\|[\s:\-|]+\|", sr))
print("\nSR table blocks (approx):", sr_tables, "+ 3 figures  -> display items (SR limit 8)")
