import sys
from docx import Document
from docx.shared import Pt

path = sys.argv[1]
d = Document(path)

sec = d.sections[0]
print("=== SECTIONS ===")
for s in d.sections:
    print("page", s.page_width, s.page_height, "margins", s.left_margin, s.right_margin, s.top_margin, s.bottom_margin)

print("=== STYLES IN USE ===")
styles = {}
for p in d.paragraphs:
    styles[p.style.name] = styles.get(p.style.name, 0) + 1
print(styles)

print("=== BODY (paragraph index | style | text) ===")
for i, p in enumerate(d.paragraphs):
    t = p.text
    if t.strip() == "":
        continue
    print(f"[{i}] <{p.style.name}> {t}")

print("=== TABLES ===", len(d.tables))
for ti, tb in enumerate(d.tables):
    print(f"--- table {ti}: rows={len(tb.rows)} cols={len(tb.columns)}")
    for r in tb.rows:
        print(" | ".join(c.text.replace("\n", " / ") for c in r.cells))
