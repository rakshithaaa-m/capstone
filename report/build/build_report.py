"""Build the capstone report body (chapters) and fill the front-matter templates."""
import copy
import re
import sys
from pathlib import Path

import docx
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import content as K  # noqa: E402
from refs import REFS  # noqa: E402

TPL = HERE / "zip" / "Report initial Pages(Page 1-10)"
IMG = HERE / "img"
PAPER_FIG = Path("D:/capstone/paper/figures")
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

BODY_FONT, HEAD_FONT, CODE_FONT = "Times New Roman", "Bookman Old Style", "Consolas"
STUDENTS = ["Arpita R", "Raksha", "Rakshitha M", "Sangeetha B A"]
GUIDE, GUIDE_DESIG = "Dr. Suresh Babu D", "Associate Professor"
TEXT_W = 17.0  # cm, A4 with 2 cm margins

# ------------------------------------------------------------------ numbering pass
ALL = K.C + [("refs",)] + K.APPX
cite_order = []
labels = {}
fig_list, tab_list = [], []
chap = None
counters = {}
for el in ALL:
    texts = []
    if el[0] == "h1":
        chap = el[1]
        counters = {"fig": 0, "tab": 0, "eq": 0, "alg": 0}
    elif el[0] == "p":
        texts = [el[1]]
    elif el[0] == "b":
        texts = el[1]
    elif el[0] == "tab":
        texts = [c for r in el[3] for c in r]
        counters["tab"] += 1
        num = f"{chap}.{counters['tab']}"
        if el[5]:
            labels["tab:" + el[5]] = num
        tab_list.append((num, el[1]))
    elif el[0] == "fig":
        counters["fig"] += 1
        num = f"{chap}.{counters['fig']}"
        if el[4]:
            labels["fig:" + el[4]] = num
        fig_list.append((num, el[2]))
    elif el[0] == "eq":
        counters["eq"] += 1
        if el[2]:
            labels["eq:" + el[2]] = f"{chap}.{counters['eq']}"
    elif el[0] == "alg":
        counters["alg"] += 1
        if el[3]:
            labels["alg:" + el[3]] = f"{chap}.{counters['alg']}"
    for t in texts:
        for k in re.findall(r"\{c:(\w+)\}", t):
            if k not in cite_order:
                cite_order.append(k)
missing = [k for k in cite_order if k not in REFS]
unused = [k for k in REFS if k not in cite_order]
assert not missing, missing
assert not unused, f"unused refs: {unused}"


def resolve(t):
    t = re.sub(r"\{c:(\w+)\}", lambda m: f"[{cite_order.index(m.group(1)) + 1}]", t)
    t = re.sub(r"\],\s\[", "], [", t)

    def lab(m):
        key = m.group(1) + ":" + m.group(2)
        assert key in labels, key
        pre = {"fig": "Fig. ", "tab": "Table ", "eq": "Eq. (", "alg": "Algorithm "}[m.group(1)]
        return pre + labels[key] + (")" if m.group(1) == "eq" else "")
    return re.sub(r"\{(fig|tab|eq|alg):(\w+)\}", lab, t)


# ------------------------------------------------------------------ helpers
def set_font(run, name=BODY_FONT, size=12, bold=None, italic=None, color=None):
    run.font.name = name
    rpr = run._element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.insert(0, rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), name)
    run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def para_fmt(p, align=WD_ALIGN_PARAGRAPH.JUSTIFY, spacing=1.5, before=0, after=6, keep_next=False,
             left=None, first=None):
    f = p.paragraph_format
    f.alignment = align
    f.line_spacing = spacing
    f.space_before = Pt(before)
    f.space_after = Pt(after)
    f.keep_with_next = keep_next
    if left is not None:
        f.left_indent = Cm(left)
    if first is not None:
        f.first_line_indent = Cm(first)


_bm = [100]


def bookmark(p, name):
    _bm[0] += 1
    s = OxmlElement("w:bookmarkStart")
    s.set(qn("w:id"), str(_bm[0]))
    s.set(qn("w:name"), name)
    e = OxmlElement("w:bookmarkEnd")
    e.set(qn("w:id"), str(_bm[0]))
    p._p.insert(1 if p._p.pPr is not None else 0, s)
    p._p.append(e)


def add_field(run_parent_p, instr, size=12, bold=False, font=BODY_FONT):
    def r(child):
        run = run_parent_p.add_run()
        set_font(run, font, size, bold)
        run._element.append(child)
        return run
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin"); r(b)
    it = OxmlElement("w:instrText"); it.set(qn("xml:space"), "preserve"); it.text = f" {instr} "; r(it)
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate"); r(s)
    t = run_parent_p.add_run("1"); set_font(t, font, size, bold)
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end"); r(e)


def cell_borders(table, sz=6):
    tbl = table._tbl
    tblPr = tbl.tblPr
    b = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:color"), "000000")
        b.append(el)
    tblPr.append(b)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def set_widths(table, widths):
    table.autofit = False
    for row in table.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    grid = table._tbl.tblGrid
    for i, gc in enumerate(grid.findall(qn("w:gridCol"))):
        if i < len(widths):
            gc.set(qn("w:w"), str(int(widths[i] * 567)))


def write_rich(p, text, size=12, font=BODY_FONT, bold=False):
    """Plain text with **bold** spans."""
    for i, part in enumerate(re.split(r"\*\*", text)):
        if part:
            r = p.add_run(part)
            set_font(r, font, size, bold or (i % 2 == 1))


# ------------------------------------------------------------------ chapters document
doc = docx.Document(TPL / "Page 10 onwards.docx")
body = doc.element.body
for el in list(body):
    if el.tag != qn("w:sectPr"):
        body.remove(el)

st = doc.styles["Normal"]
st.font.name = BODY_FONT
st.font.size = Pt(12)
st.element.rPr.rFonts.set(qn("w:ascii"), BODY_FONT)
st.element.rPr.rFonts.set(qn("w:hAnsi"), BODY_FONT)

marker = doc.add_paragraph("<<FRONT>>")
doc.add_section(WD_SECTION.NEW_PAGE)


def outline(p, lvl):
    ppr = p._p.get_or_add_pPr()
    o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), str(lvl)); ppr.append(o)


toc = []  # (level, number, title, bookmark)
first_chapter = True
_hb = [0]


def heading_bm():
    _hb[0] += 1
    return f"_RefHead{_hb[0]:03d}"


chap = None
figc = tabc = eqc = algc = 0
for el in ALL:
    kind = el[0]
    if kind in ("h1", "refs"):
        if not first_chapter:
            doc.add_section(WD_SECTION.NEW_PAGE)
        first_chapter = False
        if kind == "refs":
            chap, title, label = "R", "REFERENCES", None
        else:
            chap, title = el[1], el[2]
            label = f"CHAPTER-{chap}" if chap.isdigit() else f"APPENDIX {chap}"
        figc = tabc = eqc = algc = 0
        if label:
            p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 0, 6, True)
            set_font(p.add_run(label), HEAD_FONT, 18, True)
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 0, 18, True)
        set_font(p.add_run(title), HEAD_FONT, 18, True)
        outline(p, 0)
        bm = heading_bm(); bookmark(p, bm)
        toc.append((1, chap if chap.isdigit() else "", title if chap.isdigit() or chap == "R" else f"APPENDIX {chap}: {title}", bm))
        if kind == "refs":
            for i, k in enumerate(cite_order, 1):
                p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.15, 0, 6, left=1.0, first=-1.0)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(1.0))
                set_font(p.add_run(f"[{i}]\t" + REFS[k]), BODY_FONT, 12)
        continue
    if kind == "h2":
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 12, 6, True)
        set_font(p.add_run(f"{el[1]}  {el[2]}"), HEAD_FONT, 16, True)
        outline(p, 1)
        bm = heading_bm(); bookmark(p, bm)
        toc.append((2, el[1], el[2], bm))
    elif kind == "h3":
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 10, 4, True)
        set_font(p.add_run(f"{el[1]}  {el[2]}"), HEAD_FONT, 14, True)
        outline(p, 2)
    elif kind == "p":
        p = doc.add_paragraph(); para_fmt(p)
        write_rich(p, resolve(el[1]))
    elif kind == "b":
        for it in el[1]:
            p = doc.add_paragraph(); para_fmt(p, after=3, left=0.9, first=-0.5)
            p.paragraph_format.tab_stops.add_tab_stop(Cm(0.9))
            set_font(p.add_run("•\t"), BODY_FONT, 12)
            write_rich(p, resolve(it))
    elif kind == "eq":
        eqc += 1
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.LEFT, 1.15, 6, 6)
        ts = p.paragraph_format.tab_stops
        ts.add_tab_stop(Cm(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
        ts.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
        set_font(p.add_run("\t" + el[1]), "Cambria Math", 12, italic=False)
        set_font(p.add_run(f"\t({chap}.{eqc})"), BODY_FONT, 12)
    elif kind == "fig":
        figc += 1
        img = el[1]
        path = PAPER_FIG / img.split(":", 1)[1] if img.startswith("paper:") else IMG / img
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 6, 2, True)
        p.add_run().add_picture(str(path), width=Cm(el[3]))
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 2, 12)
        set_font(p.add_run(f"Figure {chap}.{figc}: "), BODY_FONT, 11, True)
        set_font(p.add_run(resolve(el[2])), BODY_FONT, 11)
        bookmark(p, f"_RefFig{chap}_{figc}".replace(".", "_"))
    elif kind == "tab":
        tabc += 1
        cap, head, rows, widths = el[1], el[2], el[3], el[4]
        p = doc.add_paragraph(); para_fmt(p, WD_ALIGN_PARAGRAPH.CENTER, 1.0, 8, 4, True)
        set_font(p.add_run(f"Table {chap}.{tabc}: "), BODY_FONT, 11, True)
        set_font(p.add_run(resolve(cap)), BODY_FONT, 11)
        bookmark(p, f"_RefTab{chap}_{tabc}")
        t = doc.add_table(rows=1 + len(rows), cols=len(head))
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell_borders(t)
        for i, h in enumerate(head):
            c = t.rows[0].cells[i]; c.text = ""
            pp = c.paragraphs[0]; para_fmt(pp, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 2, 2)
            set_font(pp.add_run(h), BODY_FONT, 10.5, True); shade(c, "D9E2F3")
        for r_i, row in enumerate(rows, 1):
            for c_i, val in enumerate(row):
                c = t.rows[r_i].cells[c_i]; c.text = ""
                pp = c.paragraphs[0]; para_fmt(pp, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 1, 1)
                set_font(pp.add_run(resolve(val)), BODY_FONT, 10.5)
        trpr = t.rows[0]._tr.get_or_add_trPr()
        hdr = OxmlElement("w:tblHeader"); trpr.append(hdr)
        if widths:
            set_widths(t, widths)
        sp = doc.add_paragraph(); para_fmt(sp, spacing=1.0, after=6)
    elif kind == "alg":
        algc += 1
        cap, lines = el[1], el[2]
        t = doc.add_table(rows=2, cols=1)
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        cell_borders(t, 4)
        c0 = t.rows[0].cells[0]; c0.text = ""; shade(c0, "EDEDED")
        pp = c0.paragraphs[0]; para_fmt(pp, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 2, 2, True)
        set_font(pp.add_run(f"Algorithm {chap}.{algc}: " if el[3] or chap.isdigit() else ""), BODY_FONT, 11, True)
        set_font(pp.add_run(cap), BODY_FONT, 11, True)
        c1 = t.rows[1].cells[0]; c1.text = ""
        for i, line in enumerate(lines):
            pp = c1.paragraphs[0] if i == 0 else c1.add_paragraph()
            para_fmt(pp, WD_ALIGN_PARAGRAPH.LEFT, 1.0, 0, 0, keep_next=i < len(lines) - 1)
            set_font(pp.add_run(line), CODE_FONT, 9.5)
        for row in t.rows:
            trpr = row._tr.get_or_add_trPr()
            cs = OxmlElement("w:cantSplit"); trpr.append(cs)
        set_widths(t, [TEXT_W - 0.4])
        sp = doc.add_paragraph(); para_fmt(sp, spacing=1.0, after=6)

# ------------------------------------------------------------------ sections, header, footer
sects = [s for s in body.iter(qn("w:sectPr"))]
_refs = [r for r in sects[0] if r.tag in (qn("w:headerReference"), qn("w:footerReference"))]
for r in reversed(_refs):
    sects[1].insert(0, copy.deepcopy(r))
for r in _refs:
    sects[0].remove(r)
for i, s in enumerate(sects):
    for ref in s.findall(qn("w:headerReference")) + s.findall(qn("w:footerReference")):
        if i != 1:
            s.remove(ref)
    pgSz = s.find(qn("w:pgSz")); pgSz.set(qn("w:w"), "11906"); pgSz.set(qn("w:h"), "16838")
    pgMar = s.find(qn("w:pgMar"))
    for a, v in (("w:top", 1134), ("w:bottom", 1134), ("w:left", 1134), ("w:right", 1134),
                 ("w:header", 454), ("w:footer", 454)):
        pgMar.set(qn(a), str(v))
    for old in s.findall(qn("w:pgNumType")):
        s.remove(old)
    tp = s.find(qn("w:titlePg"))
    if i == 0 and tp is not None:
        s.remove(tp)
    if i >= 1 and tp is None:
        tp = OxmlElement("w:titlePg")
        # titlePg must come after pgNumType/cols etc.; append before trailing elements Word tolerates
        s.append(tp)
    if i == 1:
        pn = OxmlElement("w:pgNumType"); pn.set(qn("w:start"), "1")
        cols = s.find(qn("w:cols"))
        (cols.addprevious(pn) if cols is not None else s.append(pn))

sec1 = doc.sections[1]
# header: title left, logo right, rule below
hdr = sec1.header
hp = hdr.paragraphs[0]
runs = hp.runs
runs[0].text = K.TITLE
set_font(runs[0], BODY_FONT, 8.5, italic=True)
hp.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
runs[0].text = K.TITLE + "\t"
for ext in runs[1]._element.iter(qn("wp:extent")):
    ext.set("cx", str(int(932019 * 0.8))); ext.set("cy", str(int(533400 * 0.8)))
for ext in runs[1]._element.iter("{http://schemas.openxmlformats.org/drawingml/2006/main}ext"):
    ext.set("cx", str(int(932019 * 0.8))); ext.set("cy", str(int(533400 * 0.8)))
rule = hdr.paragraphs[1]
for r in rule.runs:
    r.text = ""
ppr = rule._p.get_or_add_pPr()
for old in ppr.findall(qn("w:pBdr")):
    ppr.remove(old)
bdr = OxmlElement("w:pBdr"); bot = OxmlElement("w:bottom")
bot.set(qn("w:val"), "single"); bot.set(qn("w:sz"), "8"); bot.set(qn("w:space"), "1"); bot.set(qn("w:color"), "000000")
bdr.append(bot); ppr.insert(0, bdr)
rule.paragraph_format.space_after = Pt(0)

# footer: page number into the third cell; same footer on first pages of chapters
ftr = sec1.footer
cells = ftr.tables[0].rows[0].cells
c = cells[2]
p = c.paragraphs[0]
for r in p.runs:
    r.text = ""
set_font(p.add_run("Page "), BODY_FONT, 11)
add_field(p, "PAGE", 11)
for cc in cells[:2]:
    for r in cc.paragraphs[0].runs:
        set_font(r, BODY_FONT, 11)
cells[1].paragraphs[0].runs[0].text = "August – Dec, 2026"
for r in cells[1].paragraphs[0].runs[1:]:
    r.text = ""
cells[0].paragraphs[0].runs[0].text = "Dept. of CSE (AI&ML)"
for r in cells[0].paragraphs[0].runs[1:]:
    r.text = ""
fp0 = ftr.paragraphs[0]
for r in fp0.runs:
    r.text = ""
fppr = fp0._p.get_or_add_pPr()
for old in fppr.findall(qn("w:pBdr")):
    fppr.remove(old)
fb = OxmlElement("w:pBdr"); ft = OxmlElement("w:bottom")
ft.set(qn("w:val"), "single"); ft.set(qn("w:sz"), "8"); ft.set(qn("w:space"), "1"); ft.set(qn("w:color"), "000000")
fb.append(ft); fppr.insert(0, fb)
ff = sec1.first_page_footer._element
for ch in list(ff):
    ff.remove(ch)
for ch in sec1.footer._element:
    ff.append(copy.deepcopy(ch))
fh = sec1.first_page_header._element
for ch in list(fh):
    fh.remove(ch)
fh.append(OxmlElement("w:p"))

doc.save(OUT / "chapters.docx")
print("chapters ok", len(toc), "toc entries,", len(fig_list), "figures,", len(tab_list), "tables,",
      len(cite_order), "refs")

# ------------------------------------------------------------------ front matter
def replace_in_par(p, old, new, highlight=False):
    if old not in p.text:
        return False
    full = p.text
    runs = p.runs
    for r in runs[1:]:
        r.text = ""
    runs[0].text = full.replace(old, new)
    return True


def fill_names(cell, names, srn=False):
    ps = cell.paragraphs
    texts = [f"<SRN {i}>" for i in range(1, 5)] if srn else names
    for p, t in zip(ps, texts):
        runs = p.runs
        if not runs:
            continue
        runs[0].text = t
        for r in runs[1:]:
            r.text = ""
        if srn:
            for r in runs[:1]:
                r.font.highlight_color = 7  # yellow


front12 = docx.Document(TPL / "Page 1-2.docx")
for p in front12.paragraphs:
    replace_in_par(p, "“Title of the project”", f"“{K.TITLE}”")
    replace_in_par(p, "‘Title of the project’", f"‘{K.TITLE}’")
for t in front12.tables:
    for row in t.rows:
        for cell in row.cells:
            txt = cell.text
            if txt.startswith("Name 1"):
                fill_names(cell, STUDENTS)
            elif txt.startswith("<SRN 1>"):
                fill_names(cell, STUDENTS, srn=True)
            elif "Prof. Guide Name" in txt:
                ps = cell.paragraphs
                for p, new in zip(ps, [GUIDE, GUIDE_DESIG, "PES University"]):
                    if p.runs:
                        p.runs[0].text = new
                        for r in p.runs[1:]:
                            r.text = ""
            elif "<Name of the Guide>" in txt:
                for p in cell.paragraphs:
                    replace_in_par(p, "<Name of the Guide>", GUIDE)
                    if p.text.strip() == "Designation":
                        replace_in_par(p, "Designation", GUIDE_DESIG)
# certificate starts on its own page (A4 is taller than the template's Letter size)
ps12 = front12.paragraphs
for i, p in enumerate(ps12):
    if "100ft Ring Road" in p.text and i + 1 < len(ps12):
        nxt = ps12[i + 1]
        if nxt._p.findall(".//" + qn("a:blip")) or not nxt.text.strip():
            nxt.paragraph_format.page_break_before = True
        break
front12.save(OUT / "front12.docx")

front38 = docx.Document(TPL / "Page 3-8.docx")
P38 = front38.paragraphs
for p in P38:
    replace_in_par(p, "“Title of the project”", f"“{K.TITLE}”")
    replace_in_par(p, "<Prof. Guide Name, Designation>",
                   f"{GUIDE}, {GUIDE_DESIG}, Department of Computer Science and Engineering (AI&ML)")
# declaration table
dec = front38.tables[0]
for i, row in enumerate(dec.rows):
    vals = [f"<SRN {i + 1}>", STUDENTS[i], ""]
    for j, v in enumerate(vals):
        cp = row.cells[j].paragraphs[0]
        if cp.runs:
            cp.runs[0].text = v
            for r in cp.runs[1:]:
                r.text = ""
            if j == 0:
                cp.runs[0].font.highlight_color = 7

ACK = [
    f"We would like to express our sincere gratitude to {GUIDE}, {GUIDE_DESIG}, Department of Computer "
    "Science and Engineering (AI&ML), PES University, for continuous guidance, assistance and encouragement "
    "throughout the development of this UE23AM441A - Capstone Project Phase - 3.",
    "We thank Dr. Jayashree R, Chairperson, Department of Computer Science and Engineering (AI&ML), PES "
    "University, for all the knowledge and support we have received from the department.",
    "We thank Dr. Sridhar K S, Registrar, PES University, for his help.",
    "We are deeply grateful to Prof. Jawahar Doreswamy, Chancellor, PES University, and Dr. Suryaprasad J, "
    "Vice-Chancellor, PES University, for providing us with various opportunities and enlightenment every "
    "step of the way. We also thank <CEO name>, Chief Executive Officer, PES University.",
    "We are grateful to the project coordinator, Dr. Chetana Srinivas, for organising, managing and helping "
    "with the entire process.",
    "Finally, this project could not have been completed without the continual support and encouragement we "
    "have received from our parents, family and friends.",
]
ack_i = next(i for i, p in enumerate(P38) if p.text.strip() == "ACKNOWLEDGEMENT")
abs_i = next(i for i, p in enumerate(P38) if p.text.strip() == "ABSTRACT")
ack_ps = [p for p in P38[ack_i + 1:abs_i] if p.text.strip()]
template_p = ack_ps[0]
for p in ack_ps[1:]:
    p._p.getparent().remove(p._p)
anchor = template_p
for i, txt in enumerate(ACK):
    if i == 0:
        np_ = template_p
    else:
        new = copy.deepcopy(template_p._p)
        anchor._p.addnext(new)
        np_ = docx.text.paragraph.Paragraph(new, template_p._parent)
    runs = np_.runs
    for r in runs[1:]:
        r._element.getparent().remove(r._element)
    runs[0].text = txt
    set_font(runs[0], BODY_FONT, 12, bold=False)
    if "<CEO name>" in txt:
        runs[0].text = txt.split("<CEO name>")[0]
        hr = np_.add_run("<CEO name>"); set_font(hr, BODY_FONT, 12); hr.font.highlight_color = 7
        tail = np_.add_run(txt.split("<CEO name>")[1]); set_font(tail, BODY_FONT, 12)
    anchor = np_
# abstract
P38 = front38.paragraphs
abs_i = next(i for i, p in enumerate(P38) if p.text.strip() == "ABSTRACT")
ph = next(p for p in P38[abs_i + 1:] if "Write the Abstract" in p.text)
for i, txt in enumerate(K.ABSTRACT):
    if i == 0:
        np_ = ph
    else:
        new = copy.deepcopy(ph._p); prev._p.addnext(new)
        np_ = docx.text.paragraph.Paragraph(new, ph._parent)
    for r in np_.runs[1:]:
        r._element.getparent().remove(r._element)
    np_.runs[0].text = txt
    set_font(np_.runs[0], BODY_FONT, 12, bold=False)
    para_fmt(np_, WD_ALIGN_PARAGRAPH.JUSTIFY, 1.5, 0, 8, left=0, first=0)
    for r in np_.runs:
        r.font.highlight_color = None
    rpr = np_._p.pPr.find(qn("w:rPr")) if np_._p.pPr is not None else None
    if rpr is not None:
        for h in rpr.findall(qn("w:highlight")):
            rpr.remove(h)
    prev = np_
words = sum(len(t.split()) for t in K.ABSTRACT)
print("abstract words", words)

# TOC / LOF / LOT tables
def rebuild(table, entries, kind):
    for row in list(table.rows)[1:]:
        table._tbl.remove(row._tr)
    for e in entries:
        cells = table.add_row().cells
        for c in cells:
            c.text = ""
        if kind == "toc":
            lvl, num, title, bm = e
            p0 = cells[0].paragraphs[0]; set_font(p0.add_run(num if lvl == 1 else ""), BODY_FONT, 12, lvl == 1)
            p1 = cells[1].paragraphs[0]
            set_font(p1.add_run(title if lvl == 1 else f"{num}  {title}"), BODY_FONT, 12, lvl == 1)
            if lvl == 2:
                p1.paragraph_format.left_indent = Cm(0.6)
            p2 = cells[2].paragraphs[0]; p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_field(p2, f"PAGEREF {bm} \\h", 12, lvl == 1)
        else:
            num, title, bm = e
            set_font(cells[0].paragraphs[0].add_run(num), BODY_FONT, 12)
            set_font(cells[1].paragraphs[0].add_run(resolve(title)), BODY_FONT, 12)
            p2 = cells[2].paragraphs[0]; p2.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_field(p2, f"PAGEREF {bm} \\h", 12)
        for c in cells:
            for pp in c.paragraphs:
                pp.paragraph_format.space_after = Pt(2)


tables = front38.tables
toc_t, lof_t, lot_t = tables[1], tables[2], tables[3]
rebuild(toc_t, toc, "toc")
figs = []
for num, cap in fig_list:
    ch, n = num.split(".")
    figs.append((num, cap, f"_RefFig{ch}_{n}"))
tabs = []
for num, cap in tab_list:
    ch, n = num.split(".")
    tabs.append((num, cap, f"_RefTab{ch}_{n}"))
rebuild(lof_t, figs, "lof")
rebuild(lot_t, tabs, "lot")
# each front-matter heading starts at the top of a new page, without the template's blank lines
for head in ("ACKNOWLEDGEMENT", "ABSTRACT", "TABLE OF CONTENTS", "LIST OF FIGURES", "LIST OF TABLES"):
    hp_ = next(p for p in front38.paragraphs if p.text.strip() == head)
    prev_el = hp_._p.getprevious()
    while prev_el is not None and prev_el.tag == qn("w:p") and not "".join(prev_el.itertext()).strip():
        nxt_prev = prev_el.getprevious()
        prev_el.getparent().remove(prev_el)
        prev_el = nxt_prev
    hp_.paragraph_format.page_break_before = True
    hp_.paragraph_format.space_before = Pt(0)
front38.save(OUT / "front38.docx")
print("front ok")
