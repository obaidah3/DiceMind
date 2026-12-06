from __future__ import annotations

from pathlib import Path
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.enum.section import WD_SECTION

ROOT = Path(__file__).resolve().parents[1]
MD = ROOT / "docs" / "FINAL_PROJECT_REPORT.md"
OUT = ROOT / "DiceMind_Final_Project_Report.docx"

NAVY = "10243A"
TEAL = "289692"
BLUE = "276C96"
PALE = "EEF4F8"
INK = "233040"
MUTED = "68798B"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:fill'), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=70, start=90, bottom=70, end=90):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcMar = tcPr.first_child_found_in('w:tcMar')
    if tcMar is None:
        tcMar = OxmlElement('w:tcMar')
        tcPr.append(tcMar)
    for m, v in [('top', top), ('start', start), ('bottom', bottom), ('end', end)]:
        node = tcMar.find(qn('w:' + m))
        if node is None:
            node = OxmlElement('w:' + m)
            tcMar.append(node)
        node.set(qn('w:w'), str(v))
        node.set(qn('w:type'), 'dxa')


def add_page_number(paragraph):
    run = paragraph.add_run()
    fldChar1 = OxmlElement('w:fldChar'); fldChar1.set(qn('w:fldCharType'), 'begin')
    instrText = OxmlElement('w:instrText'); instrText.set(qn('xml:space'), 'preserve'); instrText.text = ' PAGE '
    fldChar2 = OxmlElement('w:fldChar'); fldChar2.set(qn('w:fldCharType'), 'end')
    run._r.append(fldChar1); run._r.append(instrText); run._r.append(fldChar2)


def add_rich_text(paragraph, text, font_size=None, color=None):
    # Lightweight Markdown inline formatting: bold and inline code.
    pattern = re.compile(r'(\*\*.*?\*\*|`[^`]+`)')
    pos = 0
    for m in pattern.finditer(text):
        if m.start() > pos:
            r = paragraph.add_run(text[pos:m.start()])
            if font_size: r.font.size = Pt(font_size)
            if color: r.font.color.rgb = RGBColor.from_string(color)
        token = m.group(0)
        if token.startswith('**'):
            r = paragraph.add_run(token[2:-2]); r.bold = True
        else:
            r = paragraph.add_run(token[1:-1]); r.font.name = 'Consolas'; r.font.size = Pt(9)
        if font_size: r.font.size = Pt(font_size)
        if color: r.font.color.rgb = RGBColor.from_string(color)
        pos = m.end()
    if pos < len(text):
        r = paragraph.add_run(text[pos:])
        if font_size: r.font.size = Pt(font_size)
        if color: r.font.color.rgb = RGBColor.from_string(color)


def parse_table(lines, doc):
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.strip().strip('|').split('|')]
        if all(re.fullmatch(r':?-{2,}:?', c or '-') for c in cells):
            continue
        rows.append(cells)
    if not rows:
        return
    col_count = max(len(r) for r in rows)
    table = doc.add_table(rows=0, cols=col_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = 'Table Grid'
    table.autofit = True
    for ri, row_data in enumerate(rows):
        cells = table.add_row().cells
        for ci in range(col_count):
            value = row_data[ci] if ci < len(row_data) else ''
            cell = cells[ci]
            cell.text = ''
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.space_before = Pt(0)
            add_rich_text(p, value, 8.2, 'FFFFFF' if ri == 0 else INK)
            for run in p.runs:
                run.font.name = 'Arial'
                run.font.size = Pt(8.2)
                if ri == 0:
                    run.bold = True
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            set_cell_margins(cell)
            set_cell_shading(cell, NAVY if ri == 0 else (PALE if ri % 2 else 'FFFFFF'))
        trPr = table.rows[-1]._tr.get_or_add_trPr()
        trPr.append(OxmlElement('w:cantSplit'))
        if ri == 0:
            repeat = OxmlElement('w:tblHeader')
            repeat.set(qn('w:val'), 'true')
            trPr.append(repeat)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def main():
    text = MD.read_text(encoding='utf-8')
    lines = text.splitlines()
    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Inches(8.27); sec.page_height = Inches(11.69)
    sec.top_margin = Inches(.72); sec.bottom_margin = Inches(.72)
    sec.left_margin = Inches(.78); sec.right_margin = Inches(.78)
    sec.header_distance = Inches(.32); sec.footer_distance = Inches(.32)

    styles = doc.styles
    normal = styles['Normal']
    normal.font.name = 'Arial'; normal.font.size = Pt(9.5); normal.font.color.rgb = RGBColor.from_string(INK)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.08
    for name, size, color in [('Heading 1', 16, NAVY), ('Heading 2', 12.5, BLUE), ('Heading 3', 10.5, TEAL)]:
        st = styles[name]
        st.font.name = 'Arial'; st.font.size = Pt(size); st.font.bold = True
        st.font.color.rgb = RGBColor.from_string(color)
        st.paragraph_format.space_before = Pt(11 if name == 'Heading 1' else 8)
        st.paragraph_format.space_after = Pt(4)
        st.paragraph_format.keep_with_next = True

    header = sec.header.paragraphs[0]
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r = header.add_run('DICEMIND  |  FINAL PROJECT REPORT')
    r.font.name = 'Arial'; r.font.size = Pt(8); r.font.bold = True; r.font.color.rgb = RGBColor.from_string(MUTED)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fr = footer.add_run('Stage 08–09 Release Candidate  ·  Page ')
    fr.font.name = 'Arial'; fr.font.size = Pt(8); fr.font.color.rgb = RGBColor.from_string(MUTED)
    add_page_number(footer)

    # Cover page
    p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(92); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('DICEMIND'); r.font.name='Arial'; r.font.size=Pt(34); r.font.bold=True; r.font.color.rgb=RGBColor.from_string(NAVY)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(10)
    r = p.add_run('Smart Dice Board Game Using Reinforcement Learning'); r.font.name='Arial'; r.font.size=Pt(18); r.font.color.rgb=RGBColor.from_string(BLUE)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(24)
    r = p.add_run('FINAL PROJECT REPORT'); r.font.name='Arial'; r.font.size=Pt(15); r.font.bold=True; r.font.color.rgb=RGBColor.from_string(TEAL)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(12)
    r = p.add_run('Stages 01–09 · Research · Reinforcement Learning · Benchmarking · Interactive Application'); r.font.name='Arial'; r.font.size=Pt(10); r.font.color.rgb=RGBColor.from_string(MUTED)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER; p.paragraph_format.space_before=Pt(145)
    r = p.add_run('Release Candidate · December 2026'); r.font.name='Arial'; r.font.size=Pt(10); r.font.color.rgb=RGBColor.from_string(MUTED)
    p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run('Stage 07 remains pending independent approval; provenance limitation is documented.'); r.font.name='Arial'; r.font.size=Pt(9); r.font.italic=True; r.font.color.rgb=RGBColor.from_string(MUTED)
    doc.add_page_break()

    # Parse Markdown. Cover represents the title so skip first top-level heading.
    i = 0
    code_mode = False
    code_lines = []
    math_mode = False
    math_lines = []
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if math_mode:
            if stripped.startswith('\\]'):
                raw_math = " ".join(math_lines)
                raw_math = raw_math.replace(r"R'(s,a,s')", "R′(s,a,s′)")
                raw_math = raw_math.replace(r"\Phi", "Φ").replace(r"\gamma", "γ")
                raw_math = raw_math.replace(r"\qquad", " ").replace(r"\,", " ")
                raw_math = raw_math.replace(r"\frac{N-s}{N-1}", "(N−s)/(N−1)")
                raw_math = raw_math.replace("s'", "s′").replace("Phi", "Φ")
                raw_math = raw_math.replace("R(s,a,s')", "R(s,a,s′)")
                p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                p.paragraph_format.space_before = Pt(4); p.paragraph_format.space_after = Pt(7)
                r = p.add_run(raw_math); r.font.name = 'Cambria Math'; r.font.size = Pt(11)
                r.font.bold = True; r.font.color.rgb = RGBColor.from_string(BLUE)
                math_mode = False; math_lines = []
            else:
                math_lines.append(stripped)
            i += 1; continue
        if stripped.startswith(r'\['):
            math_mode = True; math_lines = []
            i += 1; continue
        if stripped.startswith('```'):
            if not code_mode:
                code_mode = True; code_lines=[]
            else:
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(.18)
                p.paragraph_format.right_indent = Inches(.12)
                p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after=Pt(6)
                for ci, cl in enumerate(code_lines):
                    r=p.add_run(cl + ('\n' if ci < len(code_lines)-1 else ''))
                    r.font.name='Consolas'; r.font.size=Pt(8); r.font.color.rgb=RGBColor.from_string(INK)
                code_mode=False
            i += 1; continue
        if code_mode:
            code_lines.append(line); i += 1; continue
        if stripped.startswith('|'):
            tbl=[]
            while i < len(lines) and lines[i].strip().startswith('|'):
                tbl.append(lines[i]); i += 1
            parse_table(tbl, doc); continue
        if not stripped or stripped == '---':
            i += 1; continue
        if stripped.startswith('# '):
            i += 1; continue
        if stripped.startswith('### '):
            if stripped.startswith('### 7.2 Advanced modes'):
                doc.add_page_break()
            p=doc.add_paragraph(style='Heading 3'); add_rich_text(p,stripped[4:],11,TEAL)
        elif stripped.startswith('## '):
            p=doc.add_paragraph(style='Heading 2'); add_rich_text(p,stripped[3:],12.5,BLUE)
        elif stripped.startswith('#'):
            p=doc.add_paragraph(style='Heading 1'); add_rich_text(p,stripped.lstrip('# ').strip(),16,NAVY)
        elif stripped.startswith('- '):
            p=doc.add_paragraph(style='List Bullet')
            p.paragraph_format.left_indent=Inches(.23); p.paragraph_format.first_line_indent=Inches(-.12)
            add_rich_text(p,stripped[2:],9.4,INK)
        elif re.match(r'^\d+\.\s+', stripped):
            p=doc.add_paragraph()
            p.paragraph_format.left_indent=Inches(.22)
            p.paragraph_format.first_line_indent=Inches(-.22)
            add_rich_text(p,stripped,9.4,INK)
        else:
            p=doc.add_paragraph()
            p.paragraph_format.widow_control = True
            add_rich_text(p,stripped,9.5,INK)
        i += 1

    # Document properties
    doc.core_properties.title = 'DiceMind — Smart Dice Board Game Using Reinforcement Learning'
    doc.core_properties.subject = 'Final project report and Stage 08–09 release candidate'
    doc.core_properties.author = 'DiceMind Project Team'
    doc.core_properties.keywords = 'Reinforcement Learning, DQN, PPO, A2C, Q-Learning, SARSA'
    doc.save(OUT)
    print(OUT)

if __name__ == '__main__':
    main()
