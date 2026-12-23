"""Build a fresh, editable course report using the published Word file for its layout."""
import argparse
from copy import deepcopy
from io import BytesIO
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt
from docx.text.run import Run


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
PARTS = ["front.md", "theory.md", "experiments.md", "calendar.md", "references.md"]
TABLE_WIDTHS = {
    "原文出处": [3.05, 3.85, 3.05, 3.05, 3.5],
    "分段": [3.05, 1.95, 4.55, 4.75, 2.2],
    "参数量": [5.0, 2.25, 4.55, 4.7],
    "总体 MSE": [3.55, 3.95, 3.95, 2.6, 2.45],
    "模型差值": [4.55, 2.35, 4.8, 4.8],
    "槽数": [2.55, 2.35, 1.45, 1.9, 4.15, 4.1],
    "工作日 MSE": [3.85, 3.6, 3.55, 5.5],
    "所在目录": [3.55, 6.85, 6.1],
}


def prepare_layout(path, title):
    doc = Document(path)
    body = doc._element.body
    cover_title = doc.paragraphs[1]
    if cover_title.style.name != "Title" or len(doc.tables[0].rows) != 4:
        raise ValueError("Expected the course report cover and its four information fields.")
    main, dash, sub = title.partition("——")
    cover_title.clear()
    paragraph_layout(cover_title, before=215, after=122, spacing=36)
    cover_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for line, size in [(main, 24), (dash + sub, 18)]:
        if not line:
            continue
        line_run = cover_title.add_run()
        if size == 18:
            line_run.add_break()
        line_run.add_text(line)
        run_style(line_run._r, heading=True, bold=size == 24, size=size)
        tracking = OxmlElement("w:spacing")
        tracking.set(qn("w:val"), "12" if size == 24 else "4")
        line_run._r.rPr.append(tracking)
    cover = doc.tables[0]
    for column, width in zip(cover.columns, (3.15, .68, 5.15)):
        column.width = Cm(width)
        for cell in column.cells:
            cell.width = Cm(width)
    # Values belong to the selected template. Personal details stay out of the script.
    for i, label in enumerate(("研究生姓名", "指导老师", "课程名称", "专业")):
        p = cover.cell(i, 0).paragraphs[0]
        p.runs[0].text = label
        for run in p.runs[1:]:
            run.text = ""
        run_style(p.runs[0]._r, size=14)
        run_style(cover.cell(i, 1).paragraphs[0].runs[0]._r, size=14)
        for run in cover.cell(i, 2).paragraphs[0].runs:
            run_style(run._r, size=14)
    cover_image = doc.paragraphs[0]._p.xpath(".//a:blip/@r:embed")[0]
    table_style = deepcopy(doc.tables[1]._tbl.tblPr)
    for node in list(body)[4:]:
        if node.tag != qn("w:sectPr"):
            body.remove(node)
    for rid, rel in list(doc.part.rels.items()):
        if rel.reltype in (RT.IMAGE, RT.HYPERLINK, RT.CUSTOM_XML) and rid != cover_image:
            doc.part.drop_rel(rid)
    package = doc.part.package
    for rid, rel in list(package.rels.items()):
        if rel.reltype.endswith(("/thumbnail", "/custom-properties", "/extended-properties")):
            del package.rels[rid]
    props = doc.core_properties
    props.title = title
    props.author = props.last_modified_by = props.comments = ""
    props.keywords = "CycleNet, ETTh1, Electricity"
    props.subject = "机器学习课程研究报告"
    props.category = props.identifier = ""
    return doc, table_style


def run_style(element, heading=False, bold=False, size=None):
    props = element.find(qn("w:rPr"))
    if props is not None:
        element.remove(props)
    props = OxmlElement("w:rPr")
    element.insert(0, props)
    fonts = OxmlElement("w:rFonts")
    fonts.set(qn("w:eastAsia"), "黑体" if heading else "宋体")
    for key in ("ascii", "hAnsi", "cs"):
        fonts.set(qn("w:" + key), "Times New Roman")
    props.append(fonts)
    if bold:
        props.append(OxmlElement("w:b"))
    size = size or (16 if heading else 12)
    for key, value in (("color", "000000"), ("sz", str(int(size * 2)))):
        child = OxmlElement("w:" + key)
        child.set(qn("w:val"), value)
        props.append(child)


def paragraph_layout(p, before=0, after=4, indent=0, spacing=20):
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.first_line_indent = Pt(indent)
    pf.line_spacing = Pt(spacing)
    pf.widow_control = True
    return pf


def add_contents(doc, layout):
    """Link the two outer heading levels and preserve the last Word pagination on rebuild."""
    cached = {}
    for p in layout.paragraphs:
        if p._p.xpath('./w:hyperlink[starts-with(@w:anchor, "Section_")]'):
            tokens = p._p.xpath('.//w:t/text()')
            if len(tokens) == 2:
                cached[tokens[0]] = tokens[1]
    first = doc.paragraphs[3]
    title = first.insert_paragraph_before()
    pf = paragraph_layout(title, after=18, spacing=28)
    pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf.page_break_before = True
    run_style(title.add_run("目　录")._r, heading=True, size=18)
    headings = [p for p in doc.paragraphs if p.style.name in ("Heading 1", "Heading 2")]
    for index, target in enumerate(headings, 1):
        anchor = f"Section_{index}"
        number = str(1000 + index)
        start = OxmlElement("w:bookmarkStart")
        start.set(qn("w:id"), number)
        start.set(qn("w:name"), anchor)
        target._p.insert(1, start)
        end = OxmlElement("w:bookmarkEnd")
        end.set(qn("w:id"), number)
        target._p.append(end)
        major = target.style.name == "Heading 1"
        row = first.insert_paragraph_before()
        pf = paragraph_layout(row, before=5 if major else 0, after=4, spacing=22)
        pf.left_indent = Pt(0 if major else 24)
        pf.tab_stops.add_tab_stop(Cm(16.25), WD_TAB_ALIGNMENT.RIGHT, WD_TAB_LEADER.DOTS)
        link = OxmlElement("w:hyperlink")
        link.set(qn("w:anchor"), anchor)
        part = target.text.startswith(("第一部分", "第二部分"))
        label = row.add_run(target.text)
        run_style(label._r, heading=major, bold=part, size=14 if major else 12)
        link.append(label._r)
        row._p.append(link)
        row.add_run().add_tab()
        for kind in ("begin", "separate", "end"):
            node = OxmlElement("w:fldChar")
            node.set(qn("w:fldCharType"), kind)
            row.add_run()._r.append(node)
            if kind == "begin":
                instruction = OxmlElement("w:instrText")
                instruction.set(qn("xml:space"), "preserve")
                instruction.text = f" PAGEREF {anchor} \\h "
                row.add_run()._r.append(instruction)
            elif kind == "separate":
                run_style(row.add_run(cached.get(target.text, "–"))._r)


def make_table(doc, source, table_style):
    headers = [cell.text for cell in source.rows[0].cells]
    widths = next(TABLE_WIDTHS[name] for name in headers if name in TABLE_WIDTHS)
    if len(widths) != len(headers):
        raise ValueError(f"Unexpected columns in {headers}")
    output = doc.add_table(rows=len(source.rows), cols=len(headers))
    output._tbl.replace(output._tbl.tblPr, deepcopy(table_style))
    for col, width in zip(output.columns, widths):
        col.width = Cm(width)
    for i, original in enumerate(source.rows):
        row = output.rows[i]
        props = row._tr.get_or_add_trPr()
        props.append(OxmlElement("w:cantSplit"))
        if i == 0:
            props.append(OxmlElement("w:tblHeader"))
        for j, (cell, data) in enumerate(zip(row.cells, original.cells)):
            cell.width = Cm(widths[j])
            cell.vertical_alignment = 1
            p = cell.paragraphs[0]
            p.style = "LabCell" if i else "LabHead"
            pf = paragraph_layout(p, after=0, spacing=18)
            pf.keep_with_next = i < len(source.rows) - 1
            numeric = headers[j] in {"参数量", "MSE", "MAE", "窗口数", "槽数", "总参数",
                                     "工作日 MSE", "周末 MSE", "总体 MSE", "总体 MAE",
                                     "原文 MSE", "本文 MSE", "本文减原文",
                                     "相对日模板的 MSE 差", "均值", "96 小时块", "168 小时块"}
            pf.alignment = WD_ALIGN_PARAGRAPH.RIGHT if numeric else WD_ALIGN_PARAGRAPH.LEFT
            run_style(p.add_run(data.text)._r, bold=(i == 0), size=11)
            if i == 0:
                borders = OxmlElement("w:tcBorders")
                rule = OxmlElement("w:bottom")
                for key, value in (("val", "single"), ("sz", "6"), ("color", "000000")):
                    rule.set(qn("w:" + key), value)
                borders.append(rule)
                cell._tc.get_or_add_tcPr().append(borders)


def superscript_citations(paragraph):
    """Raise numeric source markers, leaving the bibliography and equations intact."""
    if paragraph.style.name == "LabReferences":
        return
    for run in paragraph.runs:
        pieces = re.split(r"(\[[1-9]\d*(?:,\s*[1-9]\d*)*\])", run.text)
        if len(pieces) == 1:
            continue
        for index, text in enumerate(pieces):
            if not text:
                continue
            piece = Run(deepcopy(run._r), paragraph)
            piece.text = text
            if index % 2:
                # Word scales and raises a superscript relative to this base size.
                piece.font.size = Pt(10.5)
                piece.font.superscript = True
                # Place the small marker at the upper edge of full-height CJK text.
                offset = OxmlElement("w:position")
                offset.set(qn("w:val"), "4")
                piece._r.rPr.insert_element_before(offset, "w:sz")
            run._r.addprevious(piece._r)
        paragraph._p.remove(run._r)


def add_paragraph(doc, source, paragraph):
    value = paragraph.text.strip()
    element = paragraph._p
    images = element.xpath(".//a:blip/@r:embed")
    display = bool(element.xpath(".//m:oMathPara"))
    if images:
        p = doc.add_paragraph(style="FigureAnchor")
        pf = paragraph_layout(p, before=5, after=2)
        pf.keep_with_next = True
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.line_spacing = 1.0
        blob = source.part.related_parts[images[0]].blob
        p.add_run().add_picture(BytesIO(blob), width=Cm(15.8))
        return
    heading = paragraph.style.name in ("Heading 1", "Heading 2", "Heading 3")
    part = heading and value.startswith(("第一部分", "第二部分"))
    caption = value.startswith(("表 ", "图 ")) and bool(re.match(r"^[图表] \d+　", value))
    is_ref = bool(re.match(r"^\[\d+\] ", value))
    style = "Normal"
    if heading:
        style = paragraph.style.name
    elif caption:
        style = "LabCaption"
    elif is_ref:
        style = "LabReferences"
    p = doc.add_paragraph(style=style)
    pf = paragraph_layout(p)
    if heading:
        pf.keep_with_next = True
        pf.page_break_before = part or value in ("摘　要", "参考文献") or value.startswith("附录 A")
        pf.space_before = Pt(13 if style != "Heading 3" else 8)
        pf.space_after = Pt(8 if style != "Heading 3" else 4)
        if part:
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.line_spacing = Pt(28)
            pf.space_after = Pt(14)
    elif caption:
        pf.keep_with_next = value.startswith("表 ")
        pf.keep_together = True
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.space_before = Pt(6)
        pf.line_spacing = Pt(17)
    elif display:
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.line_spacing = 1.1
        pf.keep_together = True
        pf.space_before = Pt(3)
        if len(doc.paragraphs) > 1:
            doc.paragraphs[-2].paragraph_format.keep_with_next = True
    elif is_ref:
        pf.first_line_indent = Pt(-19)
        pf.left_indent = Pt(19)
        pf.space_after = Pt(4)
        pf.line_spacing = Pt(16)
        pf.keep_together = True
    elif value.startswith(("关键词", "注　", "代码仓库")):
        pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
        pf.keep_together = True
        pf.line_spacing = Pt(17)
    else:
        pf.first_line_indent = Pt(24)
        pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for original in element:
        if original.tag in (qn("w:pPr"), qn("w:bookmarkStart"), qn("w:bookmarkEnd")):
            continue
        item = deepcopy(original)
        if item.tag == qn("w:hyperlink"):
            url = source.part.rels[original.get(qn("r:id"))].target_ref
            item.set(qn("r:id"), doc.part.relate_to(url, RT.HYPERLINK, is_external=True))
        for run in item.iter(qn("w:r")):
            size = {"Heading 1": 16, "Heading 2": 15, "Heading 3": 13}.get(style, 12)
            if part:
                size = 18
            elif is_ref or value.startswith("注　"):
                size = 10.5
            elif value.startswith(("关键词", "代码仓库")):
                size = 11
            run_style(run, heading or caption, bold=part or caption or style == "Heading 1", size=size)
        p._p.append(item)
    superscript_citations(p)


def generate_figures(python, folder, results):
    scripts = ROOT / "scripts"
    subprocess.run([python, str(scripts / "make_figures.py"), "--results", str(results),
                    "--out", str(folder)], check=True)
    subprocess.run([python, str(scripts / "compare_templates.py"), "--etth1", str(results),
                    "--etth1-weekly", str(results / "etth1_weekly"), "--electricity", str(results / "electricity"),
                    "--out", str(folder.parent / "summary"),
                    "--figure", str(folder / "template-comparison.png")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, help="Word report with the original cover, table and styles")
    parser.add_argument("--out", type=Path, default=ROOT / "rerun" / "CycleNet-研究报告.docx")
    parser.add_argument("--plot-python", default=sys.executable, help="Python environment with plotting dependencies")
    parser.add_argument("--results", type=Path, default=ROOT / "results",
                        help="Root of a complete run for plots. Edit the Markdown tables and text separately.")
    args = parser.parse_args()
    layout = args.template or REPORT / "CycleNet-研究报告.docx"
    if not layout.exists() and args.template is None:
        layout = ROOT.parent / "01_研究报告" / "CycleNet-研究报告.docx"
    if layout.resolve() == args.out.resolve():
        raise ValueError("Use a separate output file to preserve the original cover and layout")
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise SystemExit("Install Pandoc 3.8 or later and add it to PATH.")
    parts = [(REPORT / name).read_text(encoding="utf-8").strip() for name in PARTS]
    title, parts[0] = parts[0].split("\n\n", 1)
    doc, table_style = prepare_layout(layout, title)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        generate_figures(args.plot_python, work / "figures", args.results.resolve())
        content = re.sub(r"<!-- figure: ([a-z-]+\.png) -->", r"![](figures/\1){width=15.8cm}", "\n\n".join(parts))
        (work / "body.md").write_text(content, encoding="utf-8")
        subprocess.run([pandoc, "body.md", "--from=markdown+tex_math_dollars-smart", "--to=docx",
                        "--fail-if-warnings", "-o", "body.docx"], cwd=work, check=True)
        source = Document(work / "body.docx")
        for item in source.iter_inner_content():
            if hasattr(item, "rows"):
                make_table(doc, item, table_style)
            else:
                add_paragraph(doc, source, item)
    add_contents(doc, Document(layout))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(args.out)
    print(f"Created {args.out}")


if __name__ == "__main__":
    main()
