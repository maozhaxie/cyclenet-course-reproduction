"""Build the editable Chinese report. Run after generating its figures."""
from pathlib import Path
import shutil
import subprocess
import tempfile

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report"
BODY_FONT = "宋体"
HEAD_FONT = "黑体"


def font(style, family, size, bold=False, color="202020"):
    style.font.name = "Times New Roman"
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor.from_string(color)
    fonts = style.element.get_or_add_rPr().rFonts
    fonts.set(qn("w:eastAsia"), family)
    for name in ("eastAsiaTheme", "asciiTheme", "hAnsiTheme"):
        fonts.attrib.pop(qn("w:" + name), None)


def header_band(cell):
    props = cell._tc.get_or_add_tcPr()
    shade = OxmlElement("w:shd")
    shade.set(qn("w:fill"), "E9EEF1")
    props.append(shade)


def layout(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21), Cm(29.7)
    sec.left_margin, sec.right_margin = Cm(2.45), Cm(2.25)
    sec.top_margin, sec.bottom_margin = Cm(2.2), Cm(2.05)
    sec.footer_distance = Cm(0.9)
    normal = doc.styles["Normal"]
    font(normal, BODY_FONT, 11)
    for sty in list(doc.styles):
        if sty.type != WD_STYLE_TYPE.PARAGRAPH:
            continue
        name = sty.name
        if name in ("Normal", "Body Text", "First Paragraph", "Compact"):
            font(sty, BODY_FONT, 11)
            pf = sty.paragraph_format
            pf.line_spacing, pf.space_after = 1.24, Pt(4)
            pf.widow_control = True
            pf.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        elif name.startswith("Heading "):
            level = int(name.split()[-1])
            font(sty, HEAD_FONT, 16 if level == 1 else 12, True)
            pf = sty.paragraph_format
            pf.space_before, pf.space_after = Pt(13 if level == 1 else 8), Pt(4)
            pf.keep_with_next = True
        elif name in ("Caption", "Image Caption", "Table Caption"):
            font(sty, BODY_FONT, 9, color="374957")
            sty.paragraph_format.space_after = Pt(4)
    references = False
    for p in doc.paragraphs:
        pf = p.paragraph_format
        if p.text == "参考文献":
            references = True
        elif references:
            pf.line_spacing, pf.space_after = 1.05, Pt(3)
            pf.keep_together = True
            for r in p.runs:
                r.font.size = Pt(9.5)
        elif p.text.startswith("CycleNet 的周期残差预测"):
            p.style = doc.styles["Title"]
            font(p.style, HEAD_FONT, 23, True, "161F24")
            pf.space_before, pf.space_after = Pt(1), Pt(6)
            pf.keep_with_next = True
            for target in (p.style.element, p._p):
                for border in target.xpath(".//w:pBdr"):
                    border.getparent().remove(border)
        elif p.text.startswith("机器学习课程研究报告"):
            pf.space_after = Pt(12)
            pf.keep_with_next = True
            for r in p.runs:
                r.font.size = Pt(10)
                r.font.color.rgb = RGBColor.from_string("42576A")
        elif p._p.xpath(".//m:oMathPara") or (p._p.xpath(".//m:oMath") and not p.text.strip()):
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.line_spacing, pf.space_before, pf.space_after = 1.0, Pt(3), Pt(4)
            pf.keep_together = True
        elif p._p.xpath(".//w:drawing"):
            pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
            pf.keep_with_next = True
        elif p.text.startswith(("图 ", "表 ")):
            pf.keep_with_next = p.text.startswith("表 ")
            pf.keep_together = True
            pf.space_after = Pt(4)
            for r in p.runs:
                r.font.size = Pt(9.5)
    for table in doc.tables:
        columns_cm = {
            "预测步数": [2.7, 3.4, 3.4, 3.4, 3.4],
            "用途": [2.2, 3.6, 2.1, 5.7, 2.7],
            "模型": [6.4, 2.1, 3.9, 3.9] if len(table.columns) == 4 else [7.7, 4.3, 4.3],
            "比较": [5.0, 2.5, 4.4, 4.4],
            "数据集": [3.0, 3.4, 2.6, 3.7, 3.6],
        }[table.cell(0, 0).text.strip()]
        table.autofit = False
        for column, width in zip(table.columns, columns_cm):
            column.width = Cm(width)
            for cell in column.cells:
                cell.width = Cm(width)
        borders = OxmlElement("w:tblBorders")
        for edge in ("top", "bottom", "insideH"):
            line = OxmlElement("w:" + edge)
            for name, val in (("val", "single"), ("sz", "4"), ("color", "CDD6DB")):
                line.set(qn("w:" + name), val)
            borders.append(line)
        table._tbl.tblPr.append(borders)
        for i, row in enumerate(table.rows):
            trpr = row._tr.get_or_add_trPr()
            trpr.append(OxmlElement("w:cantSplit"))
            if i == 0:
                trpr.append(OxmlElement("w:tblHeader"))
            for cell in row.cells:
                if i == 0:
                    header_band(cell)
                for p in cell.paragraphs:
                    pf = p.paragraph_format
                    pf.space_before, pf.space_after, pf.line_spacing = Pt(2), Pt(2), 1.08
                    pf.keep_with_next = i < len(table.rows) - 1
                    for r in p.runs:
                        r.font.size = Pt(9)
                        if i == 0:
                            r.bold = True
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("CycleNet  研究与复现     ·     ").font.size = Pt(9)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    footer._p.append(field)
    doc.core_properties.title = "CycleNet 的周期残差预测与日历分组实验"
    doc.core_properties.author = ""
    doc.core_properties.last_modified_by = ""


def main():
    pandoc = shutil.which("pandoc")
    if not pandoc:
        raise SystemExit("Install Pandoc 3.8 or later and add it to PATH.")
    parts = ["front.md", "theory.md", "experiments.md", "calendar.md", "references.md"]
    content = "\n\n".join((REPORT / part).read_text(encoding="utf-8").strip() for part in parts)
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "report.md"
        intermediate = Path(tmp) / "report.docx"
        source.write_text(content, encoding="utf-8")
        subprocess.run([pandoc, str(source), "--from=markdown+tex_math_dollars",
                        "--to=docx", "--fail-if-warnings", "-o", str(intermediate)],
                       cwd=ROOT, check=True)
        doc = Document(intermediate)
        layout(doc)
        doc.save(REPORT / "CycleNet-研究报告.docx")


if __name__ == "__main__":
    main()
