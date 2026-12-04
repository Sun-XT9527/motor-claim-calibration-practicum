"""Render the editable paper from the checked text and result tables."""

import csv
import re
from pathlib import Path

from docx import Document
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
AUTHOR = ""
SUBMISSION_ID = f"__{AUTHOR}"
OUT = ROOT / "交付" / SUBMISSION_ID
STEM = "少量校准样本下的车险年度出险概率估计"
MODEL_NAMES = {"Logistic": "逻辑回归", "XGBoost": "XGBoost", "LightGBM": "LightGBM", "TabPFN": "TabPFN"}


def add_text(doc, text, style=None, label=""):
    paragraph = doc.add_paragraph(style=style)
    if label:
        paragraph.add_run(label + "  ").bold = True
    for word in re.split(r"(\[\d+\])", text):
        if not word:
            continue
        run = paragraph.add_run(word)
        if re.fullmatch(r"\[\d+\]", word):
            run.font.superscript = True
    return paragraph


def border(parent, edge, width):
    line = OxmlElement("w:" + edge)
    line.set(qn("w:val"), "single" if width else "nil")
    if width:
        line.set(qn("w:sz"), str(width))
        line.set(qn("w:color"), "000000")
    parent.append(line)


def table(doc, title, headings, rows, widths, *, note=None):
    doc.add_paragraph(title, "Table Caption")
    if note:
        note_paragraph = add_text(doc, note, "Front Matter")
        note_paragraph.paragraph_format.keep_with_next = True
    tbl = doc.add_table(rows=1, cols=len(headings))
    tbl.autofit = False
    for column, width in zip(tbl.columns, widths):
        column.width = Mm(width)
    lines = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom", "left", "right", "insideH", "insideV"):
        border(lines, edge, 8 if edge in ("top", "bottom") else 0)
    tbl._tbl.tblPr.append(lines)
    tbl.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for i, values in enumerate((headings, *rows)):
        row = tbl.rows[0] if i == 0 else tbl.add_row()
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell, width, value in zip(row.cells, widths, values):
            cell.width = Mm(width)
            p = cell.paragraphs[0]
            p.style = "Table Text"
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.keep_with_next = i < len(rows)
            run = p.add_run(str(value))
            run.font.size = Pt(9.5)
            run.bold = i == 0
            if i == 0:
                p.paragraph_format.keep_with_next = True
                cell_border = OxmlElement("w:tcBorders")
                border(cell_border, "bottom", 6)
                cell._tc.get_or_add_tcPr().append(cell_border)
    return tbl


def load_rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def add_results_table(doc):
    rows = load_rows("summary.csv")
    values = {(r["model"], int(r["size"]), r["method"]): r for r in rows}
    pairs = load_rows("paired.csv")
    output = []
    for name, display in MODEL_NAMES.items():
        for n in (150, 375, 750):
            points = [values[name, n, method] for method in ("raw", "logistic", "shrinkage")]
            delta = [float(r["shrink_minus_logistic"]) for r in pairs if r["model"] == name and int(r["size"]) == n]
            output.append(
                (display, n, *(f'{float(r["brier_mean"]):.6f}' for r in points),
                 f"{sum(delta) / len(delta) * 1e4:+.2f}", f"{sum(x < 0.0 for x in delta)}/5")
            )
    table(
        doc, "表 2　固定测试集 Brier 分数与收缩校准配对结果",
        ("模型", "校准数", "原始概率", "常规校准", "收缩校准", "配对差 × 10⁴", "改善轮数"),
        output, (25, 15, 23, 23, 23, 29, 22),
        note="表注　前三个分数均为五轮均值。配对差为收缩校准减常规校准，负值表示收缩后误差较小。",
    )


def add_secondary_table(doc):
    rows = load_rows("summary.csv")
    output = []
    for name, label in MODEL_NAMES.items():
        for method, translation in (("raw", "原始"), ("logistic", "常规"), ("shrinkage", "收缩")):
            row = next(r for r in rows if r["model"] == name and int(r["size"]) == 150 and r["method"] == method)
            output.append((
                label, translation,
                f'{float(row["brier_std"]):.6f}', f'{float(row["log_loss_mean"]):.5f}',
                f'{float(row["calibration_bias_mean"]) * 100:+.3f}',
                f'{float(row["roc_auc_mean"]):.4f}', f'{float(row["average_precision_mean"]):.4f}',
            ))
    table(
        doc, "表 3　150 份校准样本的波动与补充指标",
        ("模型", "处理", "Brier 标准差", "对数损失", "偏差/百分点", "ROC-AUC", "平均精确率"),
        output, (24, 15, 26, 22, 30, 20, 23),
    )


def add_repeated_cv_table(doc):
    path = ROOT / "results_repeated_cv" / "summary.csv"
    with path.open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    groups = {(r["model"], int(r["size"])): r for r in records}
    output = []
    for model, label in MODEL_NAMES.items():
        for size in (150, 375, 750):
            row = groups[model, size]
            cells = [label, size]
            for method in ("logistic", "raw"):
                key = f"shrink_minus_{method}"
                cells.extend((f'{float(row[key + "_mean"]) * 1e4:+.2f}',
                              f'{float(row[key + "_std"]) * 1e4:.2f}',
                              f'{int(row[key + "_wins"])}/25'))
            output.append(cells)
    table(
        doc, "表 4　更换测试保单后收缩校准的逐折配对结果",
        ("模型", "校准数", "对常规\n均差", "标准差", "改善折数", "对原始\n均差", "标准差", "改善折数"),
        output, (24, 16, 21, 18, 22, 21, 17, 21),
        note="表注　以同折收缩校准的 Brier 分数减去对照分数。均差和折间样本标准差均以 10⁻⁴ 为单位。差值小于零计为改善。",
    )


def place_figure(doc, filename, caption, width=142):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.first_line_indent = Pt(0)
    p.add_run().add_picture(str(RESULTS / "figures" / filename), width=Mm(width))
    doc.add_paragraph(caption, "Figure Caption")


def main():
    body = (ROOT / "论文正文.md").read_text(encoding="utf-8")
    body_section = body.split("# 1 引言", 1)[1].split("# 参考文献", 1)[0]
    n_chars = len(re.findall(r"[\u4e00-\u9fff]", body_section))
    if "{{" in body or n_chars < 6000:
        raise ValueError(f"Manuscript has unresolved fields or only {n_chars} body CJK characters.")
    doc = Document(ROOT / "论文写作模板.docx")
    doc._body.clear_content()
    doc.core_properties.author = AUTHOR
    doc.core_properties.last_modified_by = ""
    doc.core_properties.title = STEM
    eq = doc.styles.add_style("Display Equation", WD_STYLE_TYPE.PARAGRAPH)
    eq.base_style = doc.styles["Normal"]
    eq.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    eq.paragraph_format.first_line_indent = Pt(0)
    refs = doc.styles["Reference Text"]
    refs.font.size = Pt(11)
    refs.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    refs.paragraph_format.line_spacing = 1.2
    refs.paragraph_format.space_after = Pt(3)
    refs.paragraph_format.keep_together = True
    macros = {
        "!TABLE_SPLITS": lambda: table(
            doc, "表 1　每轮训练、校准和固定测试数据",
            ("用途", "记录数", "出险数", "出险比例"),
            (("训练", "3,000", 200, "6.667%"),
             ("校准 A", 150, 10, "6.667%"),
             ("校准 B", 375, 25, "6.667%"),
             ("校准 C", 750, 50, "6.667%"),
             ("固定测试", "10,000", 667, "6.670%")),
            (55, 35, 35, 35),
        ),
        "!TABLE_RESULTS": lambda: add_results_table(doc),
        "!TABLE_SECONDARY": lambda: add_secondary_table(doc),
        "!TABLE_REPEATED_CV": lambda: add_repeated_cv_table(doc),
        "!FIGURE_DELTA": lambda: place_figure(
            doc, "brier_delta.png", "图 1　各校准样本量下收缩校准减常规校准的配对 Brier 差"
        ),
        "!FIGURE_RELIABILITY": lambda: place_figure(
            doc, "reliability_seed41.png", "图 2　种子 41、150 份校准样本时的模型可靠性曲线"
        ),
    }
    references = False
    for line_no, line in enumerate(body.splitlines()):
        if not line.strip():
            continue
        if line_no == 0:
            doc.add_paragraph(line.removeprefix("# "), "Title")
        elif line.startswith("!EN_TITLE "):
            doc.add_paragraph(line.removeprefix("!EN_TITLE "), "English Title")
            author = doc.add_paragraph(SUBMISSION_ID.replace("_", "　"), "Front Matter")
            author.alignment = WD_ALIGN_PARAGRAPH.CENTER
            author.paragraph_format.first_line_indent = Pt(0)
        elif line.startswith("!ABSTRACT "):
            add_text(doc, line.removeprefix("!ABSTRACT "), "Front Matter", "摘要")
        elif line.startswith("!KEYWORDS "):
            add_text(doc, line.removeprefix("!KEYWORDS "), "Front Matter", "关键词")
        elif line.startswith("!ABSTRACT_EN "):
            add_text(doc, line.removeprefix("!ABSTRACT_EN "), "Front Matter", "Abstract")
        elif line.startswith("!KEYWORDS_EN "):
            add_text(doc, line.removeprefix("!KEYWORDS_EN "), "Front Matter", "Keywords")
        elif line.startswith("!EQUATION "):
            doc.add_paragraph(line.removeprefix("!EQUATION "), "Display Equation")
        elif line in macros:
            macros[line]()
        elif line.startswith("# "):
            references = line == "# 参考文献"
            heading = doc.add_heading(line[2:], 1)
            if line.startswith("# 附录 "):
                heading.paragraph_format.page_break_before = True
        elif line.startswith("## "):
            doc.add_heading(line[3:], 2)
        elif references:
            doc.add_paragraph(line, "Reference Text")
        else:
            add_text(doc, line)
    OUT.mkdir(parents=True, exist_ok=True)
    doc.save(OUT / f"{SUBMISSION_ID}_{STEM}.docx")
    print(f"Body CJK characters (excluding abstract, references and appendix): {n_chars}")


if __name__ == "__main__":
    main()
