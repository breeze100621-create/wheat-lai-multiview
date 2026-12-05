"""Convert the project's markdown reports into .docx.

Only the subset of markdown used by docs/*.md is supported:
  #/##/### headings, paragraphs, **bold**, `code`, - bullets, 1. numbered items,
  > blockquotes, ``` fenced blocks, ![alt](path) images and pipe tables.
"""
import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BODY_FONT = "宋体"
CODE_FONT = "Consolas"
BOLD_RE = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def set_east_asian(run, font_name):
    run.font.name = font_name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.insert(0, rFonts)
    rFonts.set(qn("w:eastAsia"), font_name)
    rFonts.set(qn("w:ascii"), font_name)
    rFonts.set(qn("w:hAnsi"), font_name)


def add_runs(paragraph, text, size=Pt(10.5), base_bold=False, color=None):
    for chunk in BOLD_RE.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(chunk[2:-2])
            run.bold = True
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            set_east_asian(run, CODE_FONT)
            run.font.size = Pt(9.5)
            run.font.color.rgb = RGBColor(0xB0, 0x30, 0x60)
            continue
        else:
            run = paragraph.add_run(chunk)
            run.bold = base_bold
        run.font.size = size
        set_east_asian(run, BODY_FONT)
        if color is not None:
            run.font.color.rgb = color


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, cell_text in enumerate(header):
        cell = table.rows[0].cells[i]
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        add_runs(paragraph, cell_text, size=Pt(9.5), base_bold=True)
    for row in body:
        cells = table.add_row().cells
        for i in range(len(header)):
            text = row[i] if i < len(row) else ""
            cells[i].text = ""
            add_runs(cells[i].paragraphs[0], text, size=Pt(9.5))
    doc.add_paragraph()


def split_row(line):
    line = line.strip()
    if line.startswith("|"):
        line = line[1:]
    if line.endswith("|"):
        line = line[:-1]
    return [cell.strip() for cell in line.split("|")]


def is_separator(line):
    stripped = line.strip()
    if not stripped.startswith("|"):
        return False
    return bool(re.fullmatch(r"\|[\s:\-|]+\|?", stripped))


def convert(md_path, docx_path):
    md_path = Path(md_path)
    lines = md_path.read_text(encoding="utf-8").splitlines()
    doc = Document()

    style = doc.styles["Normal"]
    style.font.name = BODY_FONT
    style.font.size = Pt(10.5)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)

    for section in doc.sections:
        section.left_margin = Cm(2.4)
        section.right_margin = Cm(2.4)
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)

    index = 0
    in_code = False
    code_buffer = []
    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Cm(0.4)
                paragraph.paragraph_format.line_spacing = 1.15
                run = paragraph.add_run("\n".join(code_buffer))
                set_east_asian(run, CODE_FONT)
                run.font.size = Pt(9)
                code_buffer = []
                in_code = False
            else:
                in_code = True
            index += 1
            continue
        if in_code:
            code_buffer.append(line)
            index += 1
            continue

        if not stripped:
            index += 1
            continue

        if stripped in ("---", "***", "___"):
            index += 1
            continue

        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            text = stripped[level:].strip()
            if level == 1:
                heading = doc.add_heading(level=0)
                heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
                add_runs(heading, text, size=Pt(18), base_bold=True)
            else:
                heading = doc.add_heading(level=min(level - 1, 4))
                add_runs(heading, text, size=Pt(14) if level == 2 else Pt(12), base_bold=True)
            index += 1
            continue

        if stripped.startswith("!["):
            match = re.search(r"!\[([^\]]*)\]\(([^)]+)\)", stripped)
            if match:
                alt, rel = match.group(1), match.group(2)
                image_path = (md_path.parent / rel).resolve()
                if image_path.exists():
                    doc.add_picture(str(image_path), width=Cm(15.5))
                    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
                    caption = doc.add_paragraph()
                    caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    add_runs(caption, alt, size=Pt(9))
            index += 1
            continue

        if stripped.startswith("|") and index + 1 < len(lines) and is_separator(lines[index + 1]):
            rows = [split_row(stripped)]
            index += 2
            while index < len(lines) and lines[index].strip().startswith("|"):
                rows.append(split_row(lines[index]))
                index += 1
            add_table(doc, rows)
            continue

        if stripped.startswith(">"):
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.6)
            add_runs(paragraph, stripped.lstrip(">").strip(), size=Pt(10),
                     color=RGBColor(0x55, 0x55, 0x55))
            index += 1
            continue

        if re.match(r"^[-*]\s+", stripped):
            paragraph = doc.add_paragraph(style="List Bullet")
            add_runs(paragraph, re.sub(r"^[-*]\s+", "", stripped))
            index += 1
            continue

        if re.match(r"^\d+\.\s+", stripped):
            # Write the number as literal text: Word's "List Number" style keeps
            # counting across separate lists in the same document.
            paragraph = doc.add_paragraph()
            paragraph.paragraph_format.left_indent = Cm(0.74)
            paragraph.paragraph_format.first_line_indent = Cm(-0.74)
            marker = re.match(r"^(\d+)\.\s+", stripped).group(1)
            add_runs(paragraph, "%s. " % marker + re.sub(r"^\d+\.\s+", "", stripped))
            index += 1
            continue

        paragraph = doc.add_paragraph()
        paragraph.paragraph_format.first_line_indent = Cm(0.74)
        paragraph.paragraph_format.space_after = Pt(4)
        add_runs(paragraph, stripped)
        index += 1

    doc.save(docx_path)
    print("saved: %s" % docx_path)


def main():
    parser = argparse.ArgumentParser(description="Convert a project markdown report to docx")
    parser.add_argument("markdown")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    md_path = Path(args.markdown)
    out_path = Path(args.out) if args.out else md_path.with_suffix(".docx")
    convert(md_path, out_path)


if __name__ == "__main__":
    main()
