"""Convert the Chinese manuscript into the md-to-word input contract.

Same job as build_docx_source.py, but for manuscript_v3_zh.md: the Chinese
headings, author block, keywords line and captions map onto the Chinese style
names the engine recognises. Output goes to a `zh/` subfolder so the English
`format.txt` beside the main manuscript is not picked up by the export.
"""
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "manuscript" / "manuscript_v3_zh.md"
DST_DIR = ROOT / "docs" / "manuscript" / "zh"
DST = DST_DIR / "manuscript_v3_zh_docx.md"

FIG_IMAGES = {
    1: "fig1_dataset.png",
    2: "fig2_reliability_ceiling.png",
    3: "fig3_ensemble_scatter.png",
    4: "fig4_uncertainty.png",
}

# Two-panel figures carry their own axis lettering, so they need the full
# text width to stay legible; the four-view panel is square and does not.
FIG_WIDTH_CM = {1: 11, 2: 12, 3: 12, 4: 15.9}


def blocks(lines):
    out, cur = [], []
    for line in lines:
        if line.strip() == "":
            if cur:
                out.append(cur)
                cur = []
        else:
            cur.append(line)
    if cur:
        out.append(cur)
    return out


def join(block):
    return " ".join(x.strip() for x in block).strip()


def is_table(block):
    return all(x.lstrip().startswith("|") for x in block)


def style(name, text):
    return "%%%% %s %s" % (name, text)


def main():
    text = io.open(SRC, encoding="utf-8").read()
    lines = text.split("\n")
    out = []
    in_abstract = False
    in_figcaps = False
    captions = {}

    for blk in blocks(lines):
        first = blk[0].strip()

        if first == "---" or first.startswith(">"):
            continue

        if is_table(blk):
            out.extend(blk)
            out.append("")
            continue

        if first.startswith("# "):
            out.append(style("Title", first[2:].strip()))
            out.append("")
            continue

        if first.startswith("## "):
            title = first[3:].strip()
            if title == "摘要":
                in_abstract = True
                out.append(style("Abstract Title", "摘要"))
                out.append("")
                continue
            if title == "图注":
                # Collected here and re-inserted beside the paragraph that
                # first cites each figure, as the journal requires.
                in_abstract, in_figcaps = False, True
                continue
            in_abstract, in_figcaps = False, False
            out.append("# " + title)
            out.append("")
            continue

        if first.startswith("### "):
            out.append("## " + first[4:].strip())
            out.append("")
            continue

        body = join(blk)

        if body.startswith("**作者：**"):
            out.append(style("Author", body.replace("**作者：**", "").strip()))
        elif body.startswith("**单位：**"):
            out.append(body.replace("**单位：**", "").strip())
        elif body.startswith("**通讯作者：**"):
            out.append(body.replace("**通讯作者：**", "").strip())
        elif body.startswith("**关键词：**"):
            in_abstract = False
            out.append(style("Keywords", body.replace("**关键词：**", "").strip()))
        elif in_abstract:
            out.append(style("Abstract", body))
        elif in_figcaps and body.startswith("**图"):
            m = re.match(r"^\*\*图\s*(\d+)\*\*", body)
            if m:
                captions[int(m.group(1))] = body
        elif re.match(r"^\d{1,2}\.\s", body):
            # A bare "1. " at line start is read as an ordered-list marker and
            # the number is dropped without Word numbering; the style line
            # protects it.
            out.append(style("Body Text", body))
        elif re.match(r"^\*\*表", body):
            out.append(style("Table Caption", body))
        else:
            out.append(body)
        out.append("")

    cursor = 0
    for num in sorted(captions):
        needle = re.compile(r"(?<!\d)图\s*%d(?!\d)" % num)
        idx = next((i for i, line in enumerate(out) if needle.search(line)), None)
        if idx is None:
            raise SystemExit("图 %d is never cited in the body" % num)
        at = max(idx + 1, cursor)
        insert = [""]
        if num in FIG_IMAGES:
            insert.append("![](../figures/%s){width=%scm}" % (FIG_IMAGES[num], FIG_WIDTH_CM.get(num, 11)))
            insert.append("")
        insert.append(style("Image Caption", captions[num]))
        insert.append("")
        out[at:at] = insert
        cursor = at + len(insert)

    cleaned = []
    for line in out:
        if line.strip() == "" and cleaned and cleaned[-1].strip() == "":
            continue
        cleaned.append(line)

    DST_DIR.mkdir(parents=True, exist_ok=True)
    DST.write_text("\n".join(cleaned).rstrip() + "\n", encoding="utf-8")
    print("wrote %s (%d lines)" % (DST, len(cleaned)))


if __name__ == "__main__":
    main()
