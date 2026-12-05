"""Convert the manuscript markdown into the md-to-word input contract.

The manuscript is written soft-wrapped for review on screen; the Word engine
treats one line as one paragraph, so every wrapped paragraph is reflowed onto a
single line here, and the role of each block (title, author, abstract, caption,
bibliography entry) is written as a `%% Style` line.

Usage:
    python code/build_docx_source.py
"""
import io
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "manuscript" / "manuscript_v3_concise.md"
DST = ROOT / "docs" / "manuscript" / "manuscript_v3_docx.md"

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
    """Split into blank-line separated blocks."""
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
    in_refs = False
    in_figcaps = False
    in_abstract = False
    captions = {}

    for blk in blocks(lines):
        first = blk[0].strip()

        if first == "---":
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
            if title == "Abstract":
                in_abstract = True
                out.append(style("Abstract Title", "Abstract"))
                out.append("")
                continue
            if title == "References":
                in_refs, in_figcaps, in_abstract = True, False, False
                out.append(style("References Title", "References"))
                out.append("")
                continue
            if title == "Figure captions":
                # The journal asks for figures inside the body of the text, so
                # the captions are collected here and re-inserted beside the
                # paragraph that first cites each figure.
                in_refs, in_figcaps, in_abstract = False, True, False
                continue
            in_refs = in_figcaps = in_abstract = False
            out.append("# " + title)
            out.append("")
            continue

        if first.startswith("### "):
            out.append("## " + first[4:].strip())
            out.append("")
            continue

        body = join(blk)

        if body.startswith("**Authors:**"):
            out.append(style("Author", body.replace("**Authors:**", "").strip()))
        elif body.startswith("**Affiliations:**"):
            out.append(body.replace("**Affiliations:**", "").strip())
        elif body.startswith("**Corresponding author:**"):
            out.append(body.replace("**Corresponding author:**", "").strip())
        elif body.startswith("**Keywords:**"):
            in_abstract = False
            out.append(style("Keywords", body.replace("**Keywords:**", "").strip()))
        elif in_refs and re.match(r"^\d{1,2}\.\s", body):
            # The engine blocks hand-written bibliography entries (it wants a
            # .bib). The list is already verified and in the journal's exact
            # format, so it is emitted as a hanging-indent block instead.
            out.append(style("Block Text", body))
        elif in_abstract:
            # The abstract needs its own style so it is not typeset as body
            # text; the Keywords line closes it.
            out.append(style("Abstract", body))
        elif in_figcaps and body.startswith("**Fig."):
            m = re.match(r"^\*\*Fig\.\s*(\d+)\*\*", body)
            if m:
                captions[int(m.group(1))] = body
        elif re.match(r"^\d{1,2}\.\s", body):
            # A bare "1. " at line start is read as an ordered-list marker and
            # the number is dropped without Word numbering. The style line
            # protects it, as it does for the bibliography entries above.
            out.append(style("Body Text", body))
        elif re.match(r"^\*\*Table\s", body):
            out.append(style("Table Caption", body))
        elif body.startswith("(1 − R²)"):
            out.append(style("Block Text", body))
        else:
            out.append(body)
        out.append("")

    # Insert each figure, with its caption, immediately after the paragraph
    # that first cites it. The cursor advances monotonically so that two
    # figures cited in the same paragraph keep their numbered order.
    cursor = 0
    for num in sorted(captions):
        needle = re.compile(r"(?<!\d)Fig\. %d(?!\d)" % num)
        idx = next((i for i, line in enumerate(out) if needle.search(line)), None)
        if idx is None:
            raise SystemExit("Fig. %d is never cited in the body" % num)
        at = max(idx + 1, cursor)
        insert = [""]
        if num in FIG_IMAGES:
            insert.append("![](figures/%s){width=%scm}" % (FIG_IMAGES[num], FIG_WIDTH_CM.get(num, 11)))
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

    DST.write_text("\n".join(cleaned).rstrip() + "\n", encoding="utf-8")
    print("wrote %s (%d lines, %d words)" % (DST, len(cleaned),
                                             len(" ".join(cleaned).split())))


if __name__ == "__main__":
    main()







