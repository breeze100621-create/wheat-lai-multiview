"""Audit: does every decimal in the manuscripts appear in a script output?

PowerShell redirection writes UTF-16LE; the scripts' own files are UTF-8, so the
decoder is chosen on the BOM.
"""
import io
import re
from pathlib import Path

ROOT = Path(r"E:\wheat_LAI\wheat_LAI_v2")
OUT = ROOT / "audit_out"


def slurp(p):
    raw = p.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    return raw.decode("utf-8", errors="replace")


corpus = [slurp(p) for p in sorted(OUT.glob("new_*.txt"))]
for p in sorted((ROOT / "results").glob("*")):
    if p.suffix in (".json", ".csv"):
        corpus.append(slurp(p))
corpus = "\n".join(corpus)


def numbers(s):
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"arXiv:\S+", " ", s)
    return set(m.group(0) for m in re.finditer(r"\d+\.\d{3,}", s))


def variants(v):
    out = {v}
    try:
        f = float(v)
    except ValueError:
        return out
    for fmt in ("%.3f", "%.4f", "%+.3f", "%+.4f"):
        out.add(fmt % f)
        out.add((fmt % f).lstrip("0"))
    return out


report = io.open(OUT / "verify_numbers.txt", "w", encoding="utf-8")
for name in ("manuscript_v3_concise.md", "manuscript_v3_zh.md", "supplementary_v3.md"):
    text = slurp(ROOT / "docs" / "manuscript" / name)
    nums = numbers(text)
    missing = sorted((v for v in nums if not any(c in corpus for c in variants(v))), key=float)
    report.write("\n%s: %d decimals, %d without a script source\n" % (name, len(nums), len(missing)))
    for v in missing:
        i = text.find(v)
        report.write("  %-9s ... %s ...\n"
                     % (v, text[max(0, i - 80):i + len(v) + 50].replace("\n", " ")))
report.close()
print("written")
