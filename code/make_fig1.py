"""Build Fig. 1: the four rectified views of one sampling unit, labelled (a)-(d).

Panel layout is 2x2 with a thin white gutter, so the four views read as one
sampling unit rather than four unrelated crops.
"""
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "images"
FIG_DIR = ROOT / "docs" / "manuscript" / "figures"

STEM = "AD1_R01"
VIEWS = ["%s_I%d_YD.jpg" % (STEM, i) for i in (1, 2, 3, 4)]
LETTERS = "abcd"

TILE = 512
GUTTER = 10
PAD = 10

FONT = "/d/Anaconda3/envs/levit/Lib/site-packages/matplotlib/mpl-data/fonts/ttf/DejaVuSans-Bold.ttf"


def main():
    tiles = []
    for name in VIEWS:
        im = Image.open(IMG_DIR / name).convert("RGB")
        im = im.resize((TILE, TILE), Image.LANCZOS)
        tiles.append(im)

    side = 2 * TILE + GUTTER
    canvas = Image.new("RGB", (side + 2 * PAD, side + 2 * PAD), "white")
    for k, tile in enumerate(tiles):
        x = PAD + (k % 2) * (TILE + GUTTER)
        y = PAD + (k // 2) * (TILE + GUTTER)
        canvas.paste(tile, (x, y))

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(FONT, 72) if Path(FONT).exists() else ImageFont.load_default()
    for k in range(4):
        x = PAD + (k % 2) * (TILE + GUTTER) + 16
        y = PAD + (k // 2) * (TILE + GUTTER) + 14
        letter = "(%s)" % LETTERS[k]
        # A solid tag behind the letter: the canopy is bright and busy, so a
        # halo alone is not reliably legible once the figure is scaled down.
        box = draw.textbbox((x, y), letter, font=font)
        draw.rectangle([box[0] - 9, box[1] - 7, box[2] + 9, box[3] + 7], fill="white")
        draw.text((x, y), letter, font=font, fill=(15, 15, 15))

    out = FIG_DIR / "fig1_dataset.png"
    canvas.save(out, dpi=(300, 300))
    print("wrote", out, canvas.size)


if __name__ == "__main__":
    main()
