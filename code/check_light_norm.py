"""Check whether the light-normalised images shrink the Yangduo/Anling appearance gap."""
import numpy as np
import pandas as pd
from PIL import Image

from config import DATA_DIR

RAW_DIR = DATA_DIR / "images"
NORM_DIR = (DATA_DIR.parent.parent / "wheat_LAI_project" / "canopy_images_light_normalized")
if not NORM_DIR.exists():
    NORM_DIR = DATA_DIR.parent.parent / "wheat_LAI_project" / "canopy_images_light_normalized"


def stats_for(path):
    img = Image.open(path).convert("RGB").resize((256, 256), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    total = r + g + b + 1e-6
    exg = 2 * (g / total) - (r / total) - (b / total)
    gray = a.mean(axis=2)
    return {
        "mean_r": r.mean(), "mean_g": g.mean(), "mean_b": b.mean(),
        "std_gray": gray.std(), "exg_mean": exg.mean(),
        "bright": gray.mean(), "shadow": float((gray < 0.25).mean()),
    }


labels = pd.read_csv(DATA_DIR / "labels" / "LAI_labels.csv", encoding="utf-8-sig")
print("norm dir:", NORM_DIR, "exists:", NORM_DIR.exists())
print("normalised file count:", len(list(NORM_DIR.glob('*.jpg'))) if NORM_DIR.exists() else 0)

rows = []
for record in labels.itertuples(index=False):
    raw_path = RAW_DIR / record.image
    norm_path = NORM_DIR / record.image
    if not norm_path.exists():
        continue
    s_raw = stats_for(raw_path)
    s_norm = stats_for(norm_path)
    rows.append({"location": record.location, "lai": record.LAI,
                 **{"raw_" + k: v for k, v in s_raw.items()},
                 **{"norm_" + k: v for k, v in s_norm.items()}})

df = pd.DataFrame(rows)
print("\nimages compared:", len(df))

for tag in ("raw", "norm"):
    print("\n=== %s : mean per location ===" % tag)
    cols = ["mean_r", "mean_g", "mean_b", "bright", "shadow", "exg_mean", "std_gray"]
    g = df.groupby("location")[[tag + "_" + c for c in cols]].mean()
    g.columns = cols
    print(g.round(4).to_string())
    gap = (g.loc["YD"] - g.loc["AL"]).abs()
    print("  |YD - AL| gap: " + "  ".join("%s=%.4f" % (c, gap[c]) for c in cols))
    print("  mean gap = %.4f" % gap.mean())
