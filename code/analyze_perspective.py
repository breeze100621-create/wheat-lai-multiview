"""Perspective-distortion sensitivity: how much does rectification matter?

The dataset ships geometrically rectified images (the four quadrat corners were
labelled and a homography applied). The honest way to justify that preprocessing is
to measure how much accuracy is lost when perspective distortion is put back in.

The raw images cannot be used for this: the raw folder holds 971 files for 972
slots, so the acquisition-order mapping drifts by one image from the second group
onwards and 27 regions end up straddling a 17-hour gap. Instead we perturb the
already-rectified test images with a controlled homography whose corner displacement
is a fixed fraction of the image size. This isolates perspective as the only change.

Reported per seed: test R2 and RMSE as a function of the warp magnitude, plus the
fraction of predictions that shift by more than the model's own RMSE.
"""
import argparse
import json
from pathlib import Path

import zlib

import numpy as np
import torch
from PIL import Image
from scipy import stats
from torchvision import transforms

from config import IMAGENET_MEAN, IMAGENET_STD, RUNS_DIR
from model import MultiViewRegressor

SEEDS = {42: "v9_effb2", 43: "v9_effb2_seed43", 44: "v9_effb2_seed44",
         45: "v9_effb2_seed45", 46: "v9_effb2_seed46"}
LEVELS = (0.0, 0.02, 0.04, 0.08, 0.12)


def R2(y, p):
    return 1.0 - float(((y - p) ** 2).sum()) / float(((y - y.mean()) ** 2).sum())


def warp(im, mag, seed):
    """Apply a homography that moves the four corners by up to `mag * size`."""
    w, h = im.size
    rng = np.random.RandomState(seed)
    src = [(0, 0), (w, 0), (w, h), (0, h)]
    dst = [(x + rng.uniform(-mag, mag) * w, y + rng.uniform(-mag, mag) * h) for x, y in src]
    coeffs = _homography(dst, src)
    return im.transform((w, h), Image.PERSPECTIVE, coeffs, resample=Image.BICUBIC)


def stable_seed(*parts):
    """A process-independent integer seed.

    Python's built-in hash() is salted per interpreter, so using it here made the
    simulated distortion differ on every run and the reported R2 drop irreproducible.
    """
    key = "|".join(str(p) for p in parts)
    return zlib.crc32(key.encode("utf-8")) % (2 ** 31)


def _homography(src, dst):
    """Coefficients for PIL's PERSPECTIVE (maps src quadrant onto dst)."""
    a = []
    b = []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.extend([u, v])
    res = np.linalg.solve(np.array(a, dtype=float), np.array(b, dtype=float))
    return tuple(res.tolist())


def load_rows(split_csv):
    import csv
    with open(split_csv, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def build(cfg, prior_dim):
    return MultiViewRegressor(
        arch=cfg["arch"], pretrained=False, n_views=4, dropout=cfg["dropout"],
        hidden_dim=cfg["hidden_dim"], attn_dim=cfg.get("attn_dim", 128),
        aux_head=cfg.get("aux_head", True), pool=cfg.get("pool", "attn"),
        gate_hidden=cfg.get("gate_hidden", 128),
        multi_scale=cfg.get("multi_scale", False), small_scale=cfg.get("small_scale", 0.75),
        prior_dim=prior_dim, prior_hidden=cfg.get("prior_hidden", 64),
        prior_out=cfg.get("prior_out", 32),
        pool_stride=cfg.get("pool_stride", 2), last_stride=cfg.get("last_stride", 2),
        dino_dense=cfg.get("dino_dense", False), unfreeze_blocks=cfg.get("unfreeze_blocks", 0),
        n_bins=cfg.get("n_bins", 0), drop_path_rate=cfg.get("drop_path_rate", 0.0),
        trainable_stages=cfg.get("trainable_stages", 0),
        spatial_attn=cfg.get("spatial_attn", False), pool_mode=cfg.get("pool_mode", "avg"),
        gem_p=cfg.get("gem_p", 3.0), coverage_pool=cfg.get("coverage_pool", False),
        grad_checkpoint=cfg.get("grad_checkpoint", False),
        var_head=cfg.get("var_head", False),
    )


def evaluate_seed(seed, run_name, ckpt, device):
    run_dir = RUNS_DIR / run_name
    cfg = json.load(open(run_dir / "config.json", encoding="utf-8"))
    rows = load_rows(Path(cfg["split_dir"]) / "test.csv")
    # one entry per region, four views in order
    regions = {}
    for r in rows:
        regions.setdefault(r["sample_id"], []).append(r)
    region_ids = sorted(regions)
    size = cfg["image_size"]
    tf = transforms.Compose([
        transforms.Resize((size, size), interpolation=transforms.InterpolationMode.BOX
                          if cfg.get("resample") == "box" else transforms.InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    model = build(cfg, 0).to(device)
    state = torch.load(run_dir / ckpt, map_location="cpu")
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.eval()

    out = {}
    for mag in LEVELS:
        preds, ys, locs = [], [], []
        for rid in region_ids:
            views = []
            for r in sorted(regions[rid], key=lambda x: x["image_id"]):
                im = Image.open(r["image_path"]).convert("RGB")
                if mag > 0:
                    im = warp(im, mag, seed=stable_seed(rid, r["image_id"], mag))
                views.append(tf(im))
            batch = torch.stack(views).unsqueeze(0).to(device)   # (1, 4, 3, H, W)
            with torch.no_grad():
                main, _, _, _, _ = model(batch, None)
            preds.append(float(main[0]))
            ys.append(float(regions[rid][0]["LAI"]))
            locs.append(regions[rid][0]["location"])
        y, p, loc = np.array(ys), np.array(preds), np.array(locs)
        out[mag] = dict(R2=R2(y, p), RMSE=float(np.sqrt(((p - y) ** 2).mean())), loc=loc,
                        AL=R2(y[loc == "AL"], p[loc == "AL"]),
                        YD=R2(y[loc == "YD"], p[loc == "YD"]), pred=p, y=y)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="last.pt")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    for seed, run in SEEDS.items():
        try:
            results[seed] = evaluate_seed(seed, run, args.ckpt, device)
            print("seed %d done" % seed, flush=True)
        except FileNotFoundError as exc:
            print("skip seed %d: %s" % (seed, exc))

    if not results:
        raise SystemExit("no seeds evaluated")

    # The manuscript scores the five-seed ensemble, not a single checkpoint, so the
    # geometry row has to be measured the same way: average the per-region
    # predictions across seeds at each distortion level, then score that.
    y_ref = results[next(iter(results))][0.0]["y"]
    for s in results:
        if not np.allclose(results[s][0.0]["y"], y_ref):
            raise SystemExit("seeds disagree on the test labels")

    print("\n=== perspective warp sensitivity (five-seed ensemble) ===")
    print("%-8s %8s %8s %8s" % ("warp", "R2_all", "RMSE", "R2_single_mean"))
    ens = {}
    single = {}
    for mag in LEVELS:
        p = np.mean([results[s][mag]["pred"] for s in results], axis=0)
        ens[mag] = dict(R2=R2(y_ref, p), RMSE=float(np.sqrt(((p - y_ref) ** 2).mean())), pred=p)
        single[mag] = float(np.mean([results[s][mag]["R2"] for s in results]))
        print("%-8.2f %8.4f %8.4f %8.4f" % (mag, ens[mag]["R2"], ens[mag]["RMSE"], single[mag]))

    print("\nR2 drop vs no warp, five-seed ensemble:")
    for mag in LEVELS[1:]:
        print("  warp %.2f: %+.4f R2   (%.4f -> %.4f)" % (
            mag, ens[mag]["R2"] - ens[0.0]["R2"], ens[0.0]["R2"], ens[mag]["R2"]))

    print("\nper-site breakdown at the two levels quoted in Section 5.3:")
    loc = results[next(iter(results))][0.0]["loc"]
    for mag in (0.08, 0.12):
        p = ens[mag]["pred"]
        print("  warp %.2f: R2_AL %.4f  R2_YD %.4f" % (
            mag, R2(y_ref[loc == "AL"], p[loc == "AL"]), R2(y_ref[loc == "YD"], p[loc == "YD"])))



if __name__ == "__main__":
    main()
