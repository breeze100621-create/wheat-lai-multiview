"""Domain-specific self-supervised pretraining (SimCLR) on the 972 canopy images.

Why: 5.12/5.32 showed the ImageNet-pretrained trunk carries a site-specific prior, so a
model trained on one site collapses on the other. Pretraining the trunk on the field
images themselves (no labels) replaces ImageNet statistics with in-domain statistics,
which is the only way to attack that prior without new annotations.

The four views of one quadrat are temporally adjacent photographs of the same canopy,
so they are used as natural positive pairs: for a region we take two *different* views
(I_a, I_b) as the positive pair, and every other region in the batch is a negative.
That is SimCLR with a data-structure prior instead of two random crops.

Output: runs/ssl_simclr/backbone.pt holding the trunk state dict in the same layout
that model._load_timm_with_local_weights produces (timm, num_classes=0), so the
supervised trainer can pick it up via the `pretrained_path` config key.
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from config import DATA_DIR, IMAGENET_MEAN, IMAGENET_STD, RUNS_DIR

VIEWS = ("I1", "I2", "I3", "I4")


class QuadratPairs(Dataset):
    """One item = (view_a, view_b) from the same region, plus its sample_id."""

    def __init__(self, csv_path, image_size=224):
        df = pd.read_csv(csv_path)
        df = df[df["sample_id"].notna()]
        image_dir = DATA_DIR / "images"
        groups = {sid: [] for sid in df["sample_id"].unique()}
        for _, row in df.iterrows():
            name = row["image"] if "image" in row else row.get("image_path")
            if "image_path" in df.columns:
                path = str(row["image_path"])
            else:
                path = str(image_dir / str(name))
            groups[row["sample_id"]].append(path)
        self.regions = [(sid, sorted(paths)) for sid, paths in groups.items() if len(paths) >= 2]
        self.ids = [sid for sid, _ in self.regions]
        self.size = image_size
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.6, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ColorJitter(0.4, 0.4, 0.4, 0.08),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

    def __len__(self):
        return len(self.regions)

    def __getitem__(self, index):
        _, paths = self.regions[index]
        a, b = random.sample(paths, 2)
        ia = self.tf(Image.open(a).convert("RGB"))
        ib = self.tf(Image.open(b).convert("RGB"))
        return ia, ib, index


class SimCLR(nn.Module):
    def __init__(self, backbone_name="efficientnet_b2", proj_dim=128):
        super().__init__()
        import timm
        self.backbone = timm.create_model(backbone_name, pretrained=True, num_classes=0)
        width = self.backbone.num_features
        self.proj = nn.Sequential(
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, proj_dim))

    def forward(self, x):
        feat = self.backbone(x)
        return F.normalize(self.proj(feat), dim=1)


def nt_xent(z1, z2, temperature):
    """Standard NT-Xent: positives are the paired halves, everything else negative."""
    n = z1.shape[0]
    z = torch.cat([z1, z2], dim=0)
    sim = z @ z.t() / temperature
    mask = torch.eye(2 * n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask, torch.finfo(sim.dtype).min)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def main():
    parser = argparse.ArgumentParser(description="SimCLR pretraining on canopy images")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out", default=str(RUNS_DIR / "ssl_simclr"))
    parser.add_argument("--smoke", action="store_true", help="one short epoch, then exit")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = QuadratPairs(DATA_DIR / "labels" / "LAI_labels.csv", args.image_size)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers, drop_last=True)
    print("regions=%d batches/epoch=%d device=%s" % (len(dataset), len(loader), device))

    model = SimCLR().to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    epochs = 1 if args.smoke else args.epochs
    steps = epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=args.lr,
                                               total_steps=max(steps, 1), pct_start=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for step, (a, b, _) in enumerate(loader):
            a, b = a.to(device, non_blocking=True), b.to(device, non_blocking=True)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                loss = nt_xent(model(a), model(b), args.temperature)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            total += float(loss.item())
            seen += 1
            if args.smoke and step >= 3:
                break
        print("epoch %03d  loss %.4f  (%.0fs)" % (epoch, total / max(seen, 1), time.time() - start),
              flush=True)

    torch.save(model.backbone.state_dict(), out_dir / "backbone.pt")
    with open(out_dir / "ssl_config.json", "w", encoding="utf-8") as fh:
        json.dump({"epochs": epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "temperature": args.temperature, "image_size": args.image_size,
                   "regions": len(dataset), "smoke": args.smoke}, fh, indent=2)
    print("saved %s" % (out_dir / "backbone.pt"))


if __name__ == "__main__":
    main()
