#!/usr/bin/env python3
"""
Train and evaluate the DeepLabV3-ResNet50 building segmentation model.

    # train (80/20 image split, 10% of training images held out for model selection)
    python train_deeplabv3.py train --images path/to/images --labels annotations.json --out runs/v1

    # evaluate an existing checkpoint on the saved test split
    python train_deeplabv3.py evaluate --images path/to/images --labels annotations.json --out runs/v1

Labels can be either
  * a COCO JSON file (CVAT: Export dataset -> "COCO 1.0"), polygons only, or
  * a folder of this repo's per-image JSON files ({"image_path": ..., "annotations":
    [{"type": "polygon", "raw_points": [[x, y], ...]}, ...]}).
Every building in a labelled image must be outlined: unlabelled buildings count
as background and make the scores wrong.

Outputs in --out:
  split.json            which images were used for training, validation and testing
  building_deeplabv3.pth  best checkpoint (copy to data/models/ for the web app)
  history.csv           loss per epoch
  metrics.json          pixel IoU, precision, recall, F1 on the test images, before and
                        after post-processing, overall and for dense images
  per_image.csv         the same metrics per test image
"""
import argparse
import csv
import json
import math
import os
import random
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # backend/buildingExtractor
import segmentation_core as core  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        try:
            import rasterio
            with rasterio.open(path) as src:
                return core.to_rgb_uint8(src.read([1, 2, 3]), channels_first=True)
        except Exception as err:  # pragma: no cover - depends on file
            raise IOError(f"Cannot read image {path}: {err}") from err
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    return core.to_rgb_uint8(img)


def load_coco(path):
    data = json.loads(Path(path).read_text())
    polys = {im["id"]: [] for im in data["images"]}
    names = {im["id"]: Path(im["file_name"]).name for im in data["images"]}
    for ann in data.get("annotations", []):
        seg = ann.get("segmentation")
        if isinstance(seg, dict):
            raise ValueError("RLE masks are not supported; export polygons from CVAT (COCO 1.0).")
        for flat in seg or []:
            pts = np.array(flat, dtype=np.float32).reshape(-1, 2)
            if len(pts) >= 3:
                polys[ann["image_id"]].append(pts)
    return {names[i]: polys[i] for i in polys}


def load_repo_json(folder):
    out = {}
    for f in sorted(Path(folder).glob("*.json")):
        try:
            d = json.loads(f.read_text())
        except json.JSONDecodeError:
            continue
        if "annotations" not in d or "image_path" not in d:
            continue
        name = Path(d["image_path"].replace("\\", "/")).name
        polys = [np.array(a["raw_points"], dtype=np.float32)
                 for a in d["annotations"] if a.get("type") == "polygon" and len(a.get("raw_points", [])) >= 3]
        out[name] = polys
    return out


def load_labels(labels):
    p = Path(labels)
    return load_repo_json(p) if p.is_dir() else load_coco(p)


def match_images(images_dir, labels):
    """Pair label entries with image files by file name (extension-insensitive)."""
    files = {f.name.lower(): f for f in Path(images_dir).iterdir() if f.suffix.lower() in IMAGE_EXTS}
    stems = {f.stem.lower(): f for f in files.values()}
    items = []
    for name, polys in labels.items():
        f = files.get(name.lower()) or stems.get(Path(name).stem.lower())
        if f is None:
            print(f"warning: no image file for labels '{name}', skipped")
            continue
        items.append({"name": f.name, "path": str(f), "polygons": polys})
    if not items:
        raise SystemExit("No labelled images matched files in --images.")
    return sorted(items, key=lambda d: d["name"])


def rasterize(polygons, shape, scale=1.0):
    mask = np.zeros(shape[:2], dtype=np.uint8)
    pts = [np.round(p * scale).astype(np.int32) for p in polygons]
    if pts:
        cv2.fillPoly(mask, pts, 1)
    return mask


def load_pair(item, scale):
    rgb = read_rgb(item["path"])
    if scale != 1.0:
        rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = rasterize(item["polygons"], rgb.shape, scale)
    return rgb, mask


# ---------------------------------------------------------------------------
# Split
# ---------------------------------------------------------------------------
def make_split(names, test_frac, val_frac, seed):
    names = sorted(names)
    rng = random.Random(seed)
    rng.shuffle(names)
    n_test = max(1, round(len(names) * test_frac))
    test, rest = names[:n_test], names[n_test:]
    n_val = max(1, round(len(rest) * val_frac)) if len(rest) > 1 else 0
    val, train = rest[:n_val], rest[n_val:]
    if not train:
        raise SystemExit("Not enough labelled images for a train/test split.")
    return {"seed": seed, "train": sorted(train), "val": sorted(val), "test": sorted(test)}


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def random_crops(rgb, mask, n, size, rng):
    H, W = mask.shape
    if H < size or W < size:  # pad small images
        ph, pw = max(0, size - H), max(0, size - W)
        rgb = np.pad(rgb, ((0, ph), (0, pw), (0, 0)))
        mask = np.pad(mask, ((0, ph), (0, pw)))
        H, W = mask.shape
    for _ in range(n):
        y, x = rng.randint(0, H - size), rng.randint(0, W - size)
        c, m = rgb[y:y + size, x:x + size].copy(), mask[y:y + size, x:x + size].copy()
        if rng.random() < 0.5:
            c, m = c[:, ::-1], m[:, ::-1]
        if rng.random() < 0.5:
            c, m = c[::-1], m[::-1]
        k = rng.randint(0, 3)
        c, m = np.rot90(c, k), np.rot90(m, k)
        if rng.random() < 0.5:  # mild brightness/contrast jitter
            a, b = rng.uniform(0.85, 1.15), rng.uniform(-15, 15)
            c = np.clip(c.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        yield np.ascontiguousarray(c), np.ascontiguousarray(m)


def dice_bce(logits, target):
    import torch
    import torch.nn.functional as F
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2))
    dice = 1 - (2 * inter + 1) / (p.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1)
    return bce + dice.mean()


def evaluate_items(model, items, scale, device, min_pixels=0, save_dir=None):
    """Pixel metrics over full images, raw and post-processed."""
    totals = {"raw": [0, 0, 0], "post": [0, 0, 0]}
    rows = []
    for item in items:
        rgb, truth = load_pair(item, scale)
        prob = core.predict_probability(model, rgb, device=device)
        raw = core.raw_mask(prob)
        post, _ = core.postprocess(prob, rgb, min_pixels=min_pixels)
        row = {"image": item["name"], "building_fraction": float(truth.mean())}
        for key, pred in (("raw", raw), ("post", post)):
            tp, fp, fn = core.confusion(pred, truth)
            for i, v in enumerate((tp, fp, fn)):
                totals[key][i] += v
            row.update({f"{key}_{k}": v for k, v in core.scores(tp, fp, fn).items()})
            row.update({f"{key}_tp": tp, f"{key}_fp": fp, f"{key}_fn": fn})
        rows.append(row)
        if save_dir:
            overlay = rgb.copy()
            overlay[(post == 1) & (truth == 1)] = (0, 200, 0)   # correct
            overlay[(post == 1) & (truth == 0)] = (230, 0, 0)   # false positive
            overlay[(post == 0) & (truth == 1)] = (0, 90, 255)  # missed
            cv2.imwrite(str(Path(save_dir) / f"{Path(item['name']).stem}_eval.png"),
                        cv2.cvtColor(cv2.addWeighted(rgb, 0.5, overlay, 0.5, 0), cv2.COLOR_RGB2BGR))
    return totals, rows


def summarise(rows, totals, dense_quantile):
    out = {k: core.scores(*v) for k, v in totals.items()}
    fr = np.array([r["building_fraction"] for r in rows])
    cut = float(np.quantile(fr, dense_quantile)) if len(fr) else 0.0
    dense = [r for r in rows if r["building_fraction"] >= cut]
    dense_tot = {k: [sum(r[f"{k}_{m}"] for r in dense) for m in ("tp", "fp", "fn")] for k in ("raw", "post")}
    out["dense"] = {k: core.scores(*v) for k, v in dense_tot.items()}
    out["dense_definition"] = (f"test images whose reference building fraction >= {cut:.3f} "
                               f"(the {dense_quantile:.0%} quantile); n = {len(dense)}")
    out["n_test_images"] = len(rows)
    return out


def train(args):
    import torch

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    items = match_images(args.images, load_labels(args.labels))
    by_name = {it["name"]: it for it in items}
    split = make_split(by_name, args.test_frac, args.val_frac, args.seed)
    (out / "split.json").write_text(json.dumps(split, indent=2))
    print(f"{len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test images; device {device}")

    model = core.build_model(pretrained_backbone=not args.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    best, best_epoch = math.inf, -1
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        names = split["train"][:]
        rng.shuffle(names)
        losses, batch_x, batch_y = [], [], []

        def step():
            x = torch.from_numpy(np.stack([core.normalise(c) for c in batch_x])).to(device)
            y = torch.from_numpy(np.stack(batch_y).astype(np.float32)).to(device)
            res = model(x)
            loss = dice_bce(res["out"][:, 0], y) + 0.4 * dice_bce(res["aux"][:, 0], y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
            batch_x.clear()
            batch_y.clear()

        for name in names:
            rgb, mask = load_pair(by_name[name], args.scale)
            for c, m in random_crops(rgb, mask, args.crops_per_image, core.TILE, rng):
                batch_x.append(c)
                batch_y.append(m)
                if len(batch_x) == args.batch_size:
                    step()
        if batch_x:
            step()

        # model selection on held-out validation images (never on the test set)
        val_loss = float("nan")
        if split["val"]:
            model.eval()
            with torch.no_grad():
                vl = []
                for name in split["val"]:
                    rgb, mask = load_pair(by_name[name], args.scale)
                    for c, m in random_crops(rgb, mask, args.crops_per_image, core.TILE, random.Random(0)):
                        x = torch.from_numpy(core.normalise(c)[None]).to(device)
                        y = torch.from_numpy(m[None].astype(np.float32)).to(device)
                        vl.append(float(dice_bce(model(x)["out"][:, 0], y)))
                val_loss = float(np.mean(vl))
        score = val_loss if not math.isnan(val_loss) else float(np.mean(losses))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss})
        print(f"epoch {epoch:3d}  train {history[-1]['train_loss']:.4f}  val {val_loss:.4f}")
        if score < best:
            best, best_epoch = score, epoch
            torch.save(model.state_dict(), out / "building_deeplabv3.pth")

    with open(out / "history.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        w.writeheader()
        w.writerows(history)
    print(f"best checkpoint: epoch {best_epoch} -> {out / 'building_deeplabv3.pth'}")
    evaluate(args)


def evaluate(args):
    import torch

    out = Path(args.out)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    split = json.loads((out / "split.json").read_text())
    items = {it["name"]: it for it in match_images(args.images, load_labels(args.labels))}
    test_items = [items[n] for n in split["test"] if n in items]

    model = core.load_checkpoint(core.build_model(), out / "building_deeplabv3.pth").to(device).eval()
    save_dir = out / "predictions"
    save_dir.mkdir(exist_ok=True)
    totals, rows = evaluate_items(model, test_items, args.scale, device, save_dir=save_dir)
    metrics = summarise(rows, totals, args.dense_quantile)
    metrics.update({"model": "DeepLabV3-ResNet50 (torchvision), 1 class", "tile": core.TILE,
                    "overlap": core.OVERLAP, "threshold": core.THRESHOLD, "scale": args.scale,
                    "split_seed": split["seed"]})
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if rows:
        with open(out / "per_image.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    p = metrics["post"]
    print(f"test ({len(rows)} images, post-processed): IoU {p['iou']:.3f}  P {p['precision']:.3f}  "
          f"R {p['recall']:.3f}  F1 {p['f1']:.3f}")
    print(f"dense images: IoU {metrics['dense']['post']['iou']:.3f}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate"):
        s = sub.add_parser(name)
        s.add_argument("--images", required=True, help="folder of drone images / orthophotos")
        s.add_argument("--labels", required=True, help="COCO JSON file, or folder of repo-style JSON")
        s.add_argument("--out", required=True, help="output folder")
        s.add_argument("--scale", type=float, default=0.5, help="resize factor (0.5 halves 4000x3000)")
        s.add_argument("--device", default=None)
        s.add_argument("--dense-quantile", type=float, default=2 / 3)
        if name == "train":
            s.add_argument("--epochs", type=int, default=40)
            s.add_argument("--batch-size", type=int, default=4)
            s.add_argument("--crops-per-image", type=int, default=8)
            s.add_argument("--lr", type=float, default=1e-4)
            s.add_argument("--test-frac", type=float, default=0.2)
            s.add_argument("--val-frac", type=float, default=0.1)
            s.add_argument("--seed", type=int, default=42)
            s.add_argument("--no-pretrained", action="store_true", help="skip ImageNet backbone weights")
    args = ap.parse_args(argv)
    train(args) if args.cmd == "train" else evaluate(args)


if __name__ == "__main__":
    main()
