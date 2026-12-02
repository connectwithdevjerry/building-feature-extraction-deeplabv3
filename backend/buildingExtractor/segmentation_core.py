"""
Shared building-segmentation core used by BOTH the training/evaluation script
(ml-model/train_deeplabv3.py) and the web app (get_buildings_polygon.py), so the
model that is evaluated is exactly the model that the app runs.

No Django imports here: this module must stay importable from plain scripts.

Model: torchvision DeepLabV3 with a ResNet-50 backbone and a single output
channel (building probability after a sigmoid), with the auxiliary head kept so
checkpoints load with strict=True.
"""
import numpy as np
import cv2

TILE = 512            # tile size in pixels
OVERLAP = 128         # overlap between tiles in pixels
THRESHOLD = 0.5       # probability threshold for "building"
MIN_AREA_M2 = 4.0     # drop predicted objects smaller than this (projected CRS only)
GUIDED_RADIUS = 8     # guided filter radius (pixels)
GUIDED_EPS = 1e-3     # guided filter regularisation

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(pretrained_backbone=False):
    """DeepLabV3-ResNet50, one output class (building), auxiliary head on.

    pretrained_backbone=True loads ImageNet weights into the ResNet-50 backbone
    (used when training starts). The layer names are identical either way, so a
    checkpoint saved from training loads into build_model() with strict=True.
    """
    from torchvision.models import ResNet50_Weights
    from torchvision.models.segmentation import deeplabv3_resnet50

    weights_backbone = ResNet50_Weights.IMAGENET1K_V1 if pretrained_backbone else None
    return deeplabv3_resnet50(weights=None, weights_backbone=weights_backbone,
                              num_classes=1, aux_loss=True)


def load_checkpoint(model, path):
    import torch
    checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get("model_state", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state, strict=True)
    return model


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def to_rgb_uint8(arr, channels_first=False):
    """Any-dtype RGB array -> (H, W, 3) uint8. 16-bit data is percentile-stretched."""
    if channels_first:
        arr = np.moveaxis(arr, 0, -1)
    arr = arr[..., :3].astype(np.float32)
    if arr.max() > 255:
        lo, hi = np.percentile(arr, (1, 99))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return np.clip(arr, 0, 255).astype(np.uint8)


def normalise(tile_uint8):
    """(H, W, 3) uint8 -> (3, H, W) float32 with ImageNet normalisation."""
    x = (tile_uint8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return x.transpose(2, 0, 1)


def tile_starts(length, tile=TILE, step=TILE - OVERLAP):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------
def predict_probability(model, rgb, batch_size=4, device="cpu"):
    """Tiled inference over a full (H, W, 3) uint8 image -> (H, W) float32 probability."""
    import torch

    H, W = rgb.shape[:2]
    prob_sum = np.zeros((H, W), dtype=np.float32)
    count = np.zeros((H, W), dtype=np.uint8)
    coords = [(y, x) for y in tile_starts(H) for x in tile_starts(W)]

    model.eval()
    with torch.no_grad():
        for i in range(0, len(coords), batch_size):
            chunk = coords[i:i + batch_size]
            batch = []
            for y, x in chunk:
                padded = np.zeros((TILE, TILE, 3), dtype=np.uint8)
                t = rgb[y:y + TILE, x:x + TILE]
                padded[:t.shape[0], :t.shape[1]] = t
                batch.append(normalise(padded))
            inp = torch.from_numpy(np.stack(batch)).to(device)
            out = torch.sigmoid(model(inp)["out"][:, 0]).cpu().numpy()
            for (y, x), p in zip(chunk, out):
                h, w = min(TILE, H - y), min(TILE, W - x)
                prob_sum[y:y + h, x:x + w] += p[:h, :w]
                count[y:y + h, x:x + w] += 1

    return prob_sum / np.maximum(count, 1)


# ---------------------------------------------------------------------------
# Post-processing
# ---------------------------------------------------------------------------
def guided_filter(guide_rgb, src, radius=GUIDED_RADIUS, eps=GUIDED_EPS):
    """Edge-preserving guided filter (He et al., 2013) with a grey-scale guide."""
    I = cv2.cvtColor(guide_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = src.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, -1, k)
    mean_p = cv2.boxFilter(p, -1, k)
    cov_Ip = cv2.boxFilter(I * p, -1, k) - mean_I * mean_p
    var_I = cv2.boxFilter(I * I, -1, k) - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def raw_mask(prob, threshold=THRESHOLD):
    return (prob > threshold).astype(np.uint8)


def postprocess(prob, rgb, min_pixels=0, threshold=THRESHOLD):
    """Guided filter -> threshold -> drop small objects.

    Returns (binary_mask uint8, labels int32) where labels numbers each connected
    building component from 1.
    """
    smoothed = guided_filter(rgb, prob)
    mask = (smoothed > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(min_pixels, 1)
    labels = np.where(keep[labels], labels, 0).astype(np.int32)
    return (labels > 0).astype(np.uint8), labels


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def confusion(pred, truth):
    pred, truth = pred.astype(bool), truth.astype(bool)
    tp = int(np.logical_and(pred, truth).sum())
    fp = int(np.logical_and(pred, ~truth).sum())
    fn = int(np.logical_and(~pred, truth).sum())
    return tp, fp, fn


def scores(tp, fp, fn):
    iou = tp / (tp + fp + fn) if tp + fp + fn else float("nan")
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else float("nan")
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}
