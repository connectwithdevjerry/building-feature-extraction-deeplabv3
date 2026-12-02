"""
Building footprint extraction for uploaded GeoTIFFs.

Pipeline (matches the method described in the paper):
  1. Read the GeoTIFF in overlapping tiles at native resolution (no global resize).
  2. Run a fine-tuned DeepLabV3 (ResNet-50) building/background model on each tile.
  3. Stitch tile probabilities, smooth them with an edge-preserving guided filter,
     threshold, and drop objects below a minimum area.
  4. Separate touching buildings into connected components and convert to polygons.

The model weights must be a DeepLabV3 checkpoint trained for one output class
(building). They are loaded with strict=True, so a wrong or mismatched file
raises a clear error instead of silently running an untrained network.
"""
import json
import os

import cv2
import geopandas as gpd
import numpy as np
import rasterio
import torch
from django.conf import settings
from rasterio.features import shapes
from rasterio.windows import Window
from torchvision.models.segmentation import deeplabv3_resnet50

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
MODEL_PATH = os.environ.get(
    "BUILDING_MODEL_PATH",
    os.path.join(settings.BASE_DIR, "buildingExtractor", "ml-model", "data", "models",
                 "building_deeplabv3.pth"),
)
TILE = 512            # tile size in pixels
OVERLAP = 64          # overlap between tiles in pixels
THRESHOLD = 0.5       # probability threshold for "building"
MIN_AREA_M2 = 4.0     # drop predicted objects smaller than this
GUIDED_RADIUS = 8     # guided filter radius (pixels)
GUIDED_EPS = 1e-3     # guided filter regularisation

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class ModelNotAvailable(RuntimeError):
    """Raised when no valid trained segmentation model is installed."""


_MODEL = None


def build_model():
    """DeepLabV3-ResNet50 with a single-class (building) head."""
    model = deeplabv3_resnet50(weights=None, weights_backbone=None, aux_loss=True, num_classes=1)
    return model


def load_model():
    """Load the trained checkpoint once; fail loudly if it is missing or wrong."""
    global _MODEL
    if _MODEL is not None:
        return _MODEL

    if not os.path.exists(MODEL_PATH):
        raise ModelNotAvailable(
            f"No trained building segmentation model found at {MODEL_PATH}. "
            "Train a DeepLabV3-ResNet50 building model (1 output class), save its "
            "state_dict there, or set BUILDING_MODEL_PATH."
        )

    checkpoint = torch.load(MODEL_PATH, map_location="cpu")
    state = checkpoint.get("model_state", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    model = build_model()
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as err:
        raise ModelNotAvailable(
            f"The file at {MODEL_PATH} is not a matching DeepLabV3 building checkpoint: {err}"
        ) from err

    model.eval()
    _MODEL = model
    return model


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------
def to_rgb_uint8(arr):
    """Convert a (3, H, W) array of any dtype to (H, W, 3) uint8."""
    arr = np.moveaxis(arr, 0, -1).astype(np.float32)
    if arr.max() > 255:  # e.g. 16-bit imagery: stretch to 0-255
        lo, hi = np.percentile(arr, (1, 99))
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0, 1) * 255
    return np.clip(arr, 0, 255).astype(np.uint8)


def guided_filter(guide, src, radius=GUIDED_RADIUS, eps=GUIDED_EPS):
    """Edge-preserving guided filter (He et al., 2013) with a grey-scale guide."""
    I = cv2.cvtColor(guide, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = src.astype(np.float32)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, -1, k)
    mean_p = cv2.boxFilter(p, -1, k)
    cov_Ip = cv2.boxFilter(I * p, -1, k) - mean_I * mean_p
    var_I = cv2.boxFilter(I * I, -1, k) - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    return cv2.boxFilter(a, -1, k) * I + cv2.boxFilter(b, -1, k)


def tile_starts(length, tile, step):
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile, step))
    starts.append(length - tile)
    return starts


# ---------------------------------------------------------------------------
# Main entry point (called by views.process_image)
# ---------------------------------------------------------------------------
def run_building_extraction(img_path):
    model = load_model()

    with rasterio.open(img_path) as src:
        if src.count < 3:
            raise ValueError("The GeoTIFF must have at least 3 bands (RGB).")
        H, W = src.height, src.width
        transform, crs = src.transform, src.crs
        pixel_area = abs(transform.a * transform.e)

        prob_sum = np.zeros((H, W), dtype=np.float32)
        weight = np.zeros((H, W), dtype=np.uint8)
        rgb_full = np.zeros((H, W, 3), dtype=np.uint8)

        step = TILE - OVERLAP
        with torch.no_grad():
            for y in tile_starts(H, TILE, step):
                for x in tile_starts(W, TILE, step):
                    h, w = min(TILE, H - y), min(TILE, W - x)
                    tile = to_rgb_uint8(src.read([1, 2, 3], window=Window(x, y, w, h)))
                    rgb_full[y:y + h, x:x + w] = tile

                    padded = np.zeros((TILE, TILE, 3), dtype=np.uint8)
                    padded[:h, :w] = tile
                    inp = (padded.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
                    inp = torch.from_numpy(inp.transpose(2, 0, 1)).unsqueeze(0)

                    logits = model(inp)["out"][0, 0].numpy()
                    prob = 1.0 / (1.0 + np.exp(-logits))
                    prob_sum[y:y + h, x:x + w] += prob[:h, :w]
                    weight[y:y + h, x:x + w] += 1

    prob = prob_sum / np.maximum(weight, 1)
    del prob_sum, weight

    # Post-processing: guided filter -> threshold -> remove small objects
    prob = guided_filter(rgb_full, prob)
    mask = (prob > THRESHOLD).astype(np.uint8)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    min_pixels = MIN_AREA_M2 / pixel_area if crs is not None and crs.is_projected else 0
    keep = np.zeros(n, dtype=bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_pixels
    labels = np.where(keep[labels], labels, 0).astype(np.int32)

    # Each connected component becomes one building polygon
    features = [
        {"properties": {"building_id": int(v)}, "geometry": geom}
        for geom, v in shapes(labels, mask=labels > 0, transform=transform)
    ]
    if not features:
        return {"type": "FeatureCollection", "features": []}

    gdf = gpd.GeoDataFrame.from_features(features, crs=crs)
    gdf = gdf.dissolve(by="building_id", as_index=False)
    if crs is not None:
        gdf = gdf.to_crs(epsg=4326)  # WGS84 for the web map
    return json.loads(gdf.to_json())
