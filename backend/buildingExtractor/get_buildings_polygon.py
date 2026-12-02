"""
Building footprint extraction for uploaded GeoTIFFs (used by views.process_image).

Uses the same model, tiling and post-processing as the evaluation in
ml-model/train_deeplabv3.py (see segmentation_core.py), so the web app runs
exactly the model whose accuracy is reported.

The checkpoint is produced by train_deeplabv3.py and loaded with strict=True:
a missing or mismatched file raises ModelNotAvailable instead of silently
running an untrained network.
"""
import json
import os

import geopandas as gpd
import rasterio
from django.conf import settings
from rasterio.features import shapes

from . import segmentation_core as core

MODEL_PATH = os.environ.get(
    "BUILDING_MODEL_PATH",
    os.path.join(settings.BASE_DIR, "buildingExtractor", "ml-model", "data", "models",
                 "building_deeplabv3.pth"),
)


class ModelNotAvailable(RuntimeError):
    """Raised when no valid trained segmentation model is installed."""


_MODEL = None


def load_model():
    global _MODEL
    if _MODEL is not None:
        return _MODEL
    if not os.path.exists(MODEL_PATH):
        raise ModelNotAvailable(
            f"No trained building segmentation model found at {MODEL_PATH}. "
            "Train one with ml-model/train_deeplabv3.py (see ml-model/TRAINING.md), "
            "or set BUILDING_MODEL_PATH."
        )
    try:
        _MODEL = core.load_checkpoint(core.build_model(), MODEL_PATH).eval()
    except RuntimeError as err:
        raise ModelNotAvailable(
            f"The file at {MODEL_PATH} is not a matching DeepLabV3-ResNet50 building checkpoint: {err}"
        ) from err
    return _MODEL


def run_building_extraction(img_path):
    model = load_model()

    with rasterio.open(img_path) as src:
        if src.count < 3:
            raise ValueError("The GeoTIFF must have at least 3 bands (RGB).")
        rgb = core.to_rgb_uint8(src.read([1, 2, 3]), channels_first=True)
        transform, crs = src.transform, src.crs

    prob = core.predict_probability(model, rgb)

    min_pixels = 0
    if crs is not None and crs.is_projected:
        min_pixels = core.MIN_AREA_M2 / abs(transform.a * transform.e)
    _, labels = core.postprocess(prob, rgb, min_pixels=min_pixels)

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
