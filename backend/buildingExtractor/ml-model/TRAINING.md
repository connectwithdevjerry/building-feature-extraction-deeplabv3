# Training the building segmentation model

The web app and the paper both use one model: **DeepLabV3 with a ResNet-50
backbone** (torchvision), one output class (building). It is trained and
evaluated with `train_deeplabv3.py`, and the app loads the resulting checkpoint
through the same code (`../segmentation_core.py`), so the reported accuracy is
the accuracy of the model the app runs.

## 1. Outline every building

The model learns from complete outlines. Any building left unoutlined in a
labelled image is treated as background, which teaches the model the wrong
thing and makes the scores meaningless.

1. Create a free account at <https://app.cvat.ai> and create a task with one
   label, `building`.
2. Upload 20–30 of the raw drone images (more is better), spread across the
   market: dense rows, edges, the parking area.
3. Use the **Polygon** tool to outline every roof. Treat each continuous row of
   joined shop roofs as one building (the same rule used for the reference count
   in the paper).
4. Export with **Export task dataset → COCO 1.0**. You get `annotations/instances_default.json`.

The older per-image JSON files in `data/annotations/` also load, but they cover
only some buildings in each image, so do not use them for evaluation.

## 2. Train

A GPU makes this quick. Free option: Google Colab (Runtime → Change runtime type → GPU).

```bash
pip install torch torchvision opencv-python numpy rasterio
python train_deeplabv3.py train \
    --images /path/to/drone_images \
    --labels /path/to/instances_default.json \
    --out runs/v1
```

Defaults: 80/20 random image split (seed 42), with 10% of the training images
held out to pick the best epoch; 512 px tiles at half resolution (`--scale 0.5`);
AdamW, learning rate 1e-4, 40 epochs, batch size 4; flips, 90° rotations and mild
brightness/contrast changes. On a CPU, try `--epochs 15 --crops-per-image 4`.

## 3. Read the results

`runs/v1/` contains:

| File | Contents |
| --- | --- |
| `metrics.json` | Pixel IoU, precision, recall and F1 on the test images, raw and after post-processing, overall and for dense images |
| `per_image.csv` | The same metrics for each test image |
| `predictions/*.png` | Test images coloured green (correct), red (false positive), blue (missed) |
| `split.json` | Which images were used for training, validation and testing |
| `building_deeplabv3.pth` | The trained model |

Report the post-processed values in the paper, and the split and settings above
in its methods section.

## 4. Use the model in the web app

Copy `runs/v1/building_deeplabv3.pth` to `data/models/building_deeplabv3.pth`
(or set the `BUILDING_MODEL_PATH` environment variable), then restart the Django
server. Upload a GeoTIFF on the "buildings from image" page to check it.

To re-run only the evaluation later:

```bash
python train_deeplabv3.py evaluate --images ... --labels ... --out runs/v1
```
