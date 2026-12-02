# 📊 Spatio-Temporal Urban Monitoring Dashboard (OAU, Ile-Ife)

This dashboard is a **web-based geospatial visualization and analysis system** developed to monitor **urban growth dynamics** within **Obafemi Awolowo University (OAU) campus and its environs, Ile-Ife, Nigeria**, from **2019 to October 2025**.

The system integrates **deep learning–based building extraction**, satellite imagery, drone data, and volunteered geographic information to support **evidence-based urban planning and management**.

---

## 🎯 Purpose of the Dashboard

The dashboard was designed to:
- Visualize **spatio-temporal urban expansion**
- Support **real-time monitoring** of building growth
- Enable **spatial pattern analysis** for planners and researchers
- Serve as a scalable prototype for urban monitoring in **resource-constrained environments**

---

## 🧩 Core Dashboard Capabilities

### 1. Spatio-Temporal Building Growth Visualization
- Interactive map displaying extracted buildings across multiple years (2019–2025)
- Temporal comparison of urban expansion patterns
- Visual differentiation of building footprints by time period

---

### 2. Automated Building Extraction Outputs
- Building footprints from **DeepLabV3 (ResNet-50) semantic segmentation** of drone imagery (about 2 cm/pixel)
- Tiled inference at native resolution, then a **guided filter**, small-object removal and connected components
- Training and evaluation: `backend/buildingExtractor/ml-model/train_deeplabv3.py` (see `ml-model/TRAINING.md`)
- The web app needs the trained checkpoint `ml-model/data/models/building_deeplabv3.pth`; without it, uploads return a clear error

---

### 3. Spatial Pattern Analysis
- Building density mapping
- Spatial autocorrelation analysis using **Moran’s I (0.45)** to identify clustering
- Hotspot visualization for high-growth zones within and around OAU

---

### 4. OSM-Based Reference and Validation Layer
- Integration of **OpenStreetMap (OSM)** building footprints
- OSM completeness in the drone-mapped market area (7.5158–7.5194°N, 4.5101–4.5136°E), against a visual count of 139 buildings:
  - 31 Dec 2019: 97 buildings (70%)
  - 31 Dec 2025: 126 buildings (91%)
- Changes in OSM counts reflect mapping activity and are not treated as construction

---

### 5. Metrics & Accuracy Dashboard
Pixel IoU, precision, recall and F1 on held-out test images (80/20 image split) are written to `metrics.json` by `train_deeplabv3.py`, before and after post-processing and for dense images separately.

Metrics will be added here once the model has been retrained on fully outlined images.

---

## 🗺 Data Sources

### Aerial Data
- Drone imagery (DJI Mavic, FC3170 camera, 60.9 m flying height):
  - 145 images
  - About 2 cm spatial resolution (orthomosaic)
  - Acquired: August 22, 2024

### Ancillary Data
- OpenStreetMap (OSM) building footprints
- Administrative and campus boundary data

---

## 🏗 System Architecture

1. **Image Processing & Analysis**
   - DeepLabV3 for building extraction
   - Guided filtering for noise reduction
   - Spatial metrics computation

2. **Backend**
   - Django framework
   - Handles spatial data ingestion, processing, and storage

3. **Frontend Visualization**
   - OpenLayers for interactive mapping
   - Temporal layer toggling and spatial querying
   - Attribute tables and summary statistics

---

## 📈 Key Findings Visualized in the Dashboard

- OSM held 70% of the market's buildings in 2019 and 91% in 2025, so crowdsourced records improved but remained incomplete
- Clear clustering of new developments around campus peripheries
- Predictive indicators suggest **continued urban expansion**, increasing pressure on infrastructure and land management systems

---

## ⚠ Limitations Reflected in the Dashboard

- **Small training dataset** limited DeepLabV3 generalization, especially in dense urban areas with overlapping rooftops
- OSM data quality varied due to **inconsistent volunteer mapping**, affecting early-year reliability
- Hardware constraints slowed processing of large GeoTIFF files
- Trade-off observed between:
  - DeepLabV3 (efficient, less accurate in dense zones)
  - Mask R-CNN (more accurate, computationally expensive)

These limitations are transparently documented to guide interpretation of dashboard outputs.

---

## 🔮 Planned Improvements

- Expansion of training datasets for better model generalization
- Integration of higher-resolution imagery (e.g., Landsat, commercial data)
- GPU-enabled processing for large-scale uploads
- Improved temporal prediction models for urban growth forecasting
- Enhanced dashboard analytics for planners and policymakers

---

## 👤 Author

**Adedeji Jeremiah**  
Surveying & Geoinformatics  
Geospatial & Web Systems Developer  

GitHub: https://github.com/connectwithdevjerry
