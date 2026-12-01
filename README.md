# AegisEO — Agentic AI Disaster Assessment & Emergency Response System

A working, zero-dependency Python + HTML5/ES6 web application built for the **PromptWars × TechSpark** challenge, aligned with **ISRO's Disaster Management Support Programme (DMSP)** and Earth Observation workflows.

## Key Capabilities & Problem Statement Alignment

1. **Multimodal, Multisource & Multi-Temporal Data Fusion**:
   - Three realistic disaster scenarios: *Godavari Basin Flash Flood*, *Odisha Coastal Cyclone Surge*, and *Himalayan Quake & Landslide*.
   - Switchable ISRO satellite sensor layers: **Resourcesat-2A Optical**, **EOS-04 (RISAT-1A) Cloud-Penetrating SAR**, **HySIS Hyperspectral Material Index**, and **Multi-Temporal Pre/Post Change Detection**.
2. **Edge-Optimized UAV Video Analytics & Object Detection**:
   - Animated onboard UAV video/frame player (`static/js/uav_player.js`) with bounding boxes (`person`, `vehicle`, `building`, `affected_area`), damage severity states, ground-contact anchors, confidence slider, and PNG frame export.
   - Selectable edge compute telemetry profiles (`YOLOv8n-INT8 Jetson Orin Nano`, `RT-DETR-FP16 Jetson AGX Orin`, `Ground Swin-EO+SAR Fusion`).
3. **Photogrammetric Georeferencing & Accuracy Evaluation (Target ≤ 10 m)**:
   - 3D camera-to-ENU ray-ground intersection (`app/georef.py`) combining UAV GNSS (`lat`, `lon`, `altitude_m`), gimbal orientation (`yaw`, `pitch`, `roll`), and camera intrinsics (`focal_length_mm`, `sensor_width_mm`, `sensor_height_mm`, `cx`, `cy`, radial distortion `k1`).
   - Built-in **Georeferencing Lab** calculating Mean Positional Error (MPE), RMSE, P95, and max error against ground truth checkpoints.
4. **Spatial Reasoning & Road-Network Accessibility**:
   - Dijkstra shortest-accessible-route planner (`app/routing.py`) avoiding blocked/submerged/landslide roads, detecting `PASSABLE`, `RESTRICTED`, and `CUT_OFF` sectors, and identifying nearest operational hospitals and shelters.
5. **5-Agent Collaborative Decision Support & Resource Planning**:
   - Sequential collaborating agents (`app/agents.py`):
     1. *Image Interpretation Agent*
     2. *Damage Analysis Agent*
     3. *Spatial Reasoning Agent*
     4. *Prioritisation Agent*
     5. *Emergency Response Planning Agent*
   - Interactive asset optimizer (`rescue_teams`, `boats`, `ambulances`, `helicopters`, `medical_kits`) generating explainable dispatch recommendations.
6. **GeoJSON (RFC 7946) & Formula-Safe CSV Export**:
   - Filterable detection table and downloadable `.geojson` / `.csv` endpoints (`app/exporter.py`).

## Running Locally

```bash
python run.py --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
python -m unittest discover -s tests -v
```
