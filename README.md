# DashSim — 4-Camera Real-to-Sim 3D Simulator & Indian ADAS Safety Engine

![DashSim Real-to-Sim Demo](assets/dashsim_demo.gif)

> **GitHub Topics:** `adas` · `carla-simulator` · `3d-reconstruction` · `computer-vision` · `autonomous-driving` · `onnxruntime` · `indian-roads`

DashSim takes raw footage from **vehicle cameras (Front, Rear, Left ORVM, Right ORVM)** or single dashcam MP4s, converts them into an interactive **3D road digital twin**, and runs a **Depth-Gated Road-Aware ADAS Safety Supervisor** capable of distinguishing deep **potholes**, hydroplaning **puddles**, **speed bumps**, **fallen toys/rocks**, and chaotic Indian traffic—accelerated on **NVIDIA RTX 4050 (`DmlExecutionProvider` / `CUDAExecutionProvider`)** and **CARLA Simulator 0.9.15**.

---

## Key Capabilities & Recent Engineering Fixes

1. **Zero-Reset 3D Ground-Space Tracking (`dashsim/perception.py`)**
   - Uses a `20`-frame persistence buffer and metric `(x_m, z_m)` ground-coordinate velocity prediction so rapidly approaching potholes/vehicles retain continuous Track IDs (`#1`, `#2`) all the way to impact instead of resetting mid-approach.
2. **Depth-Gated Puddle vs. Pothole Separation & Shadow Rejection (`dashsim/safety_supervisor.py`)**
   - Combines monocular depth relief with HSV specular reflection and edge-roughness checks to split **Puddles** (`HYDROPLANING_SPEED_CAP_30`, `-1.5 cm`) from **Deep Potholes** (`SUSPENSION_GUARD_BRAKE`, `> 5 cm` drop), while rejecting flat dark shadows / smooth tar patches (`0 cm` drop).
   - Paired with `HistGradientBoostingClassifier` false-positive verifier (`models/dashsim_box_verifier.joblib`) and perspective horizon grounding to prevent false bounding boxes on shop banners, poles, trees, and roofs.
3. **Dynamic Vanishing-Point Horizon Calibration**
   - Automatically estimates road horizon ratio (`0.32–0.56`) from Hough lane-line vanishing geometry + vertical luminance gradients, with an optional manual calibration slider in the dashboard UI.
4. **Hardware GPU Inference + 2×2 4-Camera Quad View (`frontend/src/App.tsx`)**
   - Automatically selects `CUDAExecutionProvider` / `DmlExecutionProvider` (`onnxruntime-directml`) on RTX 4050 (~**8.9× speedup** over CPU for `yolov8s.onnx`).
   - Interactive **2×2 Quad View** toggle (`Front | Rear | L-ORVM | R-ORVM`), single-camera focus, unique physical hazard counters, and full-video ingestion with zero 11-second cropping.

---

## Verified Zero-Leakage Benchmark (`scripts/benchmark_perception.py`)

Evaluated strictly on **disjoint held-out temporal slices** (`68%–92%` tail frames, zero overlap with `10%–55%` training frames) plus three real Indian road clips on an **NVIDIA GeForce RTX 4050 Laptop GPU**:

| Metric / Component | Measured Result | Notes |
| --- | --- | --- |
| **ONNX Backbone Inference (RTX 4050 DirectML)** | **16.89 ms/frame (59.2 FPS)** | vs `150.29 ms/frame` (`6.7 FPS`) on CPU (**8.9× faster**) |
| **Held-Out Verifier Precision / Recall / F1** | **98.81% / 100.0% / 99.40%** | `1,999` train patches vs `1,616` disjoint test patches |
| **Banner / Off-Road Rejection Rate** | **99.32%** | Filters elevated shop signs, trees, fences & poles |
| **Bengaluru Dusk Traffic (`120` frames)** | **11.6 FPS E2E** (`10.37s`) | `horizon=0.452`, `5` unique objects (`3` scooters, `1` car, `1` pedestrian) |
| **Potholes & Puddles Clip (`94` frames)** | **10.6 FPS E2E** (`8.90s`) | Separated into `9` unique potholes + `5` unique puddles (`horizon=0.413`) |
| **Unseen Bengaluru–Kundapura 720p (`118` sampled frames)** | **5.3 FPS E2E** (`22.09s`) | Full-duration scan, `horizon=0.445`, `20` unique tracks |

> Reproduce all numbers locally: `python -u scripts/benchmark_perception.py`

---

## Quick Start (Cross-Platform)

### 1. Install Dependencies
```bash
pip install -r requirements.txt
# Optional Windows RTX GPU acceleration (DirectML):
pip install onnxruntime-directml
```

### 2. Run DashSim Studio (`http://127.0.0.1:8000`)
```bash
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
*(On Windows, you can also double-click `DashSim.vbs` or run `Install_Desktop_Shortcut.bat` for a one-click desktop window.)*

### 3. Build Frontend UI (Optional Development)
```bash
cd frontend
npm install
npm run build
```

### 4. Fine-Tune Custom Indian Hazard Weights (Optional, Requires PyTorch CUDA)
```bash
python scripts/train_indian_hazards_yolo.py --data data/indian_hazards.yaml --epochs 45
```
Exports `models/yolov8_indian_hazards.onnx`, which DashSim auto-loads ahead of `models/yolov8s.onnx`.

### 5. Connect Live CARLA 0.9.15 Co-Simulation (Optional)
Launch CARLA Simulator (`CarlaUE4.exe -quality-level=Low -ResX=1920 -ResY=1080 -carla-rpc-port=2000`) and run `scripts/setup_carla_env.ps1`. When CARLA is offline, DashSim executes its deterministic 20 Hz closed-loop AEB & suspension-bounce physics backend and exports `.xodr` / `.xosc` files.
