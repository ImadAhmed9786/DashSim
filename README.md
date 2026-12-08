# DashSim — Adversarial Real-to-Sim Edge-Case Generator for Indian ADAS

End-to-end 4-stage Real-to-Sim pipeline and interactive ADAS stress-testing dashboard targeting **NVIDIA RTX 4050 (6 GB VRAM)** and **CARLA Simulator 0.9.15**.

## Architecture

1. **Stage 1 — Real-World Data Ingestion & Perception (`dashsim/perception.py`)**
   - Supports **YOLOv8 + ByteTrack + Depth Anything** (CUDA / RTX 4050 FP16) when PyTorch/Ultralytics are installed.
   - Includes a real-time **OpenCV + Optical Flow + Monocular Geometry** processor and a **Synthetic Indian Dashcam Generator** (`dashsim/sample_generator.py`) for instant local testing on Python 3.14+.
   - Extracts Indian traffic classes (`auto_rickshaw`, `two_wheeler`, `truck`, `cow_stray`, `pedestrian`, `car`, `bus`) and 2D-to-3D trajectories.

2. **Stage 2 — Real-to-Sim 3D Scene Reconstruction (`dashsim/reconstruction.py`)**
   - Generates **3D Gaussian Splatting (3DGS)** point/splat clouds with Indian road degradation artifacts (faded lane markings, wet-asphalt specular glare, oncoming high-beam bloom, unmarked speed breakers, potholes).
   - Exports industry-standard **ASAM OpenDRIVE (`.xodr`)** road network XML.

3. **Stage 3 — "Indian Chaos" Adversarial Agent Brain (`dashsim/adversarial_marl.py`)**
   - Multi-Agent Reinforcement Learning (MARL) adversarial traffic controller (Stable-Baselines3 / Ray RLlib interface + real-time kinematic policy).
   - Generates `N` parameterized edge-case variations (e.g., 500 variations from a 15-second Bengaluru Outer Ring Road clip) varying auto-rickshaw cut-in speed, blind-spot two-wheelers, rain intensity, and streetlight dimming.

4. **Stage 4 — Sensor Simulation & ADAS Stress-Testing (`dashsim/carla_runner.py`, `dashsim/aeb_evaluator.py`, `dashsim/openscenario.py`)**
   - Direct **CARLA 0.9.15** client adapter (`localhost:2000`, `generate_opendrive_world`, RGB + Radar + LiDAR sensors, weather & glare control).
   - Deterministic closed-loop AEB & lane-keeping evaluator with automatic fallback physics engine when CARLA server is offline.
   - Exports replayable **ASAM OpenSCENARIO (`.xosc`)** files and **Failure & Safety Reports** (CSV/JSON/Pandas analytics).

## Quick Start

### 1. Start the Backend API
```powershell
& "C:\Users\Imad Ahmed\AppData\Local\Python\bin\python3.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000 --reload
```

### 2. Start the Interactive Dashboard
```powershell
cd frontend
npm run dev
```

### 3. Connect CARLA 0.9.15 (Optional, for live Unreal Engine 4 sensor rendering)
Launch `CarlaUE4.exe -quality-level=Low -ResX=1920 -ResY=1080` (optimized for RTX 4050 6 GB VRAM) and use the **CARLA 0.9.15 Setup** panel in the dashboard or `scripts/setup_carla_env.ps1`.
