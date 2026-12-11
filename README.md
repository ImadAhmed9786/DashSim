# DashSim — 4-Camera Real-to-Sim 3D Simulator & Indian ADAS Applier

DashSim takes raw footage from the **4 cameras mounted on a car (Front, Rear, Left ORVM, Right ORVM)**, reconstructs an interactive **3D virtual road world**, and applies **Road-Aware ADAS** inside the simulation to detect **potholes, puddles, instant speed bumps, and small missed objects (toys, rocks)** in addition to cars, two-wheelers, pedestrians, and stray animals—optimized for **NVIDIA RTX 4050 (6 GB VRAM)** and **CARLA Simulator 0.9.15**.

## Architecture

1. **Stage 1 — 4-Camera Car Ingestion & Natural Detection (`dashsim/perception.py`, `dashsim/sample_generator.py`)**
   - Ingests synced 4-camera car rigs (`Front`, `Rear`, `Left ORVM`, `Right ORVM`) via `/api/upload-surround` (`stitch_four_cameras_to_mp4`) or single dashcam clips, plus realistic built-in presets (`surround_4cam_pothole_bump`, `bengaluru_80kmh_pothole_cow`, `bengaluru_orr_rain`).
   - Uses noise-filtered, temporally smoothed perception (median filtering, contour solidity checks, overlapping-box deduplication, and EMA smoothing—zero dust-particle boxes) to detect **`pothole`**, **`puddle`**, **`speed_bump`**, small objects missed by OEM ADAS (**`toy_object`**, **`small_rock`**), and Indian traffic (`auto_rickshaw`, `two_wheeler`, `car`, `pedestrian`, `cow_stray`).
   - Extracts monocular depth anomalies (`RoadSurfaceAnomaly`) and ORB-SLAM3-compatible ego `VisualOdometryPose` trajectories.

2. **Stage 2 — 3D World Simulator & Road Surface Reconstruction (`dashsim/reconstruction.py`, `frontend/src/components/Simulator3DWorld.tsx`)**
   - Builds an interactive **3D Driving World Simulator** from the 4 car cameras with Ego vehicle, 4-camera FOV cones, 3D potholes, puddles, speed bumps, toys, rocks, and surrounding traffic.
   - Supports live toggling between **DashSim Road-Aware ADAS** (pre-decelerates for speed bumps/potholes, caps speed on puddles, micro-steers/brakes for toys & rocks, triggers ORVM blind-spot alerts) and **Standard OEM ADAS** (cars & humans only).
   - Exports **3D Gaussian Splatting (`.ply`)**, **Wavefront 3D Road Surface Mesh (`.obj`)** embedding pothole craters and speed bump elevations for suspension physics, and **ASAM OpenDRIVE 1.6 (`.xodr`)**.

3. **Stage 3 — Behavioral Cloning & Chaos Stress Multiplier (`dashsim/adversarial_marl.py`, `dashsim/openscenario.py`)**
   - Generates a 1-to-1 **Behavioral Clone `.xosc`** of the extracted incident plus `N` physics-validated adversarial MARL variations varying speed, blind-spot scooters, rain intensity, and streetlight dimming.

4. **Stage 4 — CARLA 0.9.15 Co-Simulation & Safety Validation (`dashsim/carla_runner.py`, `dashsim/reporting.py`)**
   - Connects directly to **CARLA 0.9.15** (`localhost:2000`, `generate_opendrive_world`) when running, with a deterministic 20 Hz closed-loop AEB & suspension-bounce physics engine when CARLA is in standby.
   - Outputs **ASAM OpenSCENARIO 1.2 (`.xosc`)** replay files, 3-version ADAS patch benchmarks, and Pandas CSV/JSON safety reports.

## Quick Start

### Option A: One-Click Local Desktop App (No Terminal Needed)
1. Double-click **`DashSim.lnk`** (or **`DashSim.vbs`**) in `d:\Models\DashSim` — it starts the local server silently (`pythonw.exe`) and opens DashSim in a dedicated desktop app window.
2. To add a shortcut directly to your **Windows Desktop & Start Menu**, double-click **`Install_Desktop_Shortcut.bat`** once.

### Option B: Start Manually from Terminal (`http://127.0.0.1:8000`)
```powershell
& "C:\Users\Imad Ahmed\AppData\Local\Python\bin\python3.exe" -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

### 2. Frontend Development Mode (Optional)
```powershell
cd frontend
npm install
npm run dev
```

### 3. Connect CARLA 0.9.15 (Optional, RTX 4050 6 GB VRAM)
Launch `CarlaUE4.exe -quality-level=Low -ResX=1920 -ResY=1080 -carla-rpc-port=2000` and use `scripts/setup_carla_env.ps1` to configure a Python 3.10 + CUDA + CARLA `.venv-carla` environment.
