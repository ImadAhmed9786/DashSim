"""DashSim Backend API: Orchestrates Stages 1-4, streams live progress, and serves artifacts."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from dashsim.adversarial_marl import run_stage3_adversarial_marl
from dashsim.carla_runner import run_stage4_stress_test
from dashsim.hardware import probe_hardware_status
from dashsim.perception import run_stage1_perception
from dashsim.reconstruction import run_stage2_reconstruction
from dashsim.reporting import build_safety_report
from dashsim.sample_generator import PRESETS, generate_indian_dashcam_clip, stitch_four_cameras_to_mp4

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT_DIR / "runtime"
CLIPS_DIR = RUNTIME_DIR / "clips"
UPLOADS_DIR = RUNTIME_DIR / "uploads"
ARTIFACTS_DIR = RUNTIME_DIR / "artifacts"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

for _d in (CLIPS_DIR, UPLOADS_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)


JOBS: dict[str, dict[str, Any]] = {}
LATEST_JOB_ID: str | None = None


def _execute_pipeline_sync(job_id: str, params: dict[str, Any]) -> None:
    job = JOBS[job_id]
    try:
        preset_id = params.get("preset_id", "surround_4cam_pothole_bump")
        uploaded_file = params.get("uploaded_clip_path")
        num_variations = int(params.get("num_variations", 500))
        ego_speed_kmh = float(params.get("ego_speed_kmh", 48.0))
        ttc_trigger_s = float(params.get("ttc_trigger_s", 1.35))
        rain_bias = params.get("rain_bias")
        glare_bias = params.get("glare_bias")
        carla_host = str(params.get("carla_host", "127.0.0.1"))
        carla_port = int(params.get("carla_port", 2000))
        scan_full_video = bool(params.get("scan_full_video", True))
        raw_horizon = params.get("horizon_ratio")
        horizon_ratio = float(raw_horizon) if raw_horizon not in (None, "", "auto") else None

        # Prepare input clip
        job["status"] = "running"
        job["current_stage"] = 1
        job["stage_progress"] = 0.05
        job["logs"].append("[Stage 1] Preparing Indian dashcam footage...")

        if uploaded_file and Path(uploaded_file).exists():
            clip_path = Path(uploaded_file)
            is_surr = "surround" in clip_path.name
            clip_id = f"{'surround_' if is_surr else ''}upload_{job_id[:8]}"
            raw_clip_url = f"/uploads/{clip_path.name}"
        else:
            clip_id = f"{preset_id}_{job_id[:6]}"
            clip_path = CLIPS_DIR / f"{preset_id}.mp4"
            if not clip_path.exists():
                generate_indian_dashcam_clip(preset_id, clip_path)
            raw_clip_url = f"/clips/{clip_path.name}"

        job["raw_clip_url"] = raw_clip_url

        # Stage 1: Perception & Trajectory Extraction
        def s1_cb(p: float) -> None:
            job["stage_progress"] = round(p, 2)

        s1_res = run_stage1_perception(
            clip_path,
            clip_id,
            ARTIFACTS_DIR,
            progress_cb=s1_cb,
            scan_full_video=scan_full_video,
            horizon_ratio=horizon_ratio,
            ego_speed_kmh=ego_speed_kmh,
            ttc_trigger_s=ttc_trigger_s,
        )
        if s1_res.raw_video_url:
            job["raw_clip_url"] = s1_res.raw_video_url
        job["stage1"] = s1_res.to_dict()
        job["logs"].append(
            f"[Stage 1] Extracted {len(s1_res.tracks)} 3D trajectories ({s1_res.backend_used}). Dominant: {s1_res.dominant_event}"
        )

        # Stage 2: 3D Gaussian Splat Reconstruction & OpenDRIVE Export
        job["current_stage"] = 2
        job["stage_progress"] = 0.1
        job["logs"].append("[Stage 2] Reconstructing 3D Gaussian Splat scene & ASAM OpenDRIVE (.xodr)...")

        def s2_cb(p: float) -> None:
            job["stage_progress"] = round(p, 2)

        s2_res = run_stage2_reconstruction(s1_res, ARTIFACTS_DIR, progress_cb=s2_cb)
        job["stage2"] = s2_res.to_dict()
        job["logs"].append(
            f"[Stage 2] Exported {s2_res.gaussian_count_full:,} splats budget & {Path(s2_res.opendrive_path).name}"
        )

        # Stage 3: Adversarial MARL Chaos Generator
        job["current_stage"] = 3
        job["stage_progress"] = 0.1
        job["logs"].append(f"[Stage 3] Spawning {num_variations} Indian Chaos MARL variations...")

        def s3_cb(p: float) -> None:
            job["stage_progress"] = round(p, 2)

        s3_res = run_stage3_adversarial_marl(
            s1_res,
            s2_res,
            num_variations=num_variations,
            rain_bias=float(rain_bias) if rain_bias is not None else None,
            glare_bias=float(glare_bias) if glare_bias is not None else None,
            artifacts_dir=ARTIFACTS_DIR,
            progress_cb=s3_cb,
        )
        # Send summary + first 120 variations to keep API payload crisp; full stats are in stage4
        s3_dict = s3_res.to_dict()
        s3_dict["variations_preview"] = s3_dict["variations"][:120]
        del s3_dict["variations"]
        job["stage3"] = s3_dict
        job["logs"].append(
            f"[Stage 3] Generated {s3_res.total_variations} physics-validated chaos scenarios ({s3_res.policy_backend})"
        )

        # Stage 4: CARLA 0.9.15 / Closed-Loop ADAS Stress-Test & Reporting
        job["current_stage"] = 4
        job["stage_progress"] = 0.05
        job["logs"].append(
            f"[Stage 4] Stress-testing AEB across {num_variations} variations (probing CARLA 0.9.15 @ {carla_host}:{carla_port})..."
        )

        def s4_cb(p: float) -> None:
            job["stage_progress"] = round(p, 2)

        sim_backend, outcomes = run_stage4_stress_test(
            s2_res,
            s3_res,
            ARTIFACTS_DIR,
            carla_host=carla_host,
            carla_port=carla_port,
            ego_speed_kmh=ego_speed_kmh,
            ttc_trigger_s=ttc_trigger_s,
            progress_cb=s4_cb,
        )
        s4_res = build_safety_report(s3_res, sim_backend, outcomes, ARTIFACTS_DIR)
        job["stage4"] = s4_res.to_dict()
        job["logs"].append(f"[Stage 4] Complete ({sim_backend}): {s4_res.critical_insight}")

        job["status"] = "completed"
        job["stage_progress"] = 1.0
        job["completed_at"] = time.time()
    except Exception as exc:
        job["status"] = "failed"
        job["error"] = str(exc)
        job["logs"].append(f"[ERROR] {exc}")


async def health(request: Request) -> JSONResponse:
    host = request.query_params.get("carla_host", "127.0.0.1")
    port = int(request.query_params.get("carla_port", "2000"))
    hw = probe_hardware_status(carla_host=host, carla_port=port)
    return JSONResponse(hw.to_dict())


async def get_presets(_: Request) -> JSONResponse:
    return JSONResponse({"presets": [asdict(p) for p in PRESETS.values()]})


async def upload_clip(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "No file field provided"}, status_code=400)
    filename = Path(upload.filename or "dashcam.mp4").name
    safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    dest = UPLOADS_DIR / safe_name
    contents = await upload.read()
    dest.write_bytes(contents)
    return JSONResponse(
        {
            "filename": safe_name,
            "path": str(dest),
            "url": f"/uploads/{safe_name}",
            "size_bytes": len(contents),
        }
    )


async def upload_surround(request: Request) -> JSONResponse:
    """Accepts Front, Rear, Left ORVM, and Right ORVM clips and stitches them into a synced 4-camera MP4."""
    form = await request.form()
    front = form.get("front")
    if front is None:
        return JSONResponse({"error": "Front camera clip is required"}, status_code=400)

    uid = uuid.uuid4().hex[:8]
    saved: dict[str, Path | None] = {}
    for key in ("front", "rear", "left_orvm", "right_orvm"):
        item = form.get(key)
        if item is not None and hasattr(item, "read"):
            dest = UPLOADS_DIR / f"{uid}_{key}_{Path(item.filename or 'cam.mp4').name}"
            dest.write_bytes(await item.read())
            saved[key] = dest
        else:
            saved[key] = None

    stitched_name = f"surround_4cam_{uid}.mp4"
    stitched_path = UPLOADS_DIR / stitched_name
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        None,
        stitch_four_cameras_to_mp4,
        saved["front"],
        saved["rear"],
        saved["left_orvm"],
        saved["right_orvm"],
        stitched_path,
    )
    return JSONResponse(
        {
            "filename": stitched_name,
            "path": str(stitched_path),
            "url": f"/uploads/{stitched_name}",
        }
    )


async def run_pipeline(request: Request) -> JSONResponse:
    global LATEST_JOB_ID
    try:
        body = await request.json()
    except Exception:
        body = {}

    job_id = uuid.uuid4().hex[:10]
    LATEST_JOB_ID = job_id
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "current_stage": 0,
        "stage_progress": 0.0,
        "created_at": time.time(),
        "completed_at": None,
        "error": None,
        "logs": [],
        "raw_clip_url": None,
        "stage1": None,
        "stage2": None,
        "stage3": None,
        "stage4": None,
    }

    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _execute_pipeline_sync, job_id, body)
    return JSONResponse({"job_id": job_id, "status": "queued"})


async def get_job_status(request: Request) -> JSONResponse:
    job_id = request.path_params["job_id"]
    job = JOBS.get(job_id)
    if job is None:
        return JSONResponse({"error": "Job not found"}, status_code=404)
    return JSONResponse(job)


async def get_latest_job(_: Request) -> JSONResponse:
    if LATEST_JOB_ID is None or LATEST_JOB_ID not in JOBS:
        return JSONResponse({"job": None})
    return JSONResponse({"job": JOBS[LATEST_JOB_ID]})


async def ws_job_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    job_id = websocket.path_params["job_id"]
    last_snapshot = ""
    try:
        while True:
            job = JOBS.get(job_id)
            if job is None:
                await websocket.send_json({"error": "Job not found"})
                break
            summary = {
                "job_id": job_id,
                "status": job["status"],
                "current_stage": job["current_stage"],
                "stage_progress": job["stage_progress"],
                "logs": job["logs"],
                "has_stage1": job["stage1"] is not None,
                "has_stage2": job["stage2"] is not None,
                "has_stage3": job["stage3"] is not None,
                "has_stage4": job["stage4"] is not None,
                "error": job["error"],
            }
            snap = json.dumps(summary)
            if snap != last_snapshot:
                await websocket.send_text(snap)
                last_snapshot = snap
            if job["status"] in ("completed", "failed"):
                break
            await asyncio.sleep(0.25)
    except WebSocketDisconnect:
        pass


routes = [
    Route("/api/health", health, methods=["GET"]),
    Route("/api/presets", get_presets, methods=["GET"]),
    Route("/api/upload", upload_clip, methods=["POST"]),
    Route("/api/upload-surround", upload_surround, methods=["POST"]),
    Route("/api/pipeline/run", run_pipeline, methods=["POST"]),
    Route("/api/pipeline/latest", get_latest_job, methods=["GET"]),
    Route("/api/pipeline/status/{job_id}", get_job_status, methods=["GET"]),
    WebSocketRoute("/ws/jobs/{job_id}", ws_job_stream),
    Mount("/artifacts", app=StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts"),
    Mount("/clips", app=StaticFiles(directory=str(CLIPS_DIR)), name="clips"),
    Mount("/uploads", app=StaticFiles(directory=str(UPLOADS_DIR)), name="uploads"),
]

if FRONTEND_DIST.exists():
    routes.append(Mount("/", app=StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend"))

app = Starlette(debug=False, routes=routes)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
