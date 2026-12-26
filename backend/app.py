"""DashSim Backend API: Orchestrates Stages 1-4, streams live progress, and serves artifacts."""

from __future__ import annotations

import asyncio
import base64
import hmac
import json
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route, WebSocketRoute
from starlette.staticfiles import StaticFiles
from starlette.websockets import WebSocket, WebSocketDisconnect

from dashsim.adversarial_marl import run_stage3_adversarial_marl
from dashsim.audit_export import export_executive_pdf, export_hazards_csv, export_hazards_geojson
from dashsim.carla_runner import run_stage4_stress_test
from dashsim.corridor_tracker import CorridorTracker, DEFAULT_CORRIDOR_ID
from dashsim.gps_telemetry import parse_gps_file
from dashsim.route_traffic import clear_simulated_jams, compute_route_traffic, simulate_jam_on_segment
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
BATCH_PROJECTS: dict[str, dict[str, Any]] = {}
LATEST_BATCH_ID: str | None = None
CORRIDOR_TRACKER = CorridorTracker()
MOBILE_LOGGER_HTML = Path(__file__).resolve().parent.parent / "dashsim" / "mobile_logger.html"


def _auth_is_enabled() -> bool:
    return bool(os.environ.get("DASHSIM_API_KEY") or (os.environ.get("DASHSIM_BASIC_USER") and os.environ.get("DASHSIM_BASIC_PASS")))


def _check_auth(request: Request) -> bool:
    api_key = os.environ.get("DASHSIM_API_KEY", "")
    b_user = os.environ.get("DASHSIM_BASIC_USER", "")
    b_pass = os.environ.get("DASHSIM_BASIC_PASS", "")
    if not api_key and not (b_user and b_pass):
        return True

    hdr_key = request.headers.get("x-api-key", "") or request.query_params.get("api_key", "")
    auth_hdr = request.headers.get("authorization", "")
    if api_key and hdr_key and hmac.compare_digest(hdr_key, api_key):
        return True
    if api_key and auth_hdr.lower().startswith("bearer "):
        tok = auth_hdr[7:].strip()
        if hmac.compare_digest(tok, api_key):
            return True
    if b_user and b_pass and auth_hdr.lower().startswith("basic "):
        try:
            decoded = base64.b64decode(auth_hdr[6:].strip()).decode("utf-8")
            u, p = decoded.split(":", 1)
            if hmac.compare_digest(u, b_user) and hmac.compare_digest(p, b_pass):
                return True
        except Exception:
            pass
    return False


class ApiAuthMiddleware(BaseHTTPMiddleware):
    """Protects /api/* endpoints with API Key or Basic Auth when DASHSIM_API_KEY / DASHSIM_BASIC_USER are set."""

    async def dispatch(self, request: Request, call_next):
        path = request.url.path
        if path.startswith("/api/") and path not in ("/api/health", "/api/auth/status"):
            if not _check_auth(request):
                return JSONResponse(
                    {"error": "Unauthorized — provide X-API-Key, Bearer token, or Basic auth"},
                    status_code=401,
                    headers={"WWW-Authenticate": "Basic realm=\"DashSim SaaS\""},
                )
        return await call_next(request)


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
        gps_file_path = params.get("gps_file_path")
        gps_track = parse_gps_file(Path(gps_file_path)) if gps_file_path and Path(gps_file_path).exists() else None
        start_lat = float(params["start_lat"]) if params.get("start_lat") not in (None, "") else None
        start_lon = float(params["start_lon"]) if params.get("start_lon") not in (None, "") else None
        end_lat = float(params["end_lat"]) if params.get("end_lat") not in (None, "") else None
        end_lon = float(params["end_lon"]) if params.get("end_lon") not in (None, "") else None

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
            gps_track=gps_track,
            start_lat=start_lat,
            start_lon=start_lon,
            end_lat=end_lat,
            end_lon=end_lon,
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


async def auth_status(_: Request) -> JSONResponse:
    return JSONResponse({"auth_enabled": _auth_is_enabled()})


async def upload_gps(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "No GPS file field provided"}, status_code=400)
    filename = Path(upload.filename or "route.gpx").name
    safe_name = f"{uuid.uuid4().hex[:8]}_{filename}"
    dest = UPLOADS_DIR / safe_name
    dest.write_bytes(await upload.read())
    pts = parse_gps_file(dest)
    from dashsim.gps_telemetry import compute_route_distance_km

    return JSONResponse(
        {
            "filename": safe_name,
            "path": str(dest),
            "points_count": len(pts),
            "distance_km": compute_route_distance_km(pts),
            "start": pts[0].to_dict() if pts else None,
            "end": pts[-1].to_dict() if pts else None,
        }
    )


def _resolve_audit_target(request: Request) -> tuple[str, dict[str, Any], list[dict[str, Any]], list[dict[str, float]]] | None:
    batch_id = request.query_params.get("batch_id")
    job_id = request.query_params.get("job_id")
    if batch_id and batch_id in BATCH_PROJECTS:
        proj = BATCH_PROJECTS[batch_id]
        return (
            proj.get("project_name", f"Batch_{batch_id}"),
            proj.get("summary", {}),
            proj.get("geotagged_hazards", []),
            proj.get("gps_route", []),
        )
    target_job_id = job_id or LATEST_JOB_ID
    if not target_job_id or target_job_id not in JOBS:
        return None
    job = JOBS[target_job_id]
    s1 = job.get("stage1")
    if not s1:
        return None
    hazards = s1.get("geotagged_hazards", [])
    route_pts = s1.get("gps_route", [])
    summary = _compute_audit_summary(hazards, s1.get("distance_scanned_km", 0.0), s1.get("road_health_score", 100.0))
    return (s1.get("clip_name", f"Audit_{target_job_id}"), summary, hazards, route_pts)


def _compute_audit_summary(hazards: list[dict[str, Any]], distance_km: float, health_score: float) -> dict[str, Any]:
    potholes = [h for h in hazards if "Pothole" in str(h.get("hazard_type", ""))]
    severe = [h for h in hazards if abs(float(h.get("depth_cm", 0.0))) > 5.0 and h.get("raw_class") == "pothole"]
    puddles = [h for h in hazards if h.get("raw_class") == "puddle"]
    bumps = [h for h in hazards if h.get("raw_class") == "speed_bump"]
    debris = [h for h in hazards if h.get("raw_class") in ("toy_object", "small_rock")]
    return {
        "road_health_score": round(float(health_score), 1),
        "distance_scanned_km": round(float(distance_km), 3),
        "total_potholes": len(potholes),
        "severe_drops_gt5cm": len(severe),
        "waterlogging_zones": len(puddles),
        "speed_bumps": len(bumps),
        "road_debris": len(debris),
    }


async def export_csv(request: Request):
    resolved = _resolve_audit_target(request)
    if resolved is None:
        return JSONResponse({"error": "No completed audit job or batch found"}, status_code=404)
    title, _, hazards, _ = resolved
    out_path = ARTIFACTS_DIR / f"dashsim_audit_{uuid.uuid4().hex[:6]}.csv"
    export_hazards_csv(hazards, out_path)
    return FileResponse(str(out_path), filename=f"{Path(title).stem}_hazards.csv", media_type="text/csv")


async def export_geojson(request: Request):
    resolved = _resolve_audit_target(request)
    if resolved is None:
        return JSONResponse({"error": "No completed audit job or batch found"}, status_code=404)
    title, _, hazards, route_pts = resolved
    out_path = ARTIFACTS_DIR / f"dashsim_audit_{uuid.uuid4().hex[:6]}.geojson"
    export_hazards_geojson(hazards, route_pts, out_path)
    return FileResponse(str(out_path), filename=f"{Path(title).stem}_hazards.geojson", media_type="application/geo+json")


async def export_pdf(request: Request):
    resolved = _resolve_audit_target(request)
    if resolved is None:
        return JSONResponse({"error": "No completed audit job or batch found"}, status_code=404)
    title, summary, hazards, route_pts = resolved
    out_path = ARTIFACTS_DIR / f"dashsim_audit_{uuid.uuid4().hex[:6]}.pdf"
    export_executive_pdf(title, summary, hazards, route_pts, out_path)
    return FileResponse(str(out_path), filename=f"{Path(title).stem}_road_audit.pdf", media_type="application/pdf")


def _execute_batch_sync(batch_id: str, body: dict[str, Any]) -> None:
    proj = BATCH_PROJECTS[batch_id]
    try:
        clip_paths = [Path(p) for p in body.get("clip_paths", []) if Path(p).exists()]
        if not clip_paths:
            raise RuntimeError("No valid uploaded video paths provided for batch")
        ego_speed_kmh = float(body.get("ego_speed_kmh", 48.0))
        scan_full_video = bool(body.get("scan_full_video", True))
        gps_file_path = body.get("gps_file_path")
        gps_track = parse_gps_file(Path(gps_file_path)) if gps_file_path and Path(gps_file_path).exists() else None
        start_lat = float(body.get("start_lat", 12.9279))
        start_lon = float(body.get("start_lon", 77.6762))
        end_lat = float(body.get("end_lat", 12.9352))
        end_lon = float(body.get("end_lon", 77.6850))

        all_hazards: list[dict[str, Any]] = []
        all_route: list[dict[str, float]] = []
        total_dist = 0.0
        t_offset = 0.0
        n_clips = len(clip_paths)
        proj["status"] = "running"

        for idx, cpath in enumerate(clip_paths):
            seg_s_lat = start_lat + (end_lat - start_lat) * (idx / n_clips)
            seg_s_lon = start_lon + (end_lon - start_lon) * (idx / n_clips)
            seg_e_lat = start_lat + (end_lat - start_lat) * ((idx + 1) / n_clips)
            seg_e_lon = start_lon + (end_lon - start_lon) * ((idx + 1) / n_clips)

            s1 = run_stage1_perception(
                cpath,
                f"batch_{batch_id[:6]}_{idx+1:02d}",
                ARTIFACTS_DIR,
                scan_full_video=scan_full_video,
                ego_speed_kmh=ego_speed_kmh,
                gps_track=gps_track,
                start_lat=seg_s_lat,
                start_lon=seg_s_lon,
                end_lat=seg_e_lat,
                end_lon=seg_e_lon,
            )
            s1_dict = s1.to_dict()
            for h in s1_dict.get("geotagged_hazards", []):
                h["clip_index"] = idx + 1
                h["clip_name"] = cpath.name
                h["cumulative_timestamp_s"] = round(t_offset + float(h.get("timestamp_s", 0.0)), 2)
                all_hazards.append(h)
            all_route.extend(s1_dict.get("gps_route", []))
            total_dist += float(s1_dict.get("distance_scanned_km", 0.0))
            t_offset += float(s1_dict.get("duration_s", 0.0))
            proj["clips"].append(
                {
                    "clip_index": idx + 1,
                    "clip_name": cpath.name,
                    "duration_s": s1.duration_s,
                    "distance_km": s1.distance_scanned_km,
                    "annotated_video_url": s1.annotated_video_url,
                    "raw_video_url": s1.raw_video_url,
                    "hazards_count": len(s1_dict.get("geotagged_hazards", [])),
                }
            )
            proj["completed_clips"] = idx + 1
            proj["progress"] = round((idx + 1) / n_clips, 2)

        crit = sum(1 for h in all_hazards if h.get("severity") == "Critical")
        med = sum(1 for h in all_hazards if h.get("severity") == "Medium")
        low = sum(1 for h in all_hazards if h.get("severity") == "Low")
        penalty = (crit * 12.0 + med * 5.0 + low * 2.5) / max(0.35, total_dist * 1.8)
        health_score = round(max(12.0, min(100.0, 100.0 - penalty)), 1)

        proj["geotagged_hazards"] = all_hazards
        proj["gps_route"] = all_route
        proj["summary"] = _compute_audit_summary(all_hazards, total_dist, health_score)
        proj["status"] = "completed"
    except Exception as exc:
        proj["status"] = "failed"
        proj["error"] = str(exc)


async def run_batch(request: Request) -> JSONResponse:
    global LATEST_BATCH_ID
    try:
        body = await request.json()
    except Exception:
        body = {}
    batch_id = uuid.uuid4().hex[:10]
    LATEST_BATCH_ID = batch_id
    BATCH_PROJECTS[batch_id] = {
        "batch_id": batch_id,
        "project_name": body.get("project_name", f"Patrol Route {batch_id[:6]}"),
        "status": "queued",
        "progress": 0.0,
        "total_clips": len(body.get("clip_paths", [])),
        "completed_clips": 0,
        "clips": [],
        "geotagged_hazards": [],
        "gps_route": [],
        "summary": {},
        "error": None,
    }
    loop = asyncio.get_running_loop()
    loop.run_in_executor(None, _execute_batch_sync, batch_id, body)
    return JSONResponse({"batch_id": batch_id, "status": "queued"})


async def get_batch_status(request: Request) -> JSONResponse:
    batch_id = request.path_params["batch_id"]
    proj = BATCH_PROJECTS.get(batch_id)
    if proj is None:
        return JSONResponse({"error": "Batch project not found"}, status_code=404)
    return JSONResponse(proj)


async def get_latest_batch(_: Request) -> JSONResponse:
    if LATEST_BATCH_ID is None or LATEST_BATCH_ID not in BATCH_PROJECTS:
        return JSONResponse({"batch": None})
    return JSONResponse({"batch": BATCH_PROJECTS[LATEST_BATCH_ID]})


async def traffic_ping(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    pings = body.get("pings") if isinstance(body, dict) and "pings" in body else (body if isinstance(body, list) else [body])
    result = CORRIDOR_TRACKER.ingest_pings(pings)
    return JSONResponse(result)


async def traffic_live(request: Request) -> JSONResponse:
    corridor_id = request.query_params.get("corridor_id", DEFAULT_CORRIDOR_ID)
    window_s = float(request.query_params.get("window_s", "180"))
    return JSONResponse(CORRIDOR_TRACKER.get_live_corridor_traffic(corridor_id=corridor_id, window_s=window_s))


async def traffic_route(request: Request) -> JSONResponse:
    origin = request.query_params.get("origin", "Electronic City").strip()
    destination = request.query_params.get("destination", "Silk Board").strip()
    if not origin or not destination:
        return JSONResponse({"error": "Both origin and destination are required"}, status_code=400)
    try:
        loop = asyncio.get_running_loop()
        res = await loop.run_in_executor(None, compute_route_traffic, origin, destination, CORRIDOR_TRACKER)
        return JSONResponse(res)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=404)
    except Exception as exc:
        return JSONResponse({"error": f"Route lookup failed: {exc}"}, status_code=500)


async def traffic_simulate_jam(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        body = {}
    segment_id = str(body.get("segment_id") or "")
    lat = body.get("lat")
    lon = body.get("lon")
    if not segment_id or lat is None or lon is None:
        return JSONResponse({"error": "segment_id, lat, and lon are required"}, status_code=400)
    entry = simulate_jam_on_segment(
        segment_id=segment_id,
        lat=float(lat),
        lon=float(lon),
        hazard_type=str(body.get("hazard_type", "Deep Pothole")),
        depth_cm=float(body.get("depth_cm", -18.2)),
        speed_kmh=float(body.get("speed_kmh", 6.5)),
        pcu_density=float(body.get("pcu_density", 18.5)),
        tracker=CORRIDOR_TRACKER,
    )
    return JSONResponse({"status": "jam_injected", "jam": entry})


async def traffic_clear_jams(_: Request) -> JSONResponse:
    return JSONResponse({"cleared": clear_simulated_jams()})


async def traffic_corridors(_: Request) -> JSONResponse:
    return JSONResponse({"corridors": CORRIDOR_TRACKER.list_corridors()})


async def traffic_calibrate(request: Request) -> JSONResponse:
    try:
        body = await request.json()
    except Exception:
        return JSONResponse({"error": "Invalid JSON body"}, status_code=400)
    observations = body.get("observations") if isinstance(body, dict) else body
    if not isinstance(observations, list):
        return JSONResponse({"error": "Expected observations list"}, status_code=400)
    return JSONResponse(CORRIDOR_TRACKER.calibrate_from_telemetry(observations))


async def mobile_logger_page(_: Request) -> HTMLResponse:
    if MOBILE_LOGGER_HTML.exists():
        return HTMLResponse(MOBILE_LOGGER_HTML.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>DashSim Mobile Logger not found</h1>", status_code=404)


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
    Route("/api/auth/status", auth_status, methods=["GET"]),
    Route("/api/presets", get_presets, methods=["GET"]),
    Route("/api/upload", upload_clip, methods=["POST"]),
    Route("/api/upload-gps", upload_gps, methods=["POST"]),
    Route("/api/upload-surround", upload_surround, methods=["POST"]),
    Route("/api/pipeline/run", run_pipeline, methods=["POST"]),
    Route("/api/pipeline/latest", get_latest_job, methods=["GET"]),
    Route("/api/pipeline/status/{job_id}", get_job_status, methods=["GET"]),
    Route("/api/batch/run", run_batch, methods=["POST"]),
    Route("/api/batch/latest", get_latest_batch, methods=["GET"]),
    Route("/api/batch/status/{batch_id}", get_batch_status, methods=["GET"]),
    Route("/api/export/csv", export_csv, methods=["GET"]),
    Route("/api/export/geojson", export_geojson, methods=["GET"]),
    Route("/api/export/pdf", export_pdf, methods=["GET"]),
    Route("/api/traffic/ping", traffic_ping, methods=["POST"]),
    Route("/api/traffic/live", traffic_live, methods=["GET"]),
    Route("/api/traffic/route", traffic_route, methods=["GET"]),
    Route("/api/traffic/simulate-jam", traffic_simulate_jam, methods=["POST"]),
    Route("/api/traffic/clear-jams", traffic_clear_jams, methods=["POST"]),
    Route("/api/traffic/corridors", traffic_corridors, methods=["GET"]),
    Route("/api/traffic/calibrate", traffic_calibrate, methods=["POST"]),
    Route("/mobile-logger", mobile_logger_page, methods=["GET"]),
    WebSocketRoute("/ws/jobs/{job_id}", ws_job_stream),
    Mount("/artifacts", app=StaticFiles(directory=str(ARTIFACTS_DIR)), name="artifacts"),
    Mount("/clips", app=StaticFiles(directory=str(CLIPS_DIR)), name="clips"),
    Mount("/uploads", app=StaticFiles(directory=str(UPLOADS_DIR)), name="uploads"),
]

if FRONTEND_DIST.exists():
    routes.append(Mount("/", app=StaticFiles(directory=str(FRONTEND_DIST), html=True), name="frontend"))

app = Starlette(debug=False, routes=routes)
app.add_middleware(ApiAuthMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
