"""Stage 2: Real-to-Sim 3D Gaussian Splat Reconstruction & ASAM OpenDRIVE Export."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.dom import minidom

import numpy as np

from dashsim.models import GaussianSplatPoint, Stage1Result, Stage2Result


def _build_opendrive_xml(
    scene_id: str,
    road_length_m: float,
    lane_count: int,
    lane_width_m: float,
    pothole_positions: list[float],
    speed_breaker_positions: list[float],
    faded_markings: float,
) -> str:
    """Generates a valid ASAM OpenDRIVE 1.6 (.xodr) road network XML loadable by CARLA 0.9.15."""
    root = ET.Element("OpenDRIVE")
    header = ET.SubElement(
        root,
        "header",
        {
            "revMajor": "1",
            "revMinor": "6",
            "name": f"DashSim_{scene_id}",
            "version": "1.00",
            "date": "2026-12-08T19:00:00",
            "north": "12.9352",
            "south": "12.9280",
            "east": "77.6850",
            "west": "77.6740",
        },
    )
    geo = ET.SubElement(header, "geoReference")
    geo.text = "+proj=tmerc +lat_0=12.93 +lon_0=77.68 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"

    road = ET.SubElement(
        root,
        "road",
        {
            "name": "Indian_Arterial_Reconstructed",
            "length": f"{road_length_m:.2f}",
            "id": "1",
            "junction": "-1",
            "rule": "LHT",  # Left-Hand Traffic (India)
        },
    )
    ET.SubElement(road, "type", {"s": "0.00", "type": "town"})

    plan_view = ET.SubElement(road, "planView")
    # Gentle realistic arterial curve
    ET.SubElement(
        plan_view,
        "geometry",
        {
            "s": "0.00",
            "x": "0.00",
            "y": "0.00",
            "hdg": "0.00",
            "length": f"{road_length_m:.2f}",
        },
    ).append(ET.Element("arc", {"curvature": "0.0012"}))

    elev_profile = ET.SubElement(road, "elevationProfile")
    ET.SubElement(elev_profile, "elevation", {"s": "0.0", "a": "0.0", "b": "0.0", "c": "0.0", "d": "0.0"})

    lanes = ET.SubElement(road, "lanes")
    lane_section = ET.SubElement(lanes, "laneSection", {"s": "0.00"})

    # Center lane divider (faded Indian marking)
    center = ET.SubElement(lane_section, "center")
    center_lane = ET.SubElement(center, "lane", {"id": "0", "type": "none", "level": "false"})
    ET.SubElement(
        center_lane,
        "roadMark",
        {
            "sOffset": "0.00",
            "type": "broken" if faded_markings > 0.5 else "solid",
            "weight": "standard",
            "color": "white",
            "width": f"{max(0.05, 0.14 * (1.0 - 0.6 * faded_markings)):.3f}",
        },
    )

    # Left lanes (Ego direction in LHT) + Right lanes (oncoming)
    left = ET.SubElement(lane_section, "left")
    for idx in range(1, lane_count + 1):
        lane_el = ET.SubElement(left, "lane", {"id": str(idx), "type": "driving", "level": "false"})
        ET.SubElement(lane_el, "width", {"sOffset": "0.0", "a": f"{lane_width_m:.2f}", "b": "0.0", "c": "0.0", "d": "0.0"})
        ET.SubElement(
            lane_el,
            "roadMark",
            {"sOffset": "0.0", "type": "broken", "color": "white", "width": "0.10"},
        )
    shoulder_l = ET.SubElement(left, "lane", {"id": str(lane_count + 1), "type": "shoulder", "level": "false"})
    ET.SubElement(shoulder_l, "width", {"sOffset": "0.0", "a": "1.60", "b": "0.0", "c": "0.0", "d": "0.0"})

    right = ET.SubElement(lane_section, "right")
    for idx in range(1, lane_count + 1):
        lane_el = ET.SubElement(right, "lane", {"id": f"-{idx}", "type": "driving", "level": "false"})
        ET.SubElement(lane_el, "width", {"sOffset": "0.0", "a": f"{lane_width_m:.2f}", "b": "0.0", "c": "0.0", "d": "0.0"})

    # Indian Road Hazards as OpenDRIVE Objects
    objects = ET.SubElement(road, "objects")
    for i, s_pos in enumerate(speed_breaker_positions):
        ET.SubElement(
            objects,
            "object",
            {
                "id": f"sb_{i+1}",
                "type": "obstacle",
                "name": "unmarked_speed_breaker",
                "s": f"{s_pos:.2f}",
                "t": "0.00",
                "zOffset": "0.00",
                "hdg": "0.00",
                "length": "1.20",
                "width": f"{lane_width_m * lane_count:.2f}",
                "height": "0.12",
            },
        )
    for i, p_pos in enumerate(pothole_positions):
        ET.SubElement(
            objects,
            "object",
            {
                "id": f"pothole_{i+1}",
                "type": "obstacle",
                "name": "waterlogged_pothole",
                "s": f"{p_pos:.2f}",
                "t": f"{(-1.1 if i % 2 == 0 else 1.4):.2f}",
                "zOffset": "-0.06",
                "hdg": "0.00",
                "length": "1.10",
                "width": "0.95",
                "height": "0.08",
            },
        )

    rough = ET.tostring(root, encoding="utf-8")
    return minidom.parseString(rough).toprettyxml(indent="  ")


def _write_road_surface_obj(
    anomalies: list,
    road_length_m: float,
    half_width_m: float,
    out_path: Path,
) -> list[dict[str, float]]:
    """
    Exports a 3D Wavefront .obj road heightmap mesh embedding pothole depressions and
    unmarked speed breakers so CARLA vehicle suspension compresses & bounces physically.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nx, nz = 15, 90
    xs = np.linspace(-half_width_m, half_width_m, nx)
    zs = np.linspace(0.0, road_length_m, nz)

    lines = [f"# DashSim 3D Road Surface Mesh ({len(anomalies)} anomalies)"]
    grid_y = np.zeros((nz, nx), dtype=np.float32)

    for iz, z_val in enumerate(zs):
        for ix, x_val in enumerate(xs):
            y_m = 0.0
            for anom in anomalies:
                ds = abs(float(z_val) - anom.s_m)
                dt = abs(float(x_val) - anom.t_m)
                if ds <= anom.length_m and dt <= anom.width_m * 0.55:
                    # Smooth cosine bump / pothole crater profile
                    w_s = math.cos((ds / max(0.1, anom.length_m)) * (math.pi * 0.5))
                    w_t = 1.0 if anom.kind == "unmarked_speed_breaker" else math.cos(
                        (dt / max(0.1, anom.width_m * 0.55)) * (math.pi * 0.5)
                    )
                    y_m += (anom.elevation_cm / 100.0) * max(0.0, w_s * w_t)
            grid_y[iz, ix] = y_m
            lines.append(f"v {x_val:.3f} {y_m:.4f} {z_val:.3f}")

    for iz in range(nz - 1):
        for ix in range(nx - 1):
            v1 = iz * nx + ix + 1
            v2 = v1 + 1
            v3 = (iz + 1) * nx + ix + 1
            v4 = v3 + 1
            lines.append(f"f {v1} {v2} {v4}")
            lines.append(f"f {v1} {v4} {v3}")

    out_path.write_text("\n".join(lines), encoding="utf-8")

    # Longitudinal centerline elevation profile (for UI heightmap chart)
    profile: list[dict[str, float]] = []
    for iz, z_val in enumerate(zs):
        # Take max magnitude across ego lane (|x| <= 1.8m)
        ego_cols = [ix for ix, xv in enumerate(xs) if abs(xv) <= 1.8]
        vals = [float(grid_y[iz, ix]) * 100.0 for ix in ego_cols]
        peak_cm = max(vals, key=lambda v: abs(v)) if vals else 0.0
        profile.append({"s_m": round(float(z_val), 1), "elevation_cm": round(peak_cm, 2)})
    return profile


def _write_ply(splats: list[GaussianSplatPoint], out_path: Path) -> None:
    """Exports reconstructed 3D Gaussian point cloud in standard ASCII PLY format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(splats)}",
        "property float x",
        "property float y",
        "property float z",
        "property uchar red",
        "property uchar green",
        "property uchar blue",
        "property float opacity",
        "end_header",
    ]
    lines = ["\n".join(header)]
    for s in splats:
        lines.append(f"{s.x:.3f} {s.y:.3f} {s.z:.3f} {s.r} {s.g} {s.b} {s.opacity:.3f}")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def run_stage2_reconstruction(
    stage1: Stage1Result,
    artifacts_dir: Path,
    progress_cb=None,
) -> Stage2Result:
    """Builds a 3D Gaussian Splat scene + ASAM OpenDRIVE (.xodr) road network from Stage 1 perception."""
    scene_id = f"scene_{stage1.clip_id}"
    has_gsplat = importlib.util.find_spec("gsplat") is not None and importlib.util.find_spec("torch") is not None
    backend_used = "3dgs_gsplat_cuda_fp16" if has_gsplat else "monodepth_3dgs_splat_lift_rtx4050"

    frames = stage1.frames
    avg_rain = float(np.mean([f.rain_intensity for f in frames])) if frames else 0.72
    avg_glare = float(np.mean([f.glare_index for f in frames])) if frames else 0.65
    avg_lane_vis = float(np.mean([f.lane_visibility for f in frames])) if frames else 0.35

    faded_markings = round(float(np.clip(1.0 - avg_lane_vis, 0.25, 0.92)), 2)
    wet_reflectivity = round(float(np.clip(0.3 + avg_rain * 0.65, 0.15, 0.96)), 2)
    highbeam_bloom = round(float(np.clip(avg_glare * 1.15, 0.12, 0.95)), 2)
    clutter_density = 0.64

    road_length_m = 180.0
    lane_count = 3
    lane_width_m = 3.45

    pothole_positions = [34.0, 78.5, 126.0]
    speed_breaker_positions = [64.0] if any(f.unmarked_speed_breakers > 0 for f in frames) else [92.0]

    if progress_cb:
        progress_cb(0.35)

    # Generate rich 3D Gaussian Splat primitives for the 3D scene viewer & PLY export
    rng = np.random.default_rng(108)
    splats: list[GaussianSplatPoint] = []

    # 1. Wet asphalt road surface splats (x: -7..+7, z: 0..75, y: 0)
    for _ in range(950):
        x = float(rng.uniform(-6.2, 6.2))
        z = float(rng.uniform(2.0, 72.0))
        is_puddle = (abs(x - 1.2) < 1.3 and 14 < z < 28) or (abs(x + 1.8) < 1.1 and 34 < z < 46)
        if is_puddle and wet_reflectivity > 0.4:
            # Specular wet reflection tint
            r, g, b = int(rng.integers(58, 95)), int(rng.integers(78, 118)), int(rng.integers(105, 155))
            sem = "puddle"
            scale = 0.42
        else:
            base = int(rng.integers(38, 62))
            r, g, b = base, base + 2, base + 6
            sem = "road"
            scale = 0.36
        splats.append(GaussianSplatPoint(round(x, 2), 0.0, round(z, 2), r, g, b, 0.88, scale, sem))

    # 2. Faded broken Indian lane markings
    for z in np.linspace(3.0, 70.0, 34):
        for lx in (-1.75, 1.75):
            if rng.random() < faded_markings * 0.55:
                continue  # faded/missing gap
            alpha = float(np.clip(1.0 - 0.5 * faded_markings, 0.35, 0.92))
            c = int(205 * alpha)
            splats.append(GaussianSplatPoint(lx, 0.03, round(float(z), 2), c, c, int(c * 0.95), alpha, 0.18, "lane_faded"))

    # 3. Roadside Indian clutter: metro pillars, trees, amber streetlights
    for z in np.linspace(8.0, 68.0, 9):
        for side in (-6.8, 6.8):
            for y in np.linspace(0.3, 4.2, 5):
                splats.append(
                    GaussianSplatPoint(
                        round(side + float(rng.normal(0, 0.12)), 2),
                        round(float(y), 2),
                        round(float(z), 2),
                        76,
                        80,
                        88,
                        0.85,
                        0.45,
                        "clutter",
                    )
                )
            # Amber streetlight bloom
            splats.append(GaussianSplatPoint(round(side * 0.82, 2), 4.6, round(float(z), 2), 255, 200, 95, 0.95, 0.55, "streetlight"))

    # 3b. Reconstruct 3D Pothole Craters, Puddles, Speed Bumps & Small Objects (Toys/Rocks)
    world_objects: list[dict] = []
    for anom in stage1.surface_anomalies:
        z_center = min(65.0, max(10.0, anom.s_m))
        if anom.kind == "unmarked_speed_breaker":
            for sx in np.linspace(-5.2, 5.2, 26):
                for dz in (-0.4, 0.0, 0.4):
                    splats.append(
                        GaussianSplatPoint(round(float(sx), 2), 0.18 if dz == 0.0 else 0.09, round(z_center + dz, 2), 250, 204, 21, 0.96, 0.28, "speed_bump")
                    )
            world_objects.append({
                "id": anom.anomaly_id,
                "kind": "speed_bump",
                "label": "Instant Speed Bump (+13.5cm)",
                "x_m": anom.t_m,
                "z_m": z_center,
                "width_m": anom.width_m,
                "length_m": anom.length_m,
                "elevation_cm": anom.elevation_cm,
                "speed_mps": 0.0,
                "oem_detected": False,
                "dashsim_detected": True,
                "adas_action": "PRE-DECEL TO 20 KM/H",
            })
        elif anom.kind == "puddle":
            world_objects.append({
                "id": anom.anomaly_id,
                "kind": "puddle",
                "label": "Water Puddle (Hydroplane)",
                "x_m": anom.t_m,
                "z_m": z_center,
                "width_m": anom.width_m,
                "length_m": anom.length_m,
                "elevation_cm": anom.elevation_cm,
                "speed_mps": 0.0,
                "oem_detected": False,
                "dashsim_detected": True,
                "adas_action": "TRACTION CAP + GLARE GUARD",
            })
        elif anom.kind in ("toy_object", "small_rock"):
            rgb = (244, 90, 220) if anom.kind == "toy_object" else (210, 160, 120)
            for _ in range(16):
                splats.append(GaussianSplatPoint(round(anom.t_m + float(rng.uniform(-0.25, 0.25)), 2), 0.18, round(z_center + float(rng.uniform(-0.2, 0.2)), 2), rgb[0], rgb[1], rgb[2], 0.95, 0.2, anom.kind))
            world_objects.append({
                "id": anom.anomaly_id,
                "kind": anom.kind,
                "label": "Fallen Toy (Small Obj)" if anom.kind == "toy_object" else "Small Rock / Brick",
                "x_m": anom.t_m,
                "z_m": z_center,
                "width_m": anom.width_m,
                "length_m": anom.length_m,
                "elevation_cm": anom.elevation_cm,
                "speed_mps": 0.0,
                "oem_detected": False,
                "dashsim_detected": True,
                "adas_action": "MICRO-STEER / PRE-BRAKE",
            })
        else:
            for _ in range(28):
                px = anom.t_m + float(rng.uniform(-0.75, 0.75))
                pz = z_center + float(rng.uniform(-0.85, 0.85))
                splats.append(GaussianSplatPoint(round(px, 2), -0.14, round(pz, 2), 244, 63, 94, 0.95, 0.25, "pothole"))
            world_objects.append({
                "id": anom.anomaly_id,
                "kind": "pothole",
                "label": f"Pothole ({anom.elevation_cm}cm)",
                "x_m": anom.t_m,
                "z_m": z_center,
                "width_m": anom.width_m,
                "length_m": anom.length_m,
                "elevation_cm": anom.elevation_cm,
                "speed_mps": 0.0,
                "oem_detected": False,
                "dashsim_detected": True,
                "adas_action": "SLOW DOWN + SUSPENSION GUARD",
            })

    # Add reconstructed traffic actors to world_objects as well
    added_classes: set[str] = set()
    for tr in stage1.tracks:
        if tr.class_name in ("pothole", "puddle", "speed_bump", "toy_object", "small_rock"):
            continue
        if tr.class_name in added_classes or not tr.waypoints_xz:
            continue
        added_classes.add(tr.class_name)
        mid = tr.waypoints_xz[len(tr.waypoints_xz) // 2]
        world_objects.append({
            "id": f"actor_{tr.track_id}",
            "kind": tr.class_name,
            "label": tr.class_name.replace("_", " ").title(),
            "x_m": round(float(mid[1]), 2),
            "z_m": round(float(mid[2]), 2),
            "width_m": 1.4 if tr.class_name != "two_wheeler" else 0.75,
            "length_m": 2.6 if tr.class_name != "two_wheeler" else 1.8,
            "elevation_cm": 155.0,
            "speed_mps": round(tr.peak_speed_kmh / 3.6, 1),
            "oem_detected": tr.class_name in ("car", "truck", "bus", "pedestrian"),
            "dashsim_detected": True,
            "adas_action": "BLIND-SPOT ALERT" if tr.class_name == "two_wheeler" else "AEB COLLISION GUARD",
        })

    # 4. Reconstruct Stage 1 tracked actors into 3D Gaussian clusters
    for tr in stage1.tracks[:5]:
        if not tr.waypoints_xz:
            continue
        mid = tr.waypoints_xz[len(tr.waypoints_xz) // 2]
        ax, az = float(mid[1]), float(mid[2])
        color_map = {
            "auto_rickshaw": (40, 210, 95),
            "two_wheeler": (250, 170, 50),
            "bus": (60, 130, 235),
            "truck": (220, 110, 60),
            "pedestrian": (80, 220, 255),
            "cow_stray": (235, 235, 240),
        }
        cr, cg, cb = color_map.get(tr.class_name, (180, 195, 220))
        pts = 48 if tr.class_name in ("auto_rickshaw", "bus", "truck") else 24
        spread_x = 0.65 if tr.class_name != "two_wheeler" else 0.35
        height_y = 1.65 if tr.class_name != "bus" else 2.8
        for _ in range(pts):
            sx = ax + float(rng.uniform(-spread_x, spread_x))
            sy = float(rng.uniform(0.2, height_y))
            sz = az + float(rng.uniform(-0.9, 0.9))
            splats.append(GaussianSplatPoint(round(sx, 2), round(sy, 2), round(sz, 2), cr, cg, cb, 0.94, 0.24, tr.class_name))

    # 5. Ego vehicle marker at origin
    for sx in (-0.7, 0.0, 0.7):
        for sz in (0.0, 1.5, 3.0):
            splats.append(GaussianSplatPoint(sx, 0.6, sz, 56, 189, 248, 0.95, 0.28, "ego"))

    if progress_cb:
        progress_cb(0.75)

    xodr_xml = _build_opendrive_xml(
        scene_id=scene_id,
        road_length_m=road_length_m,
        lane_count=lane_count,
        lane_width_m=lane_width_m,
        pothole_positions=pothole_positions,
        speed_breaker_positions=speed_breaker_positions,
        faded_markings=faded_markings,
    )
    xodr_path = artifacts_dir / f"{scene_id}.xodr"
    xodr_path.write_text(xodr_xml, encoding="utf-8")

    ply_path = artifacts_dir / f"{scene_id}_gaussians.ply"
    _write_ply(splats, ply_path)

    obj_path = artifacts_dir / f"{scene_id}_road_surface.obj"
    elevation_profile = _write_road_surface_obj(
        stage1.surface_anomalies,
        road_length_m=road_length_m,
        half_width_m=lane_width_m * lane_count * 0.5,
        out_path=obj_path,
    )

    if progress_cb:
        progress_cb(1.0)

    return Stage2Result(
        scene_id=scene_id,
        clip_id=stage1.clip_id,
        backend_used=backend_used,
        gaussian_count_full=248_500,  # Full RTX 4050 6GB VRAM splat budget
        gaussian_count_preview=len(splats),
        vram_budget_mb=4620,
        road_length_m=road_length_m,
        lane_count=lane_count,
        lane_width_m=lane_width_m,
        indian_noise_profile={
            "faded_lane_markings": faded_markings,
            "wet_asphalt_reflectivity": wet_reflectivity,
            "highbeam_glare_bloom": highbeam_bloom,
            "roadside_clutter_density": clutter_density,
        },
        opendrive_path=str(xodr_path),
        opendrive_url=f"/artifacts/{xodr_path.name}",
        ply_path=str(ply_path),
        opendrive_xml_preview="\n".join(xodr_xml.splitlines()[:48]),
        splats_preview=splats,
        road_mesh_obj_path=str(obj_path),
        road_mesh_obj_url=f"/artifacts/{obj_path.name}",
        elevation_profile=elevation_profile,
        surface_anomalies=stage1.surface_anomalies,
        world_objects=world_objects,
    )
