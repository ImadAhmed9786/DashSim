"""Generates clean, realistic 4-camera Indian car footage (Front, Rear, Left ORVM, Right ORVM)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class ClipPreset:
    preset_id: str
    title: str
    location: str
    duration_s: float
    fps: float
    weather: str
    description: str


PRESETS: dict[str, ClipPreset] = {
    "surround_4cam_pothole_bump": ClipPreset(
        preset_id="surround_4cam_pothole_bump",
        title="4-Camera Car Rig (Front + Rear + L/R ORVMs) — Potholes, Puddles, Bumps, Toys & Rocks",
        location="Bengaluru Urban Corridor (Front, Rear, Left ORVM, Right ORVM)",
        duration_s=10.0,
        fps=15.0,
        weather="Post-Rain Wet Road + Potholes + Puddles + Speed Bumps + Small Objects",
        description=(
            "Synced 4-camera car footage (Front, Rear, Left ORVM, Right ORVM) containing potholes, "
            "water puddles, an instant unmarked speed bump, small fallen toys/rocks missed by OEM ADAS, "
            "and surrounding Indian traffic."
        ),
    ),
    "bengaluru_orr_rain": ClipPreset(
        preset_id="bengaluru_orr_rain",
        title="Bengaluru Outer Ring Road — Rainy Evening Cut-In & Puddles",
        location="Outer Ring Road, Bellandur, Bengaluru",
        duration_s=12.0,
        fps=15.0,
        weather="Wet Asphalt + Puddles + Auto-Rickshaw Cut-In",
        description=(
            "Rainy evening dashcam clip where an auto-rickshaw cuts across lanes over puddles "
            "while a scooter weaves into the left blind spot."
        ),
    ),
    "bengaluru_80kmh_pothole_cow": ClipPreset(
        preset_id="bengaluru_80kmh_pothole_cow",
        title="80 km/h Peripheral Ring Rd — Pothole, Speed Bump & Cow",
        location="Bengaluru NICE Corridor",
        duration_s=10.0,
        fps=15.0,
        weather="Dusk + Deep Pothole + Instant Speed Bump + Crossing Cow",
        description=(
            "High-speed clip where a deep pothole follows an instant speed bump while a stray cow "
            "steps into the lane."
        ),
    ),
}


def write_h264_mp4(frames_bgr: list[np.ndarray], out_path: Path, fps: float) -> Path:
    """Writes BGR frames to a browser-playable H.264 MP4 using imageio-ffmpeg when available."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not frames_bgr:
        raise ValueError("No frames to write")
    h, w = frames_bgr[0].shape[:2]

    try:
        import subprocess
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [
            ffmpeg_exe,
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-s",
            f"{w}x{h}",
            "-pix_fmt",
            "bgr24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-vcodec",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-preset",
            "ultrafast",
            "-movflags",
            "+faststart",
            str(out_path),
        ]
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        assert proc.stdin is not None
        for frame in frames_bgr:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait(timeout=30)
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path
    except Exception:
        pass

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for frame in frames_bgr:
        writer.write(frame)
    writer.release()
    return out_path


def _project_road_point(x_m: float, z_m: float, w: int, h: int) -> tuple[int, int, float]:
    z_clamped = max(2.2, z_m)
    fx = w * 0.78
    fy = h * 0.92
    cx = w * 0.5
    cy = h * 0.43
    cam_h = 1.42
    px = int(cx + (x_m / z_clamped) * fx)
    py = int(cy + (cam_h / z_clamped) * fy)
    scale = fx / z_clamped
    return px, py, scale


def _render_road_canvas(w: int, h: int, t: float, label: str) -> np.ndarray:
    """Renders a clean, noise-free Indian asphalt road backdrop for a camera view."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    horizon_y = int(h * 0.43)

    # Smooth twilight sky
    for y in range(horizon_y):
        alpha = y / max(1, horizon_y)
        frame[y, :] = [int(26 + 28 * alpha), int(28 + 30 * alpha), int(38 + 30 * alpha)]

    # Smooth uniform asphalt road (no artificial static grain)
    for y in range(horizon_y, h):
        alpha = (y - horizon_y) / max(1, h - horizon_y)
        frame[y, :] = [int(48 - 10 * alpha), int(50 - 10 * alpha), int(54 - 10 * alpha)]

    # Subtle roadside curb border
    p_l1, p_l2 = _project_road_point(-5.2, 3.0, w, h), _project_road_point(-5.2, 60.0, w, h)
    p_r1, p_r2 = _project_road_point(5.2, 3.0, w, h), _project_road_point(5.2, 60.0, w, h)
    cv2.line(frame, (p_l1[0], p_l1[1]), (p_l2[0], p_l2[1]), (72, 76, 82), 2)
    cv2.line(frame, (p_r1[0], p_r1[1]), (p_r2[0], p_r2[1]), (72, 76, 82), 2)

    # Dashed lane dividers
    for dash in range(7):
        z1 = 4.0 + ((dash * 9.0 - (t * 9.0)) % 60.0)
        z2 = z1 + 2.5
        for lx in (-1.75, 1.75):
            x1, y1, _ = _project_road_point(lx, z1, w, h)
            x2, y2, _ = _project_road_point(lx, z2, w, h)
            if horizon_y < y1 < h and horizon_y < y2 < h:
                cv2.line(frame, (x1, y1), (x2, y2), (165, 170, 178), max(1, (y1 - horizon_y) // 35))

    cv2.rectangle(frame, (0, 0), (w, 22), (10, 15, 24), -1)
    cv2.putText(frame, label, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (56, 189, 248), 1, cv2.LINE_AA)
    return frame


def _draw_road_hazard(
    canvas: np.ndarray,
    kind: str,
    x_m: float,
    z_m: float,
    w: int,
    h: int,
) -> None:
    """Draws distinct, physically scaled road anomalies and small missed objects."""
    if z_m < 2.6 or z_m > 52.0:
        return
    px, py, sc = _project_road_point(x_m, z_m, w, h)
    if py < int(h * 0.45) or py > h - 6:
        return

    if kind == "pothole":
        rx = max(12, int(0.85 * sc))
        ry = max(5, int(0.28 * sc))
        # Dark recessed pit with cracked rim
        cv2.ellipse(canvas, (px, py), (rx + 2, ry + 2), 0, 0, 360, (78, 82, 88), 2)
        cv2.ellipse(canvas, (px, py), (rx, ry), 0, 0, 360, (14, 15, 18), -1)

    elif kind == "puddle":
        rx = max(16, int(1.25 * sc))
        ry = max(6, int(0.36 * sc))
        # Glossy blue-slate water puddle
        cv2.ellipse(canvas, (px, py), (rx, ry), 0, 0, 360, (135, 102, 48), -1)
        cv2.ellipse(canvas, (px - rx // 4, py - ry // 5), (max(4, rx // 2), max(2, ry // 3)), 0, 0, 360, (175, 145, 90), -1)

    elif kind == "speed_bump":
        p1 = _project_road_point(-3.4, z_m, w, h)
        p2 = _project_road_point(3.4, z_m, w, h)
        thick = max(4, int(0.25 * sc))
        # Raised asphalt speed bump with faded yellow stripes
        cv2.line(canvas, (p1[0], p1[1]), (p2[0], p2[1]), (68, 72, 78), thick + 4)
        cv2.line(canvas, (p1[0], p1[1] - 1), (p2[0], p2[1] - 1), (65, 185, 235), max(2, thick // 2))

    elif kind == "toy_object":
        # Bright red/yellow fallen toy on asphalt (small object missed by OEM ADAS)
        bw = max(9, int(0.42 * sc))
        bh = max(8, int(0.38 * sc))
        cv2.rectangle(canvas, (px - bw // 2, py - bh), (px + bw // 2, py), (42, 48, 235), -1)
        cv2.rectangle(canvas, (px - bw // 4, py - bh - max(2, bh // 3)), (px + bw // 4, py - bh + 2), (45, 210, 250), -1)

    elif kind == "small_rock":
        # Angular grey-brown rock/brick obstacle on road
        bw = max(9, int(0.45 * sc))
        bh = max(7, int(0.32 * sc))
        pts = np.array(
            [
                [px - bw // 2, py],
                [px - bw // 3, py - bh],
                [px + bw // 4, py - bh + 1],
                [px + bw // 2, py],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(canvas, [pts], (125, 138, 155))
        cv2.polylines(canvas, [pts], True, (85, 92, 102), 1)


def _draw_indian_actor(
    canvas: np.ndarray,
    actor_type: str,
    x_m: float,
    z_m: float,
    w: int,
    h: int,
) -> None:
    if z_m < 2.8 or z_m > 55.0:
        return
    px, py, scale = _project_road_point(x_m, z_m, w, h)
    if py < int(h * 0.36) or py > h + 30 or px < -100 or px > w + 100:
        return

    if actor_type == "auto_rickshaw":
        bw = max(18, int(1.38 * scale))
        bh = max(22, int(1.68 * scale))
        x1, y1, x2, y2 = px - bw // 2, py - bh, px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + int(bh * 0.32)), (x2, y2), (32, 165, 48), -1)
        cv2.rectangle(canvas, (x1 + 2, y1), (x2 - 2, y1 + int(bh * 0.42)), (32, 210, 248), -1)
        cv2.rectangle(canvas, (x1 + int(bw * 0.2), y1 + int(bh * 0.1)), (x2 - int(bw * 0.2), y1 + int(bh * 0.36)), (28, 34, 42), -1)
        cv2.circle(canvas, (x1 + max(3, bw // 6), y2 - max(4, bh // 6)), max(2, bw // 12), (40, 45, 245), -1)
        cv2.circle(canvas, (x2 - max(3, bw // 6), y2 - max(4, bh // 6)), max(2, bw // 12), (40, 45, 245), -1)

    elif actor_type == "two_wheeler":
        bw = max(10, int(0.75 * scale))
        bh = max(18, int(1.48 * scale))
        x1, y1, x2, y2 = px - bw // 2, py - bh, px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + int(bh * 0.3)), (x2, y2), (185, 92, 48), -1)
        cv2.circle(canvas, (px, y1 + max(4, bh // 6)), max(3, bw // 3), (38, 42, 50), -1)

    elif actor_type == "car":
        bw = max(22, int(1.82 * scale))
        bh = max(18, int(1.45 * scale))
        x1, y1, x2, y2 = px - bw // 2, py - bh, px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + int(bh * 0.35)), (x2, y2), (195, 130, 85), -1)
        cv2.rectangle(canvas, (x1 + int(bw * 0.14), y1), (x2 - int(bw * 0.14), y1 + int(bh * 0.45)), (170, 115, 75), -1)

    elif actor_type == "pedestrian":
        bw = max(8, int(0.55 * scale))
        bh = max(18, int(1.65 * scale))
        x1, y1, x2, y2 = px - bw // 2, py - bh, px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + bh // 4), (x2, y2), (65, 175, 225), -1)
        cv2.circle(canvas, (px, y1 + bh // 7), max(3, bw // 2), (170, 200, 230), -1)

    elif actor_type == "cow_stray":
        bw = max(16, int(1.35 * scale))
        bh = max(16, int(1.35 * scale))
        x1, y1, x2, y2 = px - bw // 2, py - bh, px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + bh // 4), (x2, y2), (215, 220, 225), -1)
        cv2.circle(canvas, (x1 + bw // 5, y1 + bh // 3), max(3, bw // 5), (195, 195, 200), -1)


def stitch_four_cameras_to_mp4(
    front_path: Path,
    rear_path: Path | None,
    left_orvm_path: Path | None,
    right_orvm_path: Path | None,
    out_path: Path,
) -> Path:
    """Stitches up to 4 uploaded car camera clips (Front, Rear, Left ORVM, Right ORVM) into a synced 2x2 surround MP4."""
    caps = {
        "FRONT CAM": cv2.VideoCapture(str(front_path)),
        "REAR CAM": cv2.VideoCapture(str(rear_path)) if rear_path else None,
        "LEFT ORVM": cv2.VideoCapture(str(left_orvm_path)) if left_orvm_path else None,
        "RIGHT ORVM": cv2.VideoCapture(str(right_orvm_path)) if right_orvm_path else None,
    }
    fps = float(caps["FRONT CAM"].get(cv2.CAP_PROP_FPS) or 15.0)
    if fps <= 0 or fps > 120:
        fps = 15.0
    total_front = int(caps["FRONT CAM"].get(cv2.CAP_PROP_FRAME_COUNT) or 150)
    max_frames = 140
    stride = max(1, total_front // max_frames)
    eff_fps = max(8.0, fps / stride)

    qw, qh = 427, 240
    frames: list[np.ndarray] = []
    for f_i in range(max_frames):
        if stride > 1 and f_i > 0:
            for c in caps.values():
                if c is not None:
                    for _ in range(stride - 1):
                        c.grab()

        ret_f, f_img = caps["FRONT CAM"].read()
        if not ret_f:
            break
        quads = {}
        for name, cap in caps.items():
            if name == "FRONT CAM":
                img = f_img
            elif cap is not None:
                ok, tmp = cap.read()
                img = tmp if ok else f_img
            else:
                img = np.zeros((qh, qw, 3), dtype=np.uint8)
                cv2.putText(img, f"{name} (NO FEED)", (110, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (148, 163, 184), 1)
            q = cv2.resize(img, (qw, qh), interpolation=cv2.INTER_AREA)
            cv2.rectangle(q, (0, 0), (qw, 22), (10, 14, 22), -1)
            cv2.putText(q, name, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA)
            quads[name] = q
        top = np.hstack([quads["FRONT CAM"], quads["REAR CAM"]])
        bot = np.hstack([quads["LEFT ORVM"], quads["RIGHT ORVM"]])
        frames.append(np.vstack([top, bot]))
    for c in caps.values():
        if c is not None:
            c.release()
    return write_h264_mp4(frames, out_path, eff_fps)


def generate_indian_dashcam_clip(preset_id: str, out_path: Path) -> tuple[Path, ClipPreset]:
    """Renders clean, distinct 4-camera or single-dashcam Indian road footage with hazards & small objects."""
    preset = PRESETS.get(preset_id, PRESETS["surround_4cam_pothole_bump"])
    total_frames = int(preset.duration_s * preset.fps)

    if preset.preset_id == "surround_4cam_pothole_bump":
        qw, qh = 427, 240
        frames_4cam: list[np.ndarray] = []
        for i in range(total_frames):
            t = i / preset.fps
            loop_t = t % 10.0

            # 1. FRONT CAM: Speed bump + Pothole + Puddle + Toy + Small Rock + Auto-Rickshaw
            q_front = _render_road_canvas(qw, qh, loop_t, "FRONT CAM | ROAD & SMALL OBJECTS")
            _draw_road_hazard(q_front, "puddle", -1.4, max(4.5, 22.0 - loop_t * 1.6), qw, qh)
            _draw_road_hazard(q_front, "speed_bump", 0.0, max(4.5, 26.0 - loop_t * 1.8), qw, qh)
            _draw_road_hazard(q_front, "pothole", -0.35, max(4.5, 31.0 - loop_t * 1.9), qw, qh)
            _draw_road_hazard(q_front, "toy_object", 0.55, max(4.5, 19.0 - loop_t * 1.4), qw, qh)
            _draw_road_hazard(q_front, "small_rock", 1.35, max(4.5, 24.0 - loop_t * 1.5), qw, qh)
            auto_x = max(-0.1, 2.7 - max(0.0, (loop_t - 2.2) * 0.65))
            _draw_indian_actor(q_front, "auto_rickshaw", auto_x, max(7.0, 24.0 - loop_t * 0.8), qw, qh)

            # 2. REAR CAM: Following car + receding puddle
            q_rear = _render_road_canvas(qw, qh, -loop_t, "REAR CAM | TAILGATER & REAR ROAD")
            _draw_road_hazard(q_rear, "puddle", 1.2, 7.0 + loop_t * 1.4, qw, qh)
            _draw_indian_actor(q_rear, "car", 0.1, 13.5 + 1.4 * math.sin(loop_t), qw, qh)

            # 3. LEFT ORVM: Two-wheeler in blind spot + roadside pothole
            q_left = _render_road_canvas(qw, qh, loop_t, "LEFT ORVM | BLIND SPOT & SHOULDER")
            _draw_road_hazard(q_left, "pothole", -1.6, max(4.5, 18.0 - loop_t * 1.1), qw, qh)
            _draw_indian_actor(q_left, "two_wheeler", -0.7 + 0.4 * math.sin(loop_t * 1.5), 10.5 - 0.2 * loop_t, qw, qh)

            # 4. RIGHT ORVM: Stray cow / pedestrian + rock near curb
            q_right = _render_road_canvas(qw, qh, loop_t, "RIGHT ORVM | CURB & DEBRIS")
            _draw_road_hazard(q_right, "small_rock", 1.4, max(4.5, 16.0 - loop_t * 1.0), qw, qh)
            _draw_indian_actor(q_right, "pedestrian", 2.1, 14.0 - 0.35 * loop_t, qw, qh)

            top = np.hstack([q_front, q_rear])
            bot = np.hstack([q_left, q_right])
            grid = np.vstack([top, bot])
            cv2.line(grid, (qw, 0), (qw, qh * 2), (56, 189, 248), 2)
            cv2.line(grid, (0, qh), (qw * 2, qh), (56, 189, 248), 2)
            frames_4cam.append(grid)

        write_h264_mp4(frames_4cam, out_path, preset.fps)
        return out_path, preset

    # Single front dashcam presets
    w, h = 854, 480
    frames: list[np.ndarray] = []
    for i in range(total_frames):
        t = i / preset.fps
        frame = _render_road_canvas(w, h, t, f"FRONT DASHCAM | {preset.location}")
        if preset.preset_id == "bengaluru_80kmh_pothole_cow":
            _draw_road_hazard(frame, "speed_bump", 0.0, max(4.5, 34.0 - t * 2.7), w, h)
            _draw_road_hazard(frame, "pothole", -0.3, max(4.5, 40.0 - t * 2.7), w, h)
            _draw_road_hazard(frame, "small_rock", 0.9, max(4.5, 28.0 - t * 2.2), w, h)
            cow_x = -3.2 + min(3.2, max(0.0, (t - 2.0) * 0.65))
            _draw_indian_actor(frame, "cow_stray", cow_x, max(6.5, 42.0 - t * 2.8), w, h)
        else:
            _draw_road_hazard(frame, "puddle", -1.2, max(4.5, 24.0 - t * 1.4), w, h)
            _draw_road_hazard(frame, "toy_object", 0.4, max(4.5, 20.0 - t * 1.3), w, h)
            auto_x = max(-0.1, 2.9 - max(0.0, (t - 2.5) * 0.65))
            _draw_indian_actor(frame, "auto_rickshaw", auto_x, max(7.0, 24.0 - t * 0.9), w, h)
            _draw_indian_actor(frame, "two_wheeler", -2.0 + 0.5 * math.sin(t), 13.0, w, h)
        frames.append(frame)

    write_h264_mp4(frames, out_path, preset.fps)
    return out_path, preset
