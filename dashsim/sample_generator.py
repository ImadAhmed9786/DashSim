"""Generates realistic synthetic Indian dashcam clips for instant pipeline execution."""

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
        title="4-Camera Rig (Front + Rear + L/R ORVMs) — Potholes & Speed Bumps",
        location="Bengaluru ORR (Front, Rear, Left ORVM, Right ORVM)",
        duration_s=10.0,
        fps=15.0,
        weather="Monsoon Dusk + Deep Pothole + Instant Speed Bump + Blind-Spot Scooter",
        description=(
            "Synced 4-camera car rig (Front, Rear, Left ORVM, Right ORVM) capturing an unmarked "
            "speed bump, deep pothole, auto-rickshaw cut-in, and ORVM blind-spot scooter."
        ),
    ),
    "bengaluru_orr_rain": ClipPreset(
        preset_id="bengaluru_orr_rain",
        title="Bengaluru Outer Ring Road — Rainy Evening Cut-In",
        location="Outer Ring Road, Bellandur, Bengaluru",
        duration_s=15.0,
        fps=15.0,
        weather="Monsoon Rain + Wet Asphalt Glare + Dim Streetlights",
        description=(
            "15-second rainy evening dashcam clip where an auto-rickshaw cuts sharply "
            "across lanes in front of the ego car while a scooter weaves into the left blind spot."
        ),
    ),
    "highway_night_chaos": ClipPreset(
        preset_id="highway_night_chaos",
        title="NH-44 Night Glare — Unmarked Speed Breaker & Stray Hazard",
        location="NH-44 Outskirts, Tumakuru Corridor",
        duration_s=12.0,
        fps=15.0,
        weather="Night + High-Beam Glare + Faded Lane Markings",
        description=(
            "High-beam oncoming truck glare hides an unmarked speed breaker, parked bus "
            "pedestrian occlusion, and a stray cow near the shoulder."
        ),
    ),
    "bengaluru_80kmh_pothole_cow": ClipPreset(
        preset_id="bengaluru_80kmh_pothole_cow",
        title="80 km/h Peripheral Ring Rd — Pothole, Speed Breaker & Cow",
        location="Bengaluru NICE / Peripheral Corridor (360° Nexon EV Rig)",
        duration_s=10.0,
        fps=15.0,
        weather="Rainy Dusk + Deep Pothole + Unmarked Bump + Crossing Cow",
        description=(
            "10-second 80 km/h clip where a deep pothole follows an unmarked speed breaker "
            "while a stray cow steps into the carriageway from the left."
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
        import imageio_ffmpeg
        import subprocess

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
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        assert proc.stdin is not None
        for frame in frames_bgr:
            proc.stdin.write(frame.tobytes())
        proc.stdin.close()
        proc.wait(timeout=30)
        if out_path.exists() and out_path.stat().st_size > 0:
            return out_path
    except Exception:
        pass

    # Fallback to OpenCV mp4v
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, fps, (w, h))
    for frame in frames_bgr:
        writer.write(frame)
    writer.release()
    return out_path


def _project_road_point(x_m: float, z_m: float, w: int, h: int) -> tuple[int, int, float]:
    """Simple pinhole projection from road coordinates (x right, z forward, camera h=1.4m)."""
    z_clamped = max(2.0, z_m)
    fx = w * 0.78
    fy = h * 0.92
    cx = w * 0.5
    cy = h * 0.44
    cam_h = 1.42
    px = int(cx + (x_m / z_clamped) * fx)
    py = int(cy + (cam_h / z_clamped) * fy)
    scale = fx / z_clamped
    return px, py, scale


def _draw_indian_actor(
    canvas: np.ndarray,
    actor_type: str,
    x_m: float,
    z_m: float,
    w: int,
    h: int,
    wet_glare: float,
    night_factor: float,
) -> None:
    px, py, scale = _project_road_point(x_m, z_m, w, h)
    if py < int(h * 0.35) or py > h + 40 or px < -120 or px > w + 120:
        return

    if actor_type == "auto_rickshaw":
        bw = max(18, int(1.38 * scale))
        bh = max(22, int(1.68 * scale))
        x1, y1 = px - bw // 2, py - bh
        x2, y2 = px + bw // 2, py
        # Classic Indian green/yellow auto-rickshaw body
        cv2.rectangle(canvas, (x1, y1 + int(bh * 0.32)), (x2, y2), (24, 155, 38), -1)
        cv2.rectangle(canvas, (x1 + 2, y1), (x2 - 2, y1 + int(bh * 0.42)), (25, 200, 245), -1)
        # Rear windshield
        cv2.rectangle(canvas, (x1 + int(bw * 0.2), y1 + int(bh * 0.1)), (x2 - int(bw * 0.2), y1 + int(bh * 0.36)), (28, 34, 42), -1)
        # Taillights (dimmed/masked by rain glare)
        tl_alpha = max(0.35, 1.0 - 0.55 * wet_glare)
        tl_color = (int(40 * tl_alpha), int(40 * tl_alpha), int(255 * tl_alpha))
        cv2.circle(canvas, (x1 + max(3, bw // 6), y2 - max(4, bh // 6)), max(2, bw // 12), tl_color, -1)
        cv2.circle(canvas, (x2 - max(3, bw // 6), y2 - max(4, bh // 6)), max(2, bw // 12), tl_color, -1)
        # Wet asphalt reflection under auto
        if wet_glare > 0.2:
            cv2.ellipse(canvas, (px, y2 + 4), (bw // 2, max(3, bh // 8)), 0, 0, 360, (25, 95, 120), -1)

    elif actor_type == "two_wheeler":
        bw = max(10, int(0.75 * scale))
        bh = max(18, int(1.48 * scale))
        x1, y1 = px - bw // 2, py - bh
        x2, y2 = px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + int(bh * 0.3)), (x2, y2), (175, 80, 45), -1)
        cv2.circle(canvas, (px, y1 + max(4, bh // 6)), max(3, bw // 3), (35, 35, 45), -1)  # helmet
        cv2.circle(canvas, (px, y2 - max(3, bh // 5)), max(2, bw // 5), (30, 30, 240), -1)

    elif actor_type == "bus":
        bw = max(32, int(2.45 * scale))
        bh = max(36, int(3.05 * scale))
        x1, y1 = px - bw // 2, py - bh
        x2, y2 = px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (165, 95, 35), -1)  # BMTC blue/white vibe
        cv2.rectangle(canvas, (x1 + 3, y1 + 4), (x2 - 3, y1 + int(bh * 0.35)), (45, 58, 72), -1)
        cv2.circle(canvas, (x1 + 6, y2 - 8), max(2, bw // 16), (30, 30, 235), -1)
        cv2.circle(canvas, (x2 - 6, y2 - 8), max(2, bw // 16), (30, 30, 235), -1)

    elif actor_type == "truck":
        bw = max(30, int(2.4 * scale))
        bh = max(36, int(3.1 * scale))
        x1, y1 = px - bw // 2, py - bh
        x2, y2 = px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (45, 110, 195), -1)
        # Oncoming high beams if night
        if night_factor > 0.4:
            overlay = canvas.copy()
            cv2.circle(overlay, (x1 + bw // 4, y2 - bh // 4), max(12, bw // 2), (220, 245, 255), -1)
            cv2.circle(overlay, (x2 - bw // 4, y2 - bh // 4), max(12, bw // 2), (220, 245, 255), -1)
            cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)

    elif actor_type == "pedestrian":
        bw = max(8, int(0.55 * scale))
        bh = max(18, int(1.65 * scale))
        x1, y1 = px - bw // 2, py - bh
        x2, y2 = px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + bh // 4), (x2, y2), (60, 175, 225), -1)
        cv2.circle(canvas, (px, y1 + bh // 7), max(3, bw // 2), (160, 195, 225), -1)

    elif actor_type == "cow_stray":
        bw = max(16, int(1.35 * scale))
        bh = max(16, int(1.35 * scale))
        x1, y1 = px - bw // 2, py - bh
        x2, y2 = px + bw // 2, py
        cv2.rectangle(canvas, (x1, y1 + bh // 4), (x2, y2), (210, 215, 220), -1)
        cv2.circle(canvas, (x1 + bw // 5, y1 + bh // 3), max(3, bw // 5), (190, 190, 195), -1)


def _render_road_canvas(w: int, h: int, t: float, is_rain: bool, label: str) -> np.ndarray:
    """Renders a clean perspective Indian road background for any camera angle."""
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    horizon_y = int(h * 0.44)
    sky_top = (28, 24, 22) if is_rain else (18, 16, 22)
    sky_bot = (62, 58, 52) if is_rain else (36, 32, 42)
    for y in range(horizon_y):
        alpha = y / max(1, horizon_y)
        frame[y, :] = [int(sky_top[k] * (1 - alpha) + sky_bot[k] * alpha) for k in range(3)]
    road_top = (44, 42, 46) if is_rain else (32, 32, 36)
    road_bot = (32, 34, 38) if is_rain else (24, 24, 28)
    for y in range(horizon_y, h):
        alpha = (y - horizon_y) / max(1, h - horizon_y)
        frame[y, :] = [int(road_top[k] * (1 - alpha) + road_bot[k] * alpha) for k in range(3)]
    for dash in range(8):
        z1 = 4.0 + ((dash * 8.0 - (t * 11.5)) % 64.0)
        z2 = z1 + 2.2
        for lx in (-1.75, 1.75):
            if (dash + (1 if lx > 0 else 0)) % 3 == 0:
                continue
            x1, y1, _ = _project_road_point(lx, z1, w, h)
            x2, y2, _ = _project_road_point(lx, z2, w, h)
            if horizon_y < y1 < h and horizon_y < y2 < h:
                cv2.line(frame, (x1, y1), (x2, y2), (115, 120, 125), max(1, (y1 - horizon_y) // 30))
    cv2.rectangle(frame, (0, 0), (w, 22), (10, 14, 22), -1)
    cv2.putText(frame, label, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (56, 189, 248), 1, cv2.LINE_AA)
    return frame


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
    fps = caps["FRONT CAM"].get(cv2.CAP_PROP_FPS) or 15.0
    qw, qh = 427, 240
    frames: list[np.ndarray] = []
    for _ in range(240):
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
            q = cv2.resize(img, (qw, qh))
            cv2.rectangle(q, (0, 0), (qw, 22), (10, 14, 22), -1)
            cv2.putText(q, name, (8, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1, cv2.LINE_AA)
            quads[name] = q
        top = np.hstack([quads["FRONT CAM"], quads["REAR CAM"]])
        bot = np.hstack([quads["LEFT ORVM"], quads["RIGHT ORVM"]])
        frames.append(np.vstack([top, bot]))
    for c in caps.values():
        if c is not None:
            c.release()
    return write_h264_mp4(frames, out_path, fps)


def generate_indian_dashcam_clip(preset_id: str, out_path: Path) -> tuple[Path, ClipPreset]:
    """Renders a realistic synthetic Indian dashcam MP4 with wet glare, faded lanes, and chaotic actors."""
    preset = PRESETS.get(preset_id, PRESETS["surround_4cam_pothole_bump"])
    w, h = 854, 480
    total_frames = int(preset.duration_s * preset.fps)
    rng = np.random.default_rng(42 if preset.preset_id == "bengaluru_orr_rain" else 99)

    if preset.preset_id == "surround_4cam_pothole_bump":
        qw, qh = 427, 240
        frames_4cam: list[np.ndarray] = []
        for i in range(total_frames):
            t = i / preset.fps
            # 1. FRONT CAM: Unmarked speed bump + deep pothole + crossing cow + auto cut-in
            q_front = _render_road_canvas(qw, qh, t, True, "FRONT CAM | POTHOLE & SPEED BUMP")
            sb_z = max(4.2, 30.0 - t * 2.5)
            p1, p2 = _project_road_point(-3.4, sb_z, qw, qh), _project_road_point(3.4, sb_z, qw, qh)
            cv2.line(q_front, (p1[0], p1[1]), (p2[0], p2[1]), (92, 88, 82), 5)
            pot_z = max(4.5, 38.0 - t * 2.5)
            pp, py_p, sc_p = _project_road_point(-0.25, pot_z, qw, qh)
            cv2.ellipse(q_front, (pp, py_p), (max(10, int(0.8 * sc_p)), max(4, int(0.28 * sc_p))), 0, 0, 360, (18, 22, 28), -1)
            auto_x = max(-0.1, 2.8 - max(0.0, (t - 2.0) * 0.65))
            _draw_indian_actor(q_front, "auto_rickshaw", auto_x, max(6.0, 22.0 - t * 0.9), qw, qh, 0.72, 0.55)
            _draw_indian_actor(q_front, "cow_stray", -2.9 + min(2.6, max(0.0, (t - 3.5) * 0.55)), max(7.0, 32.0 - t * 1.6), qw, qh, 0.55, 0.55)

            # 2. REAR CAM: Tailgating SUV/truck + receding road bumps
            q_rear = _render_road_canvas(qw, qh, -t, True, "REAR CAM | TAILGATING MONITOR")
            _draw_indian_actor(q_rear, "truck", 0.2, 12.0 + 1.5 * math.sin(t), qw, qh, 0.65, 0.7)

            # 3. LEFT ORVM: Two-wheeler weaving in left blind spot + shoulder pothole
            q_left = _render_road_canvas(qw, qh, t, True, "LEFT ORVM | BLIND-SPOT SCOOTER")
            _draw_indian_actor(q_left, "two_wheeler", -0.8 + 0.5 * math.sin(t * 1.8), 9.5 - 0.3 * t, qw, qh, 0.7, 0.55)

            # 4. RIGHT ORVM: Overtaking bus + pedestrian near curb
            q_right = _render_road_canvas(qw, qh, t, True, "RIGHT ORVM | CURB & OVERTAKE")
            _draw_indian_actor(q_right, "bus", 1.1, 18.0 - 0.7 * t, qw, qh, 0.65, 0.55)
            _draw_indian_actor(q_right, "pedestrian", 2.2, 14.0 - 0.5 * t, qw, qh, 0.55, 0.55)

            top = np.hstack([q_front, q_rear])
            bot = np.hstack([q_left, q_right])
            grid = np.vstack([top, bot])
            cv2.line(grid, (qw, 0), (qw, qh * 2), (56, 189, 248), 2)
            cv2.line(grid, (0, qh), (qw * 2, qh), (56, 189, 248), 2)
            frames_4cam.append(grid)
        write_h264_mp4(frames_4cam, out_path, preset.fps)
        return out_path, preset

    is_rain = preset.preset_id == "bengaluru_orr_rain"
    frames: list[np.ndarray] = []

    for i in range(total_frames):
        t = i / preset.fps
        # Sky & twilight/monsoon gradient
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        sky_top = (28, 24, 22) if is_rain else (16, 14, 18)
        sky_bot = (62, 58, 52) if is_rain else (34, 30, 38)
        horizon_y = int(h * 0.44)
        for y in range(horizon_y):
            alpha = y / max(1, horizon_y)
            c = [int(sky_top[k] * (1 - alpha) + sky_bot[k] * alpha) for k in range(3)]
            frame[y, :] = c

        # Wet / dark asphalt ground
        road_top_c = (44, 42, 46) if is_rain else (28, 28, 32)
        road_bot_c = (32, 34, 38) if is_rain else (22, 22, 26)
        for y in range(horizon_y, h):
            alpha = (y - horizon_y) / max(1, h - horizon_y)
            c = [int(road_top_c[k] * (1 - alpha) + road_bot_c[k] * alpha) for k in range(3)]
            frame[y, :] = c

        # Roadside clutter (buildings / metro pillars / trees)
        for p in range(6):
            z_pillar = 8.0 + ((p * 14.0 - (t * 11.0)) % 78.0)
            px_l, py_l, sc_l = _project_road_point(-7.2, z_pillar, w, h)
            pw = max(6, int(0.8 * sc_l))
            ph = max(25, int(4.8 * sc_l))
            cv2.rectangle(frame, (px_l - pw, py_l - ph), (px_l + pw, py_l), (48, 50, 56), -1)
            # Dim amber streetlight
            if p % 2 == 0:
                cv2.circle(frame, (px_l + pw, py_l - ph + 4), max(2, pw // 2), (90, 195, 245), -1)

        # Faded Indian lane markings (only intermittently visible)
        for dash in range(10):
            z1 = 4.0 + ((dash * 7.5 - (t * 11.5)) % 68.0)
            z2 = z1 + 2.4
            for lane_x in (-1.75, 1.75):
                # Simulate 65% faded segments
                if (dash + (1 if lane_x > 0 else 0)) % 3 == 0:
                    continue
                x1, y1, _ = _project_road_point(lane_x, z1, w, h)
                x2, y2, _ = _project_road_point(lane_x, z2, w, h)
                if horizon_y < y1 < h and horizon_y < y2 < h:
                    cv2.line(frame, (x1, y1), (x2, y2), (115, 120, 125), max(1, (y1 - horizon_y) // 35))

        # Wet road puddle glare patches
        if is_rain:
            for g in range(4):
                gz = 7.0 + ((g * 15.0 - (t * 11.0)) % 55.0)
                gx = -2.0 + g * 1.4
                px_g, py_g, sc_g = _project_road_point(gx, gz, w, h)
                cv2.ellipse(
                    frame,
                    (px_g, py_g),
                    (max(12, int(1.3 * sc_g)), max(3, int(0.25 * sc_g))),
                    0,
                    0,
                    360,
                    (68, 72, 82),
                    -1,
                )

        if is_rain:
            # Actor 1: Auto-rickshaw starts in right lane (x=+3.0) and aggressively cuts into ego lane (x=0.0) between t=4..9s
            if t < 4.0:
                auto_x = 3.1 - 0.1 * t
                auto_z = 26.0 - 1.2 * t
            elif t < 9.2:
                prog = (t - 4.0) / 5.2
                auto_x = 2.7 * (1 - prog) + (-0.15) * prog
                auto_z = 21.2 - 1.9 * (t - 4.0)
            else:
                auto_x = -0.15 + 0.15 * math.sin(t * 2.0)
                auto_z = 11.3 + 0.8 * (t - 9.2)

            # Actor 2: Two-wheeler weaving into left blind spot
            scoot_x = -2.2 + 0.65 * math.sin(t * 1.1)
            scoot_z = 14.5 - 0.55 * t if t < 10 else 9.0 + 0.7 * (t - 10)

            # Actor 3: Slow BMTC bus ahead-right
            bus_x = 3.8
            bus_z = 38.0 - 0.8 * t

            actors = sorted(
                [
                    ("bus", bus_x, bus_z),
                    ("auto_rickshaw", auto_x, auto_z),
                    ("two_wheeler", scoot_x, scoot_z),
                ],
                key=lambda item: -item[2],
            )
            for atype, ax, az in actors:
                _draw_indian_actor(frame, atype, ax, az, w, h, wet_glare=0.82, night_factor=0.6)

            # Rain streaks & wiper blur
            for _ in range(95):
                rx = int(rng.integers(0, w))
                ry = int(rng.integers(0, h))
                cv2.line(frame, (rx, ry), (rx - 3, ry + 14), (165, 175, 190), 1)
        elif preset.preset_id == "bengaluru_80kmh_pothole_cow":
            # Unmarked speed breaker followed immediately by a deep waterlogged pothole
            sb_z = max(4.0, 42.0 - t * 3.8)
            p1 = _project_road_point(-3.5, sb_z, w, h)
            p2 = _project_road_point(3.5, sb_z, w, h)
            cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (85, 82, 78), 6)

            pot_z = max(4.0, 50.0 - t * 3.8)
            pp, py_p, sc_p = _project_road_point(-0.35, pot_z, w, h)
            cv2.ellipse(
                frame,
                (pp, py_p),
                (max(14, int(0.85 * sc_p)), max(4, int(0.28 * sc_p))),
                0,
                0,
                360,
                (22, 24, 30),
                -1,
            )

            # Cow stepping out from left shoulder into ego lane around t=3..7s
            cow_x = -3.4 + min(3.4, max(0.0, (t - 2.0) * 0.65))
            cow_z = max(5.0, 56.0 - t * 4.4)
            auto_z = 36.0 - t * 1.5

            actors = sorted(
                [
                    ("auto_rickshaw", 3.1, auto_z),
                    ("cow_stray", cow_x, cow_z),
                ],
                key=lambda item: -item[2],
            )
            for atype, ax, az in actors:
                _draw_indian_actor(frame, atype, ax, az, w, h, wet_glare=0.58, night_factor=0.65)
            for _ in range(55):
                rx = int(rng.integers(0, w))
                ry = int(rng.integers(0, h))
                cv2.line(frame, (rx, ry), (rx - 4, ry + 16), (160, 172, 188), 1)
        else:
            # Unmarked speed breaker stripe near z = 18 - t*1.1
            sb_z = max(4.0, 26.0 - t * 1.4)
            p1 = _project_road_point(-3.5, sb_z, w, h)
            p2 = _project_road_point(3.5, sb_z, w, h)
            cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), (72, 72, 78), 5)

            # Oncoming truck with high-beam glare
            truck_z = max(5.0, 48.0 - t * 3.2)
            bus_z = 28.0 - t * 0.4
            ped_x = 2.6 - max(0.0, (t - 4.0) * 0.45)
            ped_z = 19.0 - t * 0.5
            cow_x = -3.2 + 0.25 * math.sin(t)
            cow_z = 24.0 - t * 0.6

            actors = sorted(
                [
                    ("truck", -3.4, truck_z),
                    ("bus", 3.3, bus_z),
                    ("pedestrian", ped_x, ped_z),
                    ("cow_stray", cow_x, cow_z),
                ],
                key=lambda item: -item[2],
            )
            for atype, ax, az in actors:
                _draw_indian_actor(frame, atype, ax, az, w, h, wet_glare=0.25, night_factor=0.88)

        # Dashcam HUD watermark
        cv2.rectangle(frame, (0, h - 26), (w, h), (12, 14, 18), -1)
        hud_spd = "80 km/h" if preset.preset_id == "bengaluru_80kmh_pothole_cow" else "46 km/h"
        hud = f"DASHCAM REC | {preset.location} | {t:05.2f}s | 1080p->854p | EGO {hud_spd}"
        cv2.putText(frame, hud, (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (195, 210, 225), 1, cv2.LINE_AA)
        frames.append(frame)

    write_h264_mp4(frames, out_path, preset.fps)
    return out_path, preset
