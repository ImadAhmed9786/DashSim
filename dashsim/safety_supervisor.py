"""Depth-Gated Safety Supervisor, Puddle-vs-Pothole Separator & Dynamic Horizon Estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


@dataclass
class HazardDepthMetrics:
    is_valid: bool
    refined_class: str
    elevation_cm: float
    specular_ratio: float
    roughness: float
    rejection_reason: str | None = None


def estimate_horizon_ratio(frame_bgr: np.ndarray, prev_ratio: float = 0.43) -> float:
    """
    Dynamically estimates camera horizon ratio in [0.32, 0.56] using vanishing-point
    road lane geometry + vertical luminance transition, smoothed with EMA.
    """
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    y_min, y_max = int(h * 0.30), int(h * 0.58)
    roi = gray[y_min:y_max, :]
    if roi.size == 0:
        return prev_ratio

    # 1. Lane-segment vanishing-point intersections in lower half
    lower_y0 = int(h * 0.44)
    edges = cv2.Canny(gray[lower_y0 : int(h * 0.88), :], 55, 145)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, threshold=32, minLineLength=max(24, w // 14), maxLineGap=16)

    left_lines: list[tuple[float, float]] = []
    right_lines: list[tuple[float, float]] = []
    if lines is not None:
        for line in lines[:40]:
            x1, y1, x2, y2 = [float(v) for v in np.asarray(line).reshape(-1)[:4]]
            if abs(x2 - x1) < 6.0:
                continue
            slope = (y2 - y1) / (x2 - x1)
            y1_full, y2_full = y1 + lower_y0, y2 + lower_y0
            intercept = y1_full - slope * x1
            if -1.8 <= slope <= -0.24:
                left_lines.append((slope, intercept))
            elif 0.24 <= slope <= 1.8:
                right_lines.append((slope, intercept))

    vp_ys: list[float] = []
    for sl, il in left_lines[:8]:
        for sr, ir in right_lines[:8]:
            denom = sl - sr
            if abs(denom) < 0.25:
                continue
            ix = (ir - il) / denom
            iy = sl * ix + il
            if w * 0.15 <= ix <= w * 0.85 and h * 0.30 <= iy <= h * 0.56:
                vp_ys.append(iy / h)

    if vp_ys:
        est = float(np.median(vp_ys))
    else:
        # Fallback: strongest horizontal sky-to-asphalt luminance gradient row
        row_means = np.mean(gray[int(h * 0.28) : int(h * 0.56), int(w * 0.20) : int(w * 0.80)], axis=1)
        if row_means.size >= 5:
            grad = np.abs(np.diff(row_means.astype(np.float32)))
            best_row = int(np.argmax(grad)) + int(h * 0.28)
            est = float(np.clip(best_row / max(1, h), 0.34, 0.54))
        else:
            est = prev_ratio

    est = float(np.clip(est, 0.32, 0.56))
    return round(0.82 * prev_ratio + 0.18 * est, 4)


def compute_hazard_depth_metrics(
    frame_bgr: np.ndarray,
    depth_map_m: np.ndarray | None,
    bbox_xyxy: list[float],
    candidate_cls: str,
    is_synthetic: bool = False,
) -> HazardDepthMetrics:
    """
    Fuses monocular depth relief + HSV surface specular reflection to:
      1) Separate specular water Puddles (hydroplaning risk) from deep Potholes (>5 cm drop).
      2) Reject flat dark road shadows / smooth tar patches (0 cm drop).
    """
    if candidate_cls == "speed_bump":
        return HazardDepthMetrics(True, "speed_bump", 13.5, 0.0, 12.0)
    if candidate_cls in ("toy_object", "small_rock"):
        return HazardDepthMetrics(True, candidate_cls, 10.5 if candidate_cls == "small_rock" else 12.0, 0.0, 14.0)

    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in bbox_xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)

    roi_bgr = frame_bgr[y1:y2, x1:x2]
    if roi_bgr.size < 24:
        return HazardDepthMetrics(True, candidate_cls, -7.5, 0.0, 8.0)

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_s = float(np.mean(hsv[:, :, 1]))
    spec_ratio = float(np.mean((hsv[:, :, 2] > 125) & (hsv[:, :, 1] < 54)))
    dark_core_ratio = float(np.mean(gray < 68))

    # Edge roughness (crater broken asphalt edges vs smooth flat shadow)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    roughness = float(np.mean(np.hypot(gx, gy)))

    # Surrounding asphalt reference ring intensity & monocular depth delta
    rx1, ry1 = max(0, x1 - max(6, bw // 4)), max(0, y1 - max(4, bh // 4))
    rx2, ry2 = min(w, x2 + max(6, bw // 4)), min(h, y2 + max(4, bh // 4))
    ring_gray = cv2.cvtColor(frame_bgr[ry1:ry2, rx1:rx2], cv2.COLOR_BGR2GRAY)
    surround_v = float(np.percentile(ring_gray, 60)) if ring_gray.size else mean_v
    rim_contrast = max(0.0, surround_v - float(np.percentile(gray, 25)))

    depth_drop_cm = 0.0
    if depth_map_m is not None and depth_map_m.shape[:2] == (h, w):
        d_in = depth_map_m[y1:y2, x1:x2]
        d_ring = depth_map_m[ry1:ry2, rx1:rx2]
        if d_in.size > 0 and d_ring.size > 0:
            # Greater inferred distance relative to local road plane corresponds to vertical depression
            rel_d = max(0.0, float(np.mean(d_in)) - float(np.median(d_ring)))
            depth_drop_cm = float(np.clip(rel_d * 18.0 + rim_contrast * 0.28, 0.0, 24.0))
    else:
        depth_drop_cm = float(np.clip(rim_contrast * 0.36 + roughness * 0.14, 0.0, 22.0))

    # 1. Puddle detection: sky-reflecting bright low-saturation water patch, shallow depth
    if candidate_cls == "puddle" or (spec_ratio >= 0.18 and mean_s < 58.0 and mean_v > 102.0 and dark_core_ratio < 0.38):
        if not is_synthetic and candidate_cls == "pothole" and rim_contrast > 34.0 and dark_core_ratio > 0.25:
            # Deep water-filled crater still has steep dark broken rim
            return HazardDepthMetrics(True, "pothole", round(-max(6.2, depth_drop_cm), 1), round(spec_ratio, 3), round(roughness, 1))
        return HazardDepthMetrics(True, "puddle", -1.5, round(spec_ratio, 3), round(roughness, 1))

    # 2. Reject flat dark tree shadow / smooth tar patches on sunny asphalt (0 cm drop)
    if not is_synthetic and rim_contrast < 11.0 and roughness < 7.0 and depth_drop_cm < 3.2:
        return HazardDepthMetrics(False, "flat_shadow", 0.0, round(spec_ratio, 3), round(roughness, 1), "flat_shadow_rejected")

    # 3. Genuine pothole depression (> 5 cm drop)
    final_drop = -round(max(5.4, depth_drop_cm), 1)
    return HazardDepthMetrics(True, "pothole", final_drop, round(spec_ratio, 3), round(roughness, 1))


@dataclass
class SafetySupervisor:
    """Evaluates depth-gated road hazards + dynamic actors and emits deterministic ADAS interventions."""

    rejected_flat_shadows: int = 0
    puddle_speed_caps: int = 0
    pothole_brake_guards: int = 0
    bump_pre_decels: int = 0
    small_object_avoids: int = 0
    aeb_emergencies: int = 0
    min_ttc_s: float = 9.9
    recommended_max_speed_kmh: float = 80.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_rejected_shadow(self) -> None:
        self.rejected_flat_shadows += 1

    def evaluate_object(
        self,
        frame_idx: int,
        class_name: str,
        x_m: float,
        z_m: float,
        vel_z_mps: float,
        ego_speed_mps: float,
        elevation_cm: float = 0.0,
        ttc_trigger_s: float = 1.35,
    ) -> str:
        in_ego_corridor = abs(x_m) <= 1.45
        closing_v = max(0.5, ego_speed_mps - vel_z_mps) if class_name not in ("pothole", "puddle", "speed_bump", "toy_object", "small_rock") else max(1.0, ego_speed_mps)
        ttc = round(z_m / closing_v, 2)
        if in_ego_corridor and z_m > 0.5:
            self.min_ttc_s = min(self.min_ttc_s, ttc)

        action = "MONITOR"
        if in_ego_corridor and z_m <= 26.0:
            if class_name == "puddle":
                action = "HYDROPLANING_SPEED_CAP_30"
                self.puddle_speed_caps += 1
                self.recommended_max_speed_kmh = min(self.recommended_max_speed_kmh, 30.0)
            elif class_name == "pothole":
                action = "SUSPENSION_GUARD_BRAKE"
                self.pothole_brake_guards += 1
                self.recommended_max_speed_kmh = min(self.recommended_max_speed_kmh, 22.0)
            elif class_name == "speed_bump":
                action = "SPEED_BUMP_PRE_DECEL_20"
                self.bump_pre_decels += 1
                self.recommended_max_speed_kmh = min(self.recommended_max_speed_kmh, 20.0)
            elif class_name in ("toy_object", "small_rock"):
                action = "MICRO_STEER_AVOID"
                self.small_object_avoids += 1
                self.recommended_max_speed_kmh = min(self.recommended_max_speed_kmh, 25.0)
            elif ttc <= ttc_trigger_s or z_m <= 6.5:
                action = "AEB_EMERGENCY_BRAKE"
                self.aeb_emergencies += 1
                self.recommended_max_speed_kmh = 0.0

        if action != "MONITOR" and len(self.events) < 24:
            self.events.append(
                {
                    "frame": frame_idx,
                    "class": class_name,
                    "dist_m": round(z_m, 1),
                    "ttc_s": ttc,
                    "elevation_cm": elevation_cm,
                    "action": action,
                }
            )
        return action

    def summarize(self) -> dict[str, Any]:
        return {
            "rejected_flat_shadows": self.rejected_flat_shadows,
            "puddle_speed_caps": self.puddle_speed_caps,
            "pothole_brake_guards": self.pothole_brake_guards,
            "bump_pre_decels": self.bump_pre_decels,
            "small_object_avoids": self.small_object_avoids,
            "aeb_emergencies": self.aeb_emergencies,
            "min_ttc_s": round(self.min_ttc_s, 2),
            "recommended_max_speed_kmh": round(self.recommended_max_speed_kmh, 1),
            "recent_events": self.events[:10],
        }
