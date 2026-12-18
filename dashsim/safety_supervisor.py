"""Depth-Gated Safety Supervisor, Ego-Corridor Path Gating, Safe Speed Limits & Dynamic Horizon Estimator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

EGO_CORRIDOR_HALF_WIDTH_M = 1.25  # 1.85m passenger car + 0.35m buffer each side
CUT_IN_HORIZON_S = 2.5
STATIC_LATERAL_VX_THRESH_MPS = 0.20
MAX_COMFORT_HAZARD_DECEL_MPS2 = 3.5
MAX_JERK_MPS3 = 12.0
SUSPENSION_UNLOAD_DIST_M = 2.2
REAR_DRAFT_DIST_M = 14.0
REAR_DRAFT_TTC_S = 2.0
DRIVER_REACTION_S = 0.90


def evaluate_rear_drafting(
    rear_dist_m: float | None,
    rear_closing_mps: float = 0.0,
    friction_mu: float = 0.78,
) -> tuple[bool, float, float]:
    """
    Evaluates Rear Camera tailgating/drafting risk and computes maximum ego braking
    the follower can safely absorb without rear-ending the ego vehicle.
    Returns (is_drafting, rear_ttc_s, a_rear_safe_mps2).
    """
    max_grip = min(8.5, max(0.30, friction_mu) * 9.81)
    if rear_dist_m is None or rear_dist_m > 45.0:
        return False, 9.9, round(max_grip, 2)

    rear_ttc = round(float(rear_dist_m) / max(0.8, float(rear_closing_mps)), 2)
    is_drafting = (rear_dist_m <= REAR_DRAFT_DIST_M) or (rear_ttc <= REAR_DRAFT_TTC_S)
    if not is_drafting:
        return False, rear_ttc, round(max_grip, 2)

    a_rear_safe = float(np.clip((rear_dist_m - 2.0) / (2.0 * DRIVER_REACTION_S), 1.4, min(4.2, max_grip * 0.65)))
    return True, rear_ttc, round(a_rear_safe, 2)


def compute_dynamic_lookahead_zmax(v_kmh: float) -> float:
    """Scales active longitudinal threat range with ego speed: Z_max = max(15.0, v^2/140 + 12)."""
    return round(max(15.0, (float(v_kmh) ** 2) / 140.0 + 12.0), 2)


def evaluate_ego_corridor(
    x_m: float,
    z_m: float,
    vx_mps: float,
    v_ego_kmh: float,
) -> tuple[bool, bool, str, float]:
    """
    Applies 3D Ego-Corridor Path Gating:
      - Longitudinal gate: z_m <= Z_max(v_ego_kmh)
      - Lateral gate: |x_m| <= 1.25m, OR stationary |x_m| > 1.25m with |vx| < 0.2 m/s ignored as STATIC_SIDE,
        UNLESS lateral velocity predicts corridor entry within 2.5s.
    Returns (is_active_threat, is_cut_in_predicted, gate_status, z_max_m).
    """
    z_max = compute_dynamic_lookahead_zmax(v_ego_kmh)
    if z_m < 0.5 or z_m > z_max:
        return False, False, "OUT_OF_RANGE", z_max

    if abs(x_m) <= EGO_CORRIDOR_HALF_WIDTH_M:
        return True, False, "IN_CORRIDOR", z_max

    if abs(vx_mps) < STATIC_LATERAL_VX_THRESH_MPS:
        return False, False, "STATIC_SIDE", z_max

    # Check if moving toward centerline and reaches |x| <= 1.25m within 2.5 seconds
    moving_inward = (x_m > EGO_CORRIDOR_HALF_WIDTH_M and vx_mps < 0.0) or (
        x_m < -EGO_CORRIDOR_HALF_WIDTH_M and vx_mps > 0.0
    )
    if moving_inward:
        dist_to_edge = abs(x_m) - EGO_CORRIDOR_HALF_WIDTH_M
        time_to_enter = dist_to_edge / max(1e-3, abs(vx_mps))
        if time_to_enter <= CUT_IN_HORIZON_S:
            return True, True, "CUT_IN_PREDICTED", z_max

    return False, False, "STATIC_SIDE", z_max


def compute_safe_speed_decision(
    class_name: str,
    elevation_cm: float,
    z_m: float,
    v_ego_kmh: float,
    ttc_s: float = 9.9,
    ttc_trigger_s: float = 1.35,
    friction_mu: float = 0.78,
    rear_dist_m: float | None = None,
    rear_closing_mps: float = 0.0,
    left_orvm_clear: bool = True,
    right_orvm_clear: bool = True,
    prev_decel_mps2: float | None = None,
    dt_s: float = 0.067,
) -> tuple[float | None, float, str, str]:
    """
    Computes depth/hazard-based safe traversal speed (V_safe) and mechanically realistic braking:
      - Enforces physical tire-road traction limit min(8.5, mu * 9.81) & hydraulic jerk ramp
      - Caps non-lethal surface-hazard decel to 3.5 m/s^2 (never panic-slams for potholes/puddles)
      - Releases brakes right before pothole lip (<= 2.2m) so front suspension extends cleanly
      - Suppresses hard braking when a car is drafting behind, triggering ORVM-cleared straddle
    Returns (v_safe_kmh, required_decel_mps2, action_code, reason_tag).
    """
    v_safe: float | None = None
    tag = "MONITOR"
    is_surface_hazard = class_name in ("pothole", "puddle", "speed_bump", "unmarked_speed_breaker")

    depth_abs = abs(float(elevation_cm))
    if class_name == "pothole":
        if depth_abs >= 15.0:
            v_safe = 12.0
            tag = "SUSPENSION_PROTECT"
        else:
            v_safe = 25.0
            tag = "POTHOLE_MODERATE_25"
    elif class_name in ("speed_bump", "unmarked_speed_breaker"):
        v_safe = 18.0
        tag = "BUMP_APPROACH_18"
    elif class_name == "puddle":
        v_safe = 30.0
        tag = "HYDROPLANE_GUARD_30"
    elif class_name in ("toy_object", "small_rock"):
        v_safe = 0.0
        tag = "OBSTACLE_AVOID"
    elif ttc_s <= ttc_trigger_s or z_m <= 6.5:
        v_safe = 0.0
        tag = "AEB_EMERGENCY_BRAKE"

    if v_safe is None:
        return None, 0.0, "MONITOR", tag

    if v_ego_kmh <= v_safe:
        return v_safe, 0.0, "NO_ACTION_SPEED_SAFE", "CRUISE_SAFE"

    # Brake-release before pothole impact so front struts do not bottom out compressed
    if class_name == "pothole" and z_m <= SUSPENSION_UNLOAD_DIST_M:
        return v_safe, 0.0, "UNLOAD_SUSPENSION_OVER_LIP", "SUSPENSION_UNLOAD"

    max_grip_decel = min(8.5, max(0.30, friction_mu) * 9.81)
    raw_decel = ((v_ego_kmh / 3.6) ** 2 - (v_safe / 3.6) ** 2) / (2.0 * max(z_m - 1.5, 0.5))
    req_decel = min(raw_decel, max_grip_decel)

    is_drafting, _, a_rear_safe = evaluate_rear_drafting(rear_dist_m, rear_closing_mps, friction_mu)
    action_code = f"DECELERATE_TO_{int(v_safe)}_KMH"

    if is_surface_hazard:
        req_decel = min(req_decel, MAX_COMFORT_HAZARD_DECEL_MPS2)
        if is_drafting:
            req_decel = min(req_decel, a_rear_safe)
            if left_orvm_clear or right_orvm_clear:
                action_code = "DRAFT_GUARD_STRADDLE"
                tag = "ORVM_STRADDLE_TAILGATER_SAFE"
            else:
                action_code = "TAILGATER_BRAKE_CAP"
                tag = "REAR_DRAFT_CAPPED"
    elif is_drafting and (left_orvm_clear or right_orvm_clear) and class_name in ("toy_object", "small_rock"):
        req_decel = min(req_decel, a_rear_safe)
        action_code = "ORVM_CLEARED_SWERVE"
        tag = "ORVM_MICRO_SWERVE"

    if prev_decel_mps2 is not None and dt_s > 0.0:
        req_decel = min(req_decel, prev_decel_mps2 + MAX_JERK_MPS3 * dt_s)

    return v_safe, round(float(max(0.0, req_decel)), 2), action_code, tag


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
            y1_full = y1 + lower_y0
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
      1) Separate specular water Puddles (hydroplaning risk) from moderate/deep Potholes.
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
        return HazardDepthMetrics(True, candidate_cls, -10.5, 0.0, 8.0)

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    mean_v = float(np.mean(hsv[:, :, 2]))
    mean_s = float(np.mean(hsv[:, :, 1]))
    spec_ratio = float(np.mean((hsv[:, :, 2] > 125) & (hsv[:, :, 1] < 54)))
    dark_core_ratio = float(np.mean(gray < 68))

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    roughness = float(np.mean(np.hypot(gx, gy)))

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
            rel_d = max(0.0, float(np.mean(d_in)) - float(np.median(d_ring)))
            depth_drop_cm = float(np.clip(rel_d * 18.0 + rim_contrast * 0.28, 0.0, 24.0))
    else:
        depth_drop_cm = float(np.clip(rim_contrast * 0.36 + roughness * 0.14, 0.0, 22.0))

    if candidate_cls == "puddle" or (spec_ratio >= 0.18 and mean_s < 58.0 and mean_v > 102.0 and dark_core_ratio < 0.38):
        if not is_synthetic and candidate_cls == "pothole" and rim_contrast > 34.0 and dark_core_ratio > 0.25:
            return HazardDepthMetrics(True, "pothole", round(-max(6.2, depth_drop_cm), 1), round(spec_ratio, 3), round(roughness, 1))
        return HazardDepthMetrics(True, "puddle", -1.5, round(spec_ratio, 3), round(roughness, 1))

    if not is_synthetic and rim_contrast < 11.0 and roughness < 7.0 and depth_drop_cm < 3.2:
        return HazardDepthMetrics(False, "flat_shadow", 0.0, round(spec_ratio, 3), round(roughness, 1), "flat_shadow_rejected")

    final_drop = -round(max(6.0, depth_drop_cm), 1)
    return HazardDepthMetrics(True, "pothole", final_drop, round(spec_ratio, 3), round(roughness, 1))


@dataclass
class SafetySupervisor:
    """Evaluates Ego-Corridor gated objects & depth-based Safe Traversal Speed Limits."""

    ego_speed_kmh: float = 48.0
    rejected_flat_shadows: int = 0
    ignored_static_side: int = 0
    out_of_range_ignored: int = 0
    cut_in_alerts: int = 0
    puddle_speed_caps: int = 0
    pothole_brake_guards: int = 0
    bump_pre_decels: int = 0
    small_object_avoids: int = 0
    aeb_emergencies: int = 0
    speed_safe_no_brake_count: int = 0
    active_decel_events: int = 0
    tailgater_drafting_events: int = 0
    straddle_maneuvers: int = 0
    suspension_unload_releases: int = 0
    rear_min_dist_m: float = 99.0
    rear_safe_decel_cap_mps2: float = 8.5
    prev_decel_mps2: float = 0.0
    friction_mu: float = 0.78
    rear_dist_m: float | None = None
    rear_closing_mps: float = 0.0
    left_orvm_clear: bool = True
    right_orvm_clear: bool = True
    max_required_decel_mps2: float = 0.0
    min_ttc_s: float = 9.9
    recommended_max_speed_kmh: float = 80.0
    dynamic_z_max_m: float = 28.5
    events: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.recommended_max_speed_kmh = float(self.ego_speed_kmh)
        self.dynamic_z_max_m = compute_dynamic_lookahead_zmax(self.ego_speed_kmh)

    def record_rejected_shadow(self) -> None:
        self.rejected_flat_shadows += 1

    def update_surround_context(
        self,
        rear_dist_m: float | None = None,
        rear_closing_mps: float = 0.0,
        left_orvm_clear: bool = True,
        right_orvm_clear: bool = True,
        friction_mu: float = 0.78,
    ) -> None:
        self.rear_dist_m = rear_dist_m
        self.rear_closing_mps = rear_closing_mps
        self.left_orvm_clear = left_orvm_clear
        self.right_orvm_clear = right_orvm_clear
        self.friction_mu = friction_mu
        is_draft, _, a_safe = evaluate_rear_drafting(rear_dist_m, rear_closing_mps, friction_mu)
        if rear_dist_m is not None:
            self.rear_min_dist_m = min(self.rear_min_dist_m, round(rear_dist_m, 1))
        if is_draft:
            self.tailgater_drafting_events += 1
            self.rear_safe_decel_cap_mps2 = min(self.rear_safe_decel_cap_mps2, a_safe)

    def evaluate_object(
        self,
        frame_idx: int,
        class_name: str,
        x_m: float,
        z_m: float,
        vx_mps: float,
        vel_z_mps: float,
        ego_speed_mps: float,
        elevation_cm: float = 0.0,
        ttc_trigger_s: float = 1.35,
        dt_s: float = 0.067,
    ) -> tuple[str, str, bool, float | None, float]:
        """Returns (action_code, gate_status, is_active_threat, v_safe_kmh, required_decel_mps2)."""
        v_ego_kmh = ego_speed_mps * 3.6
        self.ego_speed_kmh = round(v_ego_kmh, 1)
        is_active, is_cut_in, gate_status, z_max = evaluate_ego_corridor(x_m, z_m, vx_mps, v_ego_kmh)
        self.dynamic_z_max_m = z_max

        if gate_status == "STATIC_SIDE":
            self.ignored_static_side += 1
            return "STATIC_SIDE_IGNORED", gate_status, False, None, 0.0
        if gate_status == "OUT_OF_RANGE":
            self.out_of_range_ignored += 1
            return "OUT_OF_RANGE", gate_status, False, None, 0.0

        if is_cut_in:
            self.cut_in_alerts += 1

        is_road_hazard = class_name in ("pothole", "puddle", "speed_bump", "unmarked_speed_breaker", "toy_object", "small_rock")
        closing_v = max(1.0, ego_speed_mps) if is_road_hazard else max(0.5, ego_speed_mps - vel_z_mps)
        ttc = round(z_m / closing_v, 2)
        if z_m > 0.5:
            self.min_ttc_s = min(self.min_ttc_s, ttc)

        v_safe, req_decel, action, reason_tag = compute_safe_speed_decision(
            class_name,
            elevation_cm,
            z_m,
            v_ego_kmh,
            ttc_s=ttc,
            ttc_trigger_s=ttc_trigger_s,
            friction_mu=self.friction_mu,
            rear_dist_m=self.rear_dist_m,
            rear_closing_mps=self.rear_closing_mps,
            left_orvm_clear=self.left_orvm_clear,
            right_orvm_clear=self.right_orvm_clear,
            prev_decel_mps2=self.prev_decel_mps2,
            dt_s=dt_s,
        )

        if action == "UNLOAD_SUSPENSION_OVER_LIP":
            self.suspension_unload_releases += 1
        elif action in ("DRAFT_GUARD_STRADDLE", "ORVM_CLEARED_SWERVE"):
            self.straddle_maneuvers += 1

        if v_safe is not None:
            if req_decel > 0.0:
                self.active_decel_events += 1
                self.prev_decel_mps2 = req_decel
                self.max_required_decel_mps2 = max(self.max_required_decel_mps2, req_decel)
                self.recommended_max_speed_kmh = min(self.recommended_max_speed_kmh, v_safe)
                if class_name == "puddle":
                    self.puddle_speed_caps += 1
                elif class_name == "pothole":
                    self.pothole_brake_guards += 1
                elif class_name in ("speed_bump", "unmarked_speed_breaker"):
                    self.bump_pre_decels += 1
                elif class_name in ("toy_object", "small_rock"):
                    self.small_object_avoids += 1
                else:
                    self.aeb_emergencies += 1
            else:
                self.speed_safe_no_brake_count += 1
                self.prev_decel_mps2 = max(0.0, self.prev_decel_mps2 - MAX_JERK_MPS3 * dt_s)

        if action != "MONITOR" and len(self.events) < 28:
            self.events.append(
                {
                    "frame": frame_idx,
                    "class": class_name,
                    "gate": gate_status,
                    "x_m": round(x_m, 2),
                    "dist_m": round(z_m, 1),
                    "ttc_s": ttc,
                    "elevation_cm": elevation_cm,
                    "v_safe_kmh": v_safe,
                    "decel_mps2": req_decel,
                    "action": action,
                    "tag": reason_tag,
                }
            )
        return action, gate_status, True, v_safe, req_decel

    def summarize(self) -> dict[str, Any]:
        hud_banner = (
            f"DECELERATING TO {int(self.recommended_max_speed_kmh)} KM/H (-{self.max_required_decel_mps2:.1f} m/s²)"
            if self.active_decel_events > 0
            else "SPEED SAFE — NO BRAKING NEEDED"
        )
        return {
            "ego_speed_kmh": self.ego_speed_kmh,
            "corridor_half_width_m": EGO_CORRIDOR_HALF_WIDTH_M,
            "dynamic_z_max_m": self.dynamic_z_max_m,
            "rejected_flat_shadows": self.rejected_flat_shadows,
            "ignored_static_side": self.ignored_static_side,
            "out_of_range_ignored": self.out_of_range_ignored,
            "cut_in_alerts": self.cut_in_alerts,
            "puddle_speed_caps": self.puddle_speed_caps,
            "pothole_brake_guards": self.pothole_brake_guards,
            "bump_pre_decels": self.bump_pre_decels,
            "small_object_avoids": self.small_object_avoids,
            "aeb_emergencies": self.aeb_emergencies,
            "speed_safe_no_brake_count": self.speed_safe_no_brake_count,
            "active_decel_events": self.active_decel_events,
            "tailgater_drafting_events": self.tailgater_drafting_events,
            "straddle_maneuvers": self.straddle_maneuvers,
            "suspension_unload_releases": self.suspension_unload_releases,
            "rear_min_dist_m": round(self.rear_min_dist_m, 1) if self.rear_min_dist_m < 90.0 else None,
            "rear_safe_decel_cap_mps2": round(self.rear_safe_decel_cap_mps2, 2),
            "max_required_decel_mps2": round(self.max_required_decel_mps2, 2),
            "min_ttc_s": round(self.min_ttc_s, 2),
            "recommended_max_speed_kmh": round(self.recommended_max_speed_kmh, 1),
            "hud_status": hud_banner,
            "recent_events": self.events[:12],
        }
