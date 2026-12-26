"""Shared data models and schemas across all 4 stages of the DashSim pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


INDIAN_VEHICLE_CLASSES = (
    "auto_rickshaw",
    "two_wheeler",
    "car",
    "truck",
    "bus",
    "pedestrian",
    "cow_stray",
)

ROAD_HAZARD_CLASSES = (
    "speed_breaker_unmarked",
    "pothole",
    "faded_lane_marking",
    "waterlogged_patch",
)


@dataclass
class DetectedObject3D:
    """Single tracked object detection with 2D bbox and estimated 3D kinematics."""

    track_id: int
    class_name: str
    confidence: float
    bbox_xyxy: list[float]  # [x1, y1, x2, y2] in pixels
    pos_x_m: float  # Lateral offset relative to ego lane center (m, +right)
    pos_z_m: float  # Longitudinal distance ahead of ego (m)
    vel_x_mps: float
    vel_z_mps: float
    accel_mps2: float
    yaw_deg: float
    steering_angle_deg: float
    lane_cut_risk: float  # 0..1 erratic lane-cutting score
    taillight_visibility: float  # 0..1 degraded by wet glare / darkness


@dataclass
class FramePerception:
    """Per-frame Stage 1 output."""

    frame_idx: int
    timestamp_s: float
    ego_speed_mps: float
    rain_intensity: float
    glare_index: float
    lane_visibility: float
    mean_depth_m: float
    potholes_detected: int
    unmarked_speed_breakers: int
    objects: list[DetectedObject3D] = field(default_factory=list)


@dataclass
class TrajectoryTrack:
    """Summarized 2D-to-3D trajectory extracted across the dashcam clip."""

    track_id: int
    class_name: str
    first_frame: int
    last_frame: int
    peak_speed_kmh: float
    max_lateral_vel_mps: float
    lane_changes: int
    erratic_score: float
    waypoints_xz: list[list[float]]  # [[t_s, x_m, z_m, v_mps], ...]


@dataclass
class VisualOdometryPose:
    """ORB-SLAM3 / COLMAP-compatible ego camera pose frame."""

    t_s: float
    x_m: float
    z_m: float
    speed_kmh: float
    steering_deg: float


@dataclass
class RoadSurfaceAnomaly:
    """Detected 3D road anomaly (pothole depression or unmarked speed breaker) from depth map."""

    anomaly_id: str
    kind: str  # "pothole" | "unmarked_speed_breaker" | "open_manhole"
    s_m: float
    t_m: float
    width_m: float
    length_m: float
    elevation_cm: float  # negative for pothole depth, positive for speed breaker height
    confidence: float


@dataclass
class GeotaggedHazard:
    """Unique physical road hazard tracked across frames with GPS, depth/severity, and best snapshot."""

    track_id: int
    hazard_type: str  # "Deep Pothole" | "Moderate Pothole" | "Hydroplaning Puddle" | "Unmarked Speed Bump" | "Road Debris"
    raw_class: str
    depth_cm: float
    severity: str  # "Low" | "Medium" | "Critical"
    timestamp_s: float
    frame_idx: int
    latitude: float
    longitude: float
    snapshot_path: str
    snapshot_url: str
    confidence: float


@dataclass
class Stage1Result:
    """Complete Stage 1 ingestion & perception output."""

    clip_id: str
    clip_name: str
    fps: float
    total_frames: int
    duration_s: float
    width: int
    height: int
    backend_used: str  # "yolov8_bytetrack_cuda" or "opencv_optical_flow_depth"
    annotated_video_url: str | None
    depth_preview_url: str | None
    class_counts: dict[str, int]
    frames: list[FramePerception]
    tracks: list[TrajectoryTrack]
    dominant_event: str
    raw_video_url: str | None = None
    camera_rig: str = "Front Dashcam (1080p)"
    incident_risk_label: str = "Normal Traffic Flow"
    incident_confidence: float = 0.0
    unique_class_counts: dict[str, int] = field(default_factory=dict)
    execution_provider: str = "CPUExecutionProvider"
    horizon_ratio_used: float = 0.43
    safety_supervisor_summary: dict[str, Any] = field(default_factory=dict)
    visual_odometry: list[VisualOdometryPose] = field(default_factory=list)
    surface_anomalies: list[RoadSurfaceAnomaly] = field(default_factory=list)
    gps_route: list[dict[str, float]] = field(default_factory=list)
    geotagged_hazards: list[GeotaggedHazard] = field(default_factory=list)
    road_health_score: float = 100.0
    distance_scanned_km: float = 0.0
    pcu_density: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GaussianSplatPoint:
    """Compact 3D Gaussian Splatting primitive for web visualization and PLY export."""

    x: float
    y: float
    z: float
    r: int
    g: int
    b: int
    opacity: float
    scale: float
    semantic: str  # road, lane_faded, puddle, auto_rickshaw, scooter, streetlight, clutter, ego


@dataclass
class Stage2Result:
    """Complete Stage 2 Real-to-Sim 3D Scene Reconstruction output."""

    scene_id: str
    clip_id: str
    backend_used: str
    gaussian_count_full: int
    gaussian_count_preview: int
    vram_budget_mb: int
    road_length_m: float
    lane_count: int
    lane_width_m: float
    indian_noise_profile: dict[str, float]
    opendrive_path: str
    opendrive_url: str
    ply_path: str
    opendrive_xml_preview: str
    splats_preview: list[GaussianSplatPoint]
    road_mesh_obj_path: str = ""
    road_mesh_obj_url: str = ""
    elevation_profile: list[dict[str, float]] = field(default_factory=list)
    surface_anomalies: list[RoadSurfaceAnomaly] = field(default_factory=list)
    world_objects: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AdversarialVariation:
    """Single parameterized chaos scenario generated by Stage 3 MARL."""

    variation_id: int
    seed: int
    archetype: str
    primary_adversary_class: str
    adversary_speed_kmh: float
    cut_in_distance_m: float
    cut_in_lateral_speed_mps: float
    blind_spot_scooter: bool
    blind_spot_scooter_speed_kmh: float
    pedestrian_occlusion: bool
    stray_animal_hazard: bool
    rain_intensity: float  # 0..1
    streetlight_dimming: float  # 0..1 (1 = pitch dark / broken lights)
    highbeam_glare: float  # 0..1
    lane_marking_fade: float  # 0..1
    asphalt_friction_mu: float
    traffic_density: float  # 0..1
    marl_adversarial_reward: float
    physics_valid: bool


@dataclass
class Stage3Result:
    """Complete Stage 3 Adversarial MARL output."""

    batch_id: str
    scene_id: str
    policy_backend: str
    total_variations: int
    archetype_distribution: dict[str, int]
    variations: list[AdversarialVariation]
    cloned_incident_xosc_url: str | None = None
    cloned_incident_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VariationTestOutcome:
    """Single closed-loop ADAS stress-test result from Stage 4."""

    variation_id: int
    archetype: str
    outcome: str  # "PASS", "NEAR_MISS", "COLLISION", "FALSE_POSITIVE_AEB", "LANE_LOSS"
    collision: bool
    near_miss: bool
    false_positive_aeb: bool
    lane_tracking_lost: bool
    min_ttc_s: float
    min_distance_m: float
    aeb_triggered: bool
    aeb_trigger_time_s: float | None
    aeb_reaction_latency_ms: float | None
    impact_speed_kmh: float
    taillight_glare_masked: bool
    rain_intensity: float
    streetlight_dimming: float
    adversary_speed_kmh: float
    blind_spot_scooter: bool
    openscenario_file: str | None
    openscenario_url: str | None
    key_frame_telemetry: list[dict[str, float | str]]


@dataclass
class Stage4Result:
    """Complete Stage 4 CARLA & ADAS Safety Report."""

    report_id: str
    batch_id: str
    simulator_backend: str  # "carla_0.9.15" or "closed_loop_rtx4050_kinematics"
    adas_sut_name: str
    total_runs: int
    collisions: int
    near_misses: int
    false_positive_aeb_count: int
    lane_loss_count: int
    pass_count: int
    aeb_failure_rate_pct: float
    wet_glare_failure_rate_pct: float
    dry_failure_rate_pct: float
    mean_min_ttc_s: float
    mean_aeb_latency_ms: float
    critical_insight: str
    csv_report_url: str
    json_report_url: str
    featured_openscenario_url: str | None
    outcomes: list[VariationTestOutcome]
    adas_version_comparison: list[dict[str, Any]] = field(default_factory=list)
    max_suspension_compression_cm: float = 0.0
    wet_glare_failures: int = 0
    wet_glare_runs: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
