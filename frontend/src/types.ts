export interface HardwareStatus {
  python_version: string;
  python_executable: string;
  gpu_name: string;
  gpu_vram_mb: number;
  gpu_utilization_pct: number;
  gpu_temp_c: number;
  driver_version: string;
  cuda_packages: Record<string, boolean>;
  carla_package_installed: boolean;
  carla_server_reachable: boolean;
  carla_host: string;
  carla_port: number;
  carla_install_paths: string[];
  recommended_mode: string;
}

export interface ClipPreset {
  preset_id: string;
  title: string;
  location: string;
  duration_s: number;
  fps: number;
  weather: string;
  description: string;
}

export interface TrajectoryTrack {
  track_id: number;
  class_name: string;
  first_frame: number;
  last_frame: number;
  peak_speed_kmh: number;
  max_lateral_vel_mps: number;
  lane_changes: number;
  erratic_score: number;
  waypoints_xz: number[][];
}

export interface VisualOdometryPose {
  t_s: number;
  x_m: number;
  z_m: number;
  speed_kmh: number;
  steering_deg: number;
}

export interface GeotaggedHazard {
  track_id: number;
  hazard_type: string;
  raw_class: string;
  depth_cm: number;
  severity: "Low" | "Medium" | "Critical" | string;
  timestamp_s: number;
  frame_idx: number;
  latitude: number;
  longitude: number;
  snapshot_path: string;
  snapshot_url: string;
  confidence: number;
  clip_index?: number;
  clip_name?: string;
  cumulative_timestamp_s?: number;
}

export interface GpsRoutePoint {
  t_s: number;
  lat: number;
  lon: number;
  speed_kmh: number;
}

export interface BatchProject {
  batch_id: string;
  project_name: string;
  status: "queued" | "running" | "completed" | "failed";
  progress: number;
  total_clips: number;
  completed_clips: number;
  clips: Array<{
    clip_index: number;
    clip_name: string;
    duration_s: number;
    distance_km: number;
    annotated_video_url: string | null;
    raw_video_url: string | null;
    hazards_count: number;
  }>;
  geotagged_hazards: GeotaggedHazard[];
  gps_route: GpsRoutePoint[];
  summary: {
    road_health_score?: number;
    distance_scanned_km?: number;
    total_potholes?: number;
    severe_drops_gt5cm?: number;
    waterlogging_zones?: number;
    speed_bumps?: number;
    road_debris?: number;
  };
  error: string | null;
}

export interface TrafficSegmentLive {
  segment_id: string;
  seq_idx: number;
  name: string;
  start_lat: number;
  start_lon: number;
  end_lat: number;
  end_lon: number;
  mid_lat: number;
  mid_lon: number;
  is_flyover: boolean;
  free_flow_speed_kmh: number;
  live_speed_kmh: number;
  speed_ratio_pct: number;
  status: "FREE_FLOW" | "MODERATE" | "HEAVY" | "GRIDLOCK";
  active_devices: number;
  ping_count: number;
  offline_tower_matches: number;
  avg_wifi_ble_count: number;
  bump_spikes: number;
  vision_pcu_score: number;
  vision_vehicle_count: number;
  vision_pcu_breakdown: Record<string, number>;
  fused_density_score: number;
  hazard: { hazard_type: string; severity: string; depth_cm: number } | null;
  bottleneck_reason: string | null;
  cell_towers: Array<{ cid: number; lac: number; mcc: number; mnc: number; ref_dbm: number }>;
  wifi_bssid_count: number;
}

export interface RouteTrafficSegment {
  segment_id: string;
  seq_idx: number;
  road_name: string;
  length_m: number;
  lat: number;
  lon: number;
  start_lat: number;
  start_lon: number;
  end_lat: number;
  end_lon: number;
  live_speed_kmh: number;
  free_flow_speed_kmh: number;
  pcu_density: number;
  active_devices: number;
  status: "FREE_FLOW" | "MODERATE" | "HEAVY" | "GRIDLOCK";
  data_source: "DASHSIM_VISION" | "CROWD_CELL_TOWER" | "BASELINE_MODEL";
  reason: string;
  hazard: { hazard_type: string; severity: string; depth_cm: number } | null;
}

export interface RouteTrafficResponse {
  origin: { query: string; name: string; lat: number; lon: number };
  destination: { query: string; name: string; lat: number; lon: number };
  routing_source: string;
  distance_km: number;
  total_eta_min: number;
  free_flow_eta_min: number;
  delay_min: number;
  avg_speed_kmh: number;
  congestion_pct: number;
  overall_status: "FREE_FLOW" | "MODERATE" | "HEAVY" | "GRIDLOCK";
  status_counts: Record<string, number>;
  total_segments: number;
  polyline: Array<[number, number]>;
  segments: RouteTrafficSegment[];
}

export interface LiveTrafficResponse {
  corridor_id: string;
  corridor_name: string;
  city: string;
  window_s: number;
  updated_at: number;
  overall_status: "FREE_FLOW" | "MODERATE" | "HEAVY" | "GRIDLOCK";
  avg_speed_kmh: number;
  total_active_devices: number;
  total_offline_tower_matches: number;
  bottleneck_segments: number;
  status_counts: Record<string, number>;
  segments: TrafficSegmentLive[];
}

export interface RoadSurfaceAnomaly {
  anomaly_id: string;
  kind: string;
  s_m: number;
  t_m: number;
  width_m: number;
  length_m: number;
  elevation_cm: number;
  confidence: number;
}

export interface Stage1Result {
  clip_id: string;
  clip_name: string;
  fps: number;
  total_frames: number;
  duration_s: number;
  width: number;
  height: number;
  backend_used: string;
  annotated_video_url: string | null;
  depth_preview_url: string | null;
  class_counts: Record<string, number>;
  unique_class_counts?: Record<string, number>;
  execution_provider?: string;
  horizon_ratio_used?: number;
  safety_supervisor_summary?: {
    ego_speed_kmh?: number;
    corridor_half_width_m?: number;
    dynamic_z_max_m?: number;
    rejected_flat_shadows: number;
    ignored_static_side?: number;
    out_of_range_ignored?: number;
    cut_in_alerts?: number;
    puddle_speed_caps: number;
    pothole_brake_guards: number;
    bump_pre_decels: number;
    small_object_avoids: number;
    aeb_emergencies: number;
    speed_safe_no_brake_count?: number;
    active_decel_events?: number;
    tailgater_drafting_events?: number;
    straddle_maneuvers?: number;
    suspension_unload_releases?: number;
    rear_min_dist_m?: number | null;
    rear_safe_decel_cap_mps2?: number;
    max_required_decel_mps2?: number;
    min_ttc_s: number;
    recommended_max_speed_kmh: number;
    hud_status?: string;
  };
  tracks: TrajectoryTrack[];
  dominant_event: string;
  camera_rig?: string;
  incident_risk_label?: string;
  incident_confidence?: number;
  visual_odometry?: VisualOdometryPose[];
  surface_anomalies?: RoadSurfaceAnomaly[];
  gps_route?: GpsRoutePoint[];
  geotagged_hazards?: GeotaggedHazard[];
  road_health_score?: number;
  distance_scanned_km?: number;
}

export interface GaussianSplatPoint {
  x: number;
  y: number;
  z: number;
  r: number;
  g: number;
  b: number;
  opacity: number;
  scale: number;
  semantic: string;
}

export interface WorldObject3D {
  id: string;
  kind: string;
  label: string;
  x_m: number;
  z_m: number;
  width_m: number;
  length_m: number;
  elevation_cm: number;
  speed_mps: number;
  oem_detected: boolean;
  dashsim_detected: boolean;
  adas_action: string;
}

export interface Stage2Result {
  scene_id: string;
  clip_id: string;
  backend_used: string;
  gaussian_count_full: number;
  gaussian_count_preview: number;
  vram_budget_mb: number;
  road_length_m: number;
  lane_count: number;
  lane_width_m: number;
  indian_noise_profile: Record<string, number>;
  opendrive_path: string;
  opendrive_url: string;
  ply_path: string;
  opendrive_xml_preview: string;
  splats_preview: GaussianSplatPoint[];
  road_mesh_obj_url?: string;
  elevation_profile?: Array<{ s_m: number; elevation_cm: number }>;
  surface_anomalies?: RoadSurfaceAnomaly[];
  world_objects?: WorldObject3D[];
}

export interface AdversarialVariation {
  variation_id: number;
  seed: number;
  archetype: string;
  primary_adversary_class: string;
  adversary_speed_kmh: number;
  cut_in_distance_m: number;
  cut_in_lateral_speed_mps: number;
  blind_spot_scooter: boolean;
  blind_spot_scooter_speed_kmh: number;
  pedestrian_occlusion: boolean;
  stray_animal_hazard: boolean;
  rain_intensity: number;
  streetlight_dimming: number;
  highbeam_glare: number;
  lane_marking_fade: number;
  asphalt_friction_mu: number;
  traffic_density: number;
  marl_adversarial_reward: number;
  physics_valid: boolean;
}

export interface Stage3Result {
  batch_id: string;
  scene_id: string;
  policy_backend: string;
  total_variations: number;
  archetype_distribution: Record<string, number>;
  variations_preview: AdversarialVariation[];
  cloned_incident_xosc_url?: string | null;
  cloned_incident_summary?: string;
}

export interface TelemetryFrame {
  t_s: number;
  ego_x: number;
  ego_z: number;
  ego_speed_kmh: number;
  adv_x: number;
  adv_z: number;
  scooter_x: number;
  scooter_z: number;
  ttc_s: number;
  aeb_active: number;
  camera_conf: number;
  radar_conf: number;
  lane_conf: number;
  suspension_cm?: number;
}

export interface VariationTestOutcome {
  variation_id: number;
  archetype: string;
  outcome: "PASS" | "NEAR_MISS" | "COLLISION" | "FALSE_POSITIVE_AEB" | "LANE_LOSS";
  collision: boolean;
  near_miss: boolean;
  false_positive_aeb: boolean;
  lane_tracking_lost: boolean;
  min_ttc_s: number;
  min_distance_m: number;
  aeb_triggered: boolean;
  aeb_trigger_time_s: number | null;
  aeb_reaction_latency_ms: number | null;
  impact_speed_kmh: number;
  taillight_glare_masked: boolean;
  rain_intensity: number;
  streetlight_dimming: number;
  adversary_speed_kmh: number;
  blind_spot_scooter: boolean;
  openscenario_file: string | null;
  openscenario_url: string | null;
  key_frame_telemetry: TelemetryFrame[];
}

export interface Stage4Result {
  report_id: string;
  batch_id: string;
  simulator_backend: string;
  adas_sut_name: string;
  total_runs: number;
  collisions: number;
  near_misses: number;
  false_positive_aeb_count: number;
  lane_loss_count: number;
  pass_count: number;
  aeb_failure_rate_pct: number;
  wet_glare_failure_rate_pct: number;
  dry_failure_rate_pct: number;
  mean_min_ttc_s: number;
  mean_aeb_latency_ms: number;
  critical_insight: string;
  csv_report_url: string;
  json_report_url: string;
  featured_openscenario_url: string | null;
  outcomes: VariationTestOutcome[];
  adas_version_comparison?: Array<{
    version: string;
    collision_rate_pct: number;
    wet_glare_fail_pct: number;
    false_positive_count: number;
    mean_latency_ms: number;
  }>;
  max_suspension_compression_cm?: number;
  wet_glare_failures?: number;
  wet_glare_runs?: number;
}

export interface PipelineJob {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed";
  current_stage: number;
  stage_progress: number;
  error: string | null;
  logs: string[];
  raw_clip_url: string | null;
  stage1: Stage1Result | null;
  stage2: Stage2Result | null;
  stage3: Stage3Result | null;
  stage4: Stage4Result | null;
}
