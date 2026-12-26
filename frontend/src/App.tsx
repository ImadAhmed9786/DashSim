import React, { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Box,
  Cpu,
  Download,
  Eye,
  FileCode2,
  Play,
  RefreshCw,
  ShieldAlert,
  Sparkles,
  Upload,
  Video,
} from "lucide-react";
import { CarlaReplayCanvas } from "./components/CarlaReplayCanvas";
import { ClientAuditView } from "./components/ClientAuditView";
import { GaussianSplatViewer } from "./components/GaussianSplatViewer";
import { LiveTrafficPanel } from "./components/LiveTrafficPanel";
import { Simulator3DWorld } from "./components/Simulator3DWorld";
import type { BatchProject, ClipPreset, HardwareStatus, PipelineJob, VariationTestOutcome } from "./types";

export function App() {
  const [hw, setHw] = useState<HardwareStatus | null>(null);
  const [presets, setPresets] = useState<ClipPreset[]>([]);
  const [selectedPreset, setSelectedPreset] = useState<string>("surround_4cam_pothole_bump");
  const [uploadedClipPath, setUploadedClipPath] = useState<string | null>(null);
  const [uploadedFileName, setUploadedFileName] = useState<string | null>(null);
  const [camFiles, setCamFiles] = useState<Record<string, File | null>>({
    front: null,
    rear: null,
    left_orvm: null,
    right_orvm: null,
  });
  const [stitching, setStitching] = useState<boolean>(false);
  const [scanFullVideo, setScanFullVideo] = useState<boolean>(true);
  const [horizonAuto, setHorizonAuto] = useState<boolean>(true);
  const [horizonRatio, setHorizonRatio] = useState<number>(0.43);
  const [camViewMode, setCamViewMode] = useState<"compare" | "quad" | "front" | "rear" | "left" | "right">("compare");
  const [appMode, setAppMode] = useState<"studio" | "audit" | "traffic">("studio");
  const [gpsFilePath, setGpsFilePath] = useState<string | null>(null);
  const [gpsLabel, setGpsLabel] = useState<string | null>(null);
  const [startLat, setStartLat] = useState<string>("12.9279");
  const [startLon, setStartLon] = useState<string>("77.6762");
  const [endLat, setEndLat] = useState<string>("12.9352");
  const [endLon, setEndLon] = useState<string>("77.6850");
  const [batch, setBatch] = useState<BatchProject | null>(null);
  const [authEnabled, setAuthEnabled] = useState<boolean>(false);
  const [apiKey, setApiKey] = useState<string>(() => localStorage.getItem("dashsim_api_key") || "");

  const [numVariations, setNumVariations] = useState<number>(500);
  const [egoSpeedKmh, setEgoSpeedKmh] = useState<number>(48);
  const [ttcTriggerS, setTtcTriggerS] = useState<number>(1.35);
  const [rainBias, setRainBias] = useState<number>(0.78);
  const [glareBias, setGlareBias] = useState<number>(0.72);
  const [carlaHost, setCarlaHost] = useState<string>("127.0.0.1");
  const [carlaPort, setCarlaPort] = useState<number>(2000);

  const [activeStage, setActiveStage] = useState<1 | 2 | 3 | 4>(1);
  const [job, setJob] = useState<PipelineJob | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [showCarlaGuide, setShowCarlaGuide] = useState<boolean>(false);

  const [outcomeFilter, setOutcomeFilter] = useState<string>("ALL");
  const [selectedOutcomeId, setSelectedOutcomeId] = useState<number | null>(null);

  const fetchHardware = async () => {
    try {
      const res = await fetch(`/api/health?carla_host=${encodeURIComponent(carlaHost)}&carla_port=${carlaPort}`);
      if (res.ok) setHw(await res.json());
    } catch {
      // backend might be restarting
    }
  };

  const authHeaders = (): Record<string, string> => (apiKey ? { "X-API-Key": apiKey } : {});

  useEffect(() => {
    fetchHardware();
    fetch("/api/auth/status")
      .then((r) => r.json())
      .then((d) => setAuthEnabled(!!d.auth_enabled))
      .catch(() => {});
    fetch("/api/presets", { headers: authHeaders() })
      .then((r) => r.json())
      .then((d) => setPresets(d.presets || []))
      .catch(() => {});

    fetch("/api/pipeline/latest", { headers: authHeaders() })
      .then((r) => r.json())
      .then((d) => {
        if (d.job) {
          setJob(d.job);
          if (d.job.status === "running" || d.job.status === "queued") {
            setRunning(true);
            pollJob(d.job.job_id);
          }
        }
      })
      .catch(() => {});
  }, [apiKey]);

  const pollBatch = (batchId: string) => {
    const timer = window.setInterval(async () => {
      try {
        const res = await fetch(`/api/batch/status/${batchId}`, { headers: authHeaders() });
        if (!res.ok) return;
        const data: BatchProject = await res.json();
        setBatch(data);
        if (data.status === "completed" || data.status === "failed") {
          window.clearInterval(timer);
        }
      } catch {
        // retry
      }
    }, 600);
  };

  const handleGpsUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const fd = new FormData();
    fd.append("file", file);
    const res = await fetch("/api/upload-gps", { method: "POST", body: fd, headers: authHeaders() });
    if (res.ok) {
      const data = await res.json();
      setGpsFilePath(data.path);
      setGpsLabel(`${file.name} (${data.points_count} pts, ${data.distance_km} km)`);
      if (data.start) {
        setStartLat(String(data.start.lat));
        setStartLon(String(data.start.lon));
      }
      if (data.end) {
        setEndLat(String(data.end.lat));
        setEndLon(String(data.end.lon));
      }
    }
  };

  const pollJob = (jobId: string) => {
    const timer = window.setInterval(async () => {
      try {
        const res = await fetch(`/api/pipeline/status/${jobId}`, { headers: authHeaders() });
        if (!res.ok) return;
        const data: PipelineJob = await res.json();
        setJob(data);
        if (data.status === "completed" || data.status === "failed") {
          window.clearInterval(timer);
          setRunning(false);
          if (data.stage2) setActiveStage(2);
        }
      } catch {
        // retry
      }
    }, 450);
  };

  const handleUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploadedFileName("Uploading...");
    try {
      const fd = new FormData();
      fd.append("file", file);
      const res = await fetch("/api/upload", { method: "POST", body: fd, headers: authHeaders() });
      if (res.ok) {
        const data = await res.json();
        setUploadedClipPath(data.path);
        setUploadedFileName(file.name);
      } else {
        setUploadedFileName("Upload failed — try MP4/MOV");
      }
    } catch {
      setUploadedFileName("Upload failed — network error");
    }
  };

  const handleSurroundUpload = async () => {
    if (!camFiles.front) return;
    setStitching(true);
    try {
      const fd = new FormData();
      fd.append("front", camFiles.front);
      if (camFiles.rear) fd.append("rear", camFiles.rear);
      if (camFiles.left_orvm) fd.append("left_orvm", camFiles.left_orvm);
      if (camFiles.right_orvm) fd.append("right_orvm", camFiles.right_orvm);
      const res = await fetch("/api/upload-surround", { method: "POST", body: fd, headers: authHeaders() });
      if (res.ok) {
        const data = await res.json();
        setUploadedClipPath(data.path);
        setUploadedFileName("4-Camera Surround Rig (Stitched)");
      }
    } finally {
      setStitching(false);
    }
  };

  const startPipeline = async () => {
    setRunning(true);
    setSelectedOutcomeId(null);
    const res = await fetch("/api/pipeline/run", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        preset_id: selectedPreset,
        uploaded_clip_path: uploadedClipPath,
        num_variations: numVariations,
        ego_speed_kmh: egoSpeedKmh,
        ttc_trigger_s: ttcTriggerS,
        rain_bias: rainBias,
        glare_bias: glareBias,
        carla_host: carlaHost,
        carla_port: carlaPort,
        scan_full_video: scanFullVideo,
        horizon_ratio: horizonAuto ? "auto" : horizonRatio,
        gps_file_path: gpsFilePath,
        start_lat: startLat,
        start_lon: startLon,
        end_lat: endLat,
        end_lon: endLon,
      }),
    });
    if (res.ok) {
      const { job_id } = await res.json();
      setActiveStage(1);
      pollJob(job_id);
    } else {
      setRunning(false);
    }
  };

  const filteredOutcomes = useMemo(() => {
    if (!job?.stage4) return [];
    const list = job.stage4.outcomes;
    if (outcomeFilter === "ALL") return list;
    return list.filter((o) => o.outcome === outcomeFilter);
  }, [job?.stage4, outcomeFilter]);

  const activeOutcome: VariationTestOutcome | null = useMemo(() => {
    if (!job?.stage4) return null;
    if (selectedOutcomeId !== null) {
      return job.stage4.outcomes.find((o) => o.variation_id === selectedOutcomeId) || null;
    }
    return (
      job.stage4.outcomes.find((o) => o.collision && o.key_frame_telemetry.length > 0) ||
      job.stage4.outcomes.find((o) => o.near_miss && o.key_frame_telemetry.length > 0) ||
      job.stage4.outcomes[0] ||
      null
    );
  }, [job?.stage4, selectedOutcomeId]);

  const outcomeBadge = (outcome: string) => {
    if (outcome === "COLLISION") return "pill danger";
    if (outcome === "NEAR_MISS" || outcome === "FALSE_POSITIVE_AEB" || outcome === "LANE_LOSS") return "pill warn";
    return "pill ok";
  };

  return (
    <div className="app-shell">
      {/* Top Hardware & CARLA 0.9.15 Telemetry Bar */}
      <header className="topbar">
        <div className="brand">
          <div className="brand-logo">
            <ShieldAlert size={20} />
          </div>
          <div>
            <div style={{ fontWeight: 700, fontSize: 16, letterSpacing: "-0.01em" }}>
              DashSim <span style={{ color: "var(--accent)" }}>Real-to-Sim Studio</span>
            </div>
            <div className="muted">Automated Real-to-Sim Reconstruction Engine for Indian ADAS</div>
          </div>
        </div>

        <div className="hw-strip">
          <div style={{ display: "inline-flex", background: "#070b14", border: "1px solid var(--border)", borderRadius: 8, padding: 2 }}>
            <button
              className={`pill ${appMode === "studio" ? "ok" : ""}`}
              style={{ cursor: "pointer", border: "none", fontSize: 11.5 }}
              onClick={() => setAppMode("studio")}
            >
              Engineering Studio
            </button>
            <button
              className={`pill ${appMode === "audit" ? "ok" : ""}`}
              style={{ cursor: "pointer", border: "none", fontSize: 11.5 }}
              onClick={() => setAppMode("audit")}
            >
              Client Audit View
            </button>
            <button
              className={`pill ${appMode === "traffic" ? "ok" : ""}`}
              style={{ cursor: "pointer", border: "none", fontSize: 11.5 }}
              onClick={() => setAppMode("traffic")}
            >
              Live Road Traffic
            </button>
          </div>
          {authEnabled && (
            <input
              type="password"
              value={apiKey}
              placeholder="API Key"
              onChange={(e) => {
                setApiKey(e.target.value);
                localStorage.setItem("dashsim_api_key", e.target.value);
              }}
              style={{ width: 105, background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 6, padding: "4px 8px", fontSize: 11 }}
            />
          )}
          <span className="pill ok">
            <Cpu size={13} />
            {hw ? `${hw.gpu_name} (${hw.gpu_vram_mb} MB)` : "Probing RTX 4050..."}
          </span>
          <span className={`pill ${hw?.carla_server_reachable ? "ok" : "warn"}`}>
            <Activity size={13} />
            {hw?.carla_server_reachable
              ? `CARLA 0.9.15 Connected (${carlaHost}:${carlaPort})`
              : `CARLA 0.9.15 Standby (${carlaHost}:${carlaPort})`}
          </span>
          <button className="btn" style={{ padding: "5px 10px", fontSize: 12 }} onClick={fetchHardware}>
            <RefreshCw size={12} /> Probe
          </button>
          <button
            className="btn"
            style={{ padding: "5px 10px", fontSize: 12 }}
            onClick={() => setShowCarlaGuide((s) => !s)}
          >
            CARLA 0.9.15 Setup
          </button>
        </div>
      </header>

      {showCarlaGuide && (
        <div style={{ padding: "12px 22px 0" }}>
          <div className="card" style={{ borderColor: "rgba(56, 189, 248, 0.45)" }}>
            <div className="card-title">
              <span>Local RTX 4050 (6 GB VRAM) + CARLA 0.9.15 Co-Simulation Setup</span>
              <button className="btn" style={{ padding: "4px 10px", fontSize: 12 }} onClick={() => setShowCarlaGuide(false)}>
                Close
              </button>
            </div>
            <div className="grid-2">
              <div>
                <p className="muted" style={{ marginTop: 0 }}>
                  DashSim automatically connects to CARLA 0.9.15 on <code>{carlaHost}:{carlaPort}</code> and calls{" "}
                  <code>client.generate_opendrive_world()</code> with the Stage 2 <code>.xodr</code> map. When CARLA
                  is offline, DashSim seamlessly runs its deterministic 20 Hz closed-loop AEB & wet-glare sensor
                  physics engine.
                </p>
                <div className="muted">
                  Python runtime: <code>{hw?.python_version}</code> | CARLA pkg:{" "}
                  <code>{hw?.carla_package_installed ? "installed" : "not in Python 3.14 (use .venv-carla Py3.10)"}</code>
                </div>
              </div>
              <div className="code-block">
{`# 1. Launch CARLA 0.9.15 tuned for RTX 4050 6 GB VRAM:
D:\\CARLA_0.9.15\\CarlaUE4.exe -quality-level=Low -ResX=1920 -ResY=1080 -carla-rpc-port=2000

# 2. Prepare Python 3.10 + CUDA + YOLOv8 + CARLA wheel:
.\\scripts\\setup_carla_env.ps1 -CarlaRoot D:\\CARLA_0.9.15`}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Main Split Workspace */}
      <div className="workspace">
        {/* Left Control Panel */}
        <aside style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <div className="card">
            <div className="card-title">
              <span>1. Indian Dashcam Input</span>
              <Video size={15} color="#38bdf8" />
            </div>

            {presets.map((p) => (
              <button
                key={p.preset_id}
                className={`preset-btn ${!uploadedClipPath && selectedPreset === p.preset_id ? "active" : ""}`}
                onClick={() => {
                  setUploadedClipPath(null);
                  setUploadedFileName(null);
                  setSelectedPreset(p.preset_id);
                }}
              >
                <div style={{ fontWeight: 600, fontSize: 12.5 }}>{p.title}</div>
                <div className="muted" style={{ marginTop: 3 }}>
                  {p.weather}
                </div>
              </button>
            ))}

            <label className="btn" style={{ width: "100%", marginTop: 4 }}>
              <Upload size={14} />
              {uploadedFileName ? `Uploaded: ${uploadedFileName}` : "Upload Single Dashcam MP4"}
              <input type="file" accept="video/*" style={{ display: "none" }} onChange={handleUpload} />
            </label>

            <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
              <div className="muted" style={{ marginBottom: 6, fontWeight: 600 }}>
                Or Upload 4 Car Cameras (Front, Rear, L/R ORVMs)
              </div>
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 6, marginBottom: 6 }}>
                {[
                  { key: "front", label: "Front Cam*" },
                  { key: "rear", label: "Rear Cam" },
                  { key: "left_orvm", label: "Left ORVM" },
                  { key: "right_orvm", label: "Right ORVM" },
                ].map((c) => (
                  <label key={c.key} className="btn" style={{ padding: "5px 6px", fontSize: 11 }}>
                    {camFiles[c.key] ? `✓ ${c.label}` : c.label}
                    <input
                      type="file"
                      accept="video/*"
                      style={{ display: "none" }}
                      onChange={(e) => setCamFiles((prev) => ({ ...prev, [c.key]: e.target.files?.[0] || null }))}
                    />
                  </label>
                ))}
              </div>
              {camFiles.front && (
                <button className="btn btn-primary" style={{ width: "100%", padding: "6px 10px", fontSize: 12 }} disabled={stitching} onClick={handleSurroundUpload}>
                  {stitching ? "Stitching 4 Cameras..." : "Stitch 4 Cameras & Load"}
                </button>
              )}
              <label style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 10, fontSize: 12, cursor: "pointer" }}>
                <input
                  type="checkbox"
                  checked={scanFullVideo}
                  onChange={(e) => setScanFullVideo(e.target.checked)}
                />
                <span>Scan Full Video (No 11s Crop)</span>
              </label>

              <div style={{ marginTop: 10, paddingTop: 10, borderTop: "1px solid var(--border)" }}>
                <div className="muted" style={{ marginBottom: 6, fontWeight: 600 }}>
                  GPS Telemetry (.gpx / .nmea) or Route Bounds
                </div>
                <label className="btn" style={{ width: "100%", padding: "5px 8px", fontSize: 11, marginBottom: 6 }}>
                  <Upload size={13} /> {gpsLabel ? gpsLabel : "Upload .GPX / .NMEA Log"}
                  <input type="file" accept=".gpx,.nmea,.txt" style={{ display: "none" }} onChange={handleGpsUpload} />
                </label>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 5 }}>
                  <input value={startLat} onChange={(e) => setStartLat(e.target.value)} placeholder="Start Lat" style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 6, padding: "4px 6px", fontSize: 11 }} />
                  <input value={startLon} onChange={(e) => setStartLon(e.target.value)} placeholder="Start Lon" style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 6, padding: "4px 6px", fontSize: 11 }} />
                  <input value={endLat} onChange={(e) => setEndLat(e.target.value)} placeholder="End Lat" style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 6, padding: "4px 6px", fontSize: 11 }} />
                  <input value={endLon} onChange={(e) => setEndLon(e.target.value)} placeholder="End Lon" style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 6, padding: "4px 6px", fontSize: 11 }} />
                </div>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-title">
              <span>2. Chaos & ADAS Parameters</span>
              <Sparkles size={15} color="#a78bfa" />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>MARL Stress Variations</span>
                <strong>{numVariations}</strong>
              </div>
              <input
                type="range"
                min={50}
                max={1000}
                step={50}
                value={numVariations}
                onChange={(e) => setNumVariations(Number(e.target.value))}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Ego Test Speed</span>
                <strong>{egoSpeedKmh} km/h</strong>
              </div>
              <input
                type="range"
                min={10}
                max={80}
                step={2}
                value={egoSpeedKmh}
                onChange={(e) => setEgoSpeedKmh(Number(e.target.value))}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>AEB TTC Trigger</span>
                <strong>{ttcTriggerS.toFixed(2)} s</strong>
              </div>
              <input
                type="range"
                min={0.9}
                max={2.1}
                step={0.05}
                value={ttcTriggerS}
                onChange={(e) => setTtcTriggerS(Number(e.target.value))}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Monsoon Rain Bias</span>
                <strong>{Math.round(rainBias * 100)}%</strong>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={rainBias}
                onChange={(e) => setRainBias(Number(e.target.value))}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Wet-Road / High-Beam Glare</span>
                <strong>{Math.round(glareBias * 100)}%</strong>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={glareBias}
                onChange={(e) => setGlareBias(Number(e.target.value))}
              />
            </div>

            <div className="slider-row">
              <div className="slider-head">
                <span>Horizon Calibration ({horizonAuto ? "Auto VP" : `${Math.round(horizonRatio * 100)}%`})</span>
                <label style={{ fontSize: 11, display: "inline-flex", alignItems: "center", gap: 4, cursor: "pointer" }}>
                  <input type="checkbox" checked={horizonAuto} onChange={(e) => setHorizonAuto(e.target.checked)} />
                  Auto
                </label>
              </div>
              {!horizonAuto && (
                <input
                  type="range"
                  min={0.32}
                  max={0.56}
                  step={0.01}
                  value={horizonRatio}
                  onChange={(e) => setHorizonRatio(Number(e.target.value))}
                />
              )}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 90px", gap: 8, marginBottom: 12 }}>
              <input
                value={carlaHost}
                onChange={(e) => setCarlaHost(e.target.value)}
                placeholder="CARLA Host"
                style={{
                  background: "#070b14",
                  border: "1px solid var(--border)",
                  color: "var(--text)",
                  borderRadius: 8,
                  padding: "6px 8px",
                  fontSize: 12,
                }}
              />
              <input
                type="number"
                value={carlaPort}
                onChange={(e) => setCarlaPort(Number(e.target.value))}
                style={{
                  background: "#070b14",
                  border: "1px solid var(--border)",
                  color: "var(--text)",
                  borderRadius: 8,
                  padding: "6px 8px",
                  fontSize: 12,
                }}
              />
            </div>

            <button className="btn btn-primary" style={{ width: "100%", padding: "11px 14px" }} disabled={running} onClick={startPipeline}>
              <Play size={15} />
              {running ? `Running Stage ${job?.current_stage || 1}/4...` : `Run 4-Stage Pipeline (${numVariations} Runs)`}
            </button>
          </div>

          {job && (
            <div className="card">
              <div className="card-title">
                <span>Live Pipeline Execution Log</span>
                <span className={`pill ${job.status === "completed" ? "ok" : job.status === "failed" ? "danger" : "warn"}`}>
                  {job.status.toUpperCase()}
                </span>
              </div>
              {running && (
                <div style={{ marginBottom: 10 }}>
                  <div className="bar-track">
                    <div
                      className="bar-fill"
                      style={{
                        width: `${Math.round((((job.current_stage - 1) + job.stage_progress) / 4) * 100)}%`,
                        background: "linear-gradient(90deg, #38bdf8, #818cf8)",
                      }}
                    />
                  </div>
                </div>
              )}
              <div className="log-box">
                {job.logs.length === 0 ? "Waiting for pipeline..." : job.logs.join("\n")}
              </div>
            </div>
          )}
        </aside>

        {/* Right Main Dashboard Area */}
        <main>
          {appMode === "audit" ? (
            <ClientAuditView
              job={job}
              batch={batch}
              apiKey={apiKey}
              onBatchStarted={(bid) => pollBatch(bid)}
              gpsFilePath={gpsFilePath}
              startLat={startLat}
              startLon={startLon}
              endLat={endLat}
              endLon={endLon}
              egoSpeedKmh={egoSpeedKmh}
            />
          ) : appMode === "traffic" ? (
            <LiveTrafficPanel apiKey={apiKey} />
          ) : (
            <>
          {/* 4-Stage Stepper */}
          <div className="stage-stepper">
            {[
              { id: 1 as const, title: "1. Car Cameras & Detection", sub: "Front, Rear, L/R ORVMs (No Dust Noise)", icon: Eye, ready: !!job?.stage1 },
              { id: 2 as const, title: "2. 3D Simulator & Apply ADAS", sub: "Potholes, Puddles, Bumps, Toys & Rocks", icon: Box, ready: !!job?.stage2 },
              { id: 3 as const, title: "3. Chaos Stress Multiplier", sub: "500 What-If Variations", icon: Sparkles, ready: !!job?.stage3 },
              { id: 4 as const, title: "4. Safety & Patch Report", sub: "CARLA 0.9.15 & OEM Comparison", icon: ShieldAlert, ready: !!job?.stage4 },
            ].map((st) => {
              const Icon = st.icon;
              return (
                <button
                  key={st.id}
                  className={`stage-tab ${activeStage === st.id ? "active" : ""}`}
                  onClick={() => setActiveStage(st.id)}
                >
                  <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between" }}>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: 6, fontWeight: 600, fontSize: 13 }}>
                      <Icon size={15} color={activeStage === st.id ? "#38bdf8" : "#94a3b8"} />
                      {st.title}
                    </span>
                    <span className={`pill ${st.ready ? "ok" : ""}`} style={{ padding: "2px 7px", fontSize: 10 }}>
                      {st.ready ? "READY" : "IDLE"}
                    </span>
                  </div>
                  <div className="muted">{st.sub}</div>
                </button>
              );
            })}
          </div>

          {/* Empty Welcome State */}
          {!job && (
            <div className="card" style={{ padding: 36, textAlign: "center" }}>
              <ShieldAlert size={42} color="#38bdf8" style={{ marginBottom: 12 }} />
              <h2 style={{ margin: "0 0 8px", fontSize: 20 }}>Ready to Stress-Test Indian ADAS Edge Cases</h2>
              <p className="muted" style={{ maxWidth: 640, margin: "0 auto 18px", lineHeight: 1.6 }}>
                Select the <strong>Bengaluru Outer Ring Road — Rainy Evening Cut-In</strong> clip (or upload your own
                dashcam MP4) and click <strong>Run 4-Stage Pipeline</strong>. DashSim will extract 3D trajectories,
                reconstruct a wet-asphalt 3D Gaussian Splat + OpenDRIVE road, spawn 500 adversarial MARL variations, and
                pinpoint exact AEB failure modes.
              </p>
              <button className="btn btn-primary" onClick={startPipeline}>
                <Play size={15} /> Launch Bengaluru ORR 500-Variation Stress Test
              </button>
            </div>
          )}

          {/* Global KPI Ribbon (when Stage 4 is complete) */}
          {job?.stage4 && (
            <div className="kpi-grid">
              <div className="kpi-card">
                <div className="muted">Synthetic Runs</div>
                <div className="kpi-val" style={{ color: "#38bdf8" }}>{job.stage4.total_runs}</div>
                <div className="muted">{job.stage4.simulator_backend}</div>
              </div>
              <div className="kpi-card">
                <div className="muted">Wet-Glare Failure Rate</div>
                <div className="kpi-val" style={{ color: "#fb7185" }}>{job.stage4.wet_glare_failure_rate_pct}%</div>
                <div className="muted">
                  {job.stage4.wet_glare_runs
                    ? `${job.stage4.wet_glare_failures ?? 0} / ${job.stage4.wet_glare_runs} glare runs (vs ${job.stage4.dry_failure_rate_pct}% dry)`
                    : `vs ${job.stage4.dry_failure_rate_pct}% clear/dry`}
                </div>
              </div>
              <div className="kpi-card">
                <div className="muted">Collisions / Total Runs</div>
                <div className="kpi-val" style={{ color: "#fcd34d" }}>
                  {job.stage4.collisions} / {job.stage4.total_runs}
                </div>
                <div className="muted">
                  AEB Fail: {job.stage4.aeb_failure_rate_pct}% | Near-Miss: {job.stage4.near_misses}
                </div>
              </div>
              <div className="kpi-card">
                <div className="muted">False-Positive AEB</div>
                <div className="kpi-val" style={{ color: "#a78bfa" }}>{job.stage4.false_positive_aeb_count}</div>
                <div className="muted">Lane Loss: {job.stage4.lane_loss_count}</div>
              </div>
              <div className="kpi-card">
                <div className="muted">Mean Min TTC / Latency</div>
                <div className="kpi-val" style={{ color: "#6ee7b7" }}>{job.stage4.mean_min_ttc_s}s</div>
                <div className="muted">AEB Latency: {job.stage4.mean_aeb_latency_ms} ms</div>
              </div>
            </div>
          )}

          {/* STAGE 1 VIEW */}
          {activeStage === 1 && job?.stage1 && (() => {
            const uniqueTotal = Object.values(job.stage1.unique_class_counts || {}).reduce((a, b) => a + b, 0) || job.stage1.tracks.length;
            const sup = job.stage1.safety_supervisor_summary;
            const quadTransform: Record<string, string> = {
              front: "translate(0%, 0%) scale(2)",
              rear: "translate(-50%, 0%) scale(2)",
              left: "translate(0%, -50%) scale(2)",
              right: "translate(-50%, -50%) scale(2)",
            };
            return (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div className="card" style={{ borderColor: "rgba(56, 189, 248, 0.35)", padding: "10px 14px", fontSize: 12.5, display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10 }}>
                <div>
                  <strong style={{ color: "#38bdf8" }}>What Stage 1 is doing:</strong> Detecting <strong>potholes</strong>,{" "}
                  <strong>puddles</strong>, <strong>speed bumps</strong>, vehicles, scooters &amp; pedestrians across{" "}
                  <strong>{job.stage1.camera_rig}</strong> ({uniqueTotal} unique physical objects tracked).
                </div>
                <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                  {([
                    { id: "compare", label: "Raw vs Tracked" },
                    { id: "quad", label: "2×2 Quad View" },
                    { id: "front", label: "Front Cam" },
                    { id: "rear", label: "Rear Cam" },
                    { id: "left", label: "L-ORVM" },
                    { id: "right", label: "R-ORVM" },
                  ] as const).map((m) => (
                    <button
                      key={m.id}
                      className={`pill ${camViewMode === m.id ? "ok" : ""}`}
                      style={{ cursor: "pointer", fontSize: 11 }}
                      onClick={() => setCamViewMode(m.id)}
                    >
                      {m.label}
                    </button>
                  ))}
                </div>
              </div>

              {camViewMode === "compare" && (
                <div className="grid-2">
                  <div className="card">
                    <div className="card-title">
                      <span>Raw Indian Dashcam Input</span>
                      <span className="pill">{job.stage1.fps} FPS | {job.stage1.duration_s}s</span>
                    </div>
                    {job.raw_clip_url && (
                      <video src={job.raw_clip_url} controls autoPlay loop muted style={{ width: "100%", borderRadius: 10 }} />
                    )}
                  </div>
                  <div className="card">
                    <div className="card-title">
                      <span>Stage 1: Tracked Indian Objects ({job.stage1.backend_used})</span>
                      <span className="pill ok">{uniqueTotal} Unique Objects ({job.stage1.tracks.length} Tracks)</span>
                    </div>
                    {job.stage1.annotated_video_url && (
                      <video src={job.stage1.annotated_video_url} controls autoPlay loop muted style={{ width: "100%", borderRadius: 10 }} />
                    )}
                  </div>
                </div>
              )}

              {camViewMode === "quad" && job.stage1.annotated_video_url && (
                <div className="grid-2">
                  {[
                    { key: "front", title: "FRONT CAM (Primary Lane & Hazards)" },
                    { key: "rear", title: "REAR CAM (Tailgaters & Rear Road)" },
                    { key: "left", title: "LEFT ORVM (Blind-Spot & Shoulder)" },
                    { key: "right", title: "RIGHT ORVM (Curb & Cut-In Guard)" },
                  ].map((q) => (
                    <div key={q.key} className="card" style={{ padding: 10 }}>
                      <div className="card-title" style={{ marginBottom: 6 }}>
                        <span>{q.title}</span>
                        <span className="pill ok">LIVE 4-CAM</span>
                      </div>
                      <div style={{ width: "100%", aspectRatio: "16/9", overflow: "hidden", borderRadius: 8, position: "relative" }}>
                        <video
                          src={job.stage1!.annotated_video_url!}
                          autoPlay
                          loop
                          muted
                          style={{
                            width: "100%",
                            height: "100%",
                            objectFit: "cover",
                            transformOrigin: "0 0",
                            transform: quadTransform[q.key],
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              )}

              {camViewMode !== "compare" && camViewMode !== "quad" && job.stage1.annotated_video_url && (
                <div className="card">
                  <div className="card-title">
                    <span>Focused Camera Feed: {camViewMode.toUpperCase()}</span>
                    <span className="pill ok">{uniqueTotal} Unique Objects</span>
                  </div>
                  <div style={{ width: "100%", maxWidth: 820, aspectRatio: "16/9", overflow: "hidden", borderRadius: 10, margin: "0 auto" }}>
                    <video
                      src={job.stage1.annotated_video_url}
                      controls
                      autoPlay
                      loop
                      muted
                      style={{
                        width: "100%",
                        height: "100%",
                        objectFit: "cover",
                        transformOrigin: "0 0",
                        transform: quadTransform[camViewMode],
                      }}
                    />
                  </div>
                </div>
              )}

              <div className="grid-2">
                <div className="card">
                  <div className="card-title">
                    <span>Monocular Depth Estimation & Safety Supervisor</span>
                    <span className="pill ok">{job.stage1.execution_provider || "ONNX"} | Horizon {Math.round((job.stage1.horizon_ratio_used || 0.43) * 100)}%</span>
                  </div>
                  {job.stage1.depth_preview_url && (
                    <img
                      src={job.stage1.depth_preview_url}
                      alt="Monocular Depth Map"
                      style={{ width: "100%", borderRadius: 10, border: "1px solid var(--border)" }}
                    />
                  )}
                  <div className="muted" style={{ marginTop: 8 }}>
                    Camera Rig: <strong style={{ color: "#38bdf8" }}>{job.stage1.camera_rig || "Front Dashcam"}</strong> |
                    Dominant Event: <strong style={{ color: "#fcd34d" }}>{job.stage1.dominant_event}</strong>
                  </div>
                  {sup && (
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 8 }}>
                      <span className={`pill ${(sup.active_decel_events || 0) > 0 ? "warn" : "ok"}`}>
                        {sup.hud_status || "SPEED SAFE — NO BRAKING NEEDED"}
                      </span>
                      <span className="pill">
                        Corridor: ±{sup.corridor_half_width_m ?? 1.25}m × {sup.dynamic_z_max_m ?? 28.5}m
                      </span>
                      <span className="pill ok">Static Side Ignored: {sup.ignored_static_side ?? 0}</span>
                      <span className="pill ok">Shadow/Tar Rejected: {sup.rejected_flat_shadows}</span>
                      <span className="pill warn">
                        Rear Draft Cap: {sup.rear_safe_decel_cap_mps2 ?? 8.5} m/s² ({sup.tailgater_drafting_events ?? 0} events)
                      </span>
                      <span className="pill ok">ORVM Straddles: {sup.straddle_maneuvers ?? 0} | Unloads: {sup.suspension_unload_releases ?? 0}</span>
                      <span className="pill warn">Puddle Speed Caps: {sup.puddle_speed_caps}</span>
                      <span className="pill danger">Pothole Brake Guards: {sup.pothole_brake_guards}</span>
                      <span className="pill">Cut-Ins: {sup.cut_in_alerts ?? 0} | Min TTC: {sup.min_ttc_s}s</span>
                    </div>
                  )}
                  {job.stage1.incident_risk_label && (
                    <div style={{ marginTop: 8 }}>
                      <span className={`pill ${job.stage1.incident_risk_label.includes("Normal") ? "ok" : "danger"}`}>
                        AI Scene Classification: {job.stage1.incident_risk_label} (
                        {Math.round((job.stage1.incident_confidence || 0) * 100)}%)
                      </span>
                    </div>
                  )}
                  {job.stage1.surface_anomalies && job.stage1.surface_anomalies.length > 0 && (
                    <div style={{ marginTop: 10 }}>
                      <div className="muted" style={{ marginBottom: 6, fontWeight: 600 }}>
                        Depth-Verified Road Anomalies & Visual Odometry ({job.stage1.visual_odometry?.length || 0} poses)
                      </div>
                      <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                        {job.stage1.surface_anomalies.map((a) => (
                          <span key={a.anomaly_id} className={`pill ${a.elevation_cm < 0 ? "danger" : "warn"}`}>
                            {a.kind.replaceAll("_", " ")} @ {a.s_m}m ({a.elevation_cm > 0 ? "+" : ""}
                            {a.elevation_cm} cm)
                          </span>
                        ))}
                      </div>
                    </div>
                  )}
                </div>

                <div className="card">
                  <div className="card-title">
                    <span>Extracted 2D-to-3D Trajectories & Cut-In Risk</span>
                  </div>
                  <div style={{ maxHeight: 280, overflowY: "auto" }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Track</th>
                          <th>Indian Class</th>
                          <th>Peak Speed</th>
                          <th>Lat Vel</th>
                          <th>Erratic Score</th>
                        </tr>
                      </thead>
                      <tbody>
                        {job.stage1.tracks.map((tr) => (
                          <tr key={tr.track_id}>
                            <td>#{tr.track_id}</td>
                            <td style={{ textTransform: "capitalize" }}>{tr.class_name.replace("_", " ")}</td>
                            <td>{tr.peak_speed_kmh} km/h</td>
                            <td>{tr.max_lateral_vel_mps} m/s</td>
                            <td>
                              <span className={`pill ${tr.erratic_score > 0.5 ? "danger" : "ok"}`}>
                                {tr.erratic_score.toFixed(2)}
                              </span>
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>
            </div>
            );
          })()}

          {/* STAGE 2 VIEW: Interactive 3D Simulator + Apply ADAS + Engineering Exports */}
          {activeStage === 2 && job?.stage2 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              <div className="card" style={{ borderColor: "rgba(52, 211, 153, 0.45)" }}>
                <div className="card-title">
                  <span>Interactive 3D Simulator Built From Your 4 Car Cameras — Toggle & Apply ADAS</span>
                  <span className="pill ok">Live 3D World</span>
                </div>
                <Simulator3DWorld
                  worldObjects={job.stage2.world_objects || []}
                  baseSpeedKmh={egoSpeedKmh}
                />
              </div>

              <div className="grid-2">
                <div className="card">
                  <div className="card-title">
                    <span>3D Gaussian Splatting Scene ({job.stage2.gaussian_count_full.toLocaleString()} Splats)</span>
                    <span className="pill ok">VRAM: {job.stage2.vram_budget_mb} MB / 6141 MB</span>
                  </div>
                  <GaussianSplatViewer
                    splats={job.stage2.splats_preview}
                    noiseProfile={job.stage2.indian_noise_profile}
                  />
                </div>

                <div className="card">
                  <div className="card-title">
                    <span>ASAM OpenDRIVE (.xodr) & 3D Road Surface Mesh (.obj)</span>
                    <div style={{ display: "flex", gap: 8 }}>
                      {job.stage2.road_mesh_obj_url && (
                        <a className="btn" href={job.stage2.road_mesh_obj_url} download style={{ padding: "5px 10px", fontSize: 12 }}>
                          <Download size={13} /> Road Mesh .obj
                        </a>
                      )}
                      <a className="btn btn-primary" href={job.stage2.opendrive_url} download style={{ padding: "5px 10px", fontSize: 12 }}>
                        <Download size={13} /> OpenDRIVE .xodr
                      </a>
                    </div>
                  </div>
                  <div className="muted" style={{ marginBottom: 10 }}>
                    Left-Hand Traffic (LHT) | {job.stage2.lane_count} lanes/dir ({job.stage2.lane_width_m}m width) |{" "}
                    {job.stage2.road_length_m}m reconstructed arterial + physical suspension pothole/bump mesh
                  </div>
                  {job.stage2.elevation_profile && job.stage2.elevation_profile.length > 0 && (
                    <div style={{ marginBottom: 12, background: "#050811", border: "1px solid var(--border)", borderRadius: 10, padding: 10 }}>
                      <div className="muted" style={{ marginBottom: 6 }}>
                        Reconstructed Longitudinal Road Elevation Profile (Speed Breaker + Pothole Depth in cm)
                      </div>
                      <svg viewBox="0 0 600 90" style={{ width: "100%", height: 85 }}>
                        <line x1="0" y1="45" x2="600" y2="45" stroke="#334155" strokeDasharray="4 4" />
                        <polyline
                          fill="none"
                          stroke="#38bdf8"
                          strokeWidth="2.5"
                          points={job.stage2.elevation_profile
                            .map((pt, idx) => {
                              const x = (idx / Math.max(1, job.stage2!.elevation_profile!.length - 1)) * 600;
                              const y = 45 - pt.elevation_cm * 1.9;
                              return `${x.toFixed(1)},${y.toFixed(1)}`;
                            })
                            .join(" ")}
                        />
                      </svg>
                    </div>
                  )}
                  <div className="code-block" style={{ maxHeight: 215 }}>{job.stage2.opendrive_xml_preview}</div>
                </div>
              </div>
            </div>
          )}

          {/* STAGE 3 VIEW */}
          {activeStage === 3 && job?.stage3 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              {job.stage3.cloned_incident_summary && (
                <div
                  className="card"
                  style={{
                    borderColor: "rgba(56, 189, 248, 0.45)",
                    display: "flex",
                    alignItems: "center",
                    justifyContent: "space-between",
                    gap: 12,
                    flexWrap: "wrap",
                  }}
                >
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 13.5 }}>1-to-1 Behavioral Cloning (Original Incident)</div>
                    <div className="muted" style={{ marginTop: 3 }}>{job.stage3.cloned_incident_summary}</div>
                  </div>
                  {job.stage3.cloned_incident_xosc_url && (
                    <a className="btn btn-primary" href={job.stage3.cloned_incident_xosc_url} download>
                      <FileCode2 size={14} /> Download Exact Incident .xosc
                    </a>
                  )}
                </div>
              )}
              <div className="card">
                <div className="card-title">
                  <span>Multiply Chaos — Adversarial MARL Distribution ({job.stage3.total_variations} Variations)</span>
                  <span className="pill">{job.stage3.policy_backend}</span>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(5, 1fr)", gap: 10 }}>
                  {Object.entries(job.stage3.archetype_distribution).map(([name, count]) => (
                    <div key={name} style={{ background: "rgba(18, 27, 47, 0.7)", padding: 10, borderRadius: 10 }}>
                      <div className="muted" style={{ textTransform: "capitalize" }}>{name.replaceAll("_", " ")}</div>
                      <div style={{ fontSize: 20, fontWeight: 700, marginTop: 4 }}>{count}</div>
                      <div className="bar-track" style={{ marginTop: 6 }}>
                        <div
                          className="bar-fill"
                          style={{
                            width: `${Math.round((count / Math.max(1, job.stage3!.total_variations)) * 100)}%`,
                            background: "#a78bfa",
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="card">
                <div className="card-title">
                  <span>Adversarial Parameterized Variations (Preview of First 120)</span>
                </div>
                <div style={{ maxHeight: 360, overflowY: "auto" }}>
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Var #</th>
                        <th>Chaos Archetype</th>
                        <th>Adv Speed</th>
                        <th>Cut-In Dist</th>
                        <th>Blind-Spot Scooter</th>
                        <th>Rain</th>
                        <th>Friction μ</th>
                        <th>MARL Reward</th>
                      </tr>
                    </thead>
                    <tbody>
                      {job.stage3.variations_preview.map((v) => (
                        <tr key={v.variation_id}>
                          <td>#{v.variation_id}</td>
                          <td style={{ textTransform: "capitalize" }}>{v.archetype.replaceAll("_", " ")}</td>
                          <td>{v.adversary_speed_kmh} km/h</td>
                          <td>{v.cut_in_distance_m} m</td>
                          <td>{v.blind_spot_scooter ? "Yes" : "No"}</td>
                          <td>{Math.round(v.rain_intensity * 100)}%</td>
                          <td>{v.asphalt_friction_mu}</td>
                          <td>
                            <span className="pill ok">{v.marl_adversarial_reward}</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* STAGE 4 VIEW */}
          {activeStage === 4 && job?.stage4 && (
            <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
              {/* Critical Insight Banner */}
              <div
                className="card"
                style={{
                  borderColor: "rgba(244, 63, 94, 0.45)",
                  background: "linear-gradient(90deg, rgba(244, 63, 94, 0.12), rgba(14, 21, 37, 0.95))",
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "space-between",
                  gap: 16,
                  flexWrap: "wrap",
                }}
              >
                <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
                  <AlertTriangle size={22} color="#fb7185" />
                  <div>
                    <div style={{ fontWeight: 700, fontSize: 14 }}>Deterministic Safety Finding</div>
                    <div style={{ fontSize: 13, color: "#fecdd3", marginTop: 2 }}>{job.stage4.critical_insight}</div>
                  </div>
                </div>
                <div style={{ display: "flex", gap: 8 }}>
                  <a className="btn" href={job.stage4.csv_report_url} download>
                    <Download size={14} /> CSV Report
                  </a>
                  <a className="btn" href={job.stage4.json_report_url} download>
                    <Download size={14} /> JSON Report
                  </a>
                  {job.stage4.featured_openscenario_url && (
                    <a className="btn btn-primary" href={job.stage4.featured_openscenario_url} download>
                      <FileCode2 size={14} /> Top Failure .xosc
                    </a>
                  )}
                </div>
              </div>

              <div className="grid-2">
                {/* Interactive CARLA / AEB Replay */}
                <div className="card">
                  <div className="card-title">
                    <span>
                      Scenario Replay: Variation #{activeOutcome?.variation_id} (
                      {activeOutcome?.archetype.replaceAll("_", " ")})
                    </span>
                    {activeOutcome && <span className={outcomeBadge(activeOutcome.outcome)}>{activeOutcome.outcome}</span>}
                  </div>
                  {activeOutcome && <CarlaReplayCanvas outcome={activeOutcome} />}
                </div>

                {/* Failure Breakdown Table */}
                <div className="card">
                  <div className="card-title">
                    <span>Stress-Test Outcomes ({filteredOutcomes.length})</span>
                    <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                      {["ALL", "COLLISION", "NEAR_MISS", "FALSE_POSITIVE_AEB", "LANE_LOSS", "PASS"].map((f) => (
                        <button
                          key={f}
                          onClick={() => setOutcomeFilter(f)}
                          className={`pill ${outcomeFilter === f ? "ok" : ""}`}
                          style={{ cursor: "pointer", fontSize: 10.5 }}
                        >
                          {f}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div style={{ maxHeight: 375, overflowY: "auto" }}>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>Var #</th>
                          <th>Outcome</th>
                          <th>Min TTC</th>
                          <th>Wet Glare</th>
                          <th>Impact</th>
                          <th>Replay / .xosc</th>
                        </tr>
                      </thead>
                      <tbody>
                        {filteredOutcomes.slice(0, 120).map((o) => (
                          <tr
                            key={o.variation_id}
                            onClick={() => setSelectedOutcomeId(o.variation_id)}
                            style={{
                              cursor: "pointer",
                              background:
                                activeOutcome?.variation_id === o.variation_id ? "rgba(56, 189, 248, 0.12)" : undefined,
                            }}
                          >
                            <td>#{o.variation_id}</td>
                            <td>
                              <span className={outcomeBadge(o.outcome)}>{o.outcome}</span>
                            </td>
                            <td>{o.min_ttc_s}s</td>
                            <td>{o.taillight_glare_masked ? "Masked" : "Clear"}</td>
                            <td>{o.collision ? `${o.impact_speed_kmh} km/h` : `${o.min_distance_m}m`}</td>
                            <td>
                              {o.openscenario_url ? (
                                <a
                                  href={o.openscenario_url}
                                  download
                                  onClick={(e) => e.stopPropagation()}
                                  style={{ color: "#38bdf8", textDecoration: "none", fontWeight: 600 }}
                                >
                                  .xosc
                                </a>
                              ) : (
                                <span className="muted">Inspect</span>
                              )}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              {/* Split-Screen Real Dashcam vs. CARLA 3D Twin & ADAS Patch Benchmark */}
              <div className="grid-2">
                <div className="card">
                  <div className="card-title">
                    <span>Split-Screen Demo: Real Dashcam vs. CARLA Digital Twin</span>
                    <span className="pill ok">Pitch / Validation View</span>
                  </div>
                  {job.raw_clip_url ? (
                    <video
                      src={job.raw_clip_url}
                      controls
                      autoPlay
                      loop
                      muted
                      style={{ width: "100%", borderRadius: 10, border: "1px solid var(--border)" }}
                    />
                  ) : (
                    <div className="muted">Run pipeline to view real input clip side-by-side.</div>
                  )}
                </div>

                {job.stage4.adas_version_comparison && job.stage4.adas_version_comparison.length > 0 && (
                  <div className="card">
                    <div className="card-title">
                      <span>ADAS Patch Validation (3 Software Versions on Same Batch)</span>
                      <span className="pill">Max Susp: -{job.stage4.max_suspension_compression_cm ?? 14.8} cm</span>
                    </div>
                    <table className="data-table">
                      <thead>
                        <tr>
                          <th>ADAS Build</th>
                          <th>Collision Rate</th>
                          <th>Wet-Glare Fail</th>
                          <th>False Pos</th>
                          <th>Mean Latency</th>
                        </tr>
                      </thead>
                      <tbody>
                        {job.stage4.adas_version_comparison.map((row) => (
                          <tr key={row.version}>
                            <td style={{ fontWeight: 600 }}>{row.version}</td>
                            <td>
                              <span className={`pill ${row.collision_rate_pct > 10 ? "danger" : "ok"}`}>
                                {row.collision_rate_pct}%
                              </span>
                            </td>
                            <td>{row.wet_glare_fail_pct}%</td>
                            <td>{row.false_positive_count}</td>
                            <td>{row.mean_latency_ms} ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </div>
            </div>
          )}
            </>
          )}
        </main>
      </div>
    </div>
  );
}

export default App;
