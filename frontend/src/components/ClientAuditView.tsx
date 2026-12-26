import React, { useMemo, useRef, useState } from "react";
import { Download, FileSpreadsheet, FileText, FolderKanban, MapPin, Play, Upload } from "lucide-react";
import type { BatchProject, GeotaggedHazard, GpsRoutePoint, PipelineJob } from "../types";

interface Props {
  job: PipelineJob | null;
  batch: BatchProject | null;
  apiKey: string;
  onBatchStarted: (batchId: string) => void;
  gpsFilePath: string | null;
  startLat: string;
  startLon: string;
  endLat: string;
  endLon: string;
  egoSpeedKmh: number;
}

export const ClientAuditView: React.FC<Props> = ({
  job,
  batch,
  apiKey,
  onBatchStarted,
  gpsFilePath,
  startLat,
  startLon,
  endLat,
  endLon,
  egoSpeedKmh,
}) => {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const [selectedHazard, setSelectedHazard] = useState<GeotaggedHazard | null>(null);
  const [batchFiles, setBatchFiles] = useState<File[]>([]);
  const [projectName, setProjectName] = useState<string>("NH-44 Patrol Audit Pilot");
  const [uploadingBatch, setUploadingBatch] = useState<boolean>(false);
  const [activeClipIdx, setActiveClipIdx] = useState<number>(0);

  const useBatch = !!(batch && batch.status === "completed");
  const hazards: GeotaggedHazard[] = useMemo(() => {
    if (useBatch && batch) return batch.geotagged_hazards || [];
    return job?.stage1?.geotagged_hazards || [];
  }, [useBatch, batch, job]);

  const routePts: GpsRoutePoint[] = useMemo(() => {
    if (useBatch && batch) return batch.gps_route || [];
    return job?.stage1?.gps_route || [];
  }, [useBatch, batch, job]);

  const summary = useMemo(() => {
    if (useBatch && batch?.summary) {
      return {
        healthScore: batch.summary.road_health_score ?? 100,
        distanceKm: batch.summary.distance_scanned_km ?? 0,
        totalPotholes: batch.summary.total_potholes ?? 0,
        severeDrops: batch.summary.severe_drops_gt5cm ?? 0,
        waterlogging: batch.summary.waterlogging_zones ?? 0,
      };
    }
    const potholes = hazards.filter((h) => h.hazard_type.includes("Pothole"));
    const severe = hazards.filter((h) => Math.abs(h.depth_cm) > 5 && h.raw_class === "pothole");
    const puddles = hazards.filter((h) => h.raw_class === "puddle");
    return {
      healthScore: job?.stage1?.road_health_score ?? 100,
      distanceKm: job?.stage1?.distance_scanned_km ?? 0,
      totalPotholes: potholes.length,
      severeDrops: severe.length,
      waterlogging: puddles.length,
    };
  }, [useBatch, batch, job, hazards]);

  const activeVideoUrl = useMemo(() => {
    if (useBatch && batch && batch.clips.length > 0) {
      return batch.clips[Math.min(activeClipIdx, batch.clips.length - 1)]?.annotated_video_url || null;
    }
    return job?.stage1?.annotated_video_url || null;
  }, [useBatch, batch, activeClipIdx, job]);

  const authSuffix = apiKey ? `&api_key=${encodeURIComponent(apiKey)}` : "";
  const exportBaseQuery = useBatch && batch ? `batch_id=${encodeURIComponent(batch.batch_id)}` : `job_id=${encodeURIComponent(job?.job_id || "")}`;

  // Project WGS84 coordinates into SVG viewport [0..600, 0..340]
  const mapGeometry = useMemo(() => {
    const allLats = [...routePts.map((p) => p.lat), ...hazards.map((h) => h.latitude)];
    const allLons = [...routePts.map((p) => p.lon), ...hazards.map((h) => h.longitude)];
    if (allLats.length === 0) {
      return { poly: "", pins: [], start: null, end: null };
    }
    const minLat = Math.min(...allLats);
    const maxLat = Math.max(...allLats);
    const minLon = Math.min(...allLons);
    const maxLon = Math.max(...allLons);
    const spanLat = Math.max(0.0012, maxLat - minLat);
    const spanLon = Math.max(0.0012, maxLon - minLon);

    const toXY = (lat: number, lon: number) => ({
      x: 45 + ((lon - minLon) / spanLon) * 510,
      y: 295 - ((lat - minLat) / spanLat) * 250,
    });

    const poly = routePts.map((p) => {
      const { x, y } = toXY(p.lat, p.lon);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(" ");

    const pins = hazards.map((h) => ({
      hazard: h,
      ...toXY(h.latitude, h.longitude),
    }));

    return {
      poly,
      pins,
      start: routePts.length > 0 ? toXY(routePts[0].lat, routePts[0].lon) : null,
      end: routePts.length > 1 ? toXY(routePts[routePts.length - 1].lat, routePts[routePts.length - 1].lon) : null,
    };
  }, [routePts, hazards]);

  const jumpToHazard = (h: GeotaggedHazard) => {
    setSelectedHazard(h);
    if (useBatch && h.clip_index) {
      setActiveClipIdx(h.clip_index - 1);
    }
    window.setTimeout(() => {
      if (videoRef.current) {
        videoRef.current.currentTime = Math.max(0, h.timestamp_s - 0.3);
        videoRef.current.play().catch(() => {});
      }
    }, 100);
  };

  const launchBatchAudit = async () => {
    if (batchFiles.length === 0) return;
    setUploadingBatch(true);
    try {
      const headers: Record<string, string> = {};
      if (apiKey) headers["X-API-Key"] = apiKey;

      const uploadedPaths: string[] = [];
      for (const file of batchFiles) {
        const fd = new FormData();
        fd.append("file", file);
        const up = await fetch("/api/upload", { method: "POST", body: fd, headers });
        if (up.ok) {
          const data = await up.json();
          uploadedPaths.push(data.path);
        }
      }
      if (uploadedPaths.length > 0) {
        const res = await fetch("/api/batch/run", {
          method: "POST",
          headers: { ...headers, "Content-Type": "application/json" },
          body: JSON.stringify({
            project_name: projectName,
            clip_paths: uploadedPaths,
            gps_file_path: gpsFilePath,
            start_lat: Number(startLat) || 12.9279,
            start_lon: Number(startLon) || 77.6762,
            end_lat: Number(endLat) || 12.9352,
            end_lon: Number(endLon) || 77.685,
            ego_speed_kmh: egoSpeedKmh,
            scan_full_video: true,
          }),
        });
        if (res.ok) {
          const { batch_id } = await res.json();
          onBatchStarted(batch_id);
        }
      }
    } finally {
      setUploadingBatch(false);
    }
  };

  const sevColor = (sev: string) => (sev === "Critical" ? "#ef4444" : sev === "Medium" ? "#f59e0b" : "#38bdf8");

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Executive Audit Header & One-Click Exports */}
      <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 12, borderColor: "rgba(56, 189, 248, 0.45)" }}>
        <div>
          <div style={{ fontWeight: 700, fontSize: 16 }}>
            {useBatch ? `Batch Patrol Audit: ${batch?.project_name}` : "B2B Road Audit & Fleet Safety Portal"}
          </div>
          <div className="muted">
            Client-ready Geotagged Hazard Registry, GIS Map &amp; Contractor Evidence Exports
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
          <a
            className="btn btn-primary"
            href={`/api/export/pdf?${exportBaseQuery}${authSuffix}`}
            download
          >
            <FileText size={15} /> Download PDF Report
          </a>
          <a
            className="btn"
            href={`/api/export/geojson?${exportBaseQuery}${authSuffix}`}
            download
          >
            <MapPin size={15} /> Export GeoJSON (QGIS/Maps)
          </a>
          <a
            className="btn"
            href={`/api/export/csv?${exportBaseQuery}${authSuffix}`}
            download
          >
            <FileSpreadsheet size={15} /> Export CSV
          </a>
        </div>
      </div>

      {/* Executive Summary KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="muted">Road Health Score</div>
          <div className="kpi-val" style={{ color: summary.healthScore >= 75 ? "#6ee7b7" : summary.healthScore >= 50 ? "#fcd34d" : "#fb7185" }}>
            {summary.healthScore} / 100
          </div>
          <div className="muted">{summary.healthScore >= 75 ? "Good Condition" : summary.healthScore >= 50 ? "Maintenance Needed" : "Critical Repair"}</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Distance Scanned</div>
          <div className="kpi-val" style={{ color: "#38bdf8" }}>{summary.distanceKm.toFixed(2)} km</div>
          <div className="muted">{routePts.length} GPS Waypoints</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Total Potholes</div>
          <div className="kpi-val" style={{ color: "#fcd34d" }}>{summary.totalPotholes}</div>
          <div className="muted">Unique Tracked Craters</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Severe Drops (&gt;5 cm)</div>
          <div className="kpi-val" style={{ color: "#fb7185" }}>{summary.severeDrops}</div>
          <div className="muted">Priority Patch Targets</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Waterlogging Zones</div>
          <div className="kpi-val" style={{ color: "#60a5fa" }}>{summary.waterlogging}</div>
          <div className="muted">Hydroplaning / Drainage</div>
        </div>
      </div>

      {/* Interactive GPS Route Map + Synced Video Player */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Interactive Route &amp; Hazard Severity Map</span>
            <span className="pill ok">{hazards.length} Geotagged Pins</span>
          </div>
          <div style={{ background: "#060b16", borderRadius: 10, border: "1px solid var(--border)", padding: 8 }}>
            <svg viewBox="0 0 600 340" style={{ width: "100%", height: "auto", display: "block" }}>
              {/* Coordinate Grid */}
              {[60, 130, 200, 270].map((y) => (
                <line key={y} x1="20" y1={y} x2="580" y2={y} stroke="#1e293b" strokeDasharray="3 3" />
              ))}
              {[100, 220, 340, 460].map((x) => (
                <line key={x} x1={x} y1="20" x2={x} y2="320" stroke="#1e293b" strokeDasharray="3 3" />
              ))}
              {mapGeometry.poly && (
                <polyline fill="none" stroke="#38bdf8" strokeWidth="4" strokeLinecap="round" points={mapGeometry.poly} opacity={0.85} />
              )}
              {mapGeometry.start && (
                <g>
                  <circle cx={mapGeometry.start.x} cy={mapGeometry.start.y} r="7" fill="#10b981" stroke="#fff" strokeWidth="2" />
                  <text x={mapGeometry.start.x + 10} y={mapGeometry.start.y + 4} fill="#6ee7b7" fontSize="11" fontWeight="bold">START</text>
                </g>
              )}
              {mapGeometry.end && (
                <g>
                  <rect x={mapGeometry.end.x - 6} y={mapGeometry.end.y - 6} width="12" height="12" fill="#f8fafc" stroke="#0f172a" strokeWidth="2" />
                  <text x={mapGeometry.end.x + 10} y={mapGeometry.end.y + 4} fill="#cbd5e1" fontSize="11" fontWeight="bold">END</text>
                </g>
              )}
              {mapGeometry.pins.map(({ hazard, x, y }) => {
                const isSel = selectedHazard?.track_id === hazard.track_id && selectedHazard?.timestamp_s === hazard.timestamp_s;
                return (
                  <g key={`${hazard.track_id}-${hazard.timestamp_s}`} style={{ cursor: "pointer" }} onClick={() => jumpToHazard(hazard)}>
                    <circle
                      cx={x}
                      cy={y}
                      r={isSel ? 11 : hazard.severity === "Critical" ? 8 : 6.5}
                      fill={sevColor(hazard.severity)}
                      stroke="#ffffff"
                      strokeWidth={isSel ? 3 : 1.5}
                    />
                    <text x={x + 10} y={y - 4} fill="#e2e8f0" fontSize="10" fontWeight="bold">
                      #{hazard.track_id}
                    </text>
                  </g>
                );
              })}
            </svg>
          </div>
          <div className="muted" style={{ marginTop: 8, display: "flex", gap: 14 }}>
            <span><strong style={{ color: "#ef4444" }}>● Critical</strong> (&gt;15cm / Debris)</span>
            <span><strong style={{ color: "#f59e0b" }}>● Medium</strong> (6–14cm / Bump)</span>
            <span><strong style={{ color: "#38bdf8" }}>● Low</strong> (Waterlogging)</span>
          </div>
        </div>

        <div className="card">
          <div className="card-title">
            <span>Synced Patrol Video Playback</span>
            {selectedHazard && (
              <span className="pill warn">
                Selected: #{selectedHazard.track_id} @ {selectedHazard.timestamp_s}s
              </span>
            )}
          </div>
          {activeVideoUrl ? (
            <video ref={videoRef} src={activeVideoUrl} controls muted style={{ width: "100%", borderRadius: 10 }} />
          ) : (
            <div className="muted" style={{ padding: 24, textAlign: "center" }}>
              Run a road audit pipeline or batch patrol queue to view geotagged playback.
            </div>
          )}
          {selectedHazard && (
            <div style={{ display: "flex", gap: 12, marginTop: 10, padding: 10, background: "#070b14", borderRadius: 8, border: "1px solid var(--border)", alignItems: "center" }}>
              {selectedHazard.snapshot_url && (
                <img src={selectedHazard.snapshot_url} alt="Hazard Crop" style={{ width: 110, height: 70, objectFit: "cover", borderRadius: 6 }} />
              )}
              <div style={{ fontSize: 12.5 }}>
                <strong>#{selectedHazard.track_id} {selectedHazard.hazard_type}</strong>{" "}
                <span className={`pill ${selectedHazard.severity === "Critical" ? "danger" : selectedHazard.severity === "Medium" ? "warn" : "ok"}`}>
                  {selectedHazard.severity}
                </span>
                <div className="muted" style={{ marginTop: 4 }}>
                  Drop/Elev: <strong>{selectedHazard.depth_cm} cm</strong> | GPS: {selectedHazard.latitude.toFixed(6)}, {selectedHazard.longitude.toFixed(6)}
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Geotagged Hazard Registry & Visual Evidence Table */}
      <div className="card">
        <div className="card-title">
          <span>Geotagged Road Hazard Evidence Registry ({hazards.length})</span>
          <span className="muted">Click any row to jump video &amp; highlight GPS pin</span>
        </div>
        <div style={{ maxHeight: 340, overflowY: "auto" }}>
          <table className="data-table">
            <thead>
              <tr>
                <th>Evidence</th>
                <th>Track</th>
                <th>Hazard Type</th>
                <th>Severity</th>
                <th>Depth / Drop</th>
                <th>GPS (Lat, Lon)</th>
                <th>Timestamp</th>
              </tr>
            </thead>
            <tbody>
              {hazards.map((h, idx) => (
                <tr key={`${h.track_id}-${idx}`} style={{ cursor: "pointer" }} onClick={() => jumpToHazard(h)}>
                  <td>
                    {h.snapshot_url ? (
                      <img src={h.snapshot_url} alt={h.hazard_type} style={{ width: 72, height: 44, objectFit: "cover", borderRadius: 5 }} />
                    ) : (
                      "—"
                    )}
                  </td>
                  <td>#{h.track_id}</td>
                  <td style={{ fontWeight: 600 }}>{h.hazard_type}</td>
                  <td>
                    <span className={`pill ${h.severity === "Critical" ? "danger" : h.severity === "Medium" ? "warn" : "ok"}`}>
                      {h.severity}
                    </span>
                  </td>
                  <td>{h.depth_cm} cm</td>
                  <td style={{ fontFamily: "monospace", fontSize: 11.5 }}>{h.latitude.toFixed(5)}, {h.longitude.toFixed(5)}</td>
                  <td>{h.timestamp_s}s (F{h.frame_idx})</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Batch Patrol Video Queue */}
      <div className="card">
        <div className="card-title">
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
            <FolderKanban size={16} color="#38bdf8" /> Batch Patrol Route Queue (Multi-Clip Unified Audit)
          </span>
          {batch && <span className={`pill ${batch.status === "completed" ? "ok" : "warn"}`}>{batch.status.toUpperCase()} ({batch.completed_clips}/{batch.total_clips})</span>}
        </div>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <input
            value={projectName}
            onChange={(e) => setProjectName(e.target.value)}
            placeholder="Patrol Project Name"
            style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 8, padding: "7px 10px", fontSize: 12.5, minWidth: 220 }}
          />
          <label className="btn" style={{ cursor: "pointer" }}>
            <Upload size={14} /> {batchFiles.length > 0 ? `${batchFiles.length} Clips Selected` : "Select Multiple MP4 Clips"}
            <input
              type="file"
              accept="video/*"
              multiple
              style={{ display: "none" }}
              onChange={(e) => setBatchFiles(Array.from(e.target.files || []))}
            />
          </label>
          <button className="btn btn-primary" disabled={uploadingBatch || batchFiles.length === 0} onClick={launchBatchAudit}>
            <Play size={14} /> {uploadingBatch ? "Processing Patrol Queue..." : "Run Unified Batch Audit"}
          </button>
        </div>
      </div>
    </div>
  );
};
