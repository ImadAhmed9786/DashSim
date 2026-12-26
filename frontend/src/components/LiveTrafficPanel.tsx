import React, { useEffect, useState } from "react";
import { AlertTriangle, Radio, RefreshCw, Smartphone, WifiOff } from "lucide-react";
import type { LiveTrafficResponse, TrafficSegmentLive } from "../types";

interface Props {
  apiKey: string;
}

const STATUS_STYLE: Record<string, { color: string; bg: string; label: string }> = {
  FREE_FLOW: { color: "#6ee7b7", bg: "rgba(16, 185, 129, 0.16)", label: "FREE FLOW" },
  MODERATE: { color: "#fcd34d", bg: "rgba(245, 158, 11, 0.18)", label: "MODERATE" },
  HEAVY: { color: "#fb923c", bg: "rgba(249, 115, 22, 0.22)", label: "HEAVY" },
  GRIDLOCK: { color: "#fca5a5", bg: "rgba(239, 68, 68, 0.24)", label: "GRIDLOCK" },
};

export const LiveTrafficPanel: React.FC<Props> = ({ apiKey }) => {
  const [data, setData] = useState<LiveTrafficResponse | null>(null);
  const [selectedSeg, setSelectedSeg] = useState<TrafficSegmentLive | null>(null);
  const [autoPoll, setAutoPoll] = useState<boolean>(true);
  const [loading, setLoading] = useState<boolean>(false);

  const fetchLive = async () => {
    setLoading(true);
    try {
      const headers: Record<string, string> = {};
      if (apiKey) headers["X-API-Key"] = apiKey;
      const res = await fetch("/api/traffic/live?window_s=180", { headers });
      if (res.ok) {
        const json: LiveTrafficResponse = await res.json();
        setData(json);
        if (selectedSeg) {
          const updated = json.segments.find((s) => s.segment_id === selectedSeg.segment_id);
          if (updated) setSelectedSeg(updated);
        }
      }
    } catch {
      // backend might be restarting
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchLive();
    if (!autoPoll) return;
    const t = window.setInterval(fetchLive, 4000);
    return () => window.clearInterval(t);
  }, [autoPoll, apiKey]);

  const ovStyle = STATUS_STYLE[data?.overall_status || "FREE_FLOW"] || STATUS_STYLE.FREE_FLOW;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Header Banner */}
      <div
        className="card"
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: 12,
          borderColor: "rgba(56, 189, 248, 0.45)",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, fontSize: 16 }}>
            <Radio size={17} color="#38bdf8" />
            <span>{data?.corridor_name || "Live Road Traffic & Congestion Engine"}</span>
            <span
              className="pill"
              style={{ background: ovStyle.bg, color: ovStyle.color, borderColor: ovStyle.color }}
            >
              {ovStyle.label}
            </span>
          </div>
          <div className="muted" style={{ marginTop: 3 }}>
            Where-is-my-Train-inspired 100m Corridor Strip: Cell Tower Handoff Matching + Rolling 3-Min Smartphone Telemetry + Vision PCU Fusion
          </div>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center", flexWrap: "wrap" }}>
          <label style={{ fontSize: 12, display: "inline-flex", alignItems: "center", gap: 5, cursor: "pointer" }}>
            <input type="checkbox" checked={autoPoll} onChange={(e) => setAutoPoll(e.target.checked)} />
            Auto-Refresh (4s)
          </label>
          <button className="btn" onClick={fetchLive} disabled={loading} style={{ padding: "6px 10px", fontSize: 12 }}>
            <RefreshCw size={13} /> Refresh
          </button>
          <a className="btn btn-primary" href="/mobile-logger" target="_blank" rel="noreferrer" style={{ padding: "6px 12px", fontSize: 12 }}>
            <Smartphone size={14} /> Open Mobile Drive Logger
          </a>
        </div>
      </div>

      {/* Live KPI Cards */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="muted">Corridor Live Speed</div>
          <div className="kpi-val" style={{ color: ovStyle.color }}>
            {data ? `${data.avg_speed_kmh} km/h` : "—"}
          </div>
          <div className="muted">Rolling 3-min window</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Active Devices</div>
          <div className="kpi-val" style={{ color: "#38bdf8" }}>{data?.total_active_devices ?? 0}</div>
          <div className="muted">Crowdsourced phones</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Offline Tower Matches</div>
          <div className="kpi-val" style={{ color: "#a78bfa" }}>{data?.total_offline_tower_matches ?? 0}</div>
          <div className="muted">Flyover / Zero-GPS pings</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Bottleneck Segments</div>
          <div className="kpi-val" style={{ color: (data?.bottleneck_segments || 0) > 0 ? "#fb7185" : "#6ee7b7" }}>
            {data?.bottleneck_segments ?? 0}
          </div>
          <div className="muted">HEAVY / GRIDLOCK alerts</div>
        </div>
        <div className="kpi-card">
          <div className="muted">Segment Status Split</div>
          <div style={{ display: "flex", gap: 6, marginTop: 8, flexWrap: "wrap" }}>
            <span className="pill ok">FF: {data?.status_counts?.FREE_FLOW ?? 0}</span>
            <span className="pill warn">MOD: {data?.status_counts?.MODERATE ?? 0}</span>
            <span className="pill danger">HVY/GL: {(data?.status_counts?.HEAVY ?? 0) + (data?.status_counts?.GRIDLOCK ?? 0)}</span>
          </div>
        </div>
      </div>

      {/* Where-is-my-Train Style Interactive 100m Corridor Strip */}
      <div className="grid-2">
        <div className="card">
          <div className="card-title">
            <span>Live 100m Corridor Strip (Click Segment to Inspect)</span>
            <span className="pill">{data?.segments.length ?? 0} Segments (1.2 km)</span>
          </div>
          <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 460, overflowY: "auto", paddingRight: 4 }}>
            {(data?.segments || []).map((seg) => {
              const st = STATUS_STYLE[seg.status] || STATUS_STYLE.FREE_FLOW;
              const isSel = selectedSeg?.segment_id === seg.segment_id;
              return (
                <div
                  key={seg.segment_id}
                  onClick={() => setSelectedSeg(seg)}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "28px 1fr auto",
                    gap: 10,
                    alignItems: "center",
                    padding: "9px 11px",
                    borderRadius: 10,
                    cursor: "pointer",
                    background: isSel ? "rgba(56, 189, 248, 0.14)" : "#070b14",
                    border: `1px solid ${isSel ? "#38bdf8" : "var(--border)"}`,
                  }}
                >
                  {/* Vertical Transit Node */}
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
                    <div
                      style={{
                        width: 14,
                        height: 14,
                        borderRadius: "50%",
                        background: st.color,
                        boxShadow: `0 0 8px ${st.color}`,
                      }}
                    />
                    <div style={{ width: 2, height: 14, background: st.color, opacity: 0.45, marginTop: 2 }} />
                  </div>

                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", fontSize: 13, fontWeight: 600 }}>
                      <span>#{seg.seq_idx} {seg.name}</span>
                      {seg.is_flyover && (
                        <span className="pill" style={{ fontSize: 10, padding: "1px 6px" }}>
                          <WifiOff size={10} /> Flyover
                        </span>
                      )}
                      {seg.hazard && (
                        <span className={`pill ${seg.hazard.severity === "Critical" ? "danger" : "warn"}`} style={{ fontSize: 10, padding: "1px 6px" }}>
                          {seg.hazard.hazard_type}
                        </span>
                      )}
                    </div>
                    <div className="muted" style={{ marginTop: 2, fontSize: 11.5 }}>
                      {seg.active_devices} devices · PCU {seg.vision_pcu_score.toFixed(1)} · CID{" "}
                      {seg.cell_towers.map((t) => t.cid).join("/")}
                      {seg.offline_tower_matches > 0 ? ` · ${seg.offline_tower_matches} offline handoff` : ""}
                    </div>
                    {seg.bottleneck_reason && (
                      <div style={{ marginTop: 4, fontSize: 11.5, color: "#fca5a5", display: "flex", alignItems: "center", gap: 4 }}>
                        <AlertTriangle size={12} /> {seg.bottleneck_reason}
                      </div>
                    )}
                  </div>

                  <div style={{ textAlign: "right" }}>
                    <div style={{ fontWeight: 700, fontSize: 14, color: st.color }}>{seg.live_speed_kmh} km/h</div>
                    <div className="muted" style={{ fontSize: 10.5 }}>/ {seg.free_flow_speed_kmh} free-flow</div>
                    <div className="bar-track" style={{ width: 68, marginTop: 4 }}>
                      <div
                        className="bar-fill"
                        style={{
                          width: `${Math.min(100, seg.fused_density_score)}%`,
                          background: st.color,
                        }}
                      />
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Selected Segment Inspector + PCU Breakdown */}
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          <div className="card">
            <div className="card-title">
              <span>Selected Segment Telemetry &amp; Vision PCU Fusion</span>
              {selectedSeg && (
                <span className="pill" style={{ background: STATUS_STYLE[selectedSeg.status].bg, color: STATUS_STYLE[selectedSeg.status].color }}>
                  {STATUS_STYLE[selectedSeg.status].label}
                </span>
              )}
            </div>
            {!selectedSeg ? (
              <div className="muted">
                Click any 100m segment on the corridor strip to inspect active Cell Tower IDs, Wi-Fi BSSID count, offline tower handoff matches, accelerometer bump spikes, and Indian PCU vehicle density.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: 10, fontSize: 12.5 }}>
                <div style={{ fontWeight: 700, fontSize: 14.5 }}>
                  Segment #{selectedSeg.seq_idx}: {selectedSeg.name}
                </div>
                <div className="muted" style={{ fontFamily: "monospace" }}>
                  Midpoint: {selectedSeg.mid_lat.toFixed(6)}, {selectedSeg.mid_lon.toFixed(6)}
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 8 }}>
                  <div style={{ background: "#070b14", padding: 10, borderRadius: 8, border: "1px solid var(--border)" }}>
                    <div className="muted">Fused Density Meter</div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: "#38bdf8" }}>{selectedSeg.fused_density_score} / 100</div>
                    <div className="bar-track" style={{ marginTop: 4 }}>
                      <div className="bar-fill" style={{ width: `${Math.min(100, selectedSeg.fused_density_score)}%`, background: STATUS_STYLE[selectedSeg.status].color }} />
                    </div>
                  </div>
                  <div style={{ background: "#070b14", padding: 10, borderRadius: 8, border: "1px solid var(--border)" }}>
                    <div className="muted">Camera PCU Score</div>
                    <div style={{ fontSize: 18, fontWeight: 700, color: "#a78bfa" }}>{selectedSeg.vision_pcu_score.toFixed(2)} PCU</div>
                    <div className="muted">{selectedSeg.vision_vehicle_count} vehicles verified</div>
                  </div>
                </div>
                <div>
                  <strong>Cell Tower Fingerprints:</strong>{" "}
                  {selectedSeg.cell_towers.map((t) => `MCC ${t.mcc}/MNC ${t.mnc} LAC ${t.lac} CID ${t.cid} (${t.ref_dbm} dBm)`).join(" | ")}
                </div>
                <div>
                  <strong>Offline Landmarks:</strong> {selectedSeg.wifi_bssid_count} Wi-Fi BSSIDs |{" "}
                  <strong>Offline Tower Matches:</strong> {selectedSeg.offline_tower_matches} |{" "}
                  <strong>Phone Bump Spikes:</strong> {selectedSeg.bump_spikes}
                </div>
                {Object.keys(selectedSeg.vision_pcu_breakdown || {}).length > 0 && (
                  <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                    {Object.entries(selectedSeg.vision_pcu_breakdown).map(([cls, cnt]) => (
                      <span key={cls} className="pill ok">
                        {cls.replaceAll("_", " ")}: {cnt}
                      </span>
                    ))}
                  </div>
                )}
                {selectedSeg.bottleneck_reason && (
                  <div style={{ padding: 10, background: "rgba(239, 68, 68, 0.14)", border: "1px solid rgba(239, 68, 68, 0.45)", borderRadius: 8, color: "#fecaca" }}>
                    <strong>Root Cause:</strong> {selectedSeg.bottleneck_reason}
                  </div>
                )}
              </div>
            )}
          </div>

          <div className="card">
            <div className="card-title">
              <span>Test Crowd Traffic Without Multiple Phones</span>
            </div>
            <div className="muted" style={{ marginBottom: 8 }}>
              Run the bundled crowd simulator to inject 26 commuter phones (including offline flyover tower handoffs and pothole bump spikes), or open <code>/mobile-logger</code> on your smartphone:
            </div>
            <div className="code-block">python scripts/simulate_crowd_traffic.py --devices 26</div>
          </div>
        </div>
      </div>
    </div>
  );
};
