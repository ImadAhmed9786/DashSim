import React, { useEffect, useRef, useState } from "react";
import L from "leaflet";
import "leaflet/dist/leaflet.css";
import { AlertTriangle, Navigation, Radio, RotateCcw, Search, Smartphone, Zap } from "lucide-react";
import type { RouteTrafficResponse, RouteTrafficSegment } from "../types";

interface Props {
  apiKey: string;
}

const STATUS_STYLE: Record<string, { color: string; bg: string; label: string }> = {
  FREE_FLOW: { color: "#10b981", bg: "rgba(16, 185, 129, 0.16)", label: "FREE FLOW" },
  MODERATE: { color: "#facc15", bg: "rgba(250, 204, 21, 0.16)", label: "MODERATE" },
  HEAVY: { color: "#f97316", bg: "rgba(249, 115, 22, 0.22)", label: "HEAVY" },
  GRIDLOCK: { color: "#ef4444", bg: "rgba(239, 68, 68, 0.24)", label: "GRIDLOCK" },
};

const SOURCE_BADGE: Record<string, { label: string; cls: string }> = {
  DASHSIM_VISION: { label: "VISION + AI", cls: "pill danger" },
  CROWD_CELL_TOWER: { label: "CROWD / TOWER", cls: "pill ok" },
  BASELINE_MODEL: { label: "PEAK MODEL", cls: "pill" },
};

const QUICK_ROUTES = [
  { label: "Electronic City → Silk Board", origin: "Electronic City", destination: "Silk Board" },
  { label: "Bettadasanapura → Koramangala", origin: "Bettadasanapura", destination: "Koramangala" },
  { label: "Bellandur → Indiranagar", origin: "Bellandur", destination: "Indiranagar" },
  { label: "Majestic → Hebbal", origin: "Majestic", destination: "Hebbal" },
];

export const LiveTrafficPanel: React.FC<Props> = ({ apiKey }) => {
  const [origin, setOrigin] = useState<string>("Electronic City");
  const [destination, setDestination] = useState<string>("Silk Board");
  const [routeData, setRouteData] = useState<RouteTrafficResponse | null>(null);
  const [selectedSeg, setSelectedSeg] = useState<RouteTrafficSegment | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [jamBusy, setJamBusy] = useState<boolean>(false);

  const mapContainerRef = useRef<HTMLDivElement | null>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerGroupRef = useRef<L.LayerGroup | null>(null);
  const fittedKeyRef = useRef<string>("");

  const authHeaders = (): Record<string, string> => (apiKey ? { "X-API-Key": apiKey } : {});

  const fetchRouteTraffic = async (org: string, dst: string) => {
    setLoading(true);
    setErrorMsg(null);
    try {
      const qs = `origin=${encodeURIComponent(org)}&destination=${encodeURIComponent(dst)}`;
      const res = await fetch(`/api/traffic/route?${qs}`, { headers: authHeaders() });
      const json = await res.json();
      if (!res.ok) {
        setErrorMsg(json.error || "Failed to fetch route traffic");
        return;
      }
      setRouteData(json as RouteTrafficResponse);
      setSelectedSeg((prev) => {
        if (!prev) return json.segments?.[Math.floor((json.segments?.length || 0) / 2)] || null;
        return json.segments?.find((s: RouteTrafficSegment) => s.segment_id === prev.segment_id) || json.segments?.[0] || null;
      });
    } catch {
      setErrorMsg("Could not reach backend /api/traffic/route");
    } finally {
      setLoading(false);
    }
  };

  // Load default route on mount
  useEffect(() => {
    fetchRouteTraffic("Electronic City", "Silk Board");
  }, [apiKey]);

  // Initialize Leaflet Map once
  useEffect(() => {
    if (!mapContainerRef.current || mapRef.current) return;
    const map = L.map(mapContainerRef.current, {
      center: [12.885, 77.642],
      zoom: 12,
      zoomControl: true,
    });
    L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      maxZoom: 19,
    }).addTo(map);
    const grp = L.layerGroup().addTo(map);
    mapRef.current = map;
    layerGroupRef.current = grp;

    return () => {
      map.remove();
      mapRef.current = null;
      layerGroupRef.current = null;
    };
  }, []);

  // Re-render color-coded polylines & pins whenever routeData or selectedSeg changes
  useEffect(() => {
    const map = mapRef.current;
    const grp = layerGroupRef.current;
    if (!map || !grp || !routeData) return;

    grp.clearLayers();
    const boundsPts: L.LatLngExpression[] = [];

    routeData.segments.forEach((seg) => {
      const st = STATUS_STYLE[seg.status] || STATUS_STYLE.FREE_FLOW;
      const isSel = selectedSeg?.segment_id === seg.segment_id;
      const line = L.polyline(
        [
          [seg.start_lat, seg.start_lon],
          [seg.end_lat, seg.end_lon],
        ],
        {
          color: st.color,
          weight: isSel ? 9 : seg.status === "GRIDLOCK" ? 7 : 5.5,
          opacity: isSel ? 1.0 : 0.88,
        }
      );
      line.bindPopup(
        `<div style="font-size:12px;line-height:1.45;">
          <strong>#${seg.seq_idx} ${seg.road_name}</strong><br/>
          <span style="color:${st.color};font-weight:700;">${st.label}</span> · <b>${seg.live_speed_kmh} km/h</b> / ${seg.free_flow_speed_kmh} free-flow<br/>
          PCU Density: <b>${seg.pcu_density}</b> · Source: ${seg.data_source}<br/>
          <i>${seg.reason}</i>
        </div>`
      );
      line.on("click", () => setSelectedSeg(seg));
      line.addTo(grp);
      boundsPts.push([seg.lat, seg.lon]);

      // Highlight pins on congested / hazard segments
      if (seg.hazard || seg.status === "GRIDLOCK" || isSel) {
        const pin = L.circleMarker([seg.lat, seg.lon], {
          radius: isSel ? 9 : 7,
          color: "#ffffff",
          weight: 2,
          fillColor: st.color,
          fillOpacity: 0.95,
        });
        pin.bindPopup(
          `<div style="font-size:12px;line-height:1.45;">
            <strong>${seg.hazard ? seg.hazard.hazard_type : seg.road_name}</strong><br/>
            Live Speed: <b>${seg.live_speed_kmh} km/h</b> | PCU: <b>${seg.pcu_density}</b><br/>
            <i>${seg.reason}</i>
          </div>`
        );
        pin.on("click", () => setSelectedSeg(seg));
        pin.addTo(grp);
      }
    });

    // Origin & Destination markers
    L.circleMarker([routeData.origin.lat, routeData.origin.lon], {
      radius: 9,
      color: "#fff",
      weight: 2.5,
      fillColor: "#10b981",
      fillOpacity: 1,
    })
      .bindPopup(`<b>Origin:</b> ${routeData.origin.name}`)
      .addTo(grp);

    L.circleMarker([routeData.destination.lat, routeData.destination.lon], {
      radius: 9,
      color: "#fff",
      weight: 2.5,
      fillColor: "#38bdf8",
      fillOpacity: 1,
    })
      .bindPopup(`<b>Destination:</b> ${routeData.destination.name}`)
      .addTo(grp);

    const routeKey = `${routeData.origin.lat},${routeData.origin.lon}->${routeData.destination.lat},${routeData.destination.lon}`;
    if (boundsPts.length > 1 && fittedKeyRef.current !== routeKey) {
      map.fitBounds(L.latLngBounds(boundsPts), { padding: [36, 36] });
      fittedKeyRef.current = routeKey;
    }
  }, [routeData, selectedSeg]);

  const handleSimulateJam = async () => {
    if (!routeData || !routeData.segments.length) return;
    const target = selectedSeg || routeData.segments[Math.floor(routeData.segments.length / 2)];
    setJamBusy(true);
    try {
      await fetch("/api/traffic/simulate-jam", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeaders() },
        body: JSON.stringify({
          segment_id: target.segment_id,
          lat: target.lat,
          lon: target.lon,
          hazard_type: "Deep Pothole",
          depth_cm: -18.2,
          speed_kmh: 6.5,
          pcu_density: 19.2,
        }),
      });
      await fetchRouteTraffic(origin, destination);
    } finally {
      setJamBusy(false);
    }
  };

  const handleClearJams = async () => {
    setJamBusy(true);
    try {
      await fetch("/api/traffic/clear-jams", { method: "POST", headers: authHeaders() });
      await fetchRouteTraffic(origin, destination);
    } finally {
      setJamBusy(false);
    }
  };

  const ovStyle = STATUS_STYLE[routeData?.overall_status || "FREE_FLOW"] || STATUS_STYLE.FREE_FLOW;

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
      {/* Any-Route Search Bar */}
      <div className="card" style={{ borderColor: "rgba(56, 189, 248, 0.45)" }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 10, marginBottom: 10 }}>
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 700, fontSize: 16 }}>
              <Radio size={17} color="#38bdf8" />
              <span>Where do you want to check traffic?</span>
              {routeData && (
                <span className="pill" style={{ background: ovStyle.bg, color: ovStyle.color, borderColor: ovStyle.color }}>
                  {ovStyle.label}
                </span>
              )}
            </div>
            <div className="muted" style={{ marginTop: 2 }}>
              Any-route OSRM + OpenStreetMap corridor sliced into 100 m segments · Fused with DashSim Vision, Cell-Tower Logs &amp; Peak-Hour Curves
            </div>
          </div>
          <a className="btn" href="/mobile-logger" target="_blank" rel="noreferrer" style={{ padding: "6px 11px", fontSize: 12 }}>
            <Smartphone size={14} /> Mobile Drive Logger
          </a>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr auto", gap: 8, alignItems: "center" }}>
          <input
            value={origin}
            onChange={(e) => setOrigin(e.target.value)}
            placeholder="Origin (place name or lat,lon)"
            style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 8, padding: "9px 11px", fontSize: 13 }}
          />
          <input
            value={destination}
            onChange={(e) => setDestination(e.target.value)}
            placeholder="Destination (place name or lat,lon)"
            style={{ background: "#070b14", border: "1px solid var(--border)", color: "var(--text)", borderRadius: 8, padding: "9px 11px", fontSize: 13 }}
          />
          <button
            className="btn btn-primary"
            disabled={loading}
            onClick={() => fetchRouteTraffic(origin, destination)}
            style={{ padding: "9px 16px" }}
          >
            <Search size={14} /> {loading ? "Checking..." : "Check Live Traffic"}
          </button>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap", marginTop: 10, alignItems: "center" }}>
          <span className="muted" style={{ fontSize: 11.5 }}>Quick Routes:</span>
          {QUICK_ROUTES.map((qr) => (
            <button
              key={qr.label}
              className="pill"
              style={{ cursor: "pointer", fontSize: 11 }}
              onClick={() => {
                setOrigin(qr.origin);
                setDestination(qr.destination);
                fetchRouteTraffic(qr.origin, qr.destination);
              }}
            >
              {qr.label}
            </button>
          ))}
        </div>
        {errorMsg && <div style={{ color: "#fca5a5", fontSize: 12, marginTop: 8 }}>{errorMsg}</div>}
      </div>

      {/* Route KPI Summary Cards */}
      {routeData && (
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="muted">Live Route ETA</div>
            <div className="kpi-val" style={{ color: ovStyle.color }}>{routeData.total_eta_min} min</div>
            <div className="muted">+{routeData.delay_min} min vs {routeData.free_flow_eta_min} min free-flow</div>
          </div>
          <div className="kpi-card">
            <div className="muted">Route Distance</div>
            <div className="kpi-val" style={{ color: "#38bdf8" }}>{routeData.distance_km} km</div>
            <div className="muted">{routeData.total_segments} segments ({routeData.routing_source})</div>
          </div>
          <div className="kpi-card">
            <div className="muted">Average Speed</div>
            <div className="kpi-val" style={{ color: ovStyle.color }}>{routeData.avg_speed_kmh} km/h</div>
            <div className="muted">Across full corridor</div>
          </div>
          <div className="kpi-card">
            <div className="muted">Congestion %</div>
            <div className="kpi-val" style={{ color: routeData.congestion_pct > 55 ? "#fb7185" : "#fcd34d" }}>
              {routeData.congestion_pct}%
            </div>
            <div className="muted">MOD / HVY / GRIDLOCK</div>
          </div>
          <div className="kpi-card">
            <div className="muted">Segment Breakdown</div>
            <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginTop: 8 }}>
              <span className="pill ok" style={{ fontSize: 10 }}>FF:{routeData.status_counts.FREE_FLOW}</span>
              <span className="pill warn" style={{ fontSize: 10 }}>MOD:{routeData.status_counts.MODERATE}</span>
              <span className="pill danger" style={{ fontSize: 10 }}>
                HVY/GL:{(routeData.status_counts.HEAVY || 0) + (routeData.status_counts.GRIDLOCK || 0)}
              </span>
            </div>
          </div>
        </div>
      )}

      {/* Map + Vertical Where-is-my-Train Style Corridor Strip */}
      <div className="grid-2" style={{ gridTemplateColumns: "1.35fr 1fr" }}>
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card-title" style={{ marginBottom: 0 }}>
            <span style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
              <Navigation size={15} color="#38bdf8" /> Interactive Color-Coded Traffic Map (OpenStreetMap)
            </span>
            <div style={{ display: "flex", gap: 6 }}>
              <button className="btn btn-primary" style={{ padding: "5px 10px", fontSize: 11.5 }} disabled={jamBusy || !routeData} onClick={handleSimulateJam}>
                <Zap size={13} /> Simulate Road Jam / Pothole
              </button>
              <button className="btn" style={{ padding: "5px 9px", fontSize: 11.5 }} disabled={jamBusy} onClick={handleClearJams}>
                <RotateCcw size={13} /> Clear
              </button>
            </div>
          </div>

          <div
            ref={mapContainerRef}
            style={{ width: "100%", height: 470, borderRadius: 10, overflow: "hidden", border: "1px solid var(--border)", background: "#060b16" }}
          />

          <div className="muted" style={{ display: "flex", gap: 14, flexWrap: "wrap", fontSize: 11.5 }}>
            <span><strong style={{ color: "#10b981" }}>● Free Flow</strong> (&gt;75%)</span>
            <span><strong style={{ color: "#facc15" }}>● Moderate</strong> (45–75%)</span>
            <span><strong style={{ color: "#f97316" }}>● Heavy</strong> (20–45%)</span>
            <span><strong style={{ color: "#ef4444" }}>● Gridlock</strong> (&lt;20%)</span>
          </div>
        </div>

        {/* Vertical Corridor Strip */}
        <div className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
          <div className="card-title" style={{ marginBottom: 0 }}>
            <span>Corridor Strip (Click Segment to Focus Map)</span>
            <span className="pill">{routeData?.segments.length ?? 0} Stops</span>
          </div>

          <div style={{ display: "flex", flexDirection: "column", gap: 6, maxHeight: 480, overflowY: "auto", paddingRight: 4 }}>
            {(routeData?.segments || []).map((seg) => {
              const st = STATUS_STYLE[seg.status] || STATUS_STYLE.FREE_FLOW;
              const src = SOURCE_BADGE[seg.data_source] || SOURCE_BADGE.BASELINE_MODEL;
              const isSel = selectedSeg?.segment_id === seg.segment_id;
              return (
                <div
                  key={seg.segment_id}
                  onClick={() => {
                    setSelectedSeg(seg);
                    mapRef.current?.panTo([seg.lat, seg.lon], { animate: true });
                  }}
                  style={{
                    display: "grid",
                    gridTemplateColumns: "22px 1fr auto",
                    gap: 8,
                    alignItems: "center",
                    padding: "8px 10px",
                    borderRadius: 9,
                    cursor: "pointer",
                    background: isSel ? "rgba(56, 189, 248, 0.14)" : "#070b14",
                    border: `1px solid ${isSel ? "#38bdf8" : "var(--border)"}`,
                  }}
                >
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center" }}>
                    <div style={{ width: 12, height: 12, borderRadius: "50%", background: st.color, boxShadow: `0 0 6px ${st.color}` }} />
                    <div style={{ width: 2, height: 14, background: st.color, opacity: 0.45, marginTop: 2 }} />
                  </div>
                  <div>
                    <div style={{ display: "flex", alignItems: "center", gap: 6, flexWrap: "wrap", fontSize: 12.5, fontWeight: 600 }}>
                      <span>#{seg.seq_idx} {seg.road_name}</span>
                      <span className={src.cls} style={{ fontSize: 9.5, padding: "1px 5px" }}>{src.label}</span>
                    </div>
                    <div className="muted" style={{ fontSize: 11, marginTop: 2 }}>
                      {seg.pcu_density} PCU · {seg.active_devices} phones · {seg.length_m}m
                    </div>
                    {(seg.hazard || seg.status === "HEAVY" || seg.status === "GRIDLOCK") && (
                      <div style={{ fontSize: 11, color: seg.status === "GRIDLOCK" ? "#fca5a5" : "#fdba74", marginTop: 2, display: "flex", alignItems: "center", gap: 4 }}>
                        <AlertTriangle size={11} /> {seg.reason}
                      </div>
                    )}
                  </div>
                  <div style={{ textAlign: "right" }}>
                    <div style={{ fontWeight: 700, fontSize: 13.5, color: st.color }}>{seg.live_speed_kmh} km/h</div>
                    <div className="muted" style={{ fontSize: 10 }}>/ {seg.free_flow_speed_kmh}</div>
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      </div>
    </div>
  );
};
