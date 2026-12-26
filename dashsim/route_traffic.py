"""
Dynamic Any-Route Traffic & Bottleneck Engine (OSRM + Nominatim + Hybrid DashSim Fusion).

Accepts ANY origin & destination (place names or 'lat,lon'), fetches real road geometry
from OpenStreetMap Nominatim + OSRM, slices it into sequential 100m segments, and fuses:
  1. Real crowdsourced smartphone pings & offline cell-tower handoffs (SQLite CorridorTracker)
  2. DashSim YOLOv8 vision PCU density & detected Deep Potholes / Hydroplaning Puddles
  3. Smart Indian peak-hour & road-hierarchy baseline estimator (fallback so any route works immediately)
"""

from __future__ import annotations

import json
import math
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any

from dashsim.corridor_tracker import CorridorTracker, classify_traffic_status
from dashsim.gps_telemetry import haversine_km

# Lightweight in-memory caches & demo jam overrides
_GEOCODE_CACHE: dict[str, tuple[float, float, str]] = {}
_ROUTE_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_SIMULATED_JAMS: dict[str, dict[str, Any]] = {}

# Offline fallback gazetteer for common Bengaluru corridors (used only if Nominatim fails/rate-limits)
_BENGALURU_GAZETTEER: dict[str, tuple[float, float, str]] = {
    "electronic city": (12.8456, 77.6602, "Electronic City, Bengaluru"),
    "silk board": (12.9177, 77.6229, "Silk Board Junction, Bengaluru"),
    "bettadasanapura": (12.8388, 77.6416, "Bettadasanapura, Bengaluru"),
    "koramangala": (12.9352, 77.6245, "Koramangala, Bengaluru"),
    "bellandur": (12.9260, 77.6762, "Bellandur, Bengaluru"),
    "indiranagar": (12.9784, 77.6408, "Indiranagar, Bengaluru"),
    "whitefield": (12.9698, 77.7500, "Whitefield, Bengaluru"),
    "hebbal": (13.0358, 77.5970, "Hebbal, Bengaluru"),
    "mg road": (12.9756, 77.6066, "MG Road, Bengaluru"),
    "majestic": (12.9767, 77.5713, "Majestic (KSR), Bengaluru"),
    "hsr layout": (12.9121, 77.6446, "HSR Layout, Bengaluru"),
    "btm layout": (12.9166, 77.6101, "BTM Layout, Bengaluru"),
    "marathahalli": (12.9591, 77.6974, "Marathahalli, Bengaluru"),
    "jayanagar": (12.9308, 77.5838, "Jayanagar, Bengaluru"),
    "jp nagar": (12.9063, 77.5857, "JP Nagar, Bengaluru"),
    "kr puram": (13.0012, 77.6961, "KR Puram, Bengaluru"),
    "yelahanka": (13.1007, 77.5963, "Yelahanka, Bengaluru"),
    "airport": (13.1986, 77.7066, "Kempegowda International Airport"),
    "kia": (13.1986, 77.7066, "Kempegowda International Airport"),
    "nice road": (12.8690, 77.5980, "NICE Road, Bengaluru"),
}

_COORD_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*$")


def geocode_place(query: str) -> tuple[float, float, str]:
    """Resolves a place name or 'lat,lon' string into (lat, lon, display_name)."""
    raw = query.strip()
    m = _COORD_RE.match(raw)
    if m:
        lat, lon = float(m.group(1)), float(m.group(2))
        return lat, lon, f"{lat:.4f}, {lon:.4f}"

    key = raw.lower()
    if key in _GEOCODE_CACHE:
        return _GEOCODE_CACHE[key]

    # Try OpenStreetMap Nominatim first
    try:
        q_enc = urllib.parse.quote(raw if "india" in key or "bengaluru" in key or "bangalore" in key else f"{raw}, Bengaluru, India")
        url = f"https://nominatim.openstreetmap.org/search?format=json&limit=1&q={q_enc}"
        req = urllib.request.Request(url, headers={"User-Agent": "DashSim-Traffic-Engine/1.0"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        if items:
            lat = float(items[0]["lat"])
            lon = float(items[0]["lon"])
            name = str(items[0].get("display_name", raw)).split(",")[0:2]
            label = ", ".join(p.strip() for p in name)
            _GEOCODE_CACHE[key] = (lat, lon, label)
            return lat, lon, label
    except Exception:
        pass

    # Fallback gazetteer substring match
    for g_key, val in _BENGALURU_GAZETTEER.items():
        if g_key in key or key in g_key:
            _GEOCODE_CACHE[key] = val
            return val

    raise ValueError(f"Could not geocode location: '{query}'. Try a full name or 'lat,lon'.")


def _free_flow_for_road(road_name: str) -> float:
    rn = road_name.lower()
    if any(k in rn for k in ("nh ", "nh-", "expressway", "elevated", "nice ", "highway", "flyover")):
        return 64.0
    if any(k in rn for k in ("outer ring", "hosur", "inner ring", "mg road", "airport", "main road", "arterial")):
        return 48.0
    if any(k in rn for k in ("cross", "lane", "service", "layout")):
        return 34.0
    return 44.0


def _peak_hour_factor() -> float:
    """Indian urban congestion multiplier (0.0 clear .. 1.0 peak gridlock)."""
    now = datetime.now()
    hr = now.hour + now.minute / 60.0
    if 8.5 <= hr <= 11.2:
        return 0.78
    if 17.2 <= hr <= 21.0:
        return 0.88
    if 11.2 < hr < 17.2:
        return 0.45
    if 21.0 < hr <= 23.0:
        return 0.35
    return 0.14


def _slice_polyline_segments(
    coords: list[tuple[float, float]],
    step_names: list[tuple[int, str]],
    target_seg_m: float = 100.0,
    max_segments: int = 120,
) -> list[dict[str, Any]]:
    """Slices a WGS84 polyline into sequential ~100m road segments (capped smoothly for long trips)."""
    if len(coords) < 2:
        return []

    total_m = 0.0
    cum_m = [0.0]
    for i in range(1, len(coords)):
        total_m += haversine_km(coords[i - 1][0], coords[i - 1][1], coords[i][0], coords[i][1]) * 1000.0
        cum_m.append(total_m)

    if total_m < 50.0:
        return []

    seg_len_m = max(target_seg_m, total_m / max_segments)
    num_segs = max(2, int(math.ceil(total_m / seg_len_m)))

    def interp(dist_m: float) -> tuple[float, float, int]:
        d = max(0.0, min(total_m, dist_m))
        for i in range(1, len(cum_m)):
            if cum_m[i] >= d:
                span = max(1e-6, cum_m[i] - cum_m[i - 1])
                f = (d - cum_m[i - 1]) / span
                lat = coords[i - 1][0] + (coords[i][0] - coords[i - 1][0]) * f
                lon = coords[i - 1][1] + (coords[i][1] - coords[i - 1][1]) * f
                return lat, lon, i
        return coords[-1][0], coords[-1][1], len(coords) - 1

    def name_for_idx(coord_idx: int) -> str:
        chosen = "Main Road"
        for s_idx, nm in step_names:
            if s_idx <= coord_idx and nm:
                chosen = nm
        return chosen

    segs = []
    for k in range(num_segs):
        d0 = k * seg_len_m
        d1 = min(total_m, (k + 1) * seg_len_m)
        if d1 - d0 < 15.0:
            continue
        lat0, lon0, _ = interp(d0)
        lat1, lon1, _ = interp(d1)
        mid_lat, mid_lon, c_idx = interp((d0 + d1) * 0.5)
        rname = name_for_idx(c_idx)
        segs.append(
            {
                "seq_idx": len(segs) + 1,
                "road_name": rname,
                "length_m": round(d1 - d0, 1),
                "start_lat": round(lat0, 6),
                "start_lon": round(lon0, 6),
                "end_lat": round(lat1, 6),
                "end_lon": round(lon1, 6),
                "lat": round(mid_lat, 6),
                "lon": round(mid_lon, 6),
                "free_flow_speed_kmh": _free_flow_for_road(rname),
            }
        )
    return segs


def fetch_route_geometry(
    s_lat: float,
    s_lon: float,
    e_lat: float,
    e_lon: float,
) -> tuple[list[tuple[float, float]], list[dict[str, Any]], str]:
    """Fetches real driving geometry & road names from OSRM public API (with graceful fallback)."""
    cache_key = f"{s_lat:.4f},{s_lon:.4f}->{e_lat:.4f},{e_lon:.4f}"
    cached = _ROUTE_CACHE.get(cache_key)
    if cached and (time.time() - cached[0]) < 600.0:
        return cached[1]["coords"], cached[1]["raw_segs"], cached[1]["source"]

    try:
        url = (
            f"https://router.project-osrm.org/route/v1/driving/"
            f"{s_lon},{s_lat};{e_lon},{e_lat}?overview=full&geometries=geojson&steps=true"
        )
        req = urllib.request.Request(url, headers={"User-Agent": "DashSim-Traffic-Engine/1.0"})
        with urllib.request.urlopen(req, timeout=7) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        route = payload["routes"][0]
        lonlat_coords = route["geometry"]["coordinates"]
        coords = [(float(c[1]), float(c[0])) for c in lonlat_coords]

        # Map road step names approximately onto polyline coordinate indices
        step_names: list[tuple[int, str]] = []
        steps = route.get("legs", [{}])[0].get("steps", [])
        cum_step_idx = 0
        for st in steps:
            nm = str(st.get("name") or st.get("ref") or "").strip()
            if nm:
                step_names.append((cum_step_idx, nm))
            st_len = max(1, len(st.get("geometry", {}).get("coordinates", [])))
            cum_step_idx += max(1, st_len - 1)

        raw_segs = _slice_polyline_segments(coords, step_names, target_seg_m=100.0, max_segments=120)
        _ROUTE_CACHE[cache_key] = (time.time(), {"coords": coords, "raw_segs": raw_segs, "source": "osrm_live"})
        return coords, raw_segs, "osrm_live"
    except Exception:
        # Smooth offline polyline fallback if OSRM is unreachable
        coords = []
        steps_n = 28
        for i in range(steps_n + 1):
            f = i / steps_n
            # Gentle arterial curve offset
            bend = math.sin(f * math.pi) * 0.004
            coords.append((s_lat + (e_lat - s_lat) * f + bend, s_lon + (e_lon - s_lon) * f - bend * 0.6))
        raw_segs = _slice_polyline_segments(coords, [(0, "Primary Arterial Corridor")], target_seg_m=100.0, max_segments=100)
        return coords, raw_segs, "offline_fallback"


def simulate_jam_on_segment(
    segment_id: str,
    lat: float,
    lon: float,
    hazard_type: str = "Deep Pothole",
    depth_cm: float = -18.2,
    speed_kmh: float = 6.5,
    pcu_density: float = 18.5,
    tracker: CorridorTracker | None = None,
) -> dict[str, Any]:
    """Injects a live simulated jam + pothole hazard onto a specific route segment."""
    now = time.time()
    entry = {
        "segment_id": segment_id,
        "lat": float(lat),
        "lon": float(lon),
        "hazard_type": hazard_type,
        "depth_cm": float(depth_cm),
        "severity": "Critical" if abs(depth_cm) >= 15.0 else "Medium",
        "speed_kmh": float(speed_kmh),
        "pcu_density": float(pcu_density),
        "active_devices": 9,
        "ts": now,
    }
    _SIMULATED_JAMS[segment_id] = entry

    # Also write real pings + hazard into SQLite CorridorTracker if provided
    if tracker is not None:
        pings = [
            {
                "device_hash": f"simjam_{i}",
                "ts": now - i * 2.0,
                "lat": float(lat),
                "lon": float(lon),
                "speed_kmh": float(speed_kmh) + (i % 3) * 0.8,
                "cid": 41009,
                "lac": 5120,
                "dbm": -76,
                "wifi_count": 12,
                "z_accel_spike": True,
            }
            for i in range(5)
        ]
        tracker.ingest_pings(pings)
        tracker.record_vision_hazards_and_pcu(
            geotagged_hazards=[
                {
                    "hazard_type": hazard_type,
                    "severity": entry["severity"],
                    "depth_cm": float(depth_cm),
                    "latitude": float(lat),
                    "longitude": float(lon),
                }
            ],
            gps_route=[{"t_s": 0.0, "lat": float(lat), "lon": float(lon)}],
            pcu_score=float(pcu_density),
            vehicle_count=14,
            class_breakdown={"car": 6, "two_wheeler": 5, "auto_rickshaw": 2, "bus": 1},
        )
    return entry


def clear_simulated_jams() -> int:
    count = len(_SIMULATED_JAMS)
    _SIMULATED_JAMS.clear()
    return count


def compute_route_traffic(
    origin: str,
    destination: str,
    tracker: CorridorTracker,
) -> dict[str, Any]:
    """Computes live hybrid traffic along ANY origin -> destination route."""
    s_lat, s_lon, origin_name = geocode_place(origin)
    e_lat, e_lon, dest_name = geocode_place(destination)
    coords, raw_segs, routing_source = fetch_route_geometry(s_lat, s_lon, e_lat, e_lon)

    route_slug = re.sub(r"[^a-z0-9]+", "_", f"{origin}_{destination}".lower()).strip("_")[:28]
    peak = _peak_hour_factor()

    # Load live SQLite pings, hazards & PCU from CorridorTracker
    now = time.time()
    cutoff = now - 180.0
    with tracker._lock, tracker._connect() as conn:
        live_pings = [
            dict(r)
            for r in conn.execute(
                "SELECT lat, lon, speed_kmh, z_accel_spike, device_hash, match_mode, cid FROM telemetry_pings WHERE ts >= ? AND lat IS NOT NULL AND lon IS NOT NULL",
                (cutoff,),
            ).fetchall()
        ]
        hazards_db = [dict(r) for r in conn.execute("SELECT * FROM segment_hazards").fetchall()]
        pcu_db = [dict(r) for r in conn.execute("SELECT * FROM segment_vision_pcu").fetchall()]

    # Also build midpoint lookup for PCU segments
    seg_lookup: dict[str, tuple[float, float]] = {}
    with tracker._lock, tracker._connect() as conn:
        for r in conn.execute("SELECT segment_id, mid_lat, mid_lon FROM segments").fetchall():
            seg_lookup[r["segment_id"]] = (float(r["mid_lat"]), float(r["mid_lon"]))

    out_segs: list[dict[str, Any]] = []
    status_counts = {"FREE_FLOW": 0, "MODERATE": 0, "HEAVY": 0, "GRIDLOCK": 0}
    total_dist_km = 0.0
    total_eta_min = 0.0
    free_flow_eta_min = 0.0

    for rs in raw_segs:
        seg_id = f"{route_slug}_s{rs['seq_idx']:03d}"
        slat, slon = rs["lat"], rs["lon"]
        ff_speed = float(rs["free_flow_speed_kmh"])
        seg_km = float(rs["length_m"]) / 1000.0
        total_dist_km += seg_km
        free_flow_eta_min += (seg_km / max(5.0, ff_speed)) * 60.0

        # 1. Check Simulated Jam / Pothole override first
        sim_jam = _SIMULATED_JAMS.get(seg_id)

        # 2. Match real crowdsourced phone pings within 180m
        matched_pings = [p for p in live_pings if haversine_km(slat, slon, float(p["lat"]), float(p["lon"])) <= 0.18]
        # 3. Match real DashSim vision hazards within 220m
        matched_hz = next((h for h in hazards_db if haversine_km(slat, slon, float(h["lat"]), float(h["lon"])) <= 0.22), None)
        # 4. Match real Vision PCU within 250m
        matched_pcu = None
        for pcu_r in pcu_db:
            pt_ll = seg_lookup.get(pcu_r["segment_id"])
            if pt_ll and haversine_km(slat, slon, pt_ll[0], pt_ll[1]) <= 0.25:
                matched_pcu = pcu_r
                break

        data_source = "BASELINE_MODEL"
        active_devices = 0
        pcu_density = 0.0
        reason = "Smooth flow"
        hazard_info = None
        bump_spikes = sum(int(p["z_accel_spike"]) for p in matched_pings)

        if sim_jam and (now - sim_jam["ts"]) < 900.0:
            live_speed = float(sim_jam["speed_kmh"])
            pcu_density = float(sim_jam["pcu_density"])
            active_devices = int(sim_jam["active_devices"])
            data_source = "DASHSIM_VISION"
            hazard_info = {
                "hazard_type": sim_jam["hazard_type"],
                "severity": sim_jam["severity"],
                "depth_cm": sim_jam["depth_cm"],
            }
            reason = f"Gridlock ({live_speed:.0f} km/h) — {sim_jam['hazard_type']} ({sim_jam['depth_cm']:.1f} cm) slowdown & queue"
        elif matched_pings:
            spds = [float(p["speed_kmh"]) for p in matched_pings if p["speed_kmh"] is not None]
            live_speed = round(sum(spds) / max(1, len(spds)), 1) if spds else ff_speed * 0.7
            active_devices = len({p["device_hash"] for p in matched_pings})
            data_source = "CROWD_CELL_TOWER"
            pcu_density = round(active_devices * 1.4 + (float(matched_pcu["pcu_score"]) if matched_pcu else 0.0), 1)
            if matched_hz:
                data_source = "DASHSIM_VISION"
                hazard_info = {
                    "hazard_type": matched_hz["hazard_type"],
                    "severity": matched_hz["severity"],
                    "depth_cm": matched_hz["depth_cm"],
                }
                reason = f"Slowdown ({live_speed:.0f} km/h) — {matched_hz['hazard_type']} ({matched_hz['depth_cm']:.1f} cm) detected ahead"
            elif bump_spikes >= 2:
                reason = f"Slowdown correlated with {bump_spikes} Z-axis bump spikes"
            else:
                reason = f"Live crowd telemetry ({active_devices} active phones)"
        elif matched_hz or matched_pcu:
            data_source = "DASHSIM_VISION"
            pcu_density = round(float(matched_pcu["pcu_score"]) if matched_pcu else 6.5, 1)
            if matched_hz:
                hazard_info = {
                    "hazard_type": matched_hz["hazard_type"],
                    "severity": matched_hz["severity"],
                    "depth_cm": matched_hz["depth_cm"],
                }
                drop_factor = 0.28 if matched_hz["severity"] == "Critical" else 0.56
                live_speed = round(ff_speed * drop_factor, 1)
                reason = f"Slowdown ({live_speed:.0f} km/h) — {matched_hz['hazard_type']} ({matched_hz['depth_cm']:.1f} cm) ahead"
            else:
                live_speed = round(ff_speed * max(0.35, 1.0 - pcu_density * 0.04), 1)
                reason = f"High camera PCU volume ({pcu_density:.1f} PCU)"
        else:
            # Smart Baseline Traffic Estimator using road hierarchy + Indian peak-hour curve + junction waves
            rn_low = rs["road_name"].lower()
            is_junc = any(k in rn_low for k in ("junction", "board", "flyover", "merge", "circle", "toll", "gate"))
            wave = 0.5 + 0.5 * math.sin(rs["seq_idx"] * 0.52 + (1.4 if is_junc else 0.0))
            cong_factor = min(0.86, peak * (0.38 + 0.52 * wave) + (0.16 if is_junc else 0.0))
            live_speed = round(max(6.0, ff_speed * (1.0 - cong_factor)), 1)
            pcu_density = round(2.0 + cong_factor * 14.0, 1)
            active_devices = max(0, int(round(cong_factor * 6.0)))
            if live_speed / ff_speed < 0.45:
                reason = "Peak-hour junction bottleneck" if is_junc else "Peak-hour arterial volume slowdown"
            elif live_speed / ff_speed < 0.75:
                reason = "Moderate urban traffic density"
            else:
                reason = "Smooth free-flow traffic"

        status = classify_traffic_status(live_speed, ff_speed)
        status_counts[status] += 1
        total_eta_min += (seg_km / max(4.0, live_speed)) * 60.0

        out_segs.append(
            {
                "segment_id": seg_id,
                "seq_idx": rs["seq_idx"],
                "road_name": rs["road_name"],
                "length_m": rs["length_m"],
                "lat": slat,
                "lon": slon,
                "start_lat": rs["start_lat"],
                "start_lon": rs["start_lon"],
                "end_lat": rs["end_lat"],
                "end_lon": rs["end_lon"],
                "live_speed_kmh": live_speed,
                "free_flow_speed_kmh": ff_speed,
                "pcu_density": pcu_density,
                "active_devices": active_devices,
                "status": status,
                "data_source": data_source,
                "reason": reason,
                "hazard": hazard_info,
            }
        )

    avg_speed = round(total_dist_km / max(1e-4, total_eta_min / 60.0), 1)
    congested_segs = status_counts["MODERATE"] + status_counts["HEAVY"] + status_counts["GRIDLOCK"]
    congestion_pct = round((congested_segs / max(1, len(out_segs))) * 100.0, 1)
    overall_status = classify_traffic_status(avg_speed, 46.0)

    return {
        "origin": {"query": origin, "name": origin_name, "lat": round(s_lat, 6), "lon": round(s_lon, 6)},
        "destination": {"query": destination, "name": dest_name, "lat": round(e_lat, 6), "lon": round(e_lon, 6)},
        "routing_source": routing_source,
        "distance_km": round(total_dist_km, 2),
        "total_eta_min": round(total_eta_min, 1),
        "free_flow_eta_min": round(free_flow_eta_min, 1),
        "delay_min": round(max(0.0, total_eta_min - free_flow_eta_min), 1),
        "avg_speed_kmh": avg_speed,
        "congestion_pct": congestion_pct,
        "overall_status": overall_status,
        "status_counts": status_counts,
        "total_segments": len(out_segs),
        "polyline": [[round(c[0], 6), round(c[1], 6)] for c in coords],
        "segments": out_segs,
    }
