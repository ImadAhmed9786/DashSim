"""
Live Road Traffic Density & Congestion Engine (Where-is-my-Train-inspired architecture).

Provides:
  1. SQLite Road Corridor & Cell-Tower / Wi-Fi BSSID Fingerprinting Graph (100m sequential segments).
  2. Offline Tower-Handoff Position & Transit-Speed Matcher (works when GPS/internet drop under flyovers).
  3. Auto-Learning Calibration Mode from paired GPS + tower/Wi-Fi telemetry logs.
  4. Rolling 3-minute Crowdsourced Traffic Aggregator + Indian PCU Vision Fusion + Bottleneck Root-Cause Tagging.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dashsim.gps_telemetry import haversine_km

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = ROOT_DIR / "runtime" / "corridor_db.sqlite"
DEFAULT_CORRIDOR_ID = "blr_orr_bellandur"

# Indian Passenger Car Unit (PCU) weights (IRC-106 inspired)
INDIAN_PCU_WEIGHTS: dict[str, float] = {
    "two_wheeler": 0.5,
    "bicycle": 0.5,
    "auto_rickshaw": 0.8,
    "car": 1.0,
    "bus": 2.5,
    "truck": 2.5,
    "pedestrian": 0.25,
    "cow_stray": 0.5,
}


def compute_indian_pcu(detections: list[dict[str, Any] | Any]) -> tuple[float, int, dict[str, int]]:
    """
    Computes Indian PCU density from YOLOv8 ground-space detections (within 45m lookahead).
    Accepts DetectedObject3D dataclasses or dicts with `class_name` and optional `pos_z_m`.
    """
    pcu_total = 0.0
    veh_count = 0
    breakdown: dict[str, int] = {}

    for obj in detections:
        if isinstance(obj, dict):
            cls_name = str(obj.get("class_name", ""))
            z_m = float(obj.get("pos_z_m", 15.0))
        else:
            cls_name = str(getattr(obj, "class_name", ""))
            z_m = float(getattr(obj, "pos_z_m", 15.0))

        if z_m > 45.0 or cls_name not in INDIAN_PCU_WEIGHTS:
            continue
        weight = INDIAN_PCU_WEIGHTS[cls_name]
        pcu_total += weight
        veh_count += 1
        breakdown[cls_name] = breakdown.get(cls_name, 0) + 1

    return round(pcu_total, 2), veh_count, breakdown


def classify_traffic_status(speed_kmh: float, free_flow_kmh: float) -> str:
    """Classifies congestion level from ratio of live speed vs segment free-flow speed."""
    ff = max(10.0, float(free_flow_kmh))
    ratio = float(speed_kmh) / ff
    if speed_kmh < 5.0 or ratio < 0.20:
        return "GRIDLOCK"
    if ratio < 0.45:
        return "HEAVY"
    if ratio < 0.75:
        return "MODERATE"
    return "FREE_FLOW"


@dataclass
class SegmentMatch:
    segment_id: str
    corridor_id: str
    seq_idx: int
    match_mode: str  # "gps_exact" | "tower_handoff_offline" | "wifi_landmark_offline" | "fallback_nearest"
    derived_speed_kmh: float | None = None


class CorridorTracker:
    """Thread-safe SQLite store for 100m road segments, cell/Wi-Fi fingerprints, and live traffic."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or DEFAULT_DB_PATH
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()
        self._seed_default_corridor()

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(str(self.db_path), timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS corridors (
                    corridor_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL,
                    total_segments INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS segments (
                    segment_id TEXT PRIMARY KEY,
                    corridor_id TEXT NOT NULL,
                    seq_idx INTEGER NOT NULL,
                    name TEXT NOT NULL,
                    start_lat REAL NOT NULL,
                    start_lon REAL NOT NULL,
                    end_lat REAL NOT NULL,
                    end_lon REAL NOT NULL,
                    mid_lat REAL NOT NULL,
                    mid_lon REAL NOT NULL,
                    free_flow_speed_kmh REAL NOT NULL DEFAULT 48.0,
                    is_flyover INTEGER NOT NULL DEFAULT 0,
                    cell_towers_json TEXT NOT NULL DEFAULT '[]',
                    wifi_bssids_json TEXT NOT NULL DEFAULT '[]'
                );

                CREATE TABLE IF NOT EXISTS telemetry_pings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    device_hash TEXT NOT NULL,
                    ts REAL NOT NULL,
                    lat REAL,
                    lon REAL,
                    speed_kmh REAL,
                    heading REAL DEFAULT 0.0,
                    cid INTEGER,
                    lac INTEGER,
                    mcc INTEGER DEFAULT 404,
                    mnc INTEGER DEFAULT 45,
                    dbm INTEGER DEFAULT -85,
                    wifi_count INTEGER DEFAULT 0,
                    wifi_bssids_json TEXT NOT NULL DEFAULT '[]',
                    z_accel_spike INTEGER NOT NULL DEFAULT 0,
                    segment_id TEXT,
                    match_mode TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_pings_ts ON telemetry_pings(ts);
                CREATE INDEX IF NOT EXISTS idx_pings_seg ON telemetry_pings(segment_id, ts);

                CREATE TABLE IF NOT EXISTS device_handoffs (
                    device_hash TEXT PRIMARY KEY,
                    last_segment_id TEXT,
                    last_seq_idx INTEGER,
                    last_cid INTEGER,
                    last_ts REAL,
                    last_dbm INTEGER
                );

                CREATE TABLE IF NOT EXISTS segment_hazards (
                    segment_id TEXT PRIMARY KEY,
                    hazard_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    depth_cm REAL NOT NULL,
                    lat REAL,
                    lon REAL,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS segment_vision_pcu (
                    segment_id TEXT PRIMARY KEY,
                    pcu_score REAL NOT NULL,
                    vehicle_count INTEGER NOT NULL,
                    class_breakdown_json TEXT NOT NULL DEFAULT '{}',
                    updated_ts REAL NOT NULL
                );
                """
            )
            conn.commit()

    def _seed_default_corridor(self) -> None:
        """Seeds a realistic 12-segment (1.2 km) Bengaluru Outer Ring Road corridor with cell towers & Wi-Fi BSSIDs."""
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS c FROM corridors WHERE corridor_id = ?", (DEFAULT_CORRIDOR_ID,)).fetchone()
            if row and row["c"] > 0:
                return

            conn.execute(
                "INSERT INTO corridors (corridor_id, name, city, total_segments) VALUES (?, ?, ?, ?)",
                (DEFAULT_CORRIDOR_ID, "Outer Ring Road — Silk Board to Bellandur (1.2 km)", "Bengaluru", 12),
            )

            s_lat, s_lon = 12.9240, 77.6720
            e_lat, e_lon = 12.9348, 77.6844
            names = [
                "Agara Approach",
                "Agara Lake Edge",
                "Iblur Junction Entry",
                "Iblur Flyover Underpass",
                "Iblur Flyover Exit",
                "Sun City Bus Bay",
                "Kaikondrahalli Drain Zone",
                "Bellandur Gate Merge",
                "Ecospace Service Rd",
                "Ecospace Flyover Underpass",
                "Bellandur Main Exit",
                "RMZ Tech Park Approach",
            ]
            # Sequential Indian MCC=404 MNC=45 tower IDs (shared slightly across neighboring segments like real towers)
            for idx in range(12):
                f0, f1 = idx / 12.0, (idx + 1) / 12.0
                lat0, lon0 = s_lat + (e_lat - s_lat) * f0, s_lon + (e_lon - s_lon) * f0
                lat1, lon1 = s_lat + (e_lat - s_lat) * f1, s_lon + (e_lon - s_lon) * f1
                mid_lat, mid_lon = (lat0 + lat1) * 0.5, (lon0 + lon1) * 0.5
                is_flyover = 1 if idx in (3, 9) else 0
                free_flow = 42.0 if idx in (2, 7) else (52.0 if is_flyover else 48.0)

                primary_cid = 41001 + (idx // 2)
                neighbor_cid = 41001 + ((idx + 1) // 2)
                towers = [
                    {"cid": primary_cid, "lac": 5120, "mcc": 404, "mnc": 45, "ref_dbm": -72 - (idx % 2) * 8},
                ]
                if neighbor_cid != primary_cid:
                    towers.append({"cid": neighbor_cid, "lac": 5120, "mcc": 404, "mnc": 45, "ref_dbm": -86})

                bssids = [f"aa:bb:40:00:{idx:02x}:01", f"aa:bb:40:00:{idx:02x}:02"]
                seg_id = f"{DEFAULT_CORRIDOR_ID}_seg_{idx + 1:02d}"
                conn.execute(
                    """
                    INSERT INTO segments
                    (segment_id, corridor_id, seq_idx, name, start_lat, start_lon, end_lat, end_lon,
                     mid_lat, mid_lon, free_flow_speed_kmh, is_flyover, cell_towers_json, wifi_bssids_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg_id,
                        DEFAULT_CORRIDOR_ID,
                        idx + 1,
                        names[idx],
                        round(lat0, 6),
                        round(lon0, 6),
                        round(lat1, 6),
                        round(lon1, 6),
                        round(mid_lat, 6),
                        round(mid_lon, 6),
                        free_flow,
                        is_flyover,
                        json.dumps(towers),
                        json.dumps(bssids),
                    ),
                )
            conn.commit()

    def list_corridors(self) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute("SELECT * FROM corridors ORDER BY corridor_id").fetchall()
            return [dict(r) for r in rows]

    def _load_segments(self, conn: sqlite3.Connection, corridor_id: str | None = None) -> list[dict[str, Any]]:
        if corridor_id:
            rows = conn.execute(
                "SELECT * FROM segments WHERE corridor_id = ? ORDER BY seq_idx ASC", (corridor_id,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM segments ORDER BY corridor_id, seq_idx ASC").fetchall()
        segs = []
        for r in rows:
            d = dict(r)
            d["cell_towers"] = json.loads(d.pop("cell_towers_json") or "[]")
            d["wifi_bssids"] = json.loads(d.pop("wifi_bssids_json") or "[]")
            segs.append(d)
        return segs

    def match_segment(
        self,
        conn: sqlite3.Connection,
        device_hash: str,
        ts: float,
        lat: float | None,
        lon: float | None,
        cid: int | None,
        lac: int | None,
        dbm: int | None,
        wifi_bssids: list[str] | None,
    ) -> SegmentMatch | None:
        """Matches a ping to a 100m road segment using GPS first, falling back to Cell-Tower / Wi-Fi sequence matching."""
        segs = self._load_segments(conn)
        if not segs:
            return None

        prev = conn.execute("SELECT * FROM device_handoffs WHERE device_hash = ?", (device_hash,)).fetchone()
        prev_seq = int(prev["last_seq_idx"]) if prev and prev["last_seq_idx"] is not None else None
        prev_ts = float(prev["last_ts"]) if prev and prev["last_ts"] is not None else None
        prev_cid = int(prev["last_cid"]) if prev and prev["last_cid"] is not None else None

        chosen: dict[str, Any] | None = None
        match_mode = "fallback_nearest"

        # 1. Exact GPS match (within 0.35 km of segment midpoint)
        if lat is not None and lon is not None and not (abs(lat) < 0.001 and abs(lon) < 0.001):
            ranked = sorted(segs, key=lambda s: haversine_km(lat, lon, s["mid_lat"], s["mid_lon"]))
            best_dist = haversine_km(lat, lon, ranked[0]["mid_lat"], ranked[0]["mid_lon"])
            if best_dist <= 0.65:
                chosen = ranked[0]
                match_mode = "gps_exact"

        # 2. Offline Wi-Fi BSSID landmark match (works under flyovers & basement ramps)
        if chosen is None and wifi_bssids:
            wifi_set = {b.lower().strip() for b in wifi_bssids if b}
            best_overlap = 0
            for s in segs:
                overlap = len(wifi_set & {b.lower() for b in s["wifi_bssids"]})
                if overlap > best_overlap:
                    best_overlap = overlap
                    chosen = s
            if chosen is not None and best_overlap > 0:
                match_mode = "wifi_landmark_offline"

        # 3. Offline Cell-Tower Sequence & dBm Matcher (Where-is-my-Train style!)
        if chosen is None and cid is not None:
            best_score = -1e9
            for s in segs:
                for t in s["cell_towers"]:
                    if int(t.get("cid", -1)) == int(cid) and (lac is None or int(t.get("lac", lac)) == int(lac)):
                        dbm_diff = abs(int(dbm if dbm is not None else -80) - int(t.get("ref_dbm", -80)))
                        seq_bonus = 0.0
                        if prev_seq is not None:
                            delta_seq = s["seq_idx"] - prev_seq
                            # Favor smooth forward progression along the corridor
                            seq_bonus = 18.0 - abs(delta_seq - 1) * 4.0 if delta_seq >= 0 else -12.0
                        score = 100.0 - dbm_diff * 1.5 + seq_bonus
                        if score > best_score:
                            best_score = score
                            chosen = s
            if chosen is not None:
                match_mode = "tower_handoff_offline"

        if chosen is None:
            return None

        # Compute tower-handoff transit speed when GPS dropped or tower switched
        derived_speed_kmh: float | None = None
        if prev_seq is not None and prev_ts is not None:
            dt_s = ts - prev_ts
            d_seg = abs(chosen["seq_idx"] - prev_seq)
            if dt_s >= 1.5 and d_seg >= 1 and (match_mode != "gps_exact" or (prev_cid is not None and cid != prev_cid)):
                est_kmh = (d_seg * 0.100) / (dt_s / 3600.0)
                if 1.0 <= est_kmh <= 110.0:
                    derived_speed_kmh = round(est_kmh, 1)

        conn.execute(
            """
            INSERT INTO device_handoffs (device_hash, last_segment_id, last_seq_idx, last_cid, last_ts, last_dbm)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(device_hash) DO UPDATE SET
                last_segment_id=excluded.last_segment_id,
                last_seq_idx=excluded.last_seq_idx,
                last_cid=excluded.last_cid,
                last_ts=excluded.last_ts,
                last_dbm=excluded.last_dbm
            """,
            (device_hash, chosen["segment_id"], chosen["seq_idx"], cid, ts, dbm),
        )
        return SegmentMatch(chosen["segment_id"], chosen["corridor_id"], chosen["seq_idx"], match_mode, derived_speed_kmh)

    def ingest_pings(self, pings: list[dict[str, Any]]) -> dict[str, Any]:
        """Ingests a batch of crowdsourced smartphone telemetry pings into SQLite."""
        now = time.time()
        accepted = 0
        offline_matched = 0
        bump_spikes = 0
        matched_segments: set[str] = set()

        with self._lock, self._connect() as conn:
            for p in pings:
                dev = str(p.get("device_hash") or p.get("device_id") or "anon_device")[:48]
                ts = float(p.get("ts") or p.get("timestamp") or now)
                # Normalize millisecond timestamps cleanly
                if ts > 1e12:
                    ts /= 1000.0
                lat = float(p["lat"]) if p.get("lat") is not None else None
                lon = float(p["lon"]) if p.get("lon") is not None else None
                speed_kmh = float(p["speed_kmh"]) if p.get("speed_kmh") is not None else None
                heading = float(p.get("heading") or 0.0)
                cid = int(p["cid"]) if p.get("cid") is not None else None
                lac = int(p["lac"]) if p.get("lac") is not None else None
                mcc = int(p.get("mcc") or 404)
                mnc = int(p.get("mnc") or 45)
                dbm = int(p["dbm"]) if p.get("dbm") is not None else -82
                wifi_bssids = list(p.get("wifi_bssids") or [])
                wifi_count = int(p.get("wifi_count") or len(wifi_bssids))
                z_spike = 1 if bool(p.get("z_accel_spike")) else 0

                seg_m = self.match_segment(conn, dev, ts, lat, lon, cid, lac, dbm, wifi_bssids)
                if seg_m is None:
                    continue

                if speed_kmh is None and seg_m.derived_speed_kmh is not None:
                    speed_kmh = seg_m.derived_speed_kmh
                if seg_m.match_mode in ("tower_handoff_offline", "wifi_landmark_offline"):
                    offline_matched += 1
                if z_spike:
                    bump_spikes += 1
                matched_segments.add(seg_m.segment_id)

                conn.execute(
                    """
                    INSERT INTO telemetry_pings
                    (device_hash, ts, lat, lon, speed_kmh, heading, cid, lac, mcc, mnc, dbm,
                     wifi_count, wifi_bssids_json, z_accel_spike, segment_id, match_mode)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        dev,
                        ts,
                        lat,
                        lon,
                        speed_kmh,
                        heading,
                        cid,
                        lac,
                        mcc,
                        mnc,
                        dbm,
                        wifi_count,
                        json.dumps(wifi_bssids),
                        z_spike,
                        seg_m.segment_id,
                        seg_m.match_mode,
                    ),
                )
                accepted += 1

            # Prune old pings (> 20 minutes) to keep SQLite snappy
            conn.execute("DELETE FROM telemetry_pings WHERE ts < ?", (now - 1200.0,))
            conn.commit()

        return {
            "accepted": accepted,
            "offline_matched": offline_matched,
            "bump_spikes": bump_spikes,
            "segments_updated": sorted(matched_segments),
        }

    def calibrate_from_telemetry(self, observations: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Auto-learning calibration: maps newly observed Cell Tower IDs & Wi-Fi BSSIDs
        to the nearest GPS 100m road segments in SQLite.
        """
        towers_added = 0
        bssids_added = 0
        segs_touched: set[str] = set()

        with self._lock, self._connect() as conn:
            segs = self._load_segments(conn)
            for obs in observations:
                lat = obs.get("lat")
                lon = obs.get("lon")
                if lat is None or lon is None or not segs:
                    continue
                nearest = min(segs, key=lambda s: haversine_km(float(lat), float(lon), s["mid_lat"], s["mid_lon"]))
                seg_id = nearest["segment_id"]
                changed = False

                cid = obs.get("cid")
                if cid is not None:
                    cid_i = int(cid)
                    lac_i = int(obs.get("lac") or 5120)
                    mcc_i = int(obs.get("mcc") or 404)
                    mnc_i = int(obs.get("mnc") or 45)
                    ref_dbm = int(obs.get("dbm") or -80)
                    exists = any(int(t.get("cid", -1)) == cid_i and int(t.get("lac", -1)) == lac_i for t in nearest["cell_towers"])
                    if not exists:
                        nearest["cell_towers"].append({"cid": cid_i, "lac": lac_i, "mcc": mcc_i, "mnc": mnc_i, "ref_dbm": ref_dbm})
                        towers_added += 1
                        changed = True

                for bssid in obs.get("wifi_bssids") or []:
                    b_norm = str(bssid).lower().strip()
                    if b_norm and b_norm not in {x.lower() for x in nearest["wifi_bssids"]}:
                        nearest["wifi_bssids"].append(b_norm)
                        bssids_added += 1
                        changed = True

                if changed:
                    segs_touched.add(seg_id)
                    conn.execute(
                        "UPDATE segments SET cell_towers_json = ?, wifi_bssids_json = ? WHERE segment_id = ?",
                        (json.dumps(nearest["cell_towers"]), json.dumps(nearest["wifi_bssids"]), seg_id),
                    )
            conn.commit()

        return {
            "towers_learned": towers_added,
            "wifi_bssids_learned": bssids_added,
            "segments_calibrated": sorted(segs_touched),
        }

    def record_vision_hazards_and_pcu(
        self,
        geotagged_hazards: list[dict[str, Any]],
        gps_route: list[dict[str, float]],
        pcu_score: float,
        vehicle_count: int,
        class_breakdown: dict[str, int],
        corridor_id: str | None = None,
    ) -> dict[str, Any]:
        """Links DashSim YOLOv8 PCU density and detected Deep Potholes/Puddles to road segments for root-cause tagging."""
        now = time.time()
        hazards_linked = 0
        pcu_linked = 0

        with self._lock, self._connect() as conn:
            segs = self._load_segments(conn, corridor_id)
            if not segs:
                return {"hazards_linked": 0, "pcu_linked": 0}

            for h in geotagged_hazards:
                lat, lon = float(h.get("latitude", 0.0)), float(h.get("longitude", 0.0))
                nearest = min(segs, key=lambda s: haversine_km(lat, lon, s["mid_lat"], s["mid_lon"]))
                conn.execute(
                    """
                    INSERT INTO segment_hazards (segment_id, hazard_type, severity, depth_cm, lat, lon, updated_ts)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(segment_id) DO UPDATE SET
                        hazard_type=excluded.hazard_type,
                        severity=excluded.severity,
                        depth_cm=excluded.depth_cm,
                        lat=excluded.lat,
                        lon=excluded.lon,
                        updated_ts=excluded.updated_ts
                    """,
                    (
                        nearest["segment_id"],
                        str(h.get("hazard_type", "Road Hazard")),
                        str(h.get("severity", "Medium")),
                        float(h.get("depth_cm", 0.0)),
                        lat,
                        lon,
                        now,
                    ),
                )
                hazards_linked += 1

            # Map camera PCU score onto segments traversed by the dashcam route
            if gps_route:
                seen_segs: set[str] = set()
                for pt in gps_route[:: max(1, len(gps_route) // 8)]:
                    nearest = min(segs, key=lambda s: haversine_km(float(pt["lat"]), float(pt["lon"]), s["mid_lat"], s["mid_lon"]))
                    sid = nearest["segment_id"]
                    if sid in seen_segs:
                        continue
                    seen_segs.add(sid)
                    conn.execute(
                        """
                        INSERT INTO segment_vision_pcu (segment_id, pcu_score, vehicle_count, class_breakdown_json, updated_ts)
                        VALUES (?, ?, ?, ?, ?)
                        ON CONFLICT(segment_id) DO UPDATE SET
                            pcu_score=excluded.pcu_score,
                            vehicle_count=excluded.vehicle_count,
                            class_breakdown_json=excluded.class_breakdown_json,
                            updated_ts=excluded.updated_ts
                        """,
                        (sid, float(pcu_score), int(vehicle_count), json.dumps(class_breakdown), now),
                    )
                    pcu_linked += 1
            conn.commit()

        return {"hazards_linked": hazards_linked, "pcu_linked": pcu_linked}

    def get_live_corridor_traffic(
        self,
        corridor_id: str = DEFAULT_CORRIDOR_ID,
        window_s: float = 180.0,
    ) -> dict[str, Any]:
        """Aggregates rolling 3-minute crowdsourced telemetry + vision PCU + hazard bottleneck root causes."""
        now = time.time()
        cutoff = now - float(window_s)

        with self._lock, self._connect() as conn:
            c_row = conn.execute("SELECT * FROM corridors WHERE corridor_id = ?", (corridor_id,)).fetchone()
            segs = self._load_segments(conn, corridor_id)
            hazards_map = {
                r["segment_id"]: dict(r)
                for r in conn.execute("SELECT * FROM segment_hazards").fetchall()
            }
            pcu_map = {
                r["segment_id"]: dict(r)
                for r in conn.execute("SELECT * FROM segment_vision_pcu").fetchall()
            }

            out_segments: list[dict[str, Any]] = []
            status_counts = {"FREE_FLOW": 0, "MODERATE": 0, "HEAVY": 0, "GRIDLOCK": 0}
            total_devices: set[str] = set()
            total_offline_pings = 0
            bottlenecks = 0
            speeds_seen: list[float] = []

            for s in segs:
                sid = s["segment_id"]
                rows = conn.execute(
                    "SELECT device_hash, speed_kmh, z_accel_spike, match_mode, wifi_count FROM telemetry_pings WHERE segment_id = ? AND ts >= ?",
                    (sid, cutoff),
                ).fetchall()

                devs = {r["device_hash"] for r in rows}
                total_devices.update(devs)
                spd_vals = [float(r["speed_kmh"]) for r in rows if r["speed_kmh"] is not None]
                bump_spikes = sum(int(r["z_accel_spike"]) for r in rows)
                offline_cnt = sum(1 for r in rows if r["match_mode"] in ("tower_handoff_offline", "wifi_landmark_offline"))
                total_offline_pings += offline_cnt
                avg_wifi = round(sum(int(r["wifi_count"]) for r in rows) / max(1, len(rows)), 1) if rows else 0.0

                ff_speed = float(s["free_flow_speed_kmh"])
                live_speed = round(sum(spd_vals) / len(spd_vals), 1) if spd_vals else ff_speed
                if spd_vals:
                    speeds_seen.append(live_speed)

                # Fuse Vision PCU verification
                pcu_row = pcu_map.get(sid)
                pcu_score = float(pcu_row["pcu_score"]) if pcu_row else 0.0
                cam_vehicles = int(pcu_row["vehicle_count"]) if pcu_row else 0
                pcu_breakdown = json.loads(pcu_row["class_breakdown_json"]) if pcu_row else {}

                status = classify_traffic_status(live_speed, ff_speed) if spd_vals else "FREE_FLOW"
                # If vision camera verifies high Indian PCU density, upgrade floor accordingly
                if pcu_score >= 10.0 and status == "FREE_FLOW":
                    status = "HEAVY"
                elif pcu_score >= 5.0 and status == "FREE_FLOW":
                    status = "MODERATE"
                status_counts[status] += 1

                # Bottleneck Root-Cause Tagging
                hz = hazards_map.get(sid)
                bottleneck_reason: str | None = None
                if status in ("HEAVY", "GRIDLOCK"):
                    prefix = "Gridlock" if status == "GRIDLOCK" else "Heavy congestion"
                    if hz:
                        d_cm = float(hz["depth_cm"])
                        if "Pothole" in str(hz["hazard_type"]):
                            bottleneck_reason = f"{prefix} caused by {hz['hazard_type']} ({d_cm:.1f} cm) slowdown"
                        elif "Puddle" in str(hz["hazard_type"]):
                            bottleneck_reason = f"{prefix} caused by Hydroplaning Puddle waterlogging"
                        else:
                            bottleneck_reason = f"{prefix} caused by {hz['hazard_type']}"
                    elif bump_spikes >= 2:
                        bottleneck_reason = f"{prefix} correlated with {bump_spikes} phone Z-axis bump spikes"
                    else:
                        bottleneck_reason = f"{prefix} due to high volume ({len(devs)} active devices)"
                    bottlenecks += 1

                density_score = round(min(100.0, len(devs) * 8.5 + pcu_score * 5.5 + avg_wifi * 1.2), 1)
                out_segments.append(
                    {
                        "segment_id": sid,
                        "seq_idx": s["seq_idx"],
                        "name": s["name"],
                        "start_lat": s["start_lat"],
                        "start_lon": s["start_lon"],
                        "end_lat": s["end_lat"],
                        "end_lon": s["end_lon"],
                        "mid_lat": s["mid_lat"],
                        "mid_lon": s["mid_lon"],
                        "is_flyover": bool(s["is_flyover"]),
                        "free_flow_speed_kmh": ff_speed,
                        "live_speed_kmh": live_speed,
                        "speed_ratio_pct": round((live_speed / max(1.0, ff_speed)) * 100.0, 1),
                        "status": status,
                        "active_devices": len(devs),
                        "ping_count": len(rows),
                        "offline_tower_matches": offline_cnt,
                        "avg_wifi_ble_count": avg_wifi,
                        "bump_spikes": bump_spikes,
                        "vision_pcu_score": pcu_score,
                        "vision_vehicle_count": cam_vehicles,
                        "vision_pcu_breakdown": pcu_breakdown,
                        "fused_density_score": density_score,
                        "hazard": hz,
                        "bottleneck_reason": bottleneck_reason,
                        "cell_towers": s["cell_towers"],
                        "wifi_bssid_count": len(s["wifi_bssids"]),
                    }
                )

            avg_corridor_speed = round(sum(speeds_seen) / len(speeds_seen), 1) if speeds_seen else 48.0
            overall = classify_traffic_status(avg_corridor_speed, 48.0) if speeds_seen else "FREE_FLOW"

            return {
                "corridor_id": corridor_id,
                "corridor_name": c_row["name"] if c_row else corridor_id,
                "city": c_row["city"] if c_row else "Bengaluru",
                "window_s": window_s,
                "updated_at": round(now, 1),
                "overall_status": overall,
                "avg_speed_kmh": avg_corridor_speed,
                "total_active_devices": len(total_devices),
                "total_offline_tower_matches": total_offline_pings,
                "bottleneck_segments": bottlenecks,
                "status_counts": status_counts,
                "segments": out_segments,
            }
