"""
Simulates a live crowd of commuter & fleet smartphones driving the 1.2 km Bengaluru ORR corridor
(blr_orr_bellandur) to test DashSim's Live Road Traffic Density & Congestion Engine without needing
multiple physical phones.

Includes:
  - FREE_FLOW approach segments (Agara)
  - HEAVY / GRIDLOCK bottleneck at Kaikondrahalli Drain Zone caused by Deep Pothole & bump spikes
  - Offline GPS-dropped flyover handoff pings matched strictly via Cell Tower ID (CID/LAC) & dBm
  - Auto-learning calibration test observation
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashsim.corridor_tracker import CorridorTracker, DEFAULT_CORRIDOR_ID


def build_simulated_crowd(num_devices: int = 24) -> tuple[list[dict], list[dict], list[dict]]:
    now = time.time()
    s_lat, s_lon = 12.9240, 77.6720
    e_lat, e_lon = 12.9348, 77.6844
    rng = random.Random(42)

    pings: list[dict] = []
    # Seed speed profile per 100m segment (1..12)
    speed_profile = {
        1: (44.0, 52.0),
        2: (40.0, 48.0),
        3: (24.0, 32.0),  # Iblur Junction Entry -> MODERATE
        4: (38.0, 46.0),  # Iblur Flyover Underpass (offline GPS drop!)
        5: (36.0, 44.0),
        6: (16.0, 22.0),  # Sun City Bus Bay -> HEAVY
        7: (4.5, 8.5),    # Kaikondrahalli Drain Zone -> GRIDLOCK + Deep Pothole!
        8: (14.0, 20.0),  # Bellandur Gate Merge -> HEAVY
        9: (32.0, 40.0),
        10: (40.0, 50.0), # Ecospace Flyover Underpass (offline GPS drop!)
        11: (42.0, 50.0),
        12: (44.0, 52.0),
    }

    for dev_i in range(num_devices):
        dev_hash = f"fleet_{dev_i + 1:03d}"
        # Concentrate more phones in congested segments 6-8
        seg_choices = [1, 2, 3, 4, 5, 6, 6, 7, 7, 7, 7, 8, 8, 9, 10, 11, 12]
        seg_idx = rng.choice(seg_choices)
        frac = (seg_idx - 0.5) / 12.0
        lat = s_lat + (e_lat - s_lat) * frac + rng.uniform(-0.00015, 0.00015)
        lon = s_lon + (e_lon - s_lon) * frac + rng.uniform(-0.00015, 0.00015)
        spd_lo, spd_hi = speed_profile[seg_idx]
        speed_kmh = round(rng.uniform(spd_lo, spd_hi), 1)
        cid = 41001 + ((seg_idx - 1) // 2)
        dbm = -72 - ((seg_idx - 1) % 2) * 8 + rng.randint(-3, 3)

        # Simulate GPS dropout under flyovers (segments 4 & 10) for tower-handoff offline matching!
        is_flyover_drop = seg_idx in (4, 10) and rng.random() < 0.8
        if is_flyover_drop:
            # First ping before flyover so handoff speed can also be computed
            pings.append(
                {
                    "device_hash": dev_hash,
                    "ts": now - 16.0,
                    "lat": None,
                    "lon": None,
                    "speed_kmh": None,
                    "cid": max(41001, cid - 1),
                    "lac": 5120,
                    "mcc": 404,
                    "mnc": 45,
                    "dbm": dbm - 4,
                    "wifi_count": rng.randint(1, 4),
                    "z_accel_spike": False,
                }
            )
            pings.append(
                {
                    "device_hash": dev_hash,
                    "ts": now - rng.uniform(1.0, 5.0),
                    "lat": None,
                    "lon": None,
                    "speed_kmh": None,
                    "cid": cid,
                    "lac": 5120,
                    "mcc": 404,
                    "mnc": 45,
                    "dbm": dbm,
                    "wifi_count": rng.randint(2, 6),
                    "z_accel_spike": False,
                }
            )
        else:
            pings.append(
                {
                    "device_hash": dev_hash,
                    "ts": now - rng.uniform(2.0, 45.0),
                    "lat": round(lat, 6),
                    "lon": round(lon, 6),
                    "speed_kmh": speed_kmh,
                    "heading": 42.0,
                    "cid": cid,
                    "lac": 5120,
                    "mcc": 404,
                    "mnc": 45,
                    "dbm": dbm,
                    "wifi_count": rng.randint(4, 14) if seg_idx in (6, 7, 8) else rng.randint(1, 5),
                    "z_accel_spike": seg_idx == 7 and rng.random() < 0.75,
                }
            )

    # Vision hazards seeded at Segment 7 (Kaikondrahalli) & Segment 8 (Bellandur Merge)
    hazards = [
        {
            "hazard_type": "Deep Pothole",
            "severity": "Critical",
            "depth_cm": -17.4,
            "latitude": s_lat + (e_lat - s_lat) * (6.5 / 12.0),
            "longitude": s_lon + (e_lon - s_lon) * (6.5 / 12.0),
        },
        {
            "hazard_type": "Hydroplaning Puddle",
            "severity": "Low",
            "depth_cm": -1.5,
            "latitude": s_lat + (e_lat - s_lat) * (5.5 / 12.0),
            "longitude": s_lon + (e_lon - s_lon) * (5.5 / 12.0),
        },
    ]
    route = [
        {"t_s": 0.0, "lat": s_lat + (e_lat - s_lat) * (5.2 / 12.0), "lon": s_lon + (e_lon - s_lon) * (5.2 / 12.0)},
        {"t_s": 10.0, "lat": s_lat + (e_lat - s_lat) * (6.8 / 12.0), "lon": s_lon + (e_lon - s_lon) * (6.8 / 12.0)},
    ]
    return pings, hazards, route


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate crowdsourced traffic on Bengaluru ORR corridor.")
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8000")
    parser.add_argument("--devices", type=int, default=26)
    parser.add_argument("--direct", action="store_true", help="Write directly to SQLite DB instead of HTTP")
    parser.add_argument("--api-key", type=str, default="")
    args = parser.parse_args()

    pings, hazards, route = build_simulated_crowd(args.devices)
    tracker = CorridorTracker()
    tracker.record_vision_hazards_and_pcu(
        geotagged_hazards=hazards,
        gps_route=route,
        pcu_score=8.5,
        vehicle_count=9,
        class_breakdown={"car": 4, "two_wheeler": 3, "auto_rickshaw": 1, "bus": 1},
    )

    if args.direct:
        res = tracker.ingest_pings(pings)
        live = tracker.get_live_corridor_traffic(DEFAULT_CORRIDOR_ID)
    else:
        headers = {"Content-Type": "application/json"}
        if args.api_key:
            headers["X-API-Key"] = args.api_key
        req = urllib.request.Request(
            f"{args.server.rstrip('/')}/api/traffic/ping",
            data=json.dumps({"pings": pings}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        live_req = urllib.request.Request(f"{args.server.rstrip('/')}/api/traffic/live", headers=headers)
        with urllib.request.urlopen(live_req, timeout=10) as resp:
            live = json.loads(resp.read().decode("utf-8"))

    print("Ingest:", res)
    print(f"Corridor: {live['corridor_name']} | Overall: {live['overall_status']} | Avg: {live['avg_speed_kmh']} km/h | Devices: {live['total_active_devices']} | Offline Tower Matches: {live['total_offline_tower_matches']}")
    for s in live["segments"]:
        tag = f" | CAUSE: {s['bottleneck_reason']}" if s["bottleneck_reason"] else ""
        fly = " [FLYOVER]" if s["is_flyover"] else ""
        print(f"  Seg {s['seq_idx']:02d} ({s['name']}{fly}): {s['status']:9s} | {s['live_speed_kmh']:4.1f}/{s['free_flow_speed_kmh']:.0f} km/h | devs={s['active_devices']} off={s['offline_tower_matches']} pcu={s['vision_pcu_score']}{tag}")


if __name__ == "__main__":
    main()
