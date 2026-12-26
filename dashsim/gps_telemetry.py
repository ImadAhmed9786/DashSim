"""GPS Telemetry Ingestion (.gpx, .nmea, MP4 subtitles) and Route Interpolation."""

from __future__ import annotations

import math
import re
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path


@dataclass
class GpsPoint:
    t_s: float
    lat: float
    lon: float
    speed_kmh: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "t_s": round(self.t_s, 3),
            "lat": round(self.lat, 6),
            "lon": round(self.lon, 6),
            "speed_kmh": round(self.speed_kmh, 2),
        }


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS84 coordinates in kilometers."""
    r_km = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * (math.sin(dl * 0.5) ** 2)
    return 2.0 * r_km * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def compute_route_distance_km(points: list[GpsPoint]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(points)):
        total += haversine_km(points[i - 1].lat, points[i - 1].lon, points[i].lat, points[i].lon)
    return round(total, 4)


def _nmea_deg(raw: str, hemi: str) -> float | None:
    if not raw or "." not in raw:
        return None
    try:
        dot_idx = raw.index(".")
        deg_digits = dot_idx - 2
        if deg_digits <= 0:
            return None
        deg = float(raw[:deg_digits])
        minutes = float(raw[deg_digits:])
        val = deg + minutes / 60.0
        if hemi in ("S", "W"):
            val = -val
        return val
    except ValueError:
        return None


def _nmea_time_to_s(hhmmss: str) -> float | None:
    if len(hhmmss) < 6:
        return None
    try:
        hh = int(hhmmss[0:2])
        mm = int(hhmmss[2:4])
        ss = float(hhmmss[4:])
        return hh * 3600.0 + mm * 60.0 + ss
    except ValueError:
        return None


def parse_gpx(text: str) -> list[GpsPoint]:
    """Parses a standard GPX XML track/route/waypoint file using built-in ElementTree."""
    root = ET.fromstring(text)
    raw_pts: list[tuple[float | None, float, float]] = []

    def _local(tag: str) -> str:
        return tag.split("}", 1)[-1]

    for elem in root.iter():
        if _local(elem.tag) in ("trkpt", "rtept", "wpt"):
            lat_s = elem.attrib.get("lat")
            lon_s = elem.attrib.get("lon")
            if lat_s is None or lon_s is None:
                continue
            ts: float | None = None
            for child in elem:
                if _local(child.tag) == "time" and child.text:
                    try:
                        ts = datetime.fromisoformat(child.text.strip().replace("Z", "+00:00")).timestamp()
                    except ValueError:
                        ts = None
                    break
            raw_pts.append((ts, float(lat_s), float(lon_s)))

    if not raw_pts:
        return []

    t0 = next((p[0] for p in raw_pts if p[0] is not None), None)
    out: list[GpsPoint] = []
    for idx, (ts, lat, lon) in enumerate(raw_pts):
        rel_t = (ts - t0) if (ts is not None and t0 is not None) else float(idx)
        speed_kmh = 0.0
        if out and rel_t > out[-1].t_s:
            dist_km = haversine_km(out[-1].lat, out[-1].lon, lat, lon)
            speed_kmh = dist_km / ((rel_t - out[-1].t_s) / 3600.0)
        out.append(GpsPoint(t_s=max(0.0, rel_t), lat=lat, lon=lon, speed_kmh=min(160.0, speed_kmh)))
    return out


def parse_nmea(text: str) -> list[GpsPoint]:
    """Parses $GPRMC / $GNRMC / $GPGGA / $GNGGA NMEA sentences into GpsPoints."""
    pts: list[GpsPoint] = []
    t0: float | None = None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("$"):
            continue
        parts = line.split("*")[0].split(",")
        kind = parts[0][3:] if len(parts[0]) >= 6 else ""
        if kind == "RMC" and len(parts) >= 8:
            if parts[2] != "A":
                continue
            lat = _nmea_deg(parts[3], parts[4])
            lon = _nmea_deg(parts[5], parts[6])
            t_abs = _nmea_time_to_s(parts[1])
            knots = float(parts[7]) if parts[7] else 0.0
            speed_kmh = knots * 1.852
        elif kind == "GGA" and len(parts) >= 7:
            if parts[6] in ("0", ""):
                continue
            lat = _nmea_deg(parts[2], parts[3])
            lon = _nmea_deg(parts[4], parts[5])
            t_abs = _nmea_time_to_s(parts[1])
            speed_kmh = 0.0
        else:
            continue

        if lat is None or lon is None:
            continue
        if t0 is None and t_abs is not None:
            t0 = t_abs
        rel_t = (t_abs - t0) if (t_abs is not None and t0 is not None and t_abs >= t0) else float(len(pts))
        pts.append(GpsPoint(t_s=rel_t, lat=lat, lon=lon, speed_kmh=speed_kmh))
    return pts


def extract_mp4_subtitle_gps(video_path: Path) -> list[GpsPoint]:
    """
    Attempts to extract embedded GPS telemetry from MP4 subtitle/data tracks via ffmpeg
    (SRT / NMEA / lat,lon patterns). Returns [] cleanly if no embedded track exists.
    """
    try:
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        proc = subprocess.run(
            [ffmpeg_exe, "-y", "-i", str(video_path), "-map", "0:s:0", "-f", "srt", "pipe:1"],
            capture_output=True,
            text=True,
            timeout=6,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        text = proc.stdout
    except Exception:
        return []

    nmea_pts = parse_nmea(text)
    if nmea_pts:
        return nmea_pts

    # Fallback: scan common dashcam SRT coordinate formats like "12.93521, 77.68501" or "N12.9352 E77.6850"
    coord_re = re.compile(r"(-?\d{1,2}\.\d{3,7})\s*[,;\s]\s*(-?\d{1,3}\.\d{3,7})")
    pts: list[GpsPoint] = []
    for idx, match in enumerate(coord_re.finditer(text)):
        lat, lon = float(match.group(1)), float(match.group(2))
        if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            pts.append(GpsPoint(t_s=float(idx), lat=lat, lon=lon, speed_kmh=40.0))
    return pts


def parse_gps_file(path: Path) -> list[GpsPoint]:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    ext = path.suffix.lower()
    if ext == ".gpx" or "<gpx" in raw[:300].lower():
        return parse_gpx(raw)
    return parse_nmea(raw)


def interpolate_route_gps(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
    duration_s: float,
    avg_speed_kmh: float = 42.0,
    steps: int = 32,
) -> list[GpsPoint]:
    """Interpolates an approximate GPS route between Start & End coordinates."""
    dur = max(1.0, float(duration_s))
    n = max(2, steps)
    pts: list[GpsPoint] = []
    for i in range(n):
        frac = i / (n - 1)
        pts.append(
            GpsPoint(
                t_s=round(frac * dur, 3),
                lat=start_lat + (end_lat - start_lat) * frac,
                lon=start_lon + (end_lon - start_lon) * frac,
                speed_kmh=avg_speed_kmh,
            )
        )
    return pts


def lookup_gps_at_time(track: list[GpsPoint], t_s: float) -> tuple[float, float]:
    """Linearly interpolates (lat, lon) at timestamp t_s along a GPS track."""
    if not track:
        return 12.9315, 77.6805
    if t_s <= track[0].t_s or len(track) == 1:
        return round(track[0].lat, 6), round(track[0].lon, 6)
    if t_s >= track[-1].t_s:
        return round(track[-1].lat, 6), round(track[-1].lon, 6)

    for i in range(1, len(track)):
        if track[i].t_s >= t_s:
            p0, p1 = track[i - 1], track[i]
            dt = max(1e-6, p1.t_s - p0.t_s)
            f = (t_s - p0.t_s) / dt
            lat = p0.lat + (p1.lat - p0.lat) * f
            lon = p0.lon + (p1.lon - p0.lon) * f
            return round(lat, 6), round(lon, 6)
    return round(track[-1].lat, 6), round(track[-1].lon, 6)
