"""Downloads diverse real-world dashcam videos (potholes, crashes, accidents, near-misses, night/day) into videofortraining/."""

from __future__ import annotations

import shutil
import time
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "videofortraining"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SOURCES: list[tuple[str, str, str]] = [
    # Potholes & Road Damage
    (
        "potholes_road_damage_01.mp4",
        "pothole",
        "https://raw.githubusercontent.com/FarzadNekouee/YOLOv8_Pothole_Segmentation_Road_Damage_Assessment/master/sample_video.mp4",
    ),
    # Real Car Accidents / Crashes (ud-smart-city/car-accident-video)
    *[
        (
            f"crash_accident_{i:02d}.mp4",
            "crash_accident",
            f"https://huggingface.co/datasets/ud-smart-city/car-accident-video/resolve/main/clip_{i:02d}.mp4",
        )
        for i in range(1, 11)
    ],
    # Daytime / Highway / Urban / Night Dashcam (Roadscapes)
    (
        "driving_day_urban_01.mp4",
        "urban_traffic",
        "https://huggingface.co/datasets/vijpandaturtle/roadscapes-video/resolve/main/test/Sequence_Day_8/Sequence_Day_8_clip1.mp4",
    ),
    (
        "driving_day_urban_02.mp4",
        "urban_traffic",
        "https://huggingface.co/datasets/vijpandaturtle/roadscapes-video/resolve/main/test/Sequence_Day_11/Sequence_Day_11_clip1.mp4",
    ),
    (
        "driving_day_highway_03.mp4",
        "highway_traffic",
        "https://huggingface.co/datasets/vijpandaturtle/roadscapes-video/resolve/main/test/Sequence_Day_17/Sequence_Day_17_clip1.mp4",
    ),
    (
        "night_roadscapes_01.mp4",
        "night_driving",
        "https://huggingface.co/datasets/vijpandaturtle/roadscapes-video/resolve/main/test/Sequence_Night_12/Sequence_Night_12_clip1.mp4",
    ),
    # Wikimedia Commons Open-License Crash & Tunnel Road-Rage/Traffic Videos
    (
        "crash_highway_400sb.webm",
        "crash_accident",
        "https://upload.wikimedia.org/wikipedia/commons/a/a7/400_SB_Crash.webm",
    ),
    (
        "crash_turkey_egm.webm",
        "crash_accident",
        "https://upload.wikimedia.org/wikipedia/commons/1/11/EGM_TEMMUZ_2022_Kaza_1.webm",
    ),
    (
        "roadrage_tunnel_bad_traffic.webm",
        "roadrage_tunnel",
        "https://upload.wikimedia.org/wikipedia/commons/a/ac/Bad_traffic_meeting_in_cave_tunnel.webm",
    ),
]


def main() -> None:
    headers = {
        "User-Agent": "DashSimTrainingBot/1.0 (https://github.com/ImadAhmed9786/DashSim; imadahmed1307@gmail.com)"
    }
    for filename, category, url in SOURCES:
        dest = OUT_DIR / filename
        if dest.exists() and dest.stat().st_size > 100_000:
            print(f"[SKIP] {filename} ({dest.stat().st_size:,} bytes)")
            continue
        print(f"[GET ] {filename} ({category})")
        try:
            with requests.get(url, headers=headers, stream=True, timeout=60, allow_redirects=True) as resp:
                resp.raise_for_status()
                with open(dest, "wb") as f:
                    for chunk in resp.iter_content(chunk_size=1024 * 256):
                        if chunk:
                            f.write(chunk)
            print(f"[OK  ] {filename}: {dest.stat().st_size:,} bytes")
        except Exception as exc:
            print(f"[FAIL] {filename}: {exc}")
            if dest.exists():
                dest.unlink()
        if "wikimedia.org" in url:
            time.sleep(3.5)

    blr_src = Path(
        r"C:\Users\Imad Ahmed\.gemini\antigravity\brain\1537c413-e6de-48ed-a4fc-ffa0593827a5\scratch\raw_bengaluru.mp4"
    )
    blr_dst = OUT_DIR / "indian_bengaluru_dusk.mp4"
    if blr_src.exists() and not blr_dst.exists():
        shutil.copy2(blr_src, blr_dst)
        print(f"[COPY] indian_bengaluru_dusk.mp4: {blr_dst.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
