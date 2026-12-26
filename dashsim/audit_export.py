"""Commercial B2B Road Audit Exports: CSV, GeoJSON, and Branded Executive PDF Reports."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.backends.backend_pdf import PdfPages
from PIL import Image


def export_hazards_csv(hazards: list[dict[str, Any]], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "track_id",
        "hazard_type",
        "raw_class",
        "severity",
        "depth_cm",
        "timestamp_s",
        "frame_idx",
        "latitude",
        "longitude",
        "confidence",
        "snapshot_url",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for h in hazards:
            writer.writerow({k: h.get(k, "") for k in fieldnames})
    return out_path


def export_hazards_geojson(
    hazards: list[dict[str, Any]],
    route_pts: list[dict[str, float]],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    features: list[dict[str, Any]] = []

    if len(route_pts) >= 2:
        features.append(
            {
                "type": "Feature",
                "properties": {"feature_kind": "audit_route", "name": "DashSim Audited Route", "stroke": "#38bdf8"},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[float(p["lon"]), float(p["lat"])] for p in route_pts],
                },
            }
        )

    sev_colors = {"Critical": "#ef4444", "Medium": "#f59e0b", "Low": "#38bdf8"}
    for h in hazards:
        sev = str(h.get("severity", "Medium"))
        features.append(
            {
                "type": "Feature",
                "properties": {
                    "feature_kind": "road_hazard",
                    "track_id": h.get("track_id"),
                    "hazard_type": h.get("hazard_type"),
                    "severity": sev,
                    "depth_cm": h.get("depth_cm"),
                    "timestamp_s": h.get("timestamp_s"),
                    "frame_idx": h.get("frame_idx"),
                    "confidence": h.get("confidence"),
                    "snapshot_url": h.get("snapshot_url"),
                    "marker-color": sev_colors.get(sev, "#f59e0b"),
                    "marker-size": "large" if sev == "Critical" else "medium",
                },
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(h.get("longitude", 77.68)), float(h.get("latitude", 12.93))],
                },
            }
        )

    payload = {"type": "FeatureCollection", "features": features}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def export_executive_pdf(
    project_title: str,
    summary: dict[str, Any],
    hazards: list[dict[str, Any]],
    route_pts: list[dict[str, float]],
    out_path: Path,
) -> Path:
    """Generates a multi-page A4 client-ready PDF Road Audit Report with KPIs, route map, and evidence crops."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sev_colors = {"Critical": "#dc2626", "Medium": "#d97706", "Low": "#0284c7"}

    with PdfPages(str(out_path)) as pdf:
        # PAGE 1: Executive Summary & Route Severity Map
        fig = plt.figure(figsize=(8.27, 11.69), dpi=150)
        fig.patch.set_facecolor("#ffffff")

        # Top Branded Banner
        ax_hdr = fig.add_axes([0.05, 0.88, 0.90, 0.085])
        ax_hdr.set_axis_off()
        ax_hdr.add_patch(patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", facecolor="#0f172a", edgecolor="none"))
        ax_hdr.text(0.03, 0.62, "DashSim Commercial Road Audit & Fleet Safety Report", color="#f8fafc", fontsize=14, fontweight="bold")
        ax_hdr.text(
            0.03,
            0.22,
            f"Project: {project_title}   |   Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            color="#38bdf8",
            fontsize=9.5,
        )

        # Executive Summary KPI Grid (5 boxes)
        kpis = [
            ("Road Health Score", f"{summary.get('road_health_score', 100)} / 100", "#0284c7"),
            ("Distance Scanned", f"{summary.get('distance_scanned_km', 0.0):.2f} km", "#0f172a"),
            ("Total Potholes", str(summary.get("total_potholes", 0)), "#d97706"),
            ("Severe Drops (>5cm)", str(summary.get("severe_drops_gt5cm", 0)), "#dc2626"),
            ("Waterlogging Zones", str(summary.get("waterlogging_zones", 0)), "#0369a1"),
        ]
        for idx, (lbl, val, col) in enumerate(kpis):
            ax_k = fig.add_axes([0.05 + idx * 0.182, 0.745, 0.17, 0.105])
            ax_k.set_axis_off()
            ax_k.add_patch(patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.03", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2))
            ax_k.text(0.08, 0.68, lbl, color="#475569", fontsize=8, fontweight="bold")
            ax_k.text(0.08, 0.24, val, color=col, fontsize=13.5, fontweight="bold")

        # Route Severity Map
        ax_map = fig.add_axes([0.08, 0.28, 0.84, 0.42])
        ax_map.set_facecolor("#f1f5f9")
        if route_pts:
            lons = [float(p["lon"]) for p in route_pts]
            lats = [float(p["lat"]) for p in route_pts]
            ax_map.plot(lons, lats, color="#0284c7", linewidth=2.6, label="Audited Patrol Route", zorder=2)
            ax_map.scatter([lons[0]], [lats[0]], color="#16a34a", s=70, label="Start", zorder=4)
            ax_map.scatter([lons[-1]], [lats[-1]], color="#0f172a", s=70, marker="s", label="End", zorder=4)

        plotted_sevs: set[str] = set()
        for h in hazards:
            sev = str(h.get("severity", "Medium"))
            col = sev_colors.get(sev, "#d97706")
            lbl_s = f"{sev} Hazard" if sev not in plotted_sevs else None
            plotted_sevs.add(sev)
            ax_map.scatter(
                [float(h.get("longitude", 77.68))],
                [float(h.get("latitude", 12.93))],
                color=col,
                s=95 if sev == "Critical" else 65,
                edgecolors="#ffffff",
                linewidth=1.0,
                label=lbl_s,
                zorder=5,
            )
        ax_map.set_title("Geotagged Route & Road Hazard Severity Map (WGS84)", fontsize=11, fontweight="bold", pad=10)
        ax_map.set_xlabel("Longitude", fontsize=9)
        ax_map.set_ylabel("Latitude", fontsize=9)
        ax_map.grid(True, linestyle="--", alpha=0.45)
        ax_map.legend(loc="best", fontsize=8, framealpha=0.92)

        # Breakdown Summary Box at bottom of Page 1
        ax_sum = fig.add_axes([0.05, 0.06, 0.90, 0.17])
        ax_sum.set_axis_off()
        ax_sum.add_patch(patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", facecolor="#f8fafc", edgecolor="#cbd5e1"))
        ax_sum.text(0.02, 0.78, "Audit Scope & Contractor Action Guidance", fontsize=10.5, fontweight="bold", color="#0f172a")
        notes = [
            f"• Total Unique Geotagged Hazards: {len(hazards)} (Speed Bumps: {summary.get('speed_bumps', 0)}, Road Debris: {summary.get('road_debris', 0)})",
            "• Critical (>15 cm drop or solid road debris): Immediate cold-mix / asphalt patching & signage recommended.",
            "• Medium (6–14 cm pothole or unmarked speed bump): Scheduled resurfacing & thermoplastic warning strips.",
            "• Low (Waterlogging puddle): Drainage clearing to mitigate hydroplaning & glare-induced AEB delays.",
        ]
        for idx, line in enumerate(notes):
            ax_sum.text(0.02, 0.56 - idx * 0.16, line, fontsize=8.5, color="#334155")

        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 2+: Visual Evidence Table (up to 4 hazards per page)
        if hazards:
            per_page = 4
            for page_start in range(0, min(len(hazards), 24), per_page):
                chunk = hazards[page_start : page_start + per_page]
                fig2 = plt.figure(figsize=(8.27, 11.69), dpi=150)
                fig2.patch.set_facecolor("#ffffff")
                fig2.text(0.05, 0.95, f"Visual Evidence Log (Items {page_start + 1}–{page_start + len(chunk)})", fontsize=13, fontweight="bold", color="#0f172a")

                for row_i, h in enumerate(chunk):
                    y_base = 0.72 - row_i * 0.22
                    ax_row = fig2.add_axes([0.05, y_base, 0.90, 0.19])
                    ax_row.set_axis_off()
                    ax_row.add_patch(patches.FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", facecolor="#f8fafc", edgecolor="#cbd5e1"))

                    sev = str(h.get("severity", "Medium"))
                    col = sev_colors.get(sev, "#d97706")
                    ax_row.text(0.36, 0.78, f"Track #{h.get('track_id')} — {h.get('hazard_type')}", fontsize=10.5, fontweight="bold", color="#0f172a")
                    ax_row.text(0.84, 0.78, f"[{sev.upper()}]", fontsize=9.5, fontweight="bold", color=col)
                    ax_row.text(0.36, 0.56, f"Estimated Depth / Elevation: {h.get('depth_cm')} cm   |   Confidence: {int(float(h.get('confidence', 0.8)) * 100)}%", fontsize=8.5, color="#334155")
                    ax_row.text(0.36, 0.36, f"GPS Coordinates: {h.get('latitude'):.6f}, {h.get('longitude'):.6f}", fontsize=8.5, color="#0284c7", fontweight="bold")
                    ax_row.text(0.36, 0.16, f"Timestamp: {h.get('timestamp_s')}s (Frame #{h.get('frame_idx')})", fontsize=8.5, color="#475569")

                    snap_p = Path(str(h.get("snapshot_path", "")))
                    if snap_p.exists():
                        ax_img = fig2.add_axes([0.065, y_base + 0.015, 0.27, 0.16])
                        ax_img.set_axis_off()
                        ax_img.imshow(Image.open(snap_p))

                pdf.savefig(fig2)
                plt.close(fig2)

    return out_path
