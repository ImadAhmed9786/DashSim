import React, { useEffect, useRef, useState } from "react";
import { RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import type { GaussianSplatPoint } from "../types";

interface Props {
  splats: GaussianSplatPoint[];
  noiseProfile: Record<string, number>;
}

const SEMANTIC_FILTERS = [
  { key: "pothole", label: "Potholes (Red)" },
  { key: "speed_bump", label: "Speed Bumps (Yellow)" },
  { key: "road", label: "Wet Asphalt" },
  { key: "puddle", label: "Specular Puddles" },
  { key: "lane_faded", label: "Faded Lanes" },
  { key: "auto_rickshaw", label: "Auto-Rickshaw" },
  { key: "two_wheeler", label: "Two-Wheeler" },
  { key: "streetlight", label: "Dim Streetlights" },
  { key: "clutter", label: "Roadside Clutter" },
];

export const GaussianSplatViewer: React.FC<Props> = ({ splats, noiseProfile }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [yaw, setYaw] = useState(0.28);
  const [pitch, setPitch] = useState(0.32);
  const [zoom, setZoom] = useState(1.05);
  const [dragging, setDragging] = useState(false);
  const lastPos = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const [hiddenLayers, setHiddenLayers] = useState<Record<string, boolean>>({});

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.fillStyle = "#040711";
    ctx.fillRect(0, 0, w, h);

    // Subtle atmospheric horizon glow
    const grad = ctx.createLinearGradient(0, 0, 0, h);
    grad.addColorStop(0, "#0b1326");
    grad.addColorStop(0.55, "#070c18");
    grad.addColorStop(1, "#03050c");
    ctx.fillStyle = grad;
    ctx.fillRect(0, 0, w, h);

    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const cosP = Math.cos(pitch);
    const sinP = Math.sin(pitch);

    const projected: Array<{
      sx: number;
      sy: number;
      depth: number;
      rad: number;
      r: number;
      g: number;
      b: number;
      opacity: number;
      semantic: string;
    }> = [];

    for (const pt of splats) {
      if (hiddenLayers[pt.semantic]) continue;
      // Translate relative to scene center (x=0, y=1.2, z=28)
      const cx = pt.x;
      const cy = pt.y - 1.1;
      const cz = pt.z - 28.0;

      // Rotate yaw around Y
      const rx = cx * cosY - cz * sinY;
      const rz = cx * sinY + cz * cosY;

      // Rotate pitch around X
      const ry = cy * cosP - rz * sinP;
      const fz = cy * sinP + rz * cosP + 46.0 / zoom;

      if (fz < 2.0) continue;
      const focal = 420.0;
      const sx = w * 0.5 + (rx / fz) * focal;
      const sy = h * 0.54 - (ry / fz) * focal;
      if (sx < -40 || sx > w + 40 || sy < -40 || sy > h + 40) continue;

      const rad = Math.max(1.5, ((pt.scale * focal) / fz) * 1.15);
      projected.push({
        sx,
        sy,
        depth: fz,
        rad,
        r: pt.r,
        g: pt.g,
        b: pt.b,
        opacity: pt.opacity,
        semantic: pt.semantic,
      });
    }

    // Painter's algorithm back-to-front
    projected.sort((a, b) => b.depth - a.depth);

    for (const p of projected) {
      const alpha = Math.min(0.95, p.opacity * (p.semantic === "streetlight" ? 0.9 : 0.72));
      if (p.rad > 3.2) {
        const rg = ctx.createRadialGradient(p.sx, p.sy, 0, p.sx, p.sy, p.rad * 1.4);
        rg.addColorStop(0, `rgba(${p.r},${p.g},${p.b},${alpha})`);
        rg.addColorStop(1, `rgba(${p.r},${p.g},${p.b},0)`);
        ctx.fillStyle = rg;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, p.rad * 1.4, 0, Math.PI * 2);
        ctx.fill();
      } else {
        ctx.fillStyle = `rgba(${p.r},${p.g},${p.b},${alpha})`;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, p.rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // HUD overlay
    ctx.fillStyle = "rgba(15, 23, 42, 0.75)";
    ctx.fillRect(10, 10, 290, 26);
    ctx.fillStyle = "#7dd3fc";
    ctx.font = "11px monospace";
    ctx.fillText(
      `3DGS Viewport | Drag to Orbit | Splats: ${projected.length}`,
      18,
      27
    );
  }, [splats, yaw, pitch, zoom, hiddenLayers]);

  const toggleLayer = (key: string) => {
    setHiddenLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  return (
    <div>
      <div style={{ position: "relative", borderRadius: 12, overflow: "hidden", border: "1px solid var(--border)" }}>
        <canvas
          ref={canvasRef}
          width={760}
          height={380}
          style={{ width: "100%", height: "auto", display: "block", cursor: dragging ? "grabbing" : "grab" }}
          onMouseDown={(e) => {
            setDragging(true);
            lastPos.current = { x: e.clientX, y: e.clientY };
          }}
          onMouseUp={() => setDragging(false)}
          onMouseLeave={() => setDragging(false)}
          onMouseMove={(e) => {
            if (!dragging) return;
            const dx = e.clientX - lastPos.current.x;
            const dy = e.clientY - lastPos.current.y;
            lastPos.current = { x: e.clientX, y: e.clientY };
            setYaw((y) => y + dx * 0.008);
            setPitch((p) => Math.max(-0.4, Math.min(1.1, p + dy * 0.006)));
          }}
        />
        <div style={{ position: "absolute", top: 10, right: 10, display: "flex", gap: 6 }}>
          <button className="btn" style={{ padding: "5px 8px" }} onClick={() => setZoom((z) => Math.min(2.2, z + 0.15))} title="Zoom In">
            <ZoomIn size={14} />
          </button>
          <button className="btn" style={{ padding: "5px 8px" }} onClick={() => setZoom((z) => Math.max(0.55, z - 0.15))} title="Zoom Out">
            <ZoomOut size={14} />
          </button>
          <button
            className="btn"
            style={{ padding: "5px 8px" }}
            onClick={() => {
              setYaw(0.28);
              setPitch(0.32);
              setZoom(1.05);
            }}
            title="Reset Camera"
          >
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginTop: 10 }}>
        {SEMANTIC_FILTERS.map((f) => {
          const active = !hiddenLayers[f.key];
          return (
            <button
              key={f.key}
              onClick={() => toggleLayer(f.key)}
              className={`pill ${active ? "ok" : ""}`}
              style={{ cursor: "pointer", opacity: active ? 1 : 0.48 }}
            >
              {f.label}
            </button>
          );
        })}
      </div>

      <div style={{ marginTop: 12, display: "grid", gridTemplateColumns: "repeat(2, 1fr)", gap: 10 }}>
        {Object.entries(noiseProfile).map(([k, v]) => (
          <div key={k} style={{ background: "rgba(18, 27, 47, 0.7)", padding: "8px 10px", borderRadius: 8 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 11, marginBottom: 4 }}>
              <span style={{ textTransform: "capitalize" }}>{k.replaceAll("_", " ")}</span>
              <span style={{ color: "#38bdf8", fontWeight: 600 }}>{Math.round(v * 100)}%</span>
            </div>
            <div className="bar-track">
              <div
                className="bar-fill"
                style={{
                  width: `${Math.round(v * 100)}%`,
                  background: v > 0.7 ? "#f59e0b" : "#38bdf8",
                }}
              />
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
