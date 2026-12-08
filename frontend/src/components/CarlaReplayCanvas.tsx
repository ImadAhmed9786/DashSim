import React, { useEffect, useRef, useState } from "react";
import { Pause, Play, RotateCcw } from "lucide-react";
import type { VariationTestOutcome } from "../types";

interface Props {
  outcome: VariationTestOutcome;
}

export const CarlaReplayCanvas: React.FC<Props> = ({ outcome }) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const frames = outcome.key_frame_telemetry;
  const [frameIdx, setFrameIdx] = useState(0);
  const [playing, setPlaying] = useState(true);

  useEffect(() => {
    setFrameIdx(0);
    setPlaying(true);
  }, [outcome.variation_id]);

  useEffect(() => {
    if (!playing || frames.length <= 1) return;
    const timer = window.setInterval(() => {
      setFrameIdx((idx) => (idx + 1 >= frames.length ? 0 : idx + 1));
    }, 90);
    return () => window.clearInterval(timer);
  }, [playing, frames.length]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || frames.length === 0) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const f = frames[Math.min(frameIdx, frames.length - 1)];
    const w = canvas.width;
    const h = canvas.height;

    ctx.fillStyle = "#060b16";
    ctx.fillRect(0, 0, w, h);

    // Left Half: Bird's-Eye CARLA Top-Down Sensor View
    const bevW = Math.floor(w * 0.56);
    ctx.fillStyle = "#111827";
    ctx.fillRect(0, 0, bevW, h);

    // 3 Indian Lanes
    const roadCenter = bevW * 0.5;
    const pxPerMeter = 8.2;
    const laneHalf = 5.4 * pxPerMeter;
    ctx.fillStyle = "#1b2436";
    ctx.fillRect(roadCenter - laneHalf, 0, laneHalf * 2, h);

    // Faded lane dividers
    ctx.strokeStyle = "rgba(226, 232, 240, 0.25)";
    ctx.setLineDash([12, 16]);
    ctx.lineWidth = 2;
    for (const lx of [-1.75, 1.75]) {
      const px = roadCenter + lx * pxPerMeter;
      ctx.beginPath();
      ctx.moveTo(px, 0);
      ctx.lineTo(px, h);
      ctx.stroke();
    }
    ctx.setLineDash([]);

    // Map longitudinal relative to ego (ego sits at y = h - 75)
    const egoPy = h - 75;
    const egoPx = roadCenter + f.ego_x * pxPerMeter;

    // Front camera + Radar cone
    ctx.fillStyle = f.aeb_active > 0 ? "rgba(244, 63, 94, 0.16)" : "rgba(56, 189, 248, 0.11)";
    ctx.beginPath();
    ctx.moveTo(egoPx, egoPy - 16);
    ctx.lineTo(egoPx - 85, egoPy - 245);
    ctx.lineTo(egoPx + 85, egoPy - 245);
    ctx.closePath();
    ctx.fill();

    // Rear Camera cone
    ctx.fillStyle = "rgba(148, 163, 184, 0.10)";
    ctx.beginPath();
    ctx.moveTo(egoPx, egoPy + 18);
    ctx.lineTo(egoPx - 52, egoPy + 72);
    ctx.lineTo(egoPx + 52, egoPy + 72);
    ctx.closePath();
    ctx.fill();

    // Left & Right ORVM blind-spot camera cones
    ctx.fillStyle = outcome.blind_spot_scooter ? "rgba(167, 139, 250, 0.18)" : "rgba(56, 189, 248, 0.08)";
    ctx.beginPath();
    ctx.moveTo(egoPx - 9, egoPy - 6);
    ctx.lineTo(egoPx - 70, egoPy - 42);
    ctx.lineTo(egoPx - 70, egoPy + 55);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "rgba(56, 189, 248, 0.08)";
    ctx.beginPath();
    ctx.moveTo(egoPx + 9, egoPy - 6);
    ctx.lineTo(egoPx + 70, egoPy - 42);
    ctx.lineTo(egoPx + 70, egoPy + 55);
    ctx.closePath();
    ctx.fill();

    // Draw Speed Bump (s=18m) & Pothole (s=26.5m) on Bird's-Eye road
    const bumpRelZ = 18.0 - f.ego_z;
    const bumpPy = egoPy - bumpRelZ * pxPerMeter;
    if (bumpPy > 0 && bumpPy < h) {
      ctx.fillStyle = "rgba(250, 204, 21, 0.55)";
      ctx.fillRect(roadCenter - laneHalf, bumpPy - 3, laneHalf * 2, 6);
      ctx.fillStyle = "#fde047";
      ctx.font = "9px monospace";
      ctx.fillText("SPEED BUMP +13.5cm", roadCenter + 30, bumpPy - 5);
    }

    const potRelZ = 26.5 - f.ego_z;
    const potPy = egoPy - potRelZ * pxPerMeter;
    if (potPy > 0 && potPy < h) {
      ctx.fillStyle = "rgba(244, 63, 94, 0.72)";
      ctx.beginPath();
      ctx.ellipse(roadCenter - 3, potPy, 10, 6, 0, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fda4af";
      ctx.font = "9px monospace";
      ctx.fillText("POTHOLE -16.8cm", roadCenter + 16, potPy + 3);
    }

    // LiDAR concentric rings
    ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
    ctx.lineWidth = 1;
    for (const r of [60, 125, 195]) {
      ctx.beginPath();
      ctx.arc(egoPx, egoPy, r, Math.PI * 1.15, Math.PI * 1.85);
      ctx.stroke();
    }

    // Draw Ego Vehicle
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(egoPx - 9, egoPy - 19, 18, 38);
    ctx.fillStyle = "#e0f2fe";
    ctx.font = "10px monospace";
    ctx.fillText("EGO", egoPx - 10, egoPy + 30);

    // Draw Primary Adversary (e.g. Auto-rickshaw)
    const relAdvZ = f.adv_z - f.ego_z;
    const advPx = roadCenter + f.adv_x * pxPerMeter;
    const advPy = egoPy - relAdvZ * pxPerMeter;
    ctx.fillStyle = outcome.taillight_glare_masked ? "#f59e0b" : "#10b981";
    ctx.fillRect(advPx - 8, advPy - 12, 16, 24);
    ctx.fillStyle = "#fde68a";
    ctx.fillText("ADV", advPx - 10, advPy - 16);

    // Draw Blind-spot Scooter
    if (outcome.blind_spot_scooter) {
      const relScootZ = f.scooter_z - f.ego_z;
      const sPx = roadCenter + f.scooter_x * pxPerMeter;
      const sPy = egoPy - relScootZ * pxPerMeter;
      ctx.fillStyle = "#a78bfa";
      ctx.fillRect(sPx - 4, sPy - 9, 8, 18);
      ctx.fillText("SCOOT", sPx - 16, sPy - 13);
    }

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText("CARLA 0.9.15 TOP-DOWN SENSOR VIEW", 12, 20);

    // Right Half: Simulated Wet-Glare RGB Camera HUD
    const camX = bevW + 8;
    const camW = w - camX - 8;
    const skyG = ctx.createLinearGradient(0, 0, 0, h);
    skyG.addColorStop(0, "#0b1120");
    skyG.addColorStop(0.45, "#1e293b");
    skyG.addColorStop(1, "#0f172a");
    ctx.fillStyle = skyG;
    ctx.fillRect(camX, 8, camW, h - 16);

    // Wet glare haze if taillight masked
    if (outcome.taillight_glare_masked) {
      const glare = ctx.createRadialGradient(camX + camW * 0.55, h * 0.58, 4, camX + camW * 0.55, h * 0.58, 120);
      glare.addColorStop(0, "rgba(253, 224, 71, 0.38)");
      glare.addColorStop(1, "rgba(253, 224, 71, 0)");
      ctx.fillStyle = glare;
      ctx.fillRect(camX, 8, camW, h - 16);
    }

    // Perspective adversary projection in camera frame
    const zClamped = Math.max(2.5, relAdvZ);
    const projX = camX + camW * 0.5 + (f.adv_x / zClamped) * 190;
    const projY = h * 0.45 + (1.45 / zClamped) * 190;
    const boxW = Math.max(18, (1.45 / zClamped) * 210);
    const boxH = Math.max(22, (1.65 / zClamped) * 210);
    ctx.fillStyle = "#16a34a";
    ctx.fillRect(projX - boxW / 2, projY - boxH, boxW, boxH);
    ctx.strokeStyle = f.aeb_active > 0 ? "#f43f5e" : "#38bdf8";
    ctx.lineWidth = 2;
    ctx.strokeRect(projX - boxW / 2 - 2, projY - boxH - 2, boxW + 4, boxH + 4);

    // Camera HUD readouts
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "11px monospace";
    ctx.fillText(`4-CAM FUSION HUD | t=${f.t_s.toFixed(2)}s`, camX + 10, 26);
    ctx.fillText(`EGO: ${f.ego_speed_kmh.toFixed(1)} km/h | TTC: ${f.ttc_s.toFixed(2)}s`, camX + 10, 44);
    ctx.fillStyle = f.aeb_active > 0 ? "#fb7185" : "#6ee7b7";
    ctx.fillText(f.aeb_active > 0 ? "AEB STATUS: EMERGENCY BRAKING" : "AEB STATUS: MONITORING", camX + 10, 62);
    let nextY = 80;
    if (bumpRelZ > 0 && bumpRelZ < 16) {
      ctx.fillStyle = "#fde047";
      ctx.fillText(`ADAS: SPEED BUMP ${bumpRelZ.toFixed(1)}m -> PRE-DECEL`, camX + 10, nextY);
      nextY += 18;
    }
    if (potRelZ > 0 && potRelZ < 18) {
      ctx.fillStyle = "#f472b6";
      ctx.fillText(`ADAS: POTHOLE ${potRelZ.toFixed(1)}m (-16.8cm)`, camX + 10, nextY);
      nextY += 18;
    }
    if (outcome.blind_spot_scooter) {
      ctx.fillStyle = "#c4b5fd";
      ctx.fillText("L-ORVM: SCOOTER IN BLIND SPOT", camX + 10, nextY);
      nextY += 18;
    }
    if (outcome.taillight_glare_masked) {
      ctx.fillStyle = "#fcd34d";
      ctx.fillText("! WET-ROAD TAILLIGHT GLARE MASKING", camX + 10, nextY);
    }
  }, [frames, frameIdx, outcome]);

  if (!frames || frames.length === 0) {
    return (
      <div className="muted" style={{ padding: 24, textAlign: "center", border: "1px dashed var(--border)", borderRadius: 10 }}>
        Full frame-by-frame telemetry is recorded for the primary failure & near-miss variations. Select another variation to replay.
      </div>
    );
  }

  const current = frames[Math.min(frameIdx, frames.length - 1)];

  return (
    <div>
      <canvas
        ref={canvasRef}
        width={760}
        height={310}
        style={{ width: "100%", height: "auto", borderRadius: 10, border: "1px solid var(--border)", display: "block" }}
      />
      <div style={{ display: "flex", alignItems: "center", gap: 10, marginTop: 10 }}>
        <button className="btn" style={{ padding: "6px 10px" }} onClick={() => setPlaying((p) => !p)}>
          {playing ? <Pause size={14} /> : <Play size={14} />}
        </button>
        <button className="btn" style={{ padding: "6px 10px" }} onClick={() => setFrameIdx(0)}>
          <RotateCcw size={14} />
        </button>
        <input
          type="range"
          min={0}
          max={Math.max(0, frames.length - 1)}
          value={frameIdx}
          onChange={(e) => {
            setPlaying(false);
            setFrameIdx(Number(e.target.value));
          }}
        />
        <span className="muted" style={{ minWidth: 74, textAlign: "right" }}>
          {current.t_s.toFixed(2)}s
        </span>
      </div>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 10, marginTop: 10 }}>
        <div style={{ background: "rgba(18, 27, 47, 0.7)", padding: 8, borderRadius: 8, fontSize: 12 }}>
          <div className="muted">Camera Conf</div>
          <div style={{ fontWeight: 700, color: current.camera_conf < 0.5 ? "#fb7185" : "#6ee7b7" }}>
            {Math.round(current.camera_conf * 100)}%
          </div>
        </div>
        <div style={{ background: "rgba(18, 27, 47, 0.7)", padding: 8, borderRadius: 8, fontSize: 12 }}>
          <div className="muted">Radar Conf</div>
          <div style={{ fontWeight: 700, color: "#38bdf8" }}>{Math.round(current.radar_conf * 100)}%</div>
        </div>
        <div style={{ background: "rgba(18, 27, 47, 0.7)", padding: 8, borderRadius: 8, fontSize: 12 }}>
          <div className="muted">Lane Tracker</div>
          <div style={{ fontWeight: 700, color: current.lane_conf < 0.35 ? "#fcd34d" : "#a78bfa" }}>
            {Math.round(current.lane_conf * 100)}%
          </div>
        </div>
        <div style={{ background: "rgba(18, 27, 47, 0.7)", padding: 8, borderRadius: 8, fontSize: 12 }}>
          <div className="muted">Suspension Z</div>
          <div style={{ fontWeight: 700, color: Math.abs(current.suspension_cm || 0) > 4 ? "#fb7185" : "#94a3b8" }}>
            {(current.suspension_cm ?? 0) > 0 ? "+" : ""}
            {(current.suspension_cm ?? 0).toFixed(1)} cm
          </div>
        </div>
      </div>
    </div>
  );
};
