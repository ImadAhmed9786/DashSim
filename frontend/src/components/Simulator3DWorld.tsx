import React, { useEffect, useRef, useState } from "react";
import { Pause, Play, RotateCcw, ShieldCheck, ShieldOff } from "lucide-react";
import type { WorldObject3D } from "../types";

interface Props {
  worldObjects: WorldObject3D[];
  baseSpeedKmh: number;
}

const DEFAULT_OBJECTS: WorldObject3D[] = [
  {
    id: "puddle_01",
    kind: "puddle",
    label: "Water Puddle (Hydroplane)",
    x_m: -1.4,
    z_m: 18.0,
    width_m: 2.5,
    length_m: 2.2,
    elevation_cm: -1.5,
    speed_mps: 0,
    oem_detected: false,
    dashsim_detected: true,
    adas_action: "TRACTION CAP + GLARE GUARD",
  },
  {
    id: "toy_01",
    kind: "toy_object",
    label: "Fallen Toy (Small Obj)",
    x_m: 0.55,
    z_m: 20.5,
    width_m: 0.42,
    length_m: 0.38,
    elevation_cm: 12.0,
    speed_mps: 0,
    oem_detected: false,
    dashsim_detected: true,
    adas_action: "MICRO-STEER / PRE-BRAKE",
  },
  {
    id: "sb_01",
    kind: "speed_bump",
    label: "Instant Speed Bump (+13.5cm)",
    x_m: 0.0,
    z_m: 25.0,
    width_m: 9.6,
    length_m: 1.35,
    elevation_cm: 13.5,
    speed_mps: 0,
    oem_detected: false,
    dashsim_detected: true,
    adas_action: "PRE-DECEL TO 20 KM/H",
  },
  {
    id: "rock_01",
    kind: "small_rock",
    label: "Small Rock / Brick",
    x_m: 1.35,
    z_m: 27.5,
    width_m: 0.45,
    length_m: 0.36,
    elevation_cm: 11.0,
    speed_mps: 0,
    oem_detected: false,
    dashsim_detected: true,
    adas_action: "AVOIDANCE STEER",
  },
  {
    id: "pot_01",
    kind: "pothole",
    label: "Deep Pothole (-16.8cm)",
    x_m: -0.35,
    z_m: 31.0,
    width_m: 1.35,
    length_m: 1.25,
    elevation_cm: -16.8,
    speed_mps: 0,
    oem_detected: false,
    dashsim_detected: true,
    adas_action: "SLOW DOWN + SUSPENSION GUARD",
  },
];

export const Simulator3DWorld: React.FC<Props> = ({ worldObjects, baseSpeedKmh }) => {
  const objects = worldObjects && worldObjects.length > 0 ? worldObjects : DEFAULT_OBJECTS;
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [adasMode, setAdasMode] = useState<"dashsim" | "oem">("dashsim");
  const [tailgaterDrafting, setTailgaterDrafting] = useState<boolean>(true);
  const [camPreset, setCamPreset] = useState<"chase" | "hood" | "top">("chase");
  const [playing, setPlaying] = useState<boolean>(true);
  const [yaw, setYaw] = useState<number>(0.16);
  const [pitch, setPitch] = useState<number>(0.34);
  const [dragging, setDragging] = useState<boolean>(false);
  const lastMouse = useRef<{ x: number; y: number }>({ x: 0, y: 0 });

  // Live simulation state
  const simRef = useRef<{ egoZ: number; egoX: number; speedKmh: number; targetSpeedKmh: number; hudBanner: string; logs: string[] }>({
    egoZ: 2.0,
    egoX: 0.0,
    speedKmh: baseSpeedKmh,
    targetSpeedKmh: baseSpeedKmh,
    hudBanner: "SPEED SAFE — NO BRAKING NEEDED",
    logs: [],
  });
  const [hudState, setHudState] = useState<{
    egoZ: number;
    speedKmh: number;
    zMaxM: number;
    activeAlerts: Array<{ label: string; action: string; dist: number; kind: string; vSafe: number | null; decel: number }>;
    staticSideCount: number;
    requiredDecelMps2: number;
    hudStatus: string;
    oemMissed: number;
    dashsimCaught: number;
  }>({
    egoZ: 2.0,
    speedKmh: baseSpeedKmh,
    zMaxM: Math.max(15.0, (baseSpeedKmh * baseSpeedKmh) / 140.0 + 12.0),
    activeAlerts: [],
    staticSideCount: 0,
    requiredDecelMps2: 0,
    hudStatus: "SPEED SAFE — NO BRAKING NEEDED",
    oemMissed: 0,
    dashsimCaught: 0,
  });

  useEffect(() => {
    if (camPreset === "chase") {
      setYaw(0.16);
      setPitch(0.34);
    } else if (camPreset === "hood") {
      setYaw(0.0);
      setPitch(0.14);
    } else {
      setYaw(0.0);
      setPitch(1.05);
    }
  }, [camPreset]);

  const resetSim = () => {
    simRef.current = { egoZ: 2.0, egoX: 0.0, speedKmh: baseSpeedKmh, targetSpeedKmh: baseSpeedKmh, hudBanner: "SPEED SAFE — NO BRAKING NEEDED", logs: [] };
    setPlaying(true);
  };

  useEffect(() => {
    const timer = window.setInterval(() => {
      const s = simRef.current;
      if (playing) {
        // Compute Ego-Corridor Path Gating, Mechanical Grip/Jerk Limits & Rear-Cam Drafting Guard
        const zMaxM = Math.max(15.0, (s.speedKmh * s.speedKmh) / 140.0 + 12.0);
        const maxGripDecel = 7.65;
        const maxHazardComfortDecel = 3.5;
        const rearDistM = tailgaterDrafting ? 6.5 : 40.0;
        const aRearSafe = tailgaterDrafting ? Math.max(1.4, Math.min(2.6, (rearDistM - 2.0) / 1.8)) : maxGripDecel;

        let targetSpeed = baseSpeedKmh;
        let targetX = 0.0;
        let maxReqDecel = 0.0;
        let minVSafeActive: number | null = null;
        let staticSideCount = 0;
        let straddling = false;
        let unloading = false;
        const alerts: Array<{ label: string; action: string; dist: number; kind: string; vSafe: number | null; decel: number }> = [];

        for (const obj of objects) {
          const dist = obj.z_m - s.egoZ;
          if (dist < -0.5 || dist > zMaxM) continue;

          // Ego-Corridor lateral check (±1.25 m); ignore stationary side objects on shoulder
          const relX = Math.abs(obj.x_m - s.egoX);
          const lateralVx = obj.speed_mps > 0.5 && relX > 1.25 ? -Math.sign(obj.x_m - s.egoX) * 0.6 : 0.0;
          const predictedIn25s = Math.abs(obj.x_m + lateralVx * 2.5 - s.egoX) <= 1.25;
          const inCorridor = relX <= 1.25 || (Math.abs(lateralVx) >= 0.2 && predictedIn25s);
          if (!inCorridor) {
            staticSideCount += 1;
            continue;
          }

          const detected = adasMode === "dashsim" ? obj.dashsim_detected : obj.oem_detected;
          if (!detected) continue;

          const isSurfaceHazard = obj.kind === "pothole" || obj.kind === "speed_bump" || obj.kind === "puddle";

          // Severity-based Safe Traversal Speed Limit (V_safe)
          let vSafe: number | null = null;
          if (obj.kind === "pothole") {
            vSafe = Math.abs(obj.elevation_cm) >= 15.0 ? 12.0 : 25.0;
          } else if (obj.kind === "speed_bump") {
            vSafe = 18.0;
          } else if (obj.kind === "puddle") {
            vSafe = 30.0;
          } else if (obj.kind === "toy_object" || obj.kind === "small_rock") {
            vSafe = 0.0;
          } else if (dist < 16.0) {
            vSafe = 12.0;
          }

          let reqDecel = 0.0;
          let actionText = obj.adas_action;
          if (adasMode === "dashsim" && vSafe !== null) {
            if (obj.kind === "pothole" && dist <= 2.2 && s.speedKmh > vSafe) {
              // Release brake right before pothole lip so front suspension extends cleanly
              unloading = true;
              actionText = "UNLOAD_SUSPENSION_OVER_LIP";
            } else if (obj.kind === "toy_object" || obj.kind === "small_rock") {
              if (relX < 0.95) {
                targetX = obj.x_m >= s.egoX ? -0.68 : 0.68;
                straddling = true;
              }
              if (s.speedKmh > vSafe) {
                const rawD = ((s.speedKmh / 3.6) ** 2 - (vSafe / 3.6) ** 2) / (2.0 * Math.max(dist - 1.5, 0.5));
                reqDecel = Math.min(rawD, tailgaterDrafting ? aRearSafe : maxGripDecel);
                targetSpeed = Math.min(targetSpeed, tailgaterDrafting ? 30.0 : 22.0);
                actionText = tailgaterDrafting
                  ? `ORVM_CLEARED_SWERVE (-${reqDecel.toFixed(1)} m/s²)`
                  : `MICRO-STEER / DECEL (-${reqDecel.toFixed(1)} m/s²)`;
              } else {
                actionText = "NO_ACTION_SPEED_SAFE";
              }
            } else if (s.speedKmh > vSafe) {
              const rawD = ((s.speedKmh / 3.6) ** 2 - (vSafe / 3.6) ** 2) / (2.0 * Math.max(dist - 1.5, 0.5));
              reqDecel = Math.min(rawD, maxGripDecel);
              if (isSurfaceHazard) {
                reqDecel = Math.min(reqDecel, maxHazardComfortDecel);
                if (tailgaterDrafting) {
                  reqDecel = Math.min(reqDecel, aRearSafe);
                  if (obj.kind === "pothole" && Math.abs(obj.x_m) < 0.85) {
                    targetX = obj.x_m >= 0 ? -0.48 : 0.48;
                    straddling = true;
                    actionText = `DRAFT_GUARD_STRADDLE (-${reqDecel.toFixed(1)} m/s²)`;
                  } else {
                    actionText = `TAILGATER_BRAKE_CAP (-${reqDecel.toFixed(1)} m/s²)`;
                  }
                  // Cap slowdown gently to avoid rear-end crash
                  targetSpeed = Math.min(targetSpeed, Math.max(vSafe, s.speedKmh - reqDecel * 3.6 * 0.45));
                } else {
                  targetSpeed = Math.min(targetSpeed, vSafe);
                  actionText = `DECELERATE_TO_${vSafe}_KMH (-${reqDecel.toFixed(1)} m/s²)`;
                }
              } else {
                targetSpeed = Math.min(targetSpeed, vSafe);
                actionText = `AEB_GRIP_CLAMPED (-${reqDecel.toFixed(1)} m/s²)`;
              }
              maxReqDecel = Math.max(maxReqDecel, reqDecel);
              minVSafeActive = minVSafeActive === null ? vSafe : Math.min(minVSafeActive, vSafe);
            } else {
              actionText = `SPEED SAFE (<= ${vSafe} km/h)`;
            }
          }

          alerts.push({ label: obj.label, action: actionText, dist, kind: obj.kind, vSafe, decel: reqDecel });
        }

        const hudStatus =
          adasMode === "oem"
            ? "STANDARD OEM — ROAD HAZARDS UNPROTECTED"
            : unloading
              ? "UNLOAD SUSPENSION OVER LIP (0.0 m/s²)"
              : straddling && tailgaterDrafting
                ? `DRAFT GUARD: ORVM STRADDLE (CAP -${aRearSafe.toFixed(1)} m/s²)`
                : maxReqDecel > 0.05 && minVSafeActive !== null
                  ? `DECEL TO ${minVSafeActive} KM/H (-${maxReqDecel.toFixed(2)} m/s²)`
                  : "SPEED SAFE — NO BRAKING NEEDED";

        s.targetSpeedKmh = targetSpeed;
        s.hudBanner = hudStatus;
        s.speedKmh += (targetSpeed - s.speedKmh) * 0.14;
        s.egoX += (targetX - s.egoX) * 0.12;
        s.egoZ += (s.speedKmh / 3.6) * 0.05;
        if (s.egoZ > 46.0) {
          s.egoZ = 1.0;
          s.egoX = 0.0;
          s.speedKmh = baseSpeedKmh;
        }

        const oemMissed = objects.filter((o) => !o.oem_detected).length;
        const dashsimCaught = objects.filter((o) => o.dashsim_detected).length;
        setHudState({
          egoZ: s.egoZ,
          speedKmh: s.speedKmh,
          zMaxM,
          activeAlerts: alerts,
          staticSideCount,
          requiredDecelMps2: maxReqDecel,
          hudStatus,
          oemMissed,
          dashsimCaught,
        });
      }

      // Render 3D World on Canvas
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      const w = canvas.width;
      const h = canvas.height;
      ctx.fillStyle = "#050914";
      ctx.fillRect(0, 0, w, h);

      // Sky gradient
      const sky = ctx.createLinearGradient(0, 0, 0, h * 0.52);
      sky.addColorStop(0, "#0b152b");
      sky.addColorStop(1, "#13203b");
      ctx.fillStyle = sky;
      ctx.fillRect(0, 0, w, h * 0.52);

      // 3D Projection helper relative to camera behind Ego
      const camZ = s.egoZ - (camPreset === "hood" ? -0.5 : 8.5);
      const camY = camPreset === "hood" ? 1.55 : camPreset === "top" ? 16.0 : 3.6;
      const cosY = Math.cos(yaw);
      const sinY = Math.sin(yaw);
      const cosP = Math.cos(pitch);
      const sinP = Math.sin(pitch);

      const proj = (wx: number, wy: number, wz: number): { sx: number; sy: number; fz: number } | null => {
        const dx = wx - s.egoX * 0.5;
        const dy = wy - camY;
        const dz = wz - camZ;

        const rx = dx * cosY - dz * sinY;
        const rz = dx * sinY + dz * cosY;
        const ry = dy * cosP - rz * sinP;
        const fz = dy * sinP + rz * cosP + (camPreset === "top" ? 10 : 4);
        if (fz < 1.2) return null;
        const focal = 520;
        return {
          sx: w * 0.5 + (rx / fz) * focal,
          sy: h * 0.56 - (ry / fz) * focal,
          fz,
        };
      };

      const drawQuad = (pts: Array<[number, number, number]>, fill: string, stroke?: string) => {
        const mapped = pts.map(([x, y, z]) => proj(x, y, z));
        if (mapped.some((p) => p === null)) return;
        ctx.beginPath();
        mapped.forEach((p, idx) => {
          if (!p) return;
          if (idx === 0) ctx.moveTo(p.sx, p.sy);
          else ctx.lineTo(p.sx, p.sy);
        });
        ctx.closePath();
        ctx.fillStyle = fill;
        ctx.fill();
        if (stroke) {
          ctx.strokeStyle = stroke;
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }
      };

      // Draw 3D Asphalt Road Strip in slices (z from camZ+2 to camZ+55)
      const zStart = Math.max(0, Math.floor(camZ + 1.5));
      for (let z = zStart; z < zStart + 52; z += 2) {
        drawQuad(
          [
            [-5.2, 0, z],
            [5.2, 0, z],
            [5.2, 0, z + 2],
            [-5.2, 0, z + 2],
          ],
          z % 4 === 0 ? "#1c2434" : "#18202f"
        );
        // Dashed lane markings
        if (z % 4 === 0) {
          for (const lx of [-1.75, 1.75]) {
            drawQuad(
              [
                [lx - 0.06, 0.02, z],
                [lx + 0.06, 0.02, z],
                [lx + 0.06, 0.02, z + 1.4],
                [lx - 0.06, 0.02, z + 1.4],
              ],
              "rgba(226, 232, 240, 0.45)"
            );
          }
        }
      }

      // Draw 4-Camera FOV Cones & Dynamic Ego-Path Corridor (±1.25m × Z_max)
      const ez = s.egoZ;
      const ex = s.egoX;
      const dynZMax = Math.max(15.0, (s.speedKmh * s.speedKmh) / 140.0 + 12.0);
      drawQuad(
        [
          [ex - 1.25, 0.04, ez + 1.0],
          [ex + 1.25, 0.04, ez + 1.0],
          [ex + 1.25, 0.04, ez + Math.min(48.0, dynZMax)],
          [ex - 1.25, 0.04, ez + Math.min(48.0, dynZMax)],
        ],
        "rgba(52, 211, 153, 0.09)",
        "rgba(52, 211, 153, 0.55)"
      );
      drawQuad(
        [
          [ex, 0.1, ez + 2.0],
          [ex - 4.2, 0.1, ez + 16.0],
          [ex + 4.2, 0.1, ez + 16.0],
        ],
        "rgba(56, 189, 248, 0.12)"
      );
      drawQuad(
        [
          [ex - 0.9, 0.1, ez],
          [ex - 3.6, 0.1, ez - 3.5],
          [ex - 3.6, 0.1, ez + 5.0],
        ],
        "rgba(167, 139, 250, 0.12)"
      );
      drawQuad(
        [
          [ex + 0.9, 0.1, ez],
          [ex + 3.6, 0.1, ez - 3.5],
          [ex + 3.6, 0.1, ez + 5.0],
        ],
        "rgba(167, 139, 250, 0.12)"
      );

      // Draw Reconstructed 3D World Objects (Sorted back-to-front)
      const sortedObjs = [...objects].sort((a, b) => b.z_m - a.z_m);
      for (const obj of sortedObjs) {
        const dist = obj.z_m - ez;
        if (dist < -4 || dist > 46) continue;
        const hw = obj.width_m * 0.5;
        const hl = obj.length_m * 0.5;
        const ox = obj.x_m;
        const oz = obj.z_m;

        if (obj.kind === "speed_bump") {
          drawQuad(
            [
              [-4.8, 0.16, oz - hl],
              [4.8, 0.16, oz - hl],
              [4.8, 0.16, oz + hl],
              [-4.8, 0.16, oz + hl],
            ],
            "rgba(250, 204, 21, 0.78)",
            "#fde047"
          );
        } else if (obj.kind === "pothole") {
          drawQuad(
            [
              [ox - hw, -0.05, oz - hl],
              [ox + hw, -0.05, oz - hl],
              [ox + hw, -0.05, oz + hl],
              [ox - hw, -0.05, oz + hl],
            ],
            "#090a0f",
            "#f43f5e"
          );
        } else if (obj.kind === "puddle") {
          drawQuad(
            [
              [ox - hw, 0.02, oz - hl],
              [ox + hw, 0.02, oz - hl],
              [ox + hw, 0.02, oz + hl],
              [ox - hw, 0.02, oz + hl],
            ],
            "rgba(56, 189, 248, 0.45)",
            "#38bdf8"
          );
        } else if (obj.kind === "toy_object" || obj.kind === "small_rock") {
          const h3 = obj.kind === "toy_object" ? 0.42 : 0.34;
          const col = obj.kind === "toy_object" ? "#ec4899" : "#d97706";
          drawQuad(
            [
              [ox - hw, 0, oz - hl],
              [ox + hw, 0, oz - hl],
              [ox + hw, h3, oz - hl],
              [ox - hw, h3, oz - hl],
            ],
            col
          );
          drawQuad(
            [
              [ox - hw, h3, oz - hl],
              [ox + hw, h3, oz - hl],
              [ox + hw, h3, oz + hl],
              [ox - hw, h3, oz + hl],
            ],
            col,
            "#fff"
          );
        } else {
          // 3D Vehicle / Animal / Pedestrian box
          const h3 = obj.kind === "two_wheeler" ? 1.4 : 1.65;
          const col = obj.kind === "auto_rickshaw" ? "#16a34a" : obj.kind === "two_wheeler" ? "#8b5cf6" : "#3b82f6";
          drawQuad(
            [
              [ox - hw, 0, oz - hl],
              [ox + hw, 0, oz - hl],
              [ox + hw, h3, oz - hl],
              [ox - hw, h3, oz - hl],
            ],
            col
          );
          drawQuad(
            [
              [ox - hw, h3, oz - hl],
              [ox + hw, h3, oz - hl],
              [ox + hw, h3, oz + hl],
              [ox - hw, h3, oz + hl],
            ],
            col
          );
        }

        // ADAS Detection Overlay Box & Tag in 3D World!
        const detected = adasMode === "dashsim" ? obj.dashsim_detected : obj.oem_detected;
        const pCenter = proj(ox, obj.kind === "pothole" ? 0.4 : 0.9, oz);
        if (pCenter) {
          if (detected) {
            ctx.strokeStyle = adasMode === "dashsim" ? "#34d399" : "#38bdf8";
            ctx.lineWidth = 2;
            const bw = Math.max(24, (obj.width_m / pCenter.fz) * 420);
            const bh = Math.max(18, 220 / pCenter.fz);
            ctx.strokeRect(pCenter.sx - bw * 0.5, pCenter.sy - bh * 0.5, bw, bh);
            ctx.fillStyle = "rgba(7, 11, 20, 0.84)";
            const txt = `${obj.label} (${dist.toFixed(0)}m)`;
            const tw = ctx.measureText(txt).width + 10;
            ctx.fillRect(pCenter.sx - tw * 0.5, pCenter.sy - bh * 0.5 - 18, tw, 15);
            ctx.fillStyle = "#6ee7b7";
            ctx.font = "10px monospace";
            ctx.fillText(txt, pCenter.sx - tw * 0.5 + 5, pCenter.sy - bh * 0.5 - 7);
          } else if (dist > 0 && dist < 24) {
            // OEM ADAS missed hazard!
            ctx.fillStyle = "rgba(244, 63, 94, 0.88)";
            ctx.font = "bold 10px monospace";
            ctx.fillText(`OEM MISSED: ${obj.kind.toUpperCase()}`, pCenter.sx - 48, pCenter.sy - 12);
          }
        }
      }

      // Draw Rear-Cam Tailgating / Drafting Car (when enabled)
      if (tailgaterDrafting && camPreset !== "hood") {
        const tz = ez - 6.5;
        drawQuad(
          [
            [-0.85, 0.25, tz],
            [0.85, 0.25, tz],
            [0.85, 1.35, tz],
            [-0.85, 1.35, tz],
          ],
          "rgba(245, 158, 11, 0.85)",
          "#fde047"
        );
        const pTail = proj(0, 1.55, tz);
        if (pTail) {
          ctx.fillStyle = "#fde047";
          ctx.font = "bold 10px monospace";
          ctx.fillText("TAILGATER (6.5m)", pTail.sx - 44, pTail.sy - 6);
        }
      }

      // Draw Ego 3D Car (unless in hood cam)
      if (camPreset !== "hood") {
        // Body
        drawQuad(
          [
            [ex - 0.9, 0.25, ez - 2.1],
            [ex + 0.9, 0.25, ez - 2.1],
            [ex + 0.9, 0.9, ez - 2.1],
            [ex - 0.9, 0.9, ez - 2.1],
          ],
          "#0284c7",
          "#7dd3fc"
        );
        drawQuad(
          [
            [ex - 0.85, 0.9, ez - 1.6],
            [ex + 0.85, 0.9, ez - 1.6],
            [ex + 0.85, 1.42, ez + 0.8],
            [ex - 0.85, 1.42, ez + 0.8],
          ],
          "#38bdf8",
          "#e0f2fe"
        );
        // ORVMs
        drawQuad([[ex - 1.08, 0.85, ez + 0.6], [ex - 0.88, 0.85, ez + 0.6], [ex - 0.88, 1.0, ez + 0.8], [ex - 1.08, 1.0, ez + 0.8]], "#f8fafc");
        drawQuad([[ex + 0.88, 0.85, ez + 0.6], [ex + 1.08, 0.85, ez + 0.6], [ex + 1.08, 1.0, ez + 0.8], [ex + 0.88, 1.0, ez + 0.8]], "#f8fafc");
      }

      // Top-left 3D Sim Status Overlay
      ctx.fillStyle = "rgba(7, 11, 20, 0.85)";
      ctx.fillRect(10, 10, 445, 58);
      ctx.fillStyle = adasMode === "dashsim" ? "#6ee7b7" : "#fda4af";
      ctx.font = "bold 12px monospace";
      ctx.fillText(
        adasMode === "dashsim"
          ? `DASHSIM CORRIDOR (±1.25m × ${Math.max(15, (s.speedKmh * s.speedKmh) / 140 + 12).toFixed(0)}m) | ${s.speedKmh.toFixed(0)} km/h`
          : `STANDARD OEM ADAS | ${s.speedKmh.toFixed(0)} km/h | CARS/HUMANS ONLY`,
        18,
        27
      );
      ctx.fillStyle = adasMode === "dashsim" ? "#38bdf8" : "#fda4af";
      ctx.font = "bold 11px monospace";
      const liveBanner =
        adasMode === "oem"
          ? "ROAD HAZARDS UNPROTECTED"
          : s.hudBanner || "SPEED SAFE — NO BRAKING NEEDED";
      ctx.fillText(liveBanner, 18, 44);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "10.5px monospace";
      ctx.fillText(`Ego: ${s.egoZ.toFixed(1)}m | Drag to Orbit 3D World`, 18, 60);
    }, 50);

    return () => window.clearInterval(timer);
  }, [objects, adasMode, tailgaterDrafting, camPreset, playing, yaw, pitch, baseSpeedKmh]);

  return (
    <div>
      {/* ADAS Applier Toggle Bar */}
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", flexWrap: "wrap", gap: 10, marginBottom: 10 }}>
        <div style={{ display: "flex", gap: 8 }}>
          <button
            className={`btn ${adasMode === "dashsim" ? "btn-primary" : ""}`}
            onClick={() => setAdasMode("dashsim")}
          >
            <ShieldCheck size={15} /> DashSim ADAS Applied (Potholes + Puddles + Bumps + Toys/Rocks)
          </button>
          <button
            className={`btn ${adasMode === "oem" ? "btn-primary" : ""}`}
            style={adasMode === "oem" ? { background: "linear-gradient(135deg, #be123c, #9f1239)" } : undefined}
            onClick={() => setAdasMode("oem")}
          >
            <ShieldOff size={15} /> Standard OEM ADAS (Misses Road Hazards)
          </button>
        </div>

        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
          <button
            className={`pill ${tailgaterDrafting ? "warn" : ""}`}
            style={{ cursor: "pointer" }}
            onClick={() => setTailgaterDrafting((t) => !t)}
          >
            {tailgaterDrafting ? "Rear Tailgater: ON (6.5m)" : "Rear Tailgater: OFF"}
          </button>
          {(["chase", "hood", "top"] as const).map((mode) => (
            <button
              key={mode}
              className={`pill ${camPreset === mode ? "ok" : ""}`}
              style={{ cursor: "pointer" }}
              onClick={() => setCamPreset(mode)}
            >
              {mode === "chase" ? "3D Chase Cam" : mode === "hood" ? "Driver View" : "3D Top View"}
            </button>
          ))}
          <button className="btn" style={{ padding: "4px 9px" }} onClick={() => setPlaying((p) => !p)}>
            {playing ? <Pause size={14} /> : <Play size={14} />}
          </button>
          <button className="btn" style={{ padding: "4px 9px" }} onClick={resetSim}>
            <RotateCcw size={14} />
          </button>
        </div>
      </div>

      {/* 3D Simulator Viewport */}
      <div style={{ borderRadius: 12, overflow: "hidden", border: "1px solid var(--border)" }}>
        <canvas
          ref={canvasRef}
          width={860}
          height={400}
          style={{ width: "100%", height: "auto", display: "block", cursor: dragging ? "grabbing" : "grab" }}
          onMouseDown={(e) => {
            setDragging(true);
            lastMouse.current = { x: e.clientX, y: e.clientY };
          }}
          onMouseUp={() => setDragging(false)}
          onMouseLeave={() => setDragging(false)}
          onMouseMove={(e) => {
            if (!dragging) return;
            const dx = e.clientX - lastMouse.current.x;
            const dy = e.clientY - lastMouse.current.y;
            lastMouse.current = { x: e.clientX, y: e.clientY };
            setYaw((y) => y + dx * 0.008);
            setPitch((p) => Math.max(0.05, Math.min(1.25, p + dy * 0.006)));
          }}
        />
      </div>

      {/* Live ADAS Detections & Comparison */}
      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 12, marginTop: 12 }}>
        <div style={{ background: "rgba(18, 27, 47, 0.75)", padding: 12, borderRadius: 10, border: "1px solid var(--border)" }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6, gap: 6, flexWrap: "wrap" }}>
            <span style={{ fontWeight: 700, fontSize: 12.5 }}>
              Ego Corridor Threats (±1.25m × {hudState.zMaxM.toFixed(0)}m): {hudState.activeAlerts.length}
            </span>
            <span className={`pill ${hudState.requiredDecelMps2 > 0 ? "warn" : "ok"}`} style={{ fontSize: 10.5 }}>
              {hudState.hudStatus}
            </span>
          </div>
          {hudState.activeAlerts.length === 0 ? (
            <div className="muted">
              {adasMode === "oem"
                ? "Standard OEM ADAS sees no cars/humans — driving blindly over potholes, bumps, toys & rocks!"
                : `SPEED SAFE — NO BRAKING NEEDED (Corridor ±1.25m × ${hudState.zMaxM.toFixed(0)}m clear | ${hudState.staticSideCount} shoulder objects dimmed)`}
            </div>
          ) : (
            <div style={{ display: "flex", flexDirection: "column", gap: 5 }}>
              {hudState.activeAlerts.slice(0, 4).map((a, idx) => (
                <div key={idx} style={{ display: "flex", justifyContent: "space-between", fontSize: 12 }}>
                  <span>
                    <strong style={{ color: "#38bdf8" }}>{a.label}</strong> ({a.dist.toFixed(1)}m)
                  </span>
                  <span className={`pill ${a.decel > 0 ? "warn" : "ok"}`} style={{ fontSize: 10.5 }}>{a.action}</span>
                </div>
              ))}
            </div>
          )}
        </div>

        <div style={{ background: "rgba(18, 27, 47, 0.75)", padding: 12, borderRadius: 10, border: "1px solid var(--border)" }}>
          <div style={{ fontWeight: 700, fontSize: 12.5, marginBottom: 6 }}>
            Standard OEM ADAS vs. DashSim Road-Aware ADAS
          </div>
          <div style={{ display: "flex", gap: 10 }}>
            <div style={{ flex: 1 }}>
              <div className="muted">Standard OEM ADAS</div>
              <div style={{ fontSize: 18, fontWeight: 700, color: "#fb7185" }}>
                {hudState.oemMissed} / {objects.length} Missed ({Math.round((hudState.oemMissed / Math.max(1, objects.length)) * 100)}%)
              </div>
              <div className="muted">Ignores potholes, puddles, bumps, toys & rocks</div>
            </div>
            <div style={{ flex: 1 }}>
              <div className="muted">DashSim Applied ADAS</div>
              <div style={{ fontSize: 18, fontWeight: 700, color: "#6ee7b7" }}>
                {hudState.dashsimCaught} / {objects.length} Caught ({Math.round((hudState.dashsimCaught / Math.max(1, objects.length)) * 100)}%)
              </div>
              <div className="muted">Detects all road anomalies & small objects</div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
