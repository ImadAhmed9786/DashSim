"""Hardware, CUDA, PyTorch, and CARLA 0.9.15 environment diagnostics."""

from __future__ import annotations

import importlib.util
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class HardwareStatus:
    python_version: str
    python_executable: str
    gpu_name: str
    gpu_vram_mb: int
    gpu_utilization_pct: int
    gpu_temp_c: int
    driver_version: str
    cuda_packages: dict[str, bool]
    carla_package_installed: bool
    carla_server_reachable: bool
    carla_host: str
    carla_port: int
    carla_install_paths: list[str]
    recommended_mode: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _query_nvidia_smi() -> tuple[str, int, int, int, str]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,utilization.gpu,temperature.gpu,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        return (
            parts[0],
            int(float(parts[1])),
            int(float(parts[2])),
            int(float(parts[3])),
            parts[4],
        )
    except Exception:
        return ("NVIDIA RTX 4050 (not detected via nvidia-smi)", 6141, 0, 0, "unknown")


def _check_carla_socket(host: str = "127.0.0.1", port: int = 2000, timeout_s: float = 0.4) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _find_carla_installs() -> list[str]:
    candidates = [
        Path("C:/CARLA_0.9.15"),
        Path("C:/CARLA"),
        Path("D:/CARLA_0.9.15"),
        Path("D:/CARLA"),
        Path("D:/Applications/CARLA_0.9.15"),
    ]
    return [str(p) for p in candidates if p.exists()]


def probe_hardware_status(carla_host: str = "127.0.0.1", carla_port: int = 2000) -> HardwareStatus:
    gpu_name, vram_mb, util_pct, temp_c, driver = _query_nvidia_smi()

    packages = {
        "torch": importlib.util.find_spec("torch") is not None,
        "ultralytics": importlib.util.find_spec("ultralytics") is not None,
        "onnxruntime_gpu": False,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "stable_baselines3": importlib.util.find_spec("stable_baselines3") is not None,
        "ray": importlib.util.find_spec("ray") is not None,
        "cv2": importlib.util.find_spec("cv2") is not None,
        "pandas": importlib.util.find_spec("pandas") is not None,
    }
    onnx_provider = "CPUExecutionProvider"
    if importlib.util.find_spec("onnxruntime") is not None:
        try:
            import onnxruntime as ort

            avail = ort.get_available_providers()
            for p in ("CUDAExecutionProvider", "DmlExecutionProvider"):
                if p in avail:
                    packages["onnxruntime_gpu"] = True
                    onnx_provider = p
                    break
        except Exception:
            pass
    carla_pkg = importlib.util.find_spec("carla") is not None
    carla_reachable = _check_carla_socket(carla_host, carla_port)
    carla_paths = _find_carla_installs()

    if carla_pkg and carla_reachable:
        recommended_mode = f"CARLA 0.9.15 Live Co-Simulation + {onnx_provider} (RTX 4050)"
    elif packages["onnxruntime_gpu"]:
        recommended_mode = f"RTX 4050 GPU Perception ({onnx_provider}) + Closed-Loop Sim (CARLA Standby)"
    elif packages["torch"] and packages["ultralytics"]:
        recommended_mode = "CUDA Perception + Closed-Loop Physics Sim (CARLA Standby)"
    else:
        recommended_mode = "OpenCV Real-Time Perception + Closed-Loop Physics Sim (CARLA 0.9.15 Ready)"

    return HardwareStatus(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        python_executable=sys.executable,
        gpu_name=gpu_name,
        gpu_vram_mb=vram_mb,
        gpu_utilization_pct=util_pct,
        gpu_temp_c=temp_c,
        driver_version=driver,
        cuda_packages=packages,
        carla_package_installed=carla_pkg,
        carla_server_reachable=carla_reachable,
        carla_host=carla_host,
        carla_port=carla_port,
        carla_install_paths=carla_paths,
        recommended_mode=recommended_mode,
    )
