"""Windowless Desktop App Launcher for DashSim (zero terminal needed)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
RUNTIME_DIR = ROOT_DIR / "runtime"
RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = RUNTIME_DIR / "desktop_app.log"

# Redirect stdout/stderr when launched under pythonw.exe (where streams are None)
_log_file = open(LOG_PATH, "a", encoding="utf-8", buffering=1)
if sys.stdout is None:
    sys.stdout = _log_file
if sys.stderr is None:
    sys.stderr = _log_file

os.chdir(ROOT_DIR)
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import tkinter as tk


APP_HOST = "127.0.0.1"
EDGE_PATHS = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]
CHROME_PATHS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
]


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.35)
        return s.connect_ex((host, port)) == 0


def _is_dashsim_running(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/api/presets", timeout=0.8) as resp:
            return resp.status == 200 and b"surround_4cam_pothole_bump" in resp.read()
    except Exception:
        return False


def _pick_port(host: str) -> tuple[int, bool]:
    """Returns (port, already_running)."""
    if _is_dashsim_running(host, 8000):
        return 8000, True
    for candidate in range(8000, 8015):
        if not _is_port_open(host, candidate):
            return candidate, False
    return 8015, False


def _open_app_window(url: str) -> None:
    """Opens DashSim in standalone Chrome/Edge app window (no address bar/tabs) or fallback browser."""
    for exe in [*CHROME_PATHS, *EDGE_PATHS]:
        if exe.exists():
            try:
                subprocess.Popen(
                    [str(exe), f"--app={url}", "--window-size=1440,900"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return
            except Exception:
                pass
    webbrowser.open(url)


class DashSimDesktopController:
    def __init__(self) -> None:
        self.port, self.reused_existing = _pick_port(APP_HOST)
        self.url = f"http://{APP_HOST}:{self.port}"
        self.proc: subprocess.Popen | None = None
        self.opened_once = False

        self.root = tk.Tk()
        self.root.title("DashSim Local App")
        self.root.geometry("410x240")
        self.root.resizable(False, False)
        self.root.configure(bg="#090d16")

        ico_path = ROOT_DIR / "desktop" / "dashsim.ico"
        if ico_path.exists():
            try:
                self.root.iconbitmap(str(ico_path))
            except Exception:
                pass

        self.root.protocol("WM_DELETE_WINDOW", self.quit_app)

        # Header
        tk.Label(
            self.root,
            text="DashSim Real-to-Sim Studio",
            font=("Segoe UI", 14, "bold"),
            fg="#f8fafc",
            bg="#090d16",
        ).pack(pady=(18, 2))
        tk.Label(
            self.root,
            text="Local 4-Camera 3D Simulator & ADAS Applier",
            font=("Segoe UI", 9),
            fg="#94a3b8",
            bg="#090d16",
        ).pack(pady=(0, 14))

        self.status_var = tk.StringVar(value="Starting local AI & 3D engine...")
        self.status_lbl = tk.Label(
            self.root,
            textvariable=self.status_var,
            font=("Consolas", 9),
            fg="#38bdf8",
            bg="#0f172a",
            padx=12,
            pady=8,
            relief="flat",
        )
        self.status_lbl.pack(fill="x", padx=24, pady=(0, 16))

        btn_row = tk.Frame(self.root, bg="#090d16")
        btn_row.pack(fill="x", padx=24)

        self.open_btn = tk.Button(
            btn_row,
            text="Open App Window",
            command=lambda: _open_app_window(self.url),
            font=("Segoe UI", 9, "bold"),
            fg="#ffffff",
            bg="#0284c7",
            activebackground="#0369a1",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self.open_btn.pack(side="left", expand=True, fill="x", padx=(0, 6))

        self.browser_btn = tk.Button(
            btn_row,
            text="Open in Browser",
            command=lambda: webbrowser.open(self.url),
            font=("Segoe UI", 9),
            fg="#e2e8f0",
            bg="#1e293b",
            activebackground="#334155",
            activeforeground="#ffffff",
            relief="flat",
            padx=12,
            pady=7,
            cursor="hand2",
        )
        self.browser_btn.pack(side="left", expand=True, fill="x", padx=(6, 0))

        tk.Button(
            self.root,
            text="Quit & Stop Local Server",
            command=self.quit_app,
            font=("Segoe UI", 9),
            fg="#fda4af",
            bg="#1f121b",
            activebackground="#4c0519",
            activeforeground="#ffffff",
            relief="flat",
            pady=6,
            cursor="hand2",
        ).pack(fill="x", padx=24, pady=(12, 0))

        if not self.reused_existing:
            self._start_server_subprocess()
        self.root.after(300, self._poll_ready)

    def _start_server_subprocess(self) -> None:
        py_cli = Path(sys.executable)
        if py_cli.name.lower() == "pythonw.exe":
            cand = py_cli.with_name("python.exe")
            if cand.exists():
                py_cli = cand
        cmd = [
            str(py_cli),
            "-m",
            "uvicorn",
            "backend.app:app",
            "--host",
            APP_HOST,
            "--port",
            str(self.port),
            "--log-level",
            "info",
        ]
        self.proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            stdout=_log_file,
            stderr=_log_file,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

    def _poll_ready(self) -> None:
        if _is_dashsim_running(APP_HOST, self.port):
            self.status_var.set(f"● Running locally at {self.url}")
            self.status_lbl.configure(fg="#6ee7b7")
            if not self.opened_once:
                self.opened_once = True
                _open_app_window(self.url)
        else:
            self.root.after(350, self._poll_ready)

    def quit_app(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=3)
            except Exception:
                self.proc.kill()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    DashSimDesktopController().run()
