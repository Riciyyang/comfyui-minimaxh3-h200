"""Lightweight GPU VRAM, system RAM, and stage timing monitor (zero external dependencies)."""

from __future__ import annotations

import ctypes
import os
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def query_system_ram_gib() -> dict[str, float]:
    if os.name == "nt" and hasattr(ctypes, "windll"):
        stat = _MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat))
        total = stat.ullTotalPhys / (1024 ** 3)
        avail = stat.ullAvailPhys / (1024 ** 3)
        used = total - avail
        return {
            "ram_total_gib": round(total, 2),
            "ram_used_gib": round(used, 2),
            "ram_avail_gib": round(avail, 2),
        }
    # Linux / POSIX (/proc/meminfo)
    try:
        meminfo: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    val = parts[1].strip().split()[0]
                    if val.isdigit():
                        meminfo[parts[0].strip()] = int(val)  # KiB
        total_kib = meminfo.get("MemTotal", 0)
        avail_kib = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        total = total_kib / (1024 ** 2)
        avail = avail_kib / (1024 ** 2)
        used = max(0.0, total - avail)
        return {
            "ram_total_gib": round(total, 2),
            "ram_used_gib": round(used, 2),
            "ram_avail_gib": round(avail, 2),
        }
    except Exception:
        return {"ram_total_gib": -1.0, "ram_used_gib": -1.0, "ram_avail_gib": -1.0}


def query_gpu_stats() -> dict[str, float]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.used,memory.total,memory.free,temperature.gpu,power.draw",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        first = out.splitlines()[0]
        parts = [p.strip() for p in first.split(",")]
        return {
            "vram_used_mib": float(parts[0]),
            "vram_total_mib": float(parts[1]),
            "vram_free_mib": float(parts[2]),
            "gpu_temp_c": float(parts[3]) if parts[3] not in ("[N/A]", "") else -1.0,
            "gpu_power_w": float(parts[4]) if parts[4] not in ("[N/A]", "") else -1.0,
        }
    except Exception:
        return {
            "vram_used_mib": -1.0,
            "vram_total_mib": -1.0,
            "vram_free_mib": -1.0,
            "gpu_temp_c": -1.0,
            "gpu_power_w": -1.0,
        }


@dataclass
class StageResourceMetrics:
    name: str
    duration_sec: float = 0.0
    peak_vram_used_mib: float = 0.0
    min_vram_free_mib: float = 999999.0
    peak_ram_used_gib: float = 0.0
    min_ram_avail_gib: float = 999999.0
    peak_gpu_temp_c: float = 0.0
    peak_gpu_power_w: float = 0.0
    samples: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.name,
            "duration_sec": round(self.duration_sec, 2),
            "peak_vram_used_mib": round(self.peak_vram_used_mib, 1),
            "min_vram_free_mib": round(self.min_vram_free_mib, 1) if self.samples else -1.0,
            "peak_ram_used_gib": round(self.peak_ram_used_gib, 2),
            "min_ram_avail_gib": round(self.min_ram_avail_gib, 2) if self.samples else -1.0,
            "peak_gpu_temp_c": round(self.peak_gpu_temp_c, 1),
            "peak_gpu_power_w": round(self.peak_gpu_power_w, 1),
            "samples": self.samples,
            **self.extra,
        }


@contextmanager
def monitor_resources(stage_name: str, interval_sec: float = 0.5) -> Iterator[StageResourceMetrics]:
    """Context manager sampling GPU VRAM and host RAM at `interval_sec`."""
    metrics = StageResourceMetrics(name=stage_name)
    stop_evt = threading.Event()
    t0 = time.perf_counter()

    def _poll() -> None:
        while not stop_evt.is_set():
            g = query_gpu_stats()
            r = query_system_ram_gib()
            metrics.samples += 1
            if g["vram_used_mib"] >= 0:
                metrics.peak_vram_used_mib = max(metrics.peak_vram_used_mib, g["vram_used_mib"])
                metrics.min_vram_free_mib = min(metrics.min_vram_free_mib, g["vram_free_mib"])
                metrics.peak_gpu_temp_c = max(metrics.peak_gpu_temp_c, g["gpu_temp_c"])
                metrics.peak_gpu_power_w = max(metrics.peak_gpu_power_w, g["gpu_power_w"])
            metrics.peak_ram_used_gib = max(metrics.peak_ram_used_gib, r["ram_used_gib"])
            metrics.min_ram_avail_gib = min(metrics.min_ram_avail_gib, r["ram_avail_gib"])
            stop_evt.wait(interval_sec)

    th = threading.Thread(target=_poll, daemon=True)
    th.start()
    try:
        yield metrics
    finally:
        stop_evt.set()
        th.join(timeout=2.0)
        metrics.duration_sec = time.perf_counter() - t0
