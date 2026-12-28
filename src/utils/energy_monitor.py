from __future__ import annotations

import atexit
import subprocess
import threading
import time


class WindowsRaplReader:
    """Zero-overhead reader for Windows EMI cumulative CPU package energy (pWh -> Wh)."""

    def __init__(self, instance: str = "RAPL_Package0_PKG") -> None:
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self.available = False
        self.pid: int | None = None
        self.scale_to_wh = 1e-12  # Windows Energy Meter \Energy is in picowatt-hours (pWh)

        ps_script = (
            "$ErrorActionPreference='Stop'; "
            f"$pc=New-Object System.Diagnostics.PerformanceCounter('Energy Meter','Energy','{instance}'); "
            "$s=$pc.NextSample(); "
            "[Console]::Out.WriteLine('READY ' + $pc.CounterType.ToString() + ' ' + $s.RawValue.ToString()); "
            "[Console]::Out.Flush(); "
            "while(($line=[Console]::In.ReadLine()) -ne $null){ "
            "if($line -eq 'QUIT'){break}; "
            "[Console]::Out.WriteLine($pc.NextSample().RawValue.ToString()); "
            "[Console]::Out.Flush() }"
        )
        try:
            self._proc = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            ready = self._proc.stdout.readline().strip()
            if ready.startswith("READY "):
                self.available = True
                self.pid = self._proc.pid
                atexit.register(self.close)
            else:
                self.close()
        except Exception:
            self.close()

    def read_wh(self) -> float | None:
        if not self.available or self._proc is None:
            return None
        with self._lock:
            try:
                self._proc.stdin.write("READ\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline().strip()
                if not line:
                    return None
                return int(line) * self.scale_to_wh
            except Exception:
                return None

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None:
                    self._proc.stdin.write("QUIT\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            self._proc = None
        self.available = False
        self.pid = None


_NVML_CACHE: tuple | None = None
_RAPL_CACHE: WindowsRaplReader | None = None


def get_nvml():
    """Lazy-init NVML once in the main process; returns (pynvml, handle) or (None, None)."""
    global _NVML_CACHE
    if _NVML_CACHE is not None:
        return _NVML_CACHE
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        _ = pynvml.nvmlDeviceGetPowerUsage(handle)
        atexit.register(pynvml.nvmlShutdown)
        _NVML_CACHE = (pynvml, handle)
    except Exception:
        _NVML_CACHE = (None, None)
    return _NVML_CACHE


def get_rapl() -> WindowsRaplReader:
    """Lazy-init persistent Windows EMI RAPL reader once in the main process."""
    global _RAPL_CACHE
    if _RAPL_CACHE is None:
        _RAPL_CACHE = WindowsRaplReader()
    return _RAPL_CACHE


class EnergySampler:
    """Samples GPU power via NVML (50 Hz) and reads hardware CPU package Wh via Windows RAPL."""

    def __init__(self) -> None:
        self._pynvml, self._nvml_handle = get_nvml()
        self._rapl = get_rapl()
        self._gpu_acc_j = 0.0
        self._last_t: float | None = None
        self._last_p: float | None = None
        self._cpu_wh_start: float | None = None
        self.gpu_wh = 0.0
        self.cpu_wh = 0.0
        self.total_wh = 0.0

    @property
    def excluded_pids(self) -> set[int]:
        return {self._rapl.pid} if self._rapl.pid is not None else set()

    def _read_gpu_w(self) -> float | None:
        if self._nvml_handle is None:
            return None
        try:
            return self._pynvml.nvmlDeviceGetPowerUsage(self._nvml_handle) / 1000.0
        except Exception:
            return None

    def sample_gpu(self) -> None:
        p = self._read_gpu_w()
        if p is None:
            return
        t = time.perf_counter()
        if self._last_p is not None and self._last_t is not None:
            dt = t - self._last_t
            if dt > 0.0:
                self._gpu_acc_j += 0.5 * (self._last_p + p) * dt
        self._last_p = p
        self._last_t = t

    def start(self) -> None:
        self._gpu_acc_j = 0.0
        self._last_t = None
        self._last_p = None
        self.gpu_wh = 0.0
        self.cpu_wh = 0.0
        self.total_wh = 0.0
        self._cpu_wh_start = self._rapl.read_wh()
        self.sample_gpu()

    def stop(self) -> None:
        self.sample_gpu()
        cpu_end = self._rapl.read_wh()
        self.gpu_wh = self._gpu_acc_j / 3600.0
        if self._cpu_wh_start is not None and cpu_end is not None and cpu_end >= self._cpu_wh_start:
            self.cpu_wh = cpu_end - self._cpu_wh_start
        else:
            self.cpu_wh = 0.0
        self.total_wh = self.gpu_wh + self.cpu_wh