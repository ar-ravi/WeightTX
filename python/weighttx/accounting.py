"""Enforce the student-model budget and report resource use."""

from contextlib import contextmanager
from importlib import metadata
import platform
import resource
import subprocess
import sys
import time
import tracemalloc


class BudgetExceededError(RuntimeError):
    pass


class ResourceAccountant:
    stages = ("student_forward_s", "linalg_solve_s", "cow_patch_sync_s",
              "sandbox_exec_s", "frontier_api_s", "lora_backward_s")

    def __init__(self, max_fpe):
        if max_fpe < 0:
            raise ValueError("FPE budget must be nonnegative")
        self.max_fpe = max_fpe
        self.spent = 0
        self.durations = dict.fromkeys(self.stages, 0.0)
        self.start = time.perf_counter()
        self.peak_mlx = 0
        if not tracemalloc.is_tracing():
            tracemalloc.start()
        tracemalloc.reset_peak()
        self._reset_mlx = True

    @property
    def remaining(self):
        return self.max_fpe - self.spent

    def charge(self, examples, backward=False):
        if not isinstance(examples, int) or examples < 0:
            raise ValueError("Examples must be nonnegative integers")
        cost = examples * (3 if backward else 1)
        if cost > self.remaining:
            raise BudgetExceededError(f"Requested {cost} FPE with {self.remaining} remaining")
        self.spent += cost

    @contextmanager
    def time(self, stage):
        if stage not in self.durations:
            raise ValueError(f"Unknown timing stage {stage}")
        started = time.perf_counter()
        try:
            yield
        finally:
            self.durations[stage] += time.perf_counter() - started
            self.poll()

    def poll(self):
        mx = sys.modules.get("mlx.core")
        if mx is not None and hasattr(mx, "get_peak_memory"):
            self.peak_mlx = max(self.peak_mlx, mx.get_peak_memory())
        elif mx is not None and hasattr(mx, "metal") and mx.metal.is_available():
            self.peak_mlx = max(self.peak_mlx, mx.metal.get_peak_memory())

    def reset_device_peak(self):
        mx = sys.modules.get("mlx.core")
        if self._reset_mlx and mx is not None and hasattr(mx, "reset_peak_memory"):
            mx.reset_peak_memory()
            self._reset_mlx = False

    def report(self):
        self.poll()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform != "darwin":
            rss *= 1024
        timings = dict(self.durations, total=time.perf_counter() - self.start)
        timings.update(forward=timings["student_forward_s"], linalg=timings["linalg_solve_s"],
                       cow_sync=timings["cow_patch_sync_s"], api=timings["frontier_api_s"])
        return {
            "peak_mlx_mb": self.peak_mlx / 1e6,
            "peak_rss_mb": rss / 1e6,
            "peak_python_mb": tracemalloc.get_traced_memory()[1] / 1e6,
            "wall_clock_s": timings,
        }


def hardware():
    def sysctl(key, fallback):
        try:
            return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
        except (OSError, subprocess.SubprocessError):
            return fallback

    try:
        mlx_version = metadata.version("mlx")
    except metadata.PackageNotFoundError:
        mlx_version = None
    return {"chip": sysctl("machdep.cpu.brand_string", platform.machine()),
            "ram_gb": round(int(sysctl("hw.memsize", "0")) / 1024**3) or None,
            "os": platform.platform(), "mlx_version": mlx_version}
