from __future__ import annotations

import csv
import json
import subprocess
import threading
import time
from pathlib import Path


class GpuSampler:
    """Process-wide sampled GPU/host telemetry. Peaks are sampled, not exact."""

    def __init__(self, path: Path, interval: float = 1.0):
        self.path, self.interval = path, interval
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=3)

    def _run(self):
        import psutil
        with self.path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["time", "gpu_memory_mib", "gpu_util_percent", "cpu_percent", "ram_used_mib"])
            writer.writeheader()
            while not self.stop_event.is_set():
                try:
                    query = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                                           capture_output=True, text=True, timeout=3, check=True)
                    mem, util = [float(x.strip()) for x in query.stdout.splitlines()[0].split(",")]
                except (OSError, subprocess.SubprocessError, ValueError, IndexError):
                    mem = util = None
                writer.writerow({"time": time.time(), "gpu_memory_mib": mem, "gpu_util_percent": util,
                                 "cpu_percent": psutil.cpu_percent(), "ram_used_mib": round(psutil.virtual_memory().used / 2**20, 1)})
                f.flush()
                self.stop_event.wait(self.interval)


def make_callback(path: Path, warmup_steps: int):
    from transformers import TrainerCallback
    import torch

    class MetricsCallback(TrainerCallback):
        def __init__(self):
            self.started = None
            self.last_end = None
            self.logged = {}

        def on_step_begin(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self.started = time.perf_counter()
            return control

        def on_step_end(self, args, state, control, **kwargs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            elapsed = time.perf_counter() - self.started if self.started is not None else None
            row = {"step": state.global_step, "wall_step_s": elapsed, "warmup": state.global_step <= warmup_steps,
                   "torch_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1) if torch.cuda.is_available() else None,
                   "torch_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1) if torch.cuda.is_available() else None}
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, allow_nan=False) + "\n")
            self.last_end = state.global_step
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs:
                with path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"step": state.global_step, "trl": logs}, allow_nan=False, default=str) + "\n")
            return control

    return MetricsCallback()

