"""
VRAM measurement utilities.

WHY THIS FILE EXISTS
--------------------
"How much memory did it use?" has at least three different answers, and papers
and blog posts are frequently sloppy about which one they quote. This project
reports all three, because the gaps between them are themselves interesting.

  1. torch.cuda.max_memory_allocated()
     Peak bytes in *live tensors* that PyTorch handed out. This is the number
     that matches back-of-envelope math (params x 4 bytes, etc). It EXCLUDES the
     CUDA context, cuBLAS workspaces, fragmentation, and memory the caching
     allocator is holding but not currently using.

  2. torch.cuda.max_memory_reserved()
     Peak size of PyTorch's caching allocator pool -- memory PyTorch has taken
     from the driver and will not give back without empty_cache(). Always >=
     allocated. The gap is fragmentation and cached-but-free blocks.

  3. Device-level peak (total - min(free), sampled by a poller thread)
     What the *card* actually had to give up. Includes the CUDA context
     (~250-400 MB on Windows/WDDM before you allocate a single tensor), the
     driver's own overhead, kernel workspaces, and anything else on the GPU.
     This is the number that determines whether you OOM.

On a 4 GB card, (3) minus (1) is a large fraction of your budget. Quoting only
(1) is how people convince themselves something fits when it does not.

WINDOWS / WDDM NOTE
-------------------
Under the WDDM driver model (which is what a laptop RTX 3050 uses when it is
also driving a display), `nvidia-smi` cannot report per-process VRAM -- it prints
"N/A". That is why the device-level number here is computed from
`torch.cuda.mem_get_info()` rather than by parsing nvidia-smi per-process output.
`mem_get_info` returns (free, total) for the whole device, so we record a baseline
before the run and report both the raw peak and the delta over baseline.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, asdict, field

import torch

MB = 1024 * 1024


@dataclass
class MemoryReport:
    """All three views of peak memory, in MB."""

    torch_allocated_peak_mb: float = 0.0
    torch_reserved_peak_mb: float = 0.0
    device_peak_used_mb: float = 0.0
    device_baseline_used_mb: float = 0.0
    device_peak_delta_mb: float = 0.0
    device_total_mb: float = 0.0
    samples: int = 0

    def as_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        return (
            f"torch allocated peak : {self.torch_allocated_peak_mb:8.1f} MB\n"
            f"torch reserved  peak : {self.torch_reserved_peak_mb:8.1f} MB\n"
            f"device peak (total)  : {self.device_peak_used_mb:8.1f} MB "
            f"of {self.device_total_mb:.0f} MB\n"
            f"device baseline      : {self.device_baseline_used_mb:8.1f} MB\n"
            f"device peak - base   : {self.device_peak_delta_mb:8.1f} MB"
        )


class VRAMTracker:
    """Context manager that records peak VRAM three ways.

    Usage:
        with VRAMTracker() as tracker:
            ...training...
        print(tracker.report.summary())

    The poller thread samples device free memory every `interval` seconds. A
    100 ms default is frequent enough to catch the peak of a training step
    without measurably slowing anything down (mem_get_info is a cheap driver
    query, not a synchronising call).
    """

    def __init__(self, device: int = 0, interval: float = 0.1, enabled: bool = True):
        self.device = device
        self.interval = interval
        self.enabled = enabled and torch.cuda.is_available()
        self.report = MemoryReport()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._min_free: int = 0
        self._total: int = 0
        self._samples: int = 0

    def _poll(self) -> None:
        while not self._stop.is_set():
            try:
                free, total = torch.cuda.mem_get_info(self.device)
                self._min_free = min(self._min_free, free)
                self._total = total
                self._samples += 1
            except Exception:
                # A transient driver hiccup should never take down training.
                pass
            self._stop.wait(self.interval)

    def __enter__(self) -> "VRAMTracker":
        if not self.enabled:
            return self

        # Free anything cached from a previous phase so the baseline is honest,
        # then synchronise so we are not measuring mid-flight async work.
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)

        free, total = torch.cuda.mem_get_info(self.device)
        self._min_free = free
        self._total = total
        self.report.device_baseline_used_mb = (total - free) / MB
        self.report.device_total_mb = total / MB

        self._stop.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self.enabled:
            return False

        # Synchronise BEFORE stopping the poller, so any queued kernels that are
        # still holding memory get a chance to be sampled.
        try:
            torch.cuda.synchronize(self.device)
        except Exception:
            pass

        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

        # Take one final direct sample -- guards against the peak landing between
        # poller ticks right at the end of the run.
        try:
            free, total = torch.cuda.mem_get_info(self.device)
            self._min_free = min(self._min_free, free)
            self._total = total
        except Exception:
            pass

        self.report.torch_allocated_peak_mb = (
            torch.cuda.max_memory_allocated(self.device) / MB
        )
        self.report.torch_reserved_peak_mb = (
            torch.cuda.max_memory_reserved(self.device) / MB
        )
        self.report.device_peak_used_mb = (self._total - self._min_free) / MB
        self.report.device_total_mb = self._total / MB
        self.report.device_peak_delta_mb = (
            self.report.device_peak_used_mb - self.report.device_baseline_used_mb
        )
        self.report.samples = self._samples

        # Returning False lets any exception (e.g. OOM) propagate -- we want the
        # caller to see it, we just wanted the memory numbers recorded first.
        return False


def device_info() -> dict:
    """Static facts about the GPU, recorded alongside every result."""
    if not torch.cuda.is_available():
        return {"cuda_available": False}

    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    return {
        "cuda_available": True,
        "name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "total_vram_mb": round(total / MB, 1),
        "free_vram_mb_at_startup": round(free / MB, 1),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        # bf16 needs SM 8.0+. Ampere (SM 8.6 on the 3050) qualifies, which is why
        # this project can use bf16 and skip GradScaler entirely.
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }


def format_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"
