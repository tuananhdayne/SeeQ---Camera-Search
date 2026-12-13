"""Small, dependency-free resource budgets that respect container limits."""

import math
import os
from dataclasses import asdict, dataclass
from pathlib import Path


def _read(path):
    try:
        return Path(path).read_text().strip()
    except (OSError, ValueError):
        return ""


def available_cpus():
    count = float(os.cpu_count() or 1)
    if hasattr(os, "sched_getaffinity"):
        count = min(count, len(os.sched_getaffinity(0)))
    quota = _read("/sys/fs/cgroup/cpu.max").split()
    if len(quota) == 2 and quota[0] != "max":
        count = min(count, int(quota[0]) / max(int(quota[1]), 1))
    else:
        limit = _read("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period = _read("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if limit and period and int(limit) > 0:
            count = min(count, int(limit) / max(int(period), 1))
    return max(1, math.floor(count))


def available_memory():
    limits = []
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        raw = _read(path)
        if raw.isdigit() and 0 < int(raw) < 2**60:
            limits.append(int(raw))
    try:
        limits.append(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        if os.name == "nt":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                    *[(name, ctypes.c_ulonglong) for name in ("physical", "available", "pagefile", "available_pagefile",
                                                             "virtual", "available_virtual", "extended")]]

            state = MemoryStatus()
            state.length = ctypes.sizeof(state)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
                limits.append(state.physical)
    return min(limits) if limits else 4 * 1024**3


@dataclass(frozen=True)
class ResourceBudget:
    cpus: int
    memory_mb: int
    inference_threads: int
    privacy_threads: int
    ffmpeg_threads: int
    reid_batch_size: int
    search_workers: int
    outstanding_jobs: int


def resource_budget(mode="auto", *, cpus=None, memory_bytes=None):
    cpus = available_cpus() if cpus is None else max(1, int(cpus))
    memory = available_memory() if memory_bytes is None else max(1, int(memory_bytes))
    weak = cpus <= 2 or memory <= 4 * 1024**3 or mode == "conservative"
    threads = 1 if weak else min(4 if mode == "performance" else 2, max(1, cpus // 2))
    return ResourceBudget(cpus, memory // 1024**2, threads, 1, threads,
                          8 if weak else 16 if memory < 12 * 1024**3 else 32,
                          1 if weak else 2, 2 if weak else 3)


def configure_thread_environment():
    budget = resource_budget(os.getenv("RESOURCE_MODE", "auto"))
    # Apply before NumPy/Torch/ONNX imports. Explicit operator settings win.
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, str(budget.inference_threads))
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    return budget


if __name__ == "__main__":
    import json

    print(json.dumps(asdict(configure_thread_environment())))
