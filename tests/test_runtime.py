"""Container-aware resource balancing must preserve explicit performance overrides."""

import pytest

from src.config import Settings
from src.runtime import resource_budget


def test_small_host_uses_small_batches_and_leaves_foreground_capacity():
    budget = resource_budget(cpus=2, memory_bytes=4 * 1024**3)
    assert budget.inference_threads == budget.privacy_threads == budget.ffmpeg_threads == 1
    assert budget.reid_batch_size == 8 and budget.search_workers == 1 and budget.outstanding_jobs == 2


def test_larger_host_scales_without_using_all_cores():
    budget = resource_budget(cpus=8, memory_bytes=16 * 1024**3)
    assert budget.inference_threads == 2 and budget.reid_batch_size == 32
    assert budget.search_workers == 2


def test_automatic_settings_cap_oversubscribed_threads(monkeypatch):
    import src.runtime

    monkeypatch.setattr(src.runtime, "resource_budget", lambda *_: resource_budget(cpus=2, memory_bytes=4 * 1024**3))
    settings = Settings(_env_file=None, resource_mode="auto", tracking_threads=16, ffmpeg_threads=8)
    assert settings.tracking_threads == settings.ffmpeg_threads == 1
    assert settings.tracking_reid_batch_size == 8


def test_performance_mode_preserves_operator_override():
    settings = Settings(_env_file=None, resource_mode="performance", tracking_threads=4, tracking_reid_batch_size=64)
    assert settings.tracking_threads == 4 and settings.tracking_reid_batch_size == 64


def test_api_startup_keeps_inference_libraries_unloaded():
    import subprocess
    import sys

    result = subprocess.run([sys.executable, "-c",
        "import src.main, sys; assert not any(name in sys.modules for name in ('torch','sentence_transformers','cv2','onnxruntime'))"],
        capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("enabled,backend,queue,expected", [
    (False, "openvino", "tracking", ["src.attributes.download_vehicle_color"]),
    (True, "openvino", "tracking", ["src.tracking.download_osnet_ain", "src.tracking.export_osnet_openvino",
                                      "src.attributes.download_vehicle_color"]),
    (True, "pytorch", "tracking", ["src.tracking.download_osnet_ain", "src.attributes.download_vehicle_color"]),
    (False, "openvino", "privacy", ["src.data.download_scrfd", "src.data.download_plate"]),
])
def test_worker_prepares_only_enabled_models(tmp_path, monkeypatch, enabled, backend, queue, expected):
    from src import config, worker
    from src.data import head

    weights = tmp_path / "yolo.pt"
    if queue == "tracking":
        weights.touch()
    settings = Settings(_env_file=None, tracking_yolo_model=weights,
                        tracking_reid_enabled=enabled, tracking_reid_backend=backend)
    monkeypatch.setattr(config, "get_settings", lambda: settings)
    monkeypatch.setattr(worker.sys, "argv", ["worker", queue])
    modules = []
    monkeypatch.setattr(worker.subprocess, "run", lambda command, **kwargs: modules.append(command[-1]))
    monkeypatch.setattr(head, "check_head_model", lambda: modules.append("head model checked"))

    def launch(*args):
        raise RuntimeError("worker launched")

    monkeypatch.setattr(worker.os, "execvp", launch)
    with pytest.raises(RuntimeError, match="worker launched"):
        worker.main()
    assert modules == expected + (["head model checked"] if queue == "privacy" else [])
