"""Container worker entrypoint and a heartbeat health check."""

import argparse
import os
import re
import subprocess
import sys
from datetime import UTC, datetime

from src.runtime import configure_thread_environment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("queue", choices=("tracking", "privacy"))
    parser.add_argument("--health", action="store_true")
    args = parser.parse_args()
    configure_thread_environment()
    from src.config import get_settings

    settings = get_settings()
    raw_host = re.sub(r"[^A-Za-z0-9_.-]", "-", (os.getenv("HOSTNAME") or "local")[:64]).strip("-")
    name = f"{raw_host or 'local'}-{args.queue}"
    if args.health:
        from redis import Redis
        from rq import Worker

        connection = Redis.from_url(settings.redis_url, socket_connect_timeout=3, socket_timeout=3)
        worker = Worker.find_by_key(f"rq:worker:{name}", connection=connection)
        if worker is None or worker.last_heartbeat is None:
            raise SystemExit(1)
        age = datetime.now(UTC) - worker.last_heartbeat.replace(tzinfo=UTC)
        raise SystemExit(0 if age.total_seconds() < 180 else 1)
    if args.queue == "tracking" and not settings.tracking_yolo_model.is_file():
        from ultralytics.utils.downloads import attempt_download_asset

        settings.tracking_yolo_model.parent.mkdir(parents=True, exist_ok=True)
        attempt_download_asset(str(settings.tracking_yolo_model), release="v8.3.0")
        if not settings.tracking_yolo_model.is_file():
            raise FileNotFoundError("Configured YOLO weights are unavailable")
    models = ()
    if settings.tracking_reid_enabled:
        models = ("src.tracking.download_osnet_ain",)
        if settings.tracking_reid_backend == "openvino":
            models += ("src.tracking.export_osnet_openvino",)
    models += ("src.attributes.download_vehicle_color",)
    if args.queue == "privacy":
        # Privacy processing requires all three pinned detectors.  The model
        # files live under the bind-mounted data directory and are intentionally
        # not committed to Git, so provision SCRFD and plate weights when a
        # worker starts on a fresh checkout.  Each downloader is idempotent and
        # verifies an existing file before returning.
        models = ("src.data.download_scrfd", "src.data.download_plate")
    for module in models:
        subprocess.run([sys.executable, "-m", module], check=True)
    if args.queue == "privacy":
        from src.data.head import check_head_model
        check_head_model()
    redis_url = str(settings.redis_url).strip()
    if not redis_url or redis_url.startswith("-"):
        raise ValueError("Invalid redis_url configuration")
    os.execvp("rq", ["rq", "worker", "-u", redis_url, "--name", name,
                     "--serializer", "json", "--with-scheduler", args.queue])


if __name__ == "__main__":
    main()
