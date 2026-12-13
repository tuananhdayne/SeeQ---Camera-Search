"""Run real upload, processing, Qdrant and question APIs; export evidence/timing CSVs.

Example: python scripts/evaluate_video_pipeline.py --video data/raw/test_car/testcar.mp4
The run owns a separate data directory and never rewrites the existing workspace.
"""

import argparse
import asyncio
import csv
import functools
import json
import logging
import os
import secrets
import sys
import threading
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


class Measurements:
    def __init__(self):
        self.start = time.perf_counter()
        self.events = []
        self.lock = threading.Lock()

    def record(self, stage, started, status="ok", detail=""):
        event = {"stage": stage, "start_seconds": started - self.start,
                 "end_seconds": time.perf_counter() - self.start,
                 "duration_seconds": time.perf_counter() - started, "status": status, "detail": detail}
        with self.lock:
            self.events.append(event)

    def wrap(self, owner, name, stage):
        original = getattr(owner, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            started, status = time.perf_counter(), "ok"
            try:
                return original(*args, **kwargs)
            except BaseException:
                status = "error"
                raise
            finally:
                self.record(stage, started, status)

        @functools.wraps(original)
        async def async_measured(*args, **kwargs):
            started, status = time.perf_counter(), "ok"
            try:
                return await original(*args, **kwargs)
            except BaseException:
                status = "error"
                raise
            finally:
                self.record(stage, started, status)

        setattr(owner, name, async_measured if asyncio.iscoroutinefunction(original) else measured)

    def totals(self):
        return {stage: sum(event["duration_seconds"] for event in self.events if event["stage"] == stage)
                for stage in sorted({event["stage"] for event in self.events})}


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


async def evaluate(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    data_root = output / "run_data"
    if data_root.exists() and not args.resume:
        raise ValueError("Output already contains run_data; choose a new output directory")
    if args.resume and not (output / "summary.json").is_file():
        raise ValueError("Resume requires a completed processing run with summary.json")
    # Isolation is configuration only: all detectors, providers and APIs remain real.
    os.environ.update(SEARCH_DATA_ROOT=str(data_root), QDRANT_PATH=str(data_root / "index/qdrant"),
                      QDRANT_URL="", JOB_BACKEND="local", APP_ENV="development")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.FileHandler(output / "pipeline.log", encoding="utf-8"), logging.StreamHandler()])
    print("Initializing real pipeline dependencies...", flush=True)
    import cv2
    import httpx

    from src.agents.nodes import example_node
    from src.attributes import vehicle_color
    from src.config import get_settings
    from src.main import app
    from src.services import qdrant_service
    from src.services.access_control import AccessStore
    from src.services.search import auto_ingest_service, workspace_import, workspace_processing
    from src.tracking import YOLOv8_ByteTrack_v3, select_frames_v3

    get_settings.cache_clear()
    settings = get_settings()
    measure = Measurements()
    previous_summary = None
    if args.resume:
        previous_summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        with (output / "stage_timings.csv").open(encoding="utf-8-sig", newline="") as handle:
            for event in csv.DictReader(handle):
                for field in ("start_seconds", "end_seconds", "duration_seconds"):
                    event[field] = float(event[field])
                measure.events.append(event)
        measure.start -= max(event["end_seconds"] for event in measure.events)
    for owner, function, stage in (
        (workspace_import, "stream_upload", "upload_stream"),
        (workspace_import, "probe_media", "media_probe"),
        (workspace_import, "prepare_media", "video_normalization"),
        (workspace_import, "prepare_uploaded_asset", "upload_prepare_total"),
        (YOLOv8_ByteTrack_v3, "run_tracking", "yolo_tracking"),
        (select_frames_v3, "select_run", "crop_selection"),
        (auto_ingest_service, "_call_vlm", "person_vlm"),
        (auto_ingest_service, "classify_vehicle", "vehicle_color_total"),
        (vehicle_color, "get_classifier", "vehicle_color_model_acquisition"),
        (vehicle_color, "normalize_vehicle", "vehicle_description_and_validation"),
        (vehicle_color.VehicleColorClassifier, "predict", "vehicle_color_inference"),
        (qdrant_service.QdrantHybridSearchService, "replace_video_tracks", "qdrant_index"),
        (workspace_processing, "_process_privacy_asset", "privacy_video"),
        (auto_ingest_service, "_process_asset", "analysis_total"),
        (example_node, "_format_fallback_response", "agent_fallback_response"),
    ):
        measure.wrap(owner, function, stage)
    capture = cv2.VideoCapture(str(args.video.resolve()))
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    width, height = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    capture.release()
    user_password = secrets.token_urlsafe(24)
    user_email = f"benchmark-{secrets.token_hex(4)}@local.test"
    AccessStore(data_root).create_user(user_email, "Video Benchmark", user_password, "admin")
    query_rows, failures, body, frame_references = [], [], {}, {}
    upload_start = None
    transport = httpx.ASGITransport(app=app)

    async def request(client, method, url, **kwargs):
        for attempt in range(10):
            response = await client.request(method, url, **kwargs)
            if response.status_code != 409 or response.json().get("detail") != "version_conflict":
                break
            catalog_response = await client.get("/api/v1/workspace/catalog")
            catalog_response.raise_for_status()
            payload = kwargs.get("json", {})
            version_field = "expected_version" if "expected_version" in payload else "workspace_version"
            if version_field not in payload:
                break
            kwargs["json"] = {**payload, version_field: catalog_response.json()["version"]}
        if response.status_code >= 400:
            raise RuntimeError(f"{method} {url}: HTTP {response.status_code}: {response.text[:250]}")
        return response.json()

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://benchmark.local", timeout=180) as client:
            session = await request(client, "POST", "/api/v1/auth/login", json={
                "email": user_email, "password": user_password, "role": "admin"})
            client.headers["X-CSRF-Token"] = session["csrf_token"]
            upload_start = time.perf_counter()

            async def chunks():
                with args.video.open("rb") as handle:
                    while chunk := handle.read(1024 * 1024):
                        yield chunk

            if args.resume:
                body = await request(client, "GET", "/api/v1/workspace/catalog")
                asset_id = next(asset["asset_id"] for asset in body["assets"] if asset["title"] == args.video.name)
                camera_id = next(camera["camera_id"] for camera in body["cameras"] if asset_id in camera["asset_ids"])
            else:
                body = await request(client, "POST", "/api/v1/workspace/assets", params={"filename": args.video.name},
                                     content=chunks(), headers={"Content-Type": "application/octet-stream"})
                measure.record("upload_api_total", upload_start)
                asset_id = body["imported_asset_id"]
                # Assign while processing; source IDs remain stable if tracking already started.
                body = await request(client, "POST", "/api/v1/workspace/cameras", json={
                    "name": "Test car 30s", "expected_version": body["version"], "asset_ids": [asset_id]})
                camera_id = body["cameras"][0]["camera_id"]
            deadline = time.monotonic() + args.processing_timeout
            while time.monotonic() < deadline:
                body = await request(client, "GET", "/api/v1/workspace/catalog")
                asset = next(asset for asset in body["assets"] if asset["asset_id"] == asset_id)
                if asset["processing_status"] == "failed":
                    raise RuntimeError(f"Video ingestion failed: {asset['processing_error']}")
                if asset["processing_status"] == "indexed_mock":
                    break
                await asyncio.sleep(1)
            else:
                raise TimeoutError("Video processing did not complete before the configured deadline")
            if not args.resume:
                measure.record("upload_to_index_ready", upload_start)
            (output / "catalog.json").write_text(json.dumps(body, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"Indexed asset {asset_id}; running questions", flush=True)
            question_specs = json.loads(args.questions.read_text(encoding="utf-8")) if args.questions else [
                {"question": "Tìm ô tô", "class": "car", "color": None},
                *[{"question": f"Tìm ô tô màu {label}", "class": "car", "color": name} for name, label in (
                    ("white", "trắng"), ("gray", "xám"), ("yellow", "vàng"), ("red", "đỏ"),
                    ("green", "xanh lá"), ("blue", "xanh dương"), ("black", "đen"))],
                {"question": "Tìm xe tải", "class": "truck", "color": None},
                {"question": "Tìm xe buýt", "class": "bus", "color": None},
                {"question": "Tìm xe máy", "class": "motorcycle", "color": None},
                {"question": "Tìm xe đạp", "class": "bicycle", "color": None},
            ]
            for index, spec in enumerate(question_specs, 1):
                question = spec["question"]
                for endpoint in (["workspace_query", "agent_chat"] if args.agent else ["workspace_query"]):
                    started = time.perf_counter()
                    fallback_before = sum(event["stage"] == "agent_fallback_response" for event in measure.events)
                    try:
                        if endpoint == "workspace_query":
                            catalog = await request(client, "GET", "/api/v1/workspace/catalog")
                            result = await request(client, "POST", "/api/v1/workspace/query", json={
                                "text": question, "scope": {"camera_ids": [camera_id], "video_ids": None, "time_range": None},
                                "workspace_version": catalog["version"], "limit": 50})
                            answer = json.dumps(result, ensure_ascii=False)
                        else:
                            result = await request(client, "POST", "/api/v1/chat", json={
                                "message": question, "camera_ids": [camera_id]})
                            answer = result.get("response", "")
                        matches = result.get("matches") or []
                        evidence_paths, track_ids = [], []
                        for match in matches:
                            record = match["record"]
                            track_ids.append(record["track_id"])
                            if record.get("object_class") != spec["class"]:
                                failures.append(f"{endpoint}: {question}: wrong class {record.get('object_class')}")
                            supported = record.get("vehicle_attributes", {}).get("color", {})
                            if spec["color"] and spec["color"] not in (supported.get("value") or []):
                                failures.append(f"{endpoint}: {question}: wrong/unknown color")
                            support_ids = set(supported.get("evidence_ids", [])) if spec["color"] else None
                            for evidence in record.get("evidence", []):
                                if support_ids is not None and evidence["sample_id"] not in support_ids:
                                    continue
                                image_path = (data_root / evidence["image_path"]).resolve()
                                if not image_path.is_relative_to(data_root.resolve()) or not image_path.is_file():
                                    failures.append(f"Missing/unsafe evidence: {image_path}")
                                    continue
                                evidence_paths.append(str(image_path))
                                frame_references[str(image_path)] = {
                                    "track_id": record["track_id"], "sample_id": evidence["sample_id"],
                                    "time_ms": evidence["time_ms"], "bbox": evidence["bbox_xyxy"],
                                }
                        status = result.get("status", "ok")
                    except Exception as exc:
                        answer, evidence_paths, track_ids, status = f"ERROR: {type(exc).__name__}: {exc}", [], [], "error"
                        failures.append(f"{endpoint}: {question}: {answer}")
                        result = {"error": answer}
                    duration = time.perf_counter() - started
                    (output / f"query_{index:02d}_{endpoint}.json").write_text(
                        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
                    query_rows.append({"cau_hoi_nguoi_dung": question, "ket_qua_model_tra_loi": answer,
                                       "duong_dan_frame_dan_chung": json.dumps(list(dict.fromkeys(evidence_paths)), ensure_ascii=False),
                                       "endpoint": endpoint, "track_ids": json.dumps(track_ids),
                                       "nguon_tra_loi": "structured_query" if endpoint == "workspace_query" else "guardrail" if result.get("guardrail_blocked") else (
                                           "fallback_template" if sum(event["stage"] == "agent_fallback_response"
                                                                      for event in measure.events) > fallback_before else "llm"),
                                       "so_ket_qua": len(track_ids), "trang_thai": status,
                                       "thoi_gian_truy_van_giay": round(duration, 6)})
                    print(f"{endpoint}: {question}: {len(track_ids)} matches, {duration:.3f}s", flush=True)
                    # Preserve answers even if a later provider/job fails.
                    write_csv(output / "report.csv", query_rows, list(query_rows[0]))
            privacy_deadline = time.monotonic() + args.privacy_timeout
            while time.monotonic() < privacy_deadline:
                body = await request(client, "GET", "/api/v1/workspace/catalog")
                asset = next(asset for asset in body["assets"] if asset["asset_id"] == asset_id)
                if asset.get("privacy_status") in {"ready", "failed"}:
                    break
                await asyncio.sleep(1)
            if asset.get("privacy_status") != "ready":
                failures.append(f"Privacy status: {asset.get('privacy_status')}: {asset.get('privacy_error')}")
            else:
                response = await client.get(f"/api/v1/workspace/assets/{asset_id}/media")
                if response.status_code != 200 or not response.content:
                    failures.append("Privacy playback API failed")
    attributes = json.loads((data_root / "attributes/workspace_attributes.auto.json").read_text(encoding="utf-8"))
    for record in attributes:
        if record.get("color_inference", {}).get("status") == "failed":
            failures.append(f"Color inference failed: {record['track_id']}")
    # Export full source frames with the target box, as well as the actual model crops.
    import hashlib
    full_frame_paths = {}
    evidence_directory = output / "evidence_frames"
    evidence_directory.mkdir(exist_ok=True)
    capture = cv2.VideoCapture(str(args.video.resolve()))
    try:
        for crop_path, reference in frame_references.items():
            filename = hashlib.sha256(crop_path.encode("utf-8")).hexdigest()[:20] + ".jpg"
            destination = evidence_directory / filename
            capture.set(cv2.CAP_PROP_POS_MSEC, reference["time_ms"])
            ok, frame = capture.read()
            if not ok:
                failures.append(f"Could not extract full frame at {reference['time_ms']} ms")
                continue
            if reference["bbox"]:
                x1, y1, x2, y2 = map(int, reference["bbox"])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            if not cv2.imwrite(str(destination), frame):
                failures.append(f"Could not write full frame: {destination}")
                continue
            full_frame_paths[crop_path] = str(destination.resolve())
    finally:
        capture.release()
    totals = measure.totals()
    descriptions = [event["end_seconds"] for event in measure.events
                    if event["stage"] in {"person_vlm", "vehicle_color_total"}]
    upload_offset = upload_start - measure.start
    upload_to_description = (previous_summary["upload_to_description_seconds"] if args.resume
                             else max(descriptions) - upload_offset if descriptions else None)
    timing_columns = {f"thoi_gian_{stage}_giay": round(totals.get(stage, 0), 6) for stage in (
        "upload_stream", "media_probe", "video_normalization", "upload_api_total", "yolo_tracking", "crop_selection",
        "vehicle_color_model_acquisition", "vehicle_color_inference", "vehicle_color_total",
        "vehicle_description_and_validation", "person_vlm", "qdrant_index", "privacy_video", "upload_to_index_ready")}
    timing_columns["thoi_gian_upload_den_mo_ta_giay"] = round(upload_to_description, 6) if upload_to_description else ""
    for row in query_rows:
        row.update(timing_columns)
        row["duong_dan_frame_toan_canh"] = json.dumps([
            full_frame_paths[path] for path in json.loads(row["duong_dan_frame_dan_chung"])
            if path in full_frame_paths
        ], ensure_ascii=False)
    write_csv(output / "report.csv", query_rows, list(query_rows[0]))
    write_csv(output / "stage_timings.csv", measure.events,
              ["stage", "start_seconds", "end_seconds", "duration_seconds", "status", "detail"])
    indexed_payloads = qdrant_service.get_qdrant_service().read_source_tracks(
        {(record["camera_id"], record["video_id"]) for record in attributes}
    )
    summary = {
        "video": str(args.video.resolve()), "duration_seconds": frame_count / fps if fps else None,
        "resolution": [width, height], "fps": fps, "frame_count": frame_count,
        "transport": "HTTP ASGI in-process with real login, upload, workers, providers and Qdrant",
        "network_upload_latency_included": False,
        "timing_note": "Nested stages overlap; privacy runs concurrently. Do not sum every timing column.",
        "color_model": vehicle_color.MODEL_NAME, "person_vlm_model": settings.vlm_model,
        "classes": dict(Counter(row["object_class"] for row in attributes)),
        "vehicle_color_statuses": dict(Counter(row.get("color_inference", {}).get("status", "not_vehicle") for row in attributes)),
        "attribute_records": len(attributes), "indexed_tracks": len(indexed_payloads),
        "indexed_classes": dict(Counter(record.get("object_class", "person") for record in indexed_payloads)),
        "query_rows": len(query_rows), "failures": failures,
        "stage_seconds": totals, "upload_to_description_seconds": upload_to_description,
        "color_accuracy": "Not measured: no human-labelled ground truth provided",
        "privacy_status": asset.get("privacy_status"),
        "query_only_resume": args.resume,
        "response_sources": dict(Counter(row["nguon_tra_loi"] for row in query_rows)),
    }
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    qdrant_service.get_qdrant_service().client.close()
    return 1 if failures else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    stamp = datetime.now(timezone(timedelta(hours=7))).strftime("%Y%m%d_%H%M%S")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "benchmarks" / f"test_car_{stamp}")
    parser.add_argument("--questions", type=Path, help="JSON list of question/class/color objects")
    parser.add_argument("--agent", action="store_true", help="Also collect real AI Agent /chat responses")
    parser.add_argument("--resume", action="store_true", help="Repeat queries on a completed run, preserving measured processing stages")
    parser.add_argument("--processing-timeout", type=int, default=1800)
    parser.add_argument("--privacy-timeout", type=int, default=900)
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error(f"Video does not exist: {args.video}")
    raise SystemExit(asyncio.run(evaluate(args)))


if __name__ == "__main__":
    main()
