"""Durable per-video progress and checkpoints shared by independent RQ workers."""

import inspect
import json
import math
import os
import re
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import portalocker

BRANCH_STAGES = {
    kind: tuple(f"{kind}_{step}" for step in ("attributes", "evidence", "index"))
    for kind in ("person", "vehicle")
}
STAGES = ("upload", "prepare", "tracking", "selection", *BRANCH_STAGES["person"], *BRANCH_STAGES["vehicle"], "privacy")
MAIN_STAGES = STAGES[2:-1]
LEGACY_STAGES = {step: f"person_{step}" for step in ("attributes", "evidence", "index")}
DEPENDENCIES = {
    "upload": (), "prepare": ("upload",), "tracking": ("prepare",), "selection": ("tracking",),
    "privacy": ("prepare",),
    **{stage: ("selection" if index == 0 else stages[index - 1],)
       for stages in BRANCH_STAGES.values() for index, stage in enumerate(stages)},
}


def descendants(stage):
    result = set()
    frontier = {stage}
    while frontier:
        frontier = {item for item, parents in DEPENDENCIES.items() if frontier.intersection(parents)} - result
        result.update(frontier)
    return result


def resume_stages(stage):
    stage = LEGACY_STAGES.get(stage, stage)
    return MAIN_STAGES if stage == "main" else (stage, *sorted(descendants(stage)))


def now():
    return datetime.now(UTC).isoformat()


def invoke_progress(function, *args, progress=None, object_type=None, **kwargs):
    """Allow existing integrations/providers that do not expose progress callbacks."""
    parameters = inspect.signature(function).parameters
    if progress is not None and "progress" in parameters:
        kwargs["progress"] = progress
    if object_type is not None and ("object_type" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()
    )):
        kwargs["object_type"] = object_type
    return function(*args, **kwargs)


class ProgressStore:
    def __init__(self, root: Path, asset_id: str):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,100}", asset_id):
            raise ValueError("Invalid progress ID")
        self.directory = Path(root) / "index/search_ui/workspace/progress"
        self.path = self.directory / f"{asset_id}.json"
        self.lock = self.path.with_suffix(".lock")
        self.asset_id = asset_id
        self._last_update = {}

    def _empty(self):
        return {"asset_id": self.asset_id, "revision": 0, "updated_at": now(), "stages": [
            {"id": stage, "status": "pending", "percent": 0, "metrics": {}, "error": None,
             "started_at": None, "finished_at": None, "attempt": 0}
            for stage in STAGES
        ], "checkpoint": {}}

    def read(self):
        if not self.path.exists():
            return self._empty()
        # Windows cannot replace a file while an unlocked reader has it open.
        # Readers and writers use the same lock, including sibling threads.
        with self.lock.open("a+b") as handle:
            portalocker.lock(handle, portalocker.LOCK_EX)
            try:
                return self._read_unlocked()
            finally:
                portalocker.unlock(handle)

    def _read_unlocked(self):
        if not self.path.exists():
            return self._empty()
        data = json.loads(self.path.read_text(encoding="utf-8"))
        existing = {item["id"]: item for item in data["stages"]}
        # Upgrade older sequential jobs without inventing historical measurements.
        if "attributes" in existing:
            checkpoint = data["checkpoint"]
            for kind, stages in BRANCH_STAGES.items():
                entries = [entry for entry in checkpoint.get("attributes", []) if entry.get("object_type", "person") == kind]
                checkpoint.setdefault(f"{kind}_attributes", entries)
                ids = {entry["track_id"] for entry in entries}
                checkpoint.setdefault(f"{kind}_blurred_tracks", [track for track in checkpoint.get("blurred_tracks", []) if track in ids])
                for step, new_id in zip(("attributes", "evidence", "index"), stages, strict=True):
                    previous = existing.get(step)
                    if previous is None:
                        continue
                    converted = {**previous, "id": new_id, "metrics": dict(previous["metrics"])}
                    # Old attribute failures happened in the people-first loop.
                    # The vehicle branch can run from the saved selected crops.
                    if kind == "vehicle" and existing["attributes"]["status"] != "completed":
                        converted.update(status="pending", percent=0, error=None, metrics={}, started_at=None, finished_at=None)
                    else:
                        converted["metrics"].pop("vehicles" if kind == "person" else "persons", None)
                        # Sequential measurements pooled both object types. Reuse
                        # saved per-type counts; leave unknown denominators unset.
                        if step == "attributes" and "attributes" in checkpoint:
                            converted["metrics"].update(processed_objects=len(entries),
                                total_objects=len(entries) if previous["status"] == "completed" else None)
                            if previous["status"] != "completed":
                                converted["percent"] = None
                        if step == "evidence" and "blurred_tracks" in checkpoint:
                            count = len(checkpoint[f"{kind}_blurred_tracks"])
                            converted["metrics"].update(evidence_images=count, processed_objects=count, total_objects=len(entries))
                        if step == "index":
                            converted["metrics"]["indexed_objects"] = previous["metrics"].get("persons" if kind == "person" else "vehicles")
                    existing[new_id] = converted
        defaults = {item["id"]: item for item in self._empty()["stages"]}
        data["stages"] = [existing.get(stage, defaults[stage]) for stage in STAGES]
        return data

    def _mutate(self, transform):
        self.directory.mkdir(parents=True, exist_ok=True, mode=0o770)
        # Bind-mounted data directories can inherit a file-only mode from a
        # host checkout. Restore the directory search bit when possible; a
        # failure here is harmless because the subsequent operation will
        # report the real filesystem error.
        try:
            self.directory.chmod(self.directory.stat().st_mode | 0o700)
        except OSError:
            pass
        with self.lock.open("a+b") as handle:
            portalocker.lock(handle, portalocker.LOCK_EX)
            try:
                data = self._read_unlocked()
                transform(data)
                data["revision"] = data.get("revision", 0) + 1
                data["updated_at"] = now()
                temporary = None
                try:
                    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.directory,
                                                     suffix=".tmp", delete=False) as target:
                        temporary = Path(target.name)
                        json.dump(data, target, ensure_ascii=False)
                        target.flush()
                        try:
                            os.fsync(target.fileno())
                        except OSError:
                            # Some bind-mounted filesystems do not expose
                            # fsync; the lock still protects the write.
                            pass

                    # The progress directory is a bind mount in Docker. On
                    # Docker Desktop/WSL and on some network filesystems a
                    # reader can briefly keep the destination open, making
                    # rename return EACCES even though the lock above is
                    # held. Retry the atomic replacement before falling back
                    # to an in-place write under the same inter-process lock.
                    last_error = None
                    for attempt in range(8):
                        try:
                            temporary.replace(self.path)
                            last_error = None
                            break
                        except PermissionError as exc:
                            last_error = exc
                            if attempt == 7:
                                break
                            time.sleep(0.05 * (attempt + 1))
                    else:  # pragma: no cover - defensive, loop always breaks
                        last_error = None

                    if last_error is not None:
                        # This path is intentionally non-atomic. It is only
                        # used after the atomic operation was rejected by the
                        # mounted filesystem, and all ProgressStore readers
                        # and writers use the same lock file.
                        with self.path.open("w", encoding="utf-8") as target:
                            json.dump(data, target, ensure_ascii=False)
                            target.flush()
                            try:
                                os.fsync(target.fileno())
                            except OSError:
                                pass
                finally:
                    if temporary is not None:
                        try:
                            temporary.unlink(missing_ok=True)
                        except OSError:
                            # A mounted filesystem may briefly retain the
                            # temporary name after replace. It is harmless
                            # runtime debris and must not fail the job.
                            pass
                return data
            finally:
                portalocker.unlock(handle)

    def checkpoint(self, **values):
        return self._mutate(lambda data: data["checkpoint"].update(values))["checkpoint"]

    def completed(self, stage):
        return next(item for item in self.read()["stages"] if item["id"] == stage)["status"] == "completed"

    def update(self, stage, percent=None, metrics=None, *, status="running", force=False):
        if stage not in STAGES:
            raise ValueError("Unknown processing stage")
        if percent is not None and not math.isfinite(percent):
            raise ValueError("Invalid progress percentage")
        if not force and status == "running" and time.monotonic() - self._last_update.get(stage, 0) < 0.75:
            return
        self._last_update[stage] = time.monotonic()

        def change(data):
            item = next(item for item in data["stages"] if item["id"] == stage)
            item.update(status=status, error=None)
            item["percent"] = 100 if status == "completed" else (min(99, max(0, round(percent, 1))) if percent is not None else None)
            if metrics is not None:
                item["metrics"].update(metrics)
            if status == "running" and item["started_at"] is None:
                item["started_at"] = now()
            if status == "completed":
                item["finished_at"] = now()
        self._mutate(change)

    def fail(self, stage, exception):
        # Never expose credentials/authorization headers in a worker error.
        message = re.sub(r"(?i)(authorization[=: ]+)(?:Bearer\s+)?[^\s,;]+", r"\1[redacted]", str(exception))
        message = re.sub(r"(?i)(api[_-]?key|token|password)([=: ]+)[^\s,;]+", r"\1\2[redacted]", message)[:600]

        def change(data):
            item = next(item for item in data["stages"] if item["id"] == stage)
            item.update(status="failed", error={"code": type(exception).__name__, "message": message}, finished_at=now())
            if stage != "privacy":
                data["checkpoint"].pop("main_resume_reserved", None)
            for later in data["stages"]:
                if later["id"] in descendants(stage):
                    later.update(status="blocked", percent=0, error=None)
            if stage in {"upload", "prepare", "tracking", "selection"}:
                for key in ("attributes", "blurred_tracks", "person_attributes", "vehicle_attributes",
                            "person_blurred_tracks", "vehicle_blurred_tracks"):
                    data["checkpoint"].pop(key, None)
        self._mutate(change)

    @contextmanager
    def stage(self, stage, metrics=None):
        def start(data):
            item = next(item for item in data["stages"] if item["id"] == stage)
            item.update(status="running", percent=0, error=None, started_at=now(), finished_at=None, metrics={},
                        attempt=item["attempt"] + 1)
            if metrics is not None:
                item["metrics"].update(metrics)
        self._mutate(start)
        try:
            yield
        except BaseException as exc:
            self.fail(stage, exc)
            raise
        else:
            self.update(stage, 100, status="completed", force=True)

    def reserve_resume(self, stages):
        """Atomically reject double clicks; keep completed upstream checkpoints."""
        def change(data):
            if stages != ("privacy",) and data["checkpoint"].get("main_resume_reserved"):
                raise ValueError("Processing resume is already queued")
            if any(item["status"] == "running" and item["id"] in MAIN_STAGES for item in data["stages"]) and stages != ("privacy",):
                raise ValueError("Processing branch is still running")
            failed = [item for item in data["stages"] if item["id"] in stages and item["status"] == "failed"]
            if not failed:
                raise ValueError("No failed stage to resume")
            for item in failed:
                item.update(status="pending", error=None)
            for item in data["stages"]:
                if item["id"] in stages and item["status"] == "blocked":
                    item.update(status="pending", percent=0)
            if stages != ("privacy",):
                data["checkpoint"]["main_resume_reserved"] = True
        self._mutate(change)

    def reset_main(self):
        def change(data):
            for item in data["stages"]:
                if item["id"] in MAIN_STAGES:
                    item.update(status="pending", percent=0, metrics={}, error=None, started_at=None, finished_at=None)
            for key in ("tracking_root", "attributes", "blurred_tracks", "source_signature", "person_attributes",
                        "vehicle_attributes", "person_blurred_tracks", "vehicle_blurred_tracks"):
                data["checkpoint"].pop(key, None)
        self._mutate(change)

    def reset_branch(self, kind, *, regenerate_selection=False):
        """Clear one completed object branch while preserving tracking and its sibling."""
        if kind not in BRANCH_STAGES:
            raise ValueError("Unknown processing branch")
        stages = set(BRANCH_STAGES[kind])

        def change(data):
            for item in data["stages"]:
                if item["id"] in stages or (regenerate_selection and item["id"] == "selection"):
                    item.update(
                        status="pending",
                        percent=0,
                        metrics={},
                        error=None,
                        started_at=None,
                        finished_at=None,
                    )
            data["checkpoint"].pop(f"{kind}_attributes", None)
            data["checkpoint"].pop(f"{kind}_blurred_tracks", None)

        self._mutate(change)

    def view(self, asset=None):
        if not self.path.exists() and asset is not None:
            data = self._empty()
            # Old assets have no measurements: do not fabricate stage percentages.
            for item in data["stages"]:
                item.update(status="unknown", percent=None)
            return {"asset_id": self.asset_id, "revision": 0, "updated_at": None, "stages": data["stages"], "measured": False}
        data = self.read()
        for item in data["stages"]:
            item["depends_on"] = list(DEPENDENCIES[item["id"]])
            item["branch"] = item["id"].split("_", 1)[0] if "_" in item["id"] else ("privacy" if item["id"] == "privacy" else "shared")
            item["retryable"] = item["id"] != "upload"
            if item["id"] == "prepare" and data["checkpoint"].get("upload_pending"):
                staged = data["checkpoint"].get("staged_path")
                root = self.directory.parents[3].resolve()
                source = (root / staged).resolve() if staged else None
                item["retryable"] = source is not None and source.is_relative_to(root) and source.is_file()
        return {"asset_id": self.asset_id, "revision": data.get("revision", 0), "updated_at": data["updated_at"], "stages": data["stages"], "measured": self.path.exists()}
