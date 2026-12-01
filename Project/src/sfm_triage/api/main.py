"""FastAPI application for asynchronous SFM-Triage jobs."""
from __future__ import annotations

import json
import logging
import shutil
import sqlite3
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from ..imageio import EXTS, Image, load_images
from ..recon import load_cloud
from .config import settings
from .systems import AGENT_MODES, RECON_CACHE_DIR, SYSTEMS, SYSTEMS_INFO, SystemRunner, make_demo_agent_runner

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

MAX_TOTAL_BYTES = 200 * 1024 * 1024
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
STEP_DEFINITIONS = [
    ("validate", "Checking uploads"),
    ("quality", "Quick quality checks"),
    ("router", "Deciding next step"),
    ("reconstruction", "3D reconstruction"),
    ("diagnose", "Writing diagnosis"),
]
JobState = dict[str, Any]
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEMO_ROOT = PROJECT_ROOT / "demo"
DEMO_RECON_CACHE = "demo/cache/recon"
THUMB_SIDE = 320

app = FastAPI(title="SFM-Triage API")
# Any page on this computer may call the API, whatever its port or spelling of "localhost": Vite moves to
# 5174 when 5173 is busy, and uvicorn prints 127.0.0.1:8000, which is a different origin from localhost:8000.
LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_cors_origins,
    allow_origin_regex=LOCAL_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

jobs: dict[str, JobState] = {}
jobs_lock = threading.Lock()
executor = ThreadPoolExecutor(max_workers=4)
cleanup_timers: dict[str, threading.Timer] = {}


def _error(message: str, status_code: int) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"error": message})


@app.exception_handler(RequestValidationError)
async def request_validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
    message = str(exc.errors()[0].get("msg", "Invalid request")) if exc.errors() else "Invalid request"
    return _error(message, 400)


@app.get("/api/health")
def health() -> dict[str, bool]:
    return {"ok": True}


@app.get("/api/systems")
def list_systems() -> list[dict[str, Any]]:
    return SYSTEMS_INFO


def _read_demo_manifest() -> tuple[Optional[list[dict[str, Any]]], Optional[JSONResponse]]:
    manifest_path = DEMO_ROOT / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None, _error("Demo manifest not found.", 404)
    except (OSError, json.JSONDecodeError):
        logger.exception("Could not read the demo manifest")
        return None, _error("Could not read the demo manifest.", 500)

    if not isinstance(manifest, list) or any(
        not isinstance(entry, dict)
        or any(not isinstance(entry.get(field), str) or not entry[field] for field in ("id", "title", "folder"))
        for entry in manifest
    ):
        return None, _error("Demo manifest must be a list of entries with id, title, and folder.", 500)
    return manifest, None


def _demo_folder(entry: dict[str, Any]) -> Path | JSONResponse:
    relative = Path(entry["folder"])
    if relative.is_absolute() or not relative.parts:
        return _error("Demo folder must be a relative path under demo/.", 500)

    candidate = (
        PROJECT_ROOT / relative
        if relative.parts[0].lower() == DEMO_ROOT.name.lower()
        else DEMO_ROOT / relative
    )
    demo_root = DEMO_ROOT.resolve()
    candidate = candidate.resolve()
    try:
        candidate.relative_to(demo_root)
    except ValueError:
        return _error("Demo folder must be under demo/.", 500)
    if not candidate.is_dir():
        return _error("Demo image folder not found.", 404)
    return candidate


@app.get("/api/demos", response_model=None)
def list_demos() -> list[dict[str, Any]] | JSONResponse:
    manifest, error = _read_demo_manifest()
    return error if error is not None else manifest or []


# ---------------- optional Gaussian splat preview for demo sets (prototype, not evaluated) ----------------
SPLAT_EXTENSIONS = (".spz", ".ply")      # compressed first


def _splat_files(demo_id: str) -> tuple[Optional[Path], Optional[dict[str, Any]]]:
    """The splat file and its display transform for a demo set, if `splat/train_splat.py` made them."""
    folder = DEMO_ROOT / "splats"
    path = next((folder / f"{demo_id}{ext}" for ext in SPLAT_EXTENSIONS if (folder / f"{demo_id}{ext}").is_file()), None)
    transform = None
    try:
        data = json.loads((folder / f"{demo_id}.json").read_text(encoding="utf-8"))
        if (isinstance(data.get("scale"), (int, float)) and len(data.get("centre", [])) == 3
                and len(data.get("rotation", [])) == 3):
            transform = {"centre": data["centre"], "scale": data["scale"], "rotation": data["rotation"]}
    except (OSError, ValueError, AttributeError, TypeError):
        pass
    return path, transform


def _known_demo(demo_id: str) -> Optional[JSONResponse]:
    manifest, error = _read_demo_manifest()
    if error is not None:
        return error
    if not any(item["id"] == demo_id for item in manifest or []):
        return _error("Demo not found.", 404)
    return None


@app.get("/api/demos/{demo_id}/splat", response_model=None)
def get_demo_splat(demo_id: str) -> dict[str, Any] | JSONResponse:
    """{"available": false} when no splat was made for this demo: a normal answer, not an error."""
    error = _known_demo(demo_id)
    if error is not None:
        return error
    path, transform = _splat_files(demo_id)
    if path is None:
        return {"available": False}
    return {"available": True, "url": f"/api/demos/{demo_id}/splat/file", "format": path.suffix[1:],
            "bytes": path.stat().st_size, "transform": transform}


@app.get("/api/demos/{demo_id}/splat/file", response_model=None)
def get_demo_splat_file(demo_id: str) -> FileResponse | JSONResponse:
    error = _known_demo(demo_id)
    if error is not None:
        return error
    path, _ = _splat_files(demo_id)
    if path is None:
        return _error("No splat for this demo.", 404)
    return FileResponse(path, media_type="application/octet-stream", filename=path.name)


def _validate_uploads(files: list[UploadFile]) -> tuple[list[tuple[str, bytes, Image]], float]:
    if len(files) < 3:
        raise ValueError("At least 3 images are required.")
    if len(files) > settings.max_files:
        raise ValueError(f"At most {settings.max_files} images are allowed.")

    max_file_bytes = int(settings.max_file_mb * 1024 * 1024)
    total_bytes = 0
    uploads: list[tuple[str, bytes, Image]] = []
    started = time.perf_counter()
    for upload in files:
        original_name = upload.filename or ""
        if (
            not original_name
            or any(char in original_name for char in ("/", "\\", ":", "\0"))
            or original_name in {".", ".."}
            or Path(original_name).name != original_name
        ):
            raise ValueError(f"Invalid filename: {original_name!r}. Path components are not allowed.")
        extension = Path(original_name).suffix.lower()
        if extension not in ALLOWED_EXTENSIONS:
            raise ValueError(f"Unsupported file type for {original_name!r}; upload JPG, JPEG, or PNG images.")

        content = upload.file.read(max_file_bytes + 1)
        if len(content) > max_file_bytes:
            raise ValueError(f"File {original_name!r} exceeds the {settings.max_file_mb:g} MB per-file limit.")
        total_bytes += len(content)
        if total_bytes > MAX_TOTAL_BYTES:
            raise ValueError("Uploads exceed the 200 MB total limit.")

        try:
            decoded = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        except cv2.error:
            decoded = None
        if decoded is None or decoded.size == 0:
            raise ValueError(f"File {original_name!r} is not a valid decodable image.")
        scale = 1000 / max(decoded.shape[:2])
        if scale < 1:
            # Match imageio.load_images so API and CLI quality thresholds see the same scale.
            decoded = cv2.resize(decoded, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        uploads.append((original_name, content, (original_name, decoded)))

    return uploads, time.perf_counter() - started


def _new_steps(validation_seconds: float, count: int) -> list[dict[str, Any]]:
    return [
        {
            "id": step_id,
            "label": label,
            "status": "done" if step_id == "validate" else "pending",
            "seconds": round(validation_seconds, 3) if step_id == "validate" else 0.0,
            "summary": f"{count} images accepted" if step_id == "validate" else "",
        }
        for step_id, label in STEP_DEFINITIONS
    ]


def _set_progress(job_id: str, step_id: str, status: str, summary: str) -> None:
    with jobs_lock:
        state = jobs[job_id]
        step = next(step for step in state["steps"] if step["id"] == step_id)
        if status == "running":
            state["_step_started"][step_id] = time.perf_counter()
        elif step_id in state["_step_started"]:
            step["seconds"] = round(time.perf_counter() - state["_step_started"].pop(step_id), 3)
        step["status"] = status
        step["summary"] = summary


def _write_job_log(job_id: str, state: JobState) -> None:
    db_path = settings.workdir / "logs.db"
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        step_seconds = {step["id"]: step["seconds"] for step in state["steps"]}
        result = state["result"]
        diagnosis = result["diagnosis"] if result else None
        with sqlite3.connect(db_path) as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS jobs (
                    job_id TEXT PRIMARY KEY,
                    time TEXT NOT NULL,
                    system TEXT NOT NULL,
                    n_images INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    step_seconds TEXT NOT NULL,
                    verdict TEXT,
                    cause TEXT,
                    error TEXT
                )
                """
            )
            connection.execute(
                """
                INSERT OR REPLACE INTO jobs
                (job_id, time, system, n_images, status, step_seconds, verdict, cause, error)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    datetime.now(timezone.utc).isoformat(),
                    state["system"],
                    state["n_images"],
                    state["status"],
                    json.dumps(step_seconds),
                    diagnosis["verdict"] if diagnosis else None,
                    diagnosis["cause"] if diagnosis else None,
                    state["error"],
                ),
            )
    except (OSError, sqlite3.Error):
        logger.exception("Could not write SQLite log row for job %s", job_id)


def _make_thumbnails(images: list[Image]) -> dict[str, bytes]:
    """Small JPEGs (longest side THUMB_SIDE px) kept in memory, so they outlive the deleted upload folder."""
    thumbs: dict[str, bytes] = {}
    for name, image in images:
        scale = THUMB_SIDE / max(image.shape[:2])
        small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
        ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            thumbs[name] = buffer.tobytes()
    return thumbs


def _remove_uploads(job_id: str, folder: Path) -> None:
    try:
        shutil.rmtree(folder)
    except FileNotFoundError:
        pass
    except OSError:
        logger.exception("Could not remove uploaded files for job %s", job_id)


def _run_job(
    job_id: str,
    images: list[Image],
    folder: Optional[Path],
    cache_dir: Optional[str],
) -> None:
    cache_token = RECON_CACHE_DIR.set(cache_dir)
    with jobs_lock:
        state = jobs[job_id]
        state["status"] = "running"
        state["_started"] = time.perf_counter()

    result: Optional[dict[str, Any]] = None
    error: Optional[str] = None
    final_status = "error"
    try:
        def progress(step: str, status: str, summary: str) -> None:
            _set_progress(job_id, step, status, summary)

        quality, recon, diagnosis, note = state["_runner"](images, progress)
        result = {
            "quality": quality.model_dump(mode="json"),
            "recon": recon.model_dump(mode="json") if recon else None,
            "diagnosis": diagnosis.model_dump(mode="json"),
            "total_seconds": round(time.perf_counter() - state["_started"], 3),
            "note": note,
        }
        final_status = "done"
    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        with jobs_lock:
            for step in state["steps"]:
                if step["status"] == "running":
                    started = state["_step_started"].pop(step["id"], None)
                    if started is not None:
                        step["seconds"] = round(time.perf_counter() - started, 3)
                    step["status"] = "error"
                    step["summary"] = str(exc)[:300]
                elif step["status"] == "pending":
                    step["status"] = "skipped"
                    step["summary"] = "Skipped because an earlier step failed"
        error = str(exc)[:300] or "Pipeline failed"
    finally:
        RECON_CACHE_DIR.reset(cache_token)
        with jobs_lock:
            state = jobs[job_id]
            log_state = dict(state)
            log_state.update(status=final_status, result=result, error=error)
        _write_job_log(job_id, log_state)
        if folder is not None:
            _remove_uploads(job_id, folder)
        with jobs_lock:
            state["result"] = result
            state["error"] = error
            state["status"] = final_status
            timer = cleanup_timers.pop(job_id, None)
            if timer:
                timer.cancel()


def _schedule_job(
    job_id: str,
    system: str,
    images: list[Image],
    validation_seconds: float,
    cleanup_folder: Optional[Path],
    cache_dir: Optional[str] = None,
    runner: Optional[SystemRunner] = None,
) -> JSONResponse:
    state: JobState = {
        "_runner": runner or SYSTEMS[system],
        "job_id": job_id,
        "status": "queued",
        "system": system,
        "n_images": len(images),
        "steps": _new_steps(validation_seconds, len(images)),
        "result": None,
        "error": None,
        "_step_started": {},
        "_started": None,
        "_thumbs": _make_thumbnails(images),
    }
    with jobs_lock:
        jobs[job_id] = state

    timer: Optional[threading.Timer] = None
    if cleanup_folder is not None:
        timer = threading.Timer(3600, _remove_uploads, args=(job_id, cleanup_folder))
        timer.daemon = True
        timer.start()
        with jobs_lock:
            cleanup_timers[job_id] = timer
    try:
        executor.submit(_run_job, job_id, images, cleanup_folder, cache_dir)
    except RuntimeError:
        logger.exception("Could not schedule job %s", job_id)
        with jobs_lock:
            jobs.pop(job_id, None)
            cleanup_timers.pop(job_id, None)
        if timer is not None:
            timer.cancel()
        if cleanup_folder is not None:
            _remove_uploads(job_id, cleanup_folder)
        return _error("Could not schedule the job.", 503)
    return JSONResponse(status_code=202, content={"job_id": job_id})


@app.post("/api/jobs", status_code=202)
def create_job(
    files: Optional[list[UploadFile]] = File(default=None),
    system: str = Form(default="baseline"),
) -> JSONResponse:
    if system not in SYSTEMS:
        return _error(f"Unknown system: {system!r}.", 400)
    if not files:
        return _error("At least 3 images are required.", 400)

    try:
        uploads, validation_seconds = _validate_uploads(files)
    except ValueError as exc:
        return _error(str(exc), 400)

    job_id = uuid.uuid4().hex[:12]
    folder = settings.workdir / "jobs" / job_id
    try:
        folder.mkdir(parents=True, exist_ok=False)
        images: list[Image] = []
        for index, (original_name, content, image) in enumerate(uploads):
            extension = Path(original_name).suffix.lower()
            stored_path = folder / f"image_{index:03d}{extension}"
            stored_path.write_bytes(content)
            images.append(image)
    except OSError:
        logger.exception("Could not save uploads for a new job")
        _remove_uploads(job_id, folder)
        return _error("Could not save uploaded files.", 500)

    return _schedule_job(
        job_id,
        system,
        images,
        validation_seconds,
        cleanup_folder=folder,
    )


@app.post("/api/demos/{demo_id}/jobs", status_code=202)
def create_demo_job(demo_id: str, system: str = "baseline") -> JSONResponse:
    if system not in SYSTEMS:
        return _error(f"Unknown system: {system!r}.", 400)
    manifest, error = _read_demo_manifest()
    if error is not None:
        return error
    entry = next((item for item in manifest or [] if item["id"] == demo_id), None)
    if entry is None:
        return _error("Demo not found.", 404)

    folder = _demo_folder(entry)
    if isinstance(folder, JSONResponse):
        return folder
    image_files = sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in EXTS
    )
    if len(image_files) < 3:
        return _error("Demo set must contain at least 3 images.", 400)
    if len(image_files) > settings.max_files:
        return _error(f"Demo set may contain at most {settings.max_files} images.", 400)

    started = time.perf_counter()
    images = load_images(folder)
    validation_seconds = time.perf_counter() - started
    if len(images) != len(image_files):
        return _error("Demo set contains an unreadable image.", 400)

    # AI systems on a demo set replay the answer saved by precompute_agent_demo: no live LLM call.
    return _schedule_job(
        uuid.uuid4().hex[:12],
        system,
        images,
        validation_seconds,
        cleanup_folder=None,
        cache_dir=DEMO_RECON_CACHE,
        runner=make_demo_agent_runner(system, demo_id) if system in AGENT_MODES else None,
    )


def _public_state(state: JobState) -> dict[str, Any]:
    return {
        "job_id": state["job_id"],
        "status": state["status"],
        "steps": state["steps"],
        "result": state["result"],
        "error": state["error"],
    }


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> JSONResponse:
    with jobs_lock:
        state = jobs.get(job_id)
        if state is None:
            return _error("Job not found.", 404)
        response = _public_state(state)
    return JSONResponse(content=response)


@app.get("/api/jobs/{job_id}/thumb/{image_name}", response_model=None)
def get_thumbnail(job_id: str, image_name: str) -> Response:
    with jobs_lock:
        state = jobs.get(job_id)
        if state is None:
            return _error("Job not found.", 404)
        data = state["_thumbs"].get(image_name)
    if data is None:
        return _error("Image not found in this job.", 404)
    return Response(content=data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/jobs/{job_id}/pointcloud")
def get_pointcloud(job_id: str) -> JSONResponse:
    with jobs_lock:
        state = jobs.get(job_id)
        if state is None:
            return _error("Job not found.", 404)
        if state["status"] not in {"done", "error"}:
            return _error("Point cloud is not ready.", 409)
        recon_data = state["result"]["recon"] if state["result"] else None

    if not recon_data or not recon_data.get("cloud_file"):
        return _error("This job has no point cloud.", 404)
    try:
        cloud = load_cloud(recon_data["cloud_file"])
    except FileNotFoundError:
        return _error("Point cloud file is no longer available.", 404)
    return JSONResponse(content=cloud.model_dump(mode="json"))


frontend_dist = Path(__file__).resolve().parents[3] / "frontend" / "dist"
if frontend_dist.is_dir():
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")
