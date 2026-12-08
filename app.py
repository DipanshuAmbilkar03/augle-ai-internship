#!/usr/bin/env python3
"""End-to-end web application for the robotic-arm detector and RAG auditor.

Run:
    python app.py
    # or: .venv/bin/python -m uvicorn app:app --port 8010

Then open http://127.0.0.1:8010

The app has two live surfaces:
  * /api/detect  - upload an image (or a webcam frame) and get boxes back
  * /api/audit   - ask the dataset/training auditor a question

Everything runs locally.  The auditor defaults to the deterministic offline
planner; set ``AUGLE_AUDITOR_PROVIDER`` plus an API key in ``.env`` to use an
LLM.  Sample images come from the labelled dataset so a first-time user can
try the detector without hunting for a photo.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from augle.auditor_service import AuditorService  # noqa: E402
from augle.coco_utils import load_json  # noqa: E402
from augle.inference import DetectorService  # noqa: E402

WEB = ROOT / "web"
MAX_UPLOAD_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 40_000_000
UPLOAD_CHUNK = 1024 * 1024

# Curated from the labelled set: different robots, sizes and box counts.
SAMPLE_IMAGE_IDS = (13, 9, 44, 143, 152, 125)
SAMPLE_THUMB_MAX = 360
SAMPLE_IMAGE_MAX = 1400


def _read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return load_json(path)


def _sample_catalog() -> dict[int, dict[str, Any]]:
    """Resolve the curated sample ids against the COCO file and disk."""
    annotations = _read_json(ROOT / "data/coco/annotations.json", {}) or {}
    images = {int(image["id"]): image for image in annotations.get("images", [])}
    box_counts = Counter(
        int(annotation["image_id"]) for annotation in annotations.get("annotations", [])
    )
    catalog: dict[int, dict[str, Any]] = {}
    for image_id in SAMPLE_IMAGE_IDS:
        image = images.get(image_id)
        if not image:
            continue
        path = ROOT / "data/raw/images" / str(image["file_name"])
        if not path.exists():
            continue
        title = str(image.get("source_title", "Robotic arm"))
        title = title.removeprefix("File:").replace("_", " ")
        if "." in title:
            title = title.rsplit(".", 1)[0]
        catalog[image_id] = {
            "id": image_id,
            "path": path,
            "width": int(image["width"]),
            "height": int(image["height"]),
            "boxes": int(box_counts.get(image_id, 0)),
            "title": title[:90],
            "license": image.get("license"),
            "artist": image.get("artist"),
            "source_url": image.get("source_url"),
            "thumbnail": f"/api/samples/{image_id}/thumbnail",
            "image": f"/api/samples/{image_id}/image",
        }
    return catalog


def build_overview() -> dict[str, Any]:
    """Small cached snapshot of the project for the dashboard."""
    annotations = _read_json(ROOT / "data/coco/annotations.json", {}) or {}
    splits = _read_json(ROOT / "data/coco/splits.json", {}) or {}
    validation = _read_json(ROOT / "data/coco/validation_report.json", {}) or {}
    summary = (
        _read_json(ROOT / "runs/robotic_arm_detector_20261204_132545/summary.json", {})
        or {}
    )
    test = _read_json(ROOT / "artifacts/test_evaluation.json", {}) or {}
    index_meta = _read_json(ROOT / "artifacts/auditor_index/meta.json", {}) or {}

    images = annotations.get("images", [])
    boxes = annotations.get("annotations", [])
    licences: dict[str, int] = {}
    for image in images:
        name = str(image.get("license", "Unknown"))
        licences[name] = licences.get(name, 0) + 1

    best = summary.get("best_metrics", {})
    test_metrics = test.get("metrics", {})
    return {
        "dataset": {
            "images": len(images),
            "boxes": len(boxes),
            "categories": len(annotations.get("categories", [])),
            "licences": licences,
            "validation_valid": validation.get("valid"),
            "validation_errors": len(validation.get("errors", [])),
            "validation_warnings": len(validation.get("warnings", [])),
        },
        "splits": {
            "train": len(splits.get("train", [])),
            "validation": len(splits.get("validation", splits.get("val", []))),
            "test": len(splits.get("test", [])),
        },
        "training": {
            "parameters": summary.get("parameter_count"),
            "epochs_completed": summary.get("epochs_completed"),
            "elapsed_seconds": summary.get("elapsed_seconds"),
            "best_epoch": (best.get("epoch", -1) + 1) if best else None,
            "best_val_map50": best.get("val_map50"),
            "best_val_loss": best.get("val_loss"),
            "device": summary.get("device"),
        },
        "test": {
            "ap50": test_metrics.get("ap50"),
            "precision": test_metrics.get("precision"),
            "recall": test_metrics.get("recall"),
            "detections": test_metrics.get("num_detections"),
            "ground_truth": test_metrics.get("num_ground_truth"),
            "images": test_metrics.get("num_images"),
        },
        "audit": {
            "documents": index_meta.get("num_documents", 0),
            "tools": 6,
            "suspicious_boxes": 4,
        },
    }


def _resize_jpeg(path: Path, max_side: int, quality: int = 84) -> bytes:
    """Decode once, resize to a browser-friendly JPEG, return the bytes."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=404, detail="Sample image is unreadable")
    height, width = image.shape[:2]
    scale = min(1.0, float(max_side) / max(height, width))
    if scale < 1.0:
        image = cv2.resize(
            image,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail="Could not encode sample image")
    return buffer.tobytes()


def _cached_sample(app: FastAPI, image_id: int, size: str) -> bytes:
    catalog = app.state.samples
    if image_id not in catalog:
        raise HTTPException(status_code=404, detail="Unknown sample image")
    cache: dict[tuple[int, str], bytes] = app.state.sample_cache
    key = (image_id, size)
    if key not in cache:
        max_side = SAMPLE_THUMB_MAX if size == "thumbnail" else SAMPLE_IMAGE_MAX
        cache[key] = _resize_jpeg(catalog[image_id]["path"], max_side)
    return cache[key]


@asynccontextmanager
async def lifespan(application: FastAPI):
    application.state.started_at = time.time()
    application.state.overview = build_overview()
    application.state.detector = DetectorService()
    application.state.auditor = AuditorService()
    application.state.samples = _sample_catalog()
    application.state.sample_cache = {}
    application.state.feedback_path = Path(
        os.getenv("AUGLE_FEEDBACK_PATH", str(ROOT / "artifacts/feedback.jsonl"))
    )
    application.state.feedback_lock = threading.Lock()
    yield


app = FastAPI(
    title="Augle Vision: detector + auditor",
    version="1.0.0",
    description=(
        "Upload an image for robotic-arm detection, or ask the RAG auditor "
        "about the dataset and training run."
    ),
    docs_url="/api/docs",
    redoc_url=None,
    lifespan=lifespan,
)


@app.middleware("http")
async def add_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    if request.url.path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")
    return response


class AuditRequest(BaseModel):
    question: str = Field(min_length=3, max_length=800)


class FeedbackRequest(BaseModel):
    rating: int = Field(ge=1, le=5)
    comment: str = Field(default="", max_length=1000)
    role: str = Field(default="", max_length=40)
    page: str = Field(default="", max_length=200)


def _feedback_entries(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    entries: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                entries.append(value)
    return entries


def _feedback_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    ratings = [
        int(entry["rating"])
        for entry in entries
        if isinstance(entry.get("rating"), int) and 1 <= entry["rating"] <= 5
    ]
    distribution = {str(score): ratings.count(score) for score in range(1, 6)}
    return {
        "count": len(entries),
        "ratings_count": len(ratings),
        "average": round(sum(ratings) / len(ratings), 2) if ratings else None,
        "ratings": distribution,
    }


async def _read_upload(file: UploadFile) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while chunk := await file.read(UPLOAD_CHUNK):
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=(f"Image is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB"),
            )
        chunks.append(chunk)
    return b"".join(chunks)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.get("/api/health")
def health() -> dict[str, Any]:
    detector: DetectorService = app.state.detector
    auditor: AuditorService = app.state.auditor
    return {
        "status": "ok",
        "uptime_seconds": round(time.time() - app.state.started_at, 1),
        "detector": detector.model_info(),
        "auditor": auditor.status(),
        "samples": len(app.state.samples),
    }


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    return app.state.overview


@app.get("/api/examples")
def examples() -> dict[str, Any]:
    auditor: AuditorService = app.state.auditor
    return {"questions": auditor.examples()}


@app.get("/api/samples")
def samples() -> dict[str, Any]:
    catalog = app.state.samples
    items = []
    for image_id in SAMPLE_IMAGE_IDS:
        sample = catalog.get(image_id)
        if not sample:
            continue
        items.append({key: value for key, value in sample.items() if key != "path"})
    return {"samples": items}


@app.get("/api/samples/{image_id}/thumbnail", include_in_schema=False)
def sample_thumbnail(image_id: int) -> Response:
    return Response(
        content=_cached_sample(app, image_id, "thumbnail"),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.get("/api/samples/{image_id}/image", include_in_schema=False)
def sample_image(image_id: int) -> Response:
    return Response(
        content=_cached_sample(app, image_id, "image"),
        media_type="image/jpeg",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    score_threshold: float = Query(0.05, ge=0.01, le=0.95),
    nms_iou: float = Query(0.5, ge=0.1, le=0.9),
    max_detections: int = Query(100, ge=1, le=300),
) -> JSONResponse:
    detector: DetectorService = app.state.detector
    payload = await _read_upload(file)
    if not payload:
        raise HTTPException(status_code=400, detail="Empty upload")
    array = np.frombuffer(payload, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(
            status_code=415,
            detail="Could not decode the image. Use JPEG, PNG or WebP.",
        )
    height, width = image.shape[:2]
    if width * height > MAX_PIXELS:
        raise HTTPException(
            status_code=413,
            detail="Image resolution is too high; resize it below 40 megapixels.",
        )

    started = time.perf_counter()
    try:
        prediction = detector.predict(
            image,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
            max_detections=max_detections,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    elapsed = (time.perf_counter() - started) * 1000.0
    result = prediction.to_dict()
    result["request_ms"] = round(elapsed, 2)
    result["filename"] = file.filename
    result["model"] = detector.model_info()
    return JSONResponse(result)


@app.post("/api/audit")
def audit(request: AuditRequest) -> JSONResponse:
    auditor: AuditorService = app.state.auditor
    if not auditor.available:
        raise HTTPException(
            status_code=503,
            detail=auditor.error or "Auditor is not available",
        )
    try:
        result = auditor.ask(request.question.strip())
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return JSONResponse(result)


@app.post("/api/feedback", status_code=201)
def submit_feedback(request: FeedbackRequest) -> dict[str, Any]:
    """Store a UAT response locally as one JSONL record."""
    path: Path = app.state.feedback_path
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rating": request.rating,
        "comment": request.comment.strip(),
        "role": request.role.strip(),
        "page": request.page.strip(),
    }
    with app.state.feedback_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        entries = _feedback_entries(path)
    return {"ok": True, **_feedback_summary(entries)}


@app.get("/api/feedback/summary")
def feedback_summary() -> dict[str, Any]:
    with app.state.feedback_lock:
        entries = _feedback_entries(app.state.feedback_path)
    return _feedback_summary(entries)


@app.get("/favicon.ico", include_in_schema=False)
def favicon() -> Response:
    return Response(status_code=204)


app.mount("/static", StaticFiles(directory=WEB), name="static")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8010")),
        reload=False,
    )
