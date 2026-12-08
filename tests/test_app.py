"""Regression tests for single-image inference and the web API.

These tests load the real checkpoint and the persisted auditor index.  They
are skipped automatically when the large artifacts are missing, so the core
geometry/COCO tests still run in a fresh checkout.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

# Keep the integration test deterministic even if the developer has an LLM
# key exported in their shell.
os.environ["AUGLE_AUDITOR_PROVIDER"] = "offline"

import app as app_module  # noqa: E402
from augle.inference import DetectorService, latest_checkpoint  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAS_CHECKPOINT = bool(list((ROOT / "runs").glob("*/best.pt")))
HAS_INDEX = (ROOT / "artifacts/auditor_index/meta.json").exists()

pytestmark = pytest.mark.skipif(
    not HAS_CHECKPOINT, reason="trained checkpoint is not available"
)


@pytest.fixture(scope="module")
def service() -> DetectorService:
    return DetectorService()


@pytest.fixture(scope="module")
def client() -> TestClient:
    with TestClient(app_module.app) as test_client:
        yield test_client


def _noise_image(height: int = 360, width: int = 480) -> np.ndarray:
    rng = np.random.default_rng(7)
    return rng.integers(0, 256, (height, width, 3), dtype=np.uint8)


def test_latest_checkpoint_resolves(service: DetectorService) -> None:
    assert (
        service.checkpoint_path.resolve() == latest_checkpoint(ROOT / "runs").resolve()
    )
    assert service.parameter_count == 3_105_445
    assert service.image_size == 256


def test_predict_maps_boxes_to_original_pixels(service: DetectorService) -> None:
    image = _noise_image()
    prediction = service.predict(image, score_threshold=0.01, nms_iou=0.5)
    assert prediction.width == 480
    assert prediction.height == 360
    assert prediction.candidates > 0
    assert prediction.inference_ms > 0
    for detection in prediction.detections:
        assert 0.0 <= detection.x1 <= detection.x2 <= 480.0
        assert 0.0 <= detection.y1 <= detection.y2 <= 360.0
        assert 0.0 <= detection.score <= 1.0
    payload = prediction.to_dict()
    assert payload["count"] == len(prediction.detections)
    assert payload["detections"][0]["label"] == "robotic arm"
    assert payload["grid_size"] == 32
    assert payload["raw_candidates"] == 1024
    assert payload["candidates"] <= payload["raw_candidates"]


def test_predict_bytes_decodes_jpeg(service: DetectorService) -> None:
    ok, buffer = cv2.imencode(".jpg", _noise_image(240, 320))
    assert ok
    prediction = service.predict_bytes(buffer.tobytes(), score_threshold=0.05)
    assert prediction.width == 320
    assert prediction.height == 240


def test_predict_bytes_rejects_garbage(service: DetectorService) -> None:
    with pytest.raises(ValueError, match="decode"):
        service.predict_bytes(b"not an image")


def test_index_page_renders(client: TestClient) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "Augle Vision" in response.text
    assert "/static/app.js" in response.text
    assert 'id="tour"' in response.text
    assert 'id="pipeline"' in response.text
    assert 'id="flow"' in response.text
    assert 'id="result-trace"' in response.text
    assert 'id="help-flow"' in response.text
    assert 'id="help-sliders"' in response.text
    assert 'id="help-modal"' in response.text
    assert 'id="feedback-modal"' in response.text


def test_health_reports_models(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["detector"]["parameters"] == 3_105_445
    assert payload["detector"]["image_size"] == 256


def test_overview_uses_real_files(client: TestClient) -> None:
    payload = client.get("/api/overview").json()
    assert payload["dataset"]["images"] == 168
    assert payload["dataset"]["boxes"] == 283
    assert payload["splits"] == {"train": 134, "validation": 17, "test": 17}
    assert payload["training"]["parameters"] == 3_105_445
    assert payload["test"]["images"] == 17


def test_samples_are_listed_and_served(client: TestClient) -> None:
    payload = client.get("/api/samples").json()
    samples = payload["samples"]
    assert len(samples) >= 4
    first = samples[0]
    assert first["boxes"] >= 1
    thumbnail = client.get(first["thumbnail"])
    assert thumbnail.status_code == 200
    assert thumbnail.headers["content-type"] == "image/jpeg"
    image = client.get(first["image"])
    assert image.status_code == 200
    assert len(image.content) > 1000
    assert client.get("/api/samples/999999/thumbnail").status_code == 404


def test_detect_endpoint_returns_boxes(client: TestClient) -> None:
    ok, buffer = cv2.imencode(".jpg", _noise_image(240, 320))
    assert ok
    response = client.post(
        "/api/detect?score_threshold=0.05&nms_iou=0.5",
        files={"file": ("frame.jpg", buffer.tobytes(), "image/jpeg")},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["image"] == {"width": 320, "height": 240}
    assert payload["model"]["image_size"] == 256
    for detection in payload["detections"]:
        x1, y1, x2, y2 = detection["box"]
        assert 0 <= x1 <= x2 <= 320
        assert 0 <= y1 <= y2 <= 240


def test_detect_endpoint_rejects_non_image(client: TestClient) -> None:
    response = client.post(
        "/api/detect",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 415


def test_audit_endpoint_answers_with_tools(client: TestClient) -> None:
    health = client.get("/api/health").json()
    if not health["auditor"]["available"]:
        pytest.skip("auditor index or embedder is not available")
    response = client.post(
        "/api/audit",
        json={"question": "How many images and boxes are in the dataset?"},
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["provider"] == "offline"
    assert payload["tool_calls"]
    assert "283" in payload["answer"]


def test_feedback_endpoint_records_and_summarises(
    client: TestClient, tmp_path: Path
) -> None:
    original = app_module.app.state.feedback_path
    app_module.app.state.feedback_path = tmp_path / "feedback.jsonl"
    try:
        empty = client.get("/api/feedback/summary")
        assert empty.status_code == 200
        assert empty.json()["count"] == 0
        assert empty.json()["average"] is None

        first = client.post(
            "/api/feedback",
            json={
                "rating": 5,
                "comment": "Clear first-run tour.",
                "role": "Student",
                "page": "/",
            },
        )
        assert first.status_code == 201
        first_payload = first.json()
        assert first_payload["ok"] is True
        assert first_payload["count"] == 1
        assert first_payload["average"] == 5.0

        second = client.post(
            "/api/feedback",
            json={"rating": 3, "comment": "", "role": "Recruiter"},
        )
        assert second.status_code == 201
        assert second.json()["count"] == 2
        assert second.json()["average"] == 4.0

        summary = client.get("/api/feedback/summary").json()
        assert summary["count"] == 2
        assert summary["ratings_count"] == 2
        assert summary["average"] == 4.0
        assert summary["ratings"] == {"1": 0, "2": 0, "3": 1, "4": 0, "5": 1}

        lines = (tmp_path / "feedback.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert '"rating": 5' in lines[0]
    finally:
        app_module.app.state.feedback_path = original


def test_feedback_endpoint_validates_input(client: TestClient) -> None:
    assert client.post("/api/feedback", json={"rating": 0}).status_code == 422
    assert client.post("/api/feedback", json={"rating": 6}).status_code == 422
    assert (
        client.post(
            "/api/feedback",
            json={"rating": 4, "comment": "x" * 1001},
        ).status_code
        == 422
    )
