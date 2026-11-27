"""API endpoint tests (FastAPI TestClient, temporary database)."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import config
import src.database as db
from backend.main import app

needs_model = pytest.mark.skipif(
    not (config.MODELS_DIR / "best_model.pth").exists(),
    reason="trained model file not present",
)
needs_metrics = pytest.mark.skipif(
    not (config.OUTPUTS_DIR / "metrics.json").exists(),
    reason="metrics.json not present",
)


def png_bytes(size=128):
    arr = np.random.default_rng(2).integers(0, 256, (size, size), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def upload(name="x.png", data=None):
    return {"file": (name, data if data is not None else png_bytes(), "image/png")}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    engine = create_engine(
        f"sqlite:///{tmp_path / 'api.db'}", connect_args={"check_same_thread": False}
    )
    monkeypatch.setattr(db, "engine", engine)
    monkeypatch.setattr(
        db, "SessionLocal", sessionmaker(bind=engine, expire_on_commit=False)
    )
    with TestClient(app) as test_client:
        yield test_client


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert "disclaimer" in body


@needs_metrics
def test_metrics(client):
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "test_default_threshold" in r.json()


def test_history_starts_empty(client):
    r = client.get("/history")
    assert r.status_code == 200
    assert r.json() == []


def test_predict_without_file_is_rejected(client):
    assert client.post("/predict").status_code == 422


def test_predict_rejects_wrong_extension(client):
    r = client.post("/predict", files=upload("notes.txt"))
    assert r.status_code == 422
    assert "Unsupported" in r.json()["detail"]


def test_predict_rejects_fake_image(client):
    r = client.post("/predict", files=upload("x.png", b"not an image"))
    assert r.status_code == 422


def test_predict_rejects_oversize_file(client):
    big = b"0" * (config.MAX_UPLOAD_MB * 1024 * 1024 + 1)
    r = client.post("/predict", files=upload("x.png", big))
    assert r.status_code == 413


def test_explain_rejects_bad_file(client):
    assert client.post("/explain", files=upload("x.png", b"nope")).status_code == 422


def test_delete_missing_record_returns_404(client):
    assert client.delete("/history/999").status_code == 404


@needs_model
def test_predict_saves_to_history_and_can_be_deleted(client):
    r = client.post("/predict", files=upload())
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["pattern_probability"] <= 1
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-6
    assert "disclaimer" in body

    history = client.get("/history").json()
    assert len(history) == 1
    assert history[0]["id"] == body["analysis_id"]

    assert client.delete(f"/history/{body['analysis_id']}").status_code == 200
    assert client.get("/history").json() == []
    assert client.delete(f"/history/{body['analysis_id']}").status_code == 404


@needs_model
def test_explain_returns_images_and_note(client):
    r = client.post("/explain", files=upload())
    assert r.status_code == 200
    body = r.json()
    assert body["original_png_b64"]
    assert body["overlay_png_b64"]
    assert "not proof" in body["note"]