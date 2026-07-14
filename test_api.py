"""
Test API
--------
اختبارات للـ endpoints باستخدام FastAPI TestClient.

بنستخدم mock للموديل بدل ما نحمل الموديل الحقيقي، عشان:
1. الاختبارات تشتغل بسرعة
2. تشتغل حتى لو ملف الموديل مش موجود (زي بيئة CI/CD)
"""

import io
from unittest.mock import patch, MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def fake_image_bytes():
    """بتولد صورة PNG وهمية في الذاكرة للاستخدام في الاختبارات."""
    img = Image.new("RGB", (224, 224), color=(255, 0, 0))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    return buffer.read()


@pytest.fixture(autouse=True)
def mock_model():
    """بتستبدل الموديل الحقيقي بموديل وهمي يرجع قيمة ثابتة."""
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([[0.85]])  # dog

    with patch("app.model_loader.get_model", return_value=fake_model), \
         patch("app.predict.get_model", return_value=fake_model), \
         patch("app.main.get_model", return_value=fake_model), \
         patch("app.main.is_model_loaded", return_value=True):
        yield fake_model


class TestHealthEndpoint:
    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


class TestPredictEndpoint:
    def test_predict_valid_image_returns_prediction(self, client, fake_image_bytes):
        response = client.post(
            "/predict",
            files={"file": ("test.png", fake_image_bytes, "image/png")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["class_name"] in ["cat", "dog"]
        assert 0.0 <= data["confidence"] <= 1.0

    def test_predict_invalid_file_type_returns_400(self, client):
        response = client.post(
            "/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")},
        )
        assert response.status_code == 400

    def test_predict_corrupted_image_returns_400(self, client):
        response = client.post(
            "/predict",
            files={"file": ("test.png", b"corrupted-bytes", "image/png")},
        )
        assert response.status_code == 400

    def test_predict_empty_file_returns_400(self, client):
        response = client.post(
            "/predict",
            files={"file": ("test.png", b"", "image/png")},
        )
        assert response.status_code == 400

    def test_predict_missing_file_returns_422(self, client):
        response = client.post("/predict")
        assert response.status_code == 422
