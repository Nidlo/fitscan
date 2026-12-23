"""The measure endpoint answers a blurry photo or a missing scale with a
422 the app can show, instead of a 500."""

import io

import pytest
from fastapi.testclient import TestClient

from fitscan.api.dependencies import get_measurement_service
from fitscan.api.main import app
from fitscan.domain.exceptions import ImageQualityError, ScaleCalibrationError


class _FailingService:
    def __init__(self, exc: Exception):
        self._exc = exc

    def measure(self, **_kwargs):
        raise self._exc


@pytest.fixture
def client_with(request):
    app.dependency_overrides[get_measurement_service] = lambda: _FailingService(
        request.param
    )
    yield TestClient(app)
    app.dependency_overrides.clear()


def _post(client: TestClient, **data):
    image = io.BytesIO(b"\xff\xd8\xff\xe0" + b"\x00" * 100)
    return client.post(
        "/api/v1/measure",
        files={"image": ("scan.jpg", image, "image/jpeg")},
        data=data,
    )


@pytest.mark.parametrize("client_with", [ImageQualityError("blurry")], indirect=True)
def test_blurry_photo_is_a_retake_not_a_crash(client_with):
    response = _post(client_with, height_cm="170")

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "image_quality"
    assert response.json()["detail"]["message"].startswith("Retake the photo")


@pytest.mark.parametrize(
    "client_with", [ScaleCalibrationError("not estimated")], indirect=True
)
def test_height_estimate_without_consent_asks_for_height(client_with):
    response = _post(client_with, estimate_height="true")

    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "scale_unavailable"
