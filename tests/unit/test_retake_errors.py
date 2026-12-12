"""Photo and scale problems the user can fix are a 422 with a message safe
to show and a stable code, never a server error."""

import pytest

from fitscan.api.routes import _retake_error
from fitscan.domain.exceptions import (
    ImageQualityError,
    MeasurementError,
    PoseDetectionError,
    ScaleCalibrationError,
)


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (ImageQualityError("too blurry: variance 12"), "image_quality"),
        (PoseDetectionError("no landmarks"), "pose_not_found"),
        (ScaleCalibrationError("no height"), "scale_unavailable"),
    ],
)
def test_user_fixable_errors_become_422(exc, code):
    http = _retake_error(exc)

    assert http is not None
    assert http.status_code == 422
    assert http.detail["code"] == code
    # The internal reason never reaches the caller.
    assert str(exc) not in http.detail["message"]


@pytest.mark.parametrize(
    "exc", [MeasurementError("x"), RuntimeError("x"), ValueError("x")]
)
def test_other_errors_stay_server_errors(exc):
    assert _retake_error(exc) is None
