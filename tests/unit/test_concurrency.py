"""Shared CV models are never driven by two request threads at once, and a
worker runs a bounded number of scans before asking callers to retry."""

import threading
import time

import numpy as np
import pytest
from fastapi import HTTPException

from fitscan.api import routes
from fitscan.cv_pipeline.pose_detector import PoseDetector


class _ReentryDetectingPose:
    """Stands in for the MediaPipe graph and records overlapping calls."""

    def __init__(self):
        self.active = 0
        self.max_active = 0
        self._guard = threading.Lock()

    def process(self, image):
        with self._guard:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(0.02)
        with self._guard:
            self.active -= 1

        class _NoPose:
            pose_landmarks = None

        return _NoPose()


def test_pose_detector_runs_one_image_at_a_time():
    detector = PoseDetector()
    fake = _ReentryDetectingPose()
    detector._pose = fake
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    def detect():
        try:
            detector.detect(image)
        except Exception:  # noqa: BLE001 - no landmarks in the fake
            pass

    threads = [threading.Thread(target=detect) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert fake.max_active == 1


def test_busy_worker_asks_the_caller_to_retry(monkeypatch):
    monkeypatch.setattr(routes, "_scan_slots", threading.BoundedSemaphore(1))

    with routes._scan_slot():
        with pytest.raises(HTTPException) as busy:
            with routes._scan_slot():
                pass

    assert busy.value.status_code == 503
    assert busy.value.headers["Retry-After"] == "15"

    # The slot is released afterwards.
    with routes._scan_slot():
        pass


def test_slot_is_released_when_the_scan_fails(monkeypatch):
    monkeypatch.setattr(routes, "_scan_slots", threading.BoundedSemaphore(1))

    with pytest.raises(RuntimeError):
        with routes._scan_slot():
            raise RuntimeError("pipeline crashed")

    with routes._scan_slot():
        pass
