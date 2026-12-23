"""Tests for image loader."""

import numpy as np
import pytest

from fitscan.domain.exceptions import ImageQualityError
from fitscan.infrastructure.image_loader import ImageLoader


class TestImageLoader:
    loader = ImageLoader()

    def test_load_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            self.loader.load("/nonexistent/path.jpg")

    def test_validate_quality_rejects_small_image(self):
        small = np.zeros((100, 100, 3), dtype=np.uint8)
        ok, reason = self.loader.validate_quality(small)
        assert not ok
        assert "too small" in reason.lower()

    def test_validate_quality_accepts_large_sharp_image(self):
        img = np.random.randint(0, 255, (800, 600, 3), dtype=np.uint8)
        ok, _ = self.loader.validate_quality(img)
        # Random noise has high variance → passes blur check
        assert ok

    def test_load_rejects_oversized_file(self, tmp_path):
        """FS-NIDLO-TEST-09 - ImageLoader.MAX_FILE_SIZE_MB cap. The
        route already streams + caps at 10MB before this code runs,
        but the loader cap is the second line of defence (called
        from CLI / direct code paths that bypass the route). Pinning
        so a refactor can't quietly drop the safety net.
        """
        oversize = tmp_path / "huge.jpg"
        # MAX_FILE_SIZE_MB = 10; write 11MB of zeros.
        oversize.write_bytes(b"\x00" * (11 * 1024 * 1024))
        with pytest.raises(ImageQualityError, match="exceeds"):
            self.loader.load(oversize)

    def test_load_accepts_file_at_size_cap(self, tmp_path):
        """A real JPEG header so cv2.imread doesn't reject before the
        size check has a chance to pass. We construct it via opencv
        rather than fake bytes so the file is genuinely loadable."""
        import cv2

        path = tmp_path / "small.jpg"
        img = np.full((200, 200, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(path), img)
        # File is well under 10MB; should load without raising.
        loaded = self.loader.load(path)
        assert loaded.shape[:2] == (200, 200)


class TestDecompressionBombGuard:
    """A small compressed file can declare enormous dimensions; the loader
    must refuse it from the header, before OpenCV allocates the bitmap."""

    @staticmethod
    def _png(path, width: int, height: int) -> None:
        import cv2

        cv2.imwrite(str(path), np.zeros((height, width), dtype=np.uint8))

    def test_rejects_declared_size_over_budget_without_decoding(
        self, tmp_path, monkeypatch
    ):
        import cv2

        from fitscan.infrastructure import image_loader

        path = tmp_path / "bomb.png"
        self._png(path, 640, 480)
        monkeypatch.setattr(image_loader, "MAX_IMAGE_PIXELS", 640 * 480 - 1)

        def _must_not_decode(*_args, **_kwargs):
            raise AssertionError("OpenCV decoded an over-budget image")

        monkeypatch.setattr(cv2, "imread", _must_not_decode)
        with pytest.raises(ImageQualityError, match="too large"):
            ImageLoader().load(path)

    def test_real_bomb_png_is_refused(self, tmp_path):
        """A ~100 KB PNG declaring 10000x10000 grey pixels (100 MP)."""
        import struct
        import zlib

        width = height = 10_000
        raw = zlib.compress(b"\x00" * ((width + 1) * height), 9)

        def chunk(kind: bytes, data: bytes) -> bytes:
            body = kind + data
            return (
                struct.pack(">I", len(data))
                + body
                + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
            )

        png = (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", raw)
            + chunk(b"IEND", b"")
        )
        path = tmp_path / "bomb.png"
        path.write_bytes(png)
        assert path.stat().st_size < 1024 * 1024
        with pytest.raises(ImageQualityError, match="too large"):
            ImageLoader().load(path)

    def test_accepts_image_within_budget(self, tmp_path):
        path = tmp_path / "ok.png"
        self._png(path, 640, 480)
        assert ImageLoader().load(path).shape[:2] == (480, 640)

    def test_unreadable_file_is_a_quality_error_not_a_crash(self, tmp_path):
        path = tmp_path / "not-an-image.jpg"
        path.write_bytes(b"definitely not an image")
        with pytest.raises(ImageQualityError, match="Could not read"):
            ImageLoader().load(path)
