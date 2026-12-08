"""Tests for a zone's brightness_fallback."""

import unittest
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
from pydantic import ValidationError

from swatch.config import SwatchConfig
from swatch.image import ImageProcessor
from swatch.snapshot import SnapshotProcessor
from swatch.util import region_brightness


def _frame(spot_level: int, light_visible: bool) -> bytes:
    """A 200x100 grey frame: optionally a white 'light' in the zone (left
    half) and a spot of the given grey level in the fallback region."""
    img = np.full((100, 200, 3), 60, dtype=np.uint8)
    if light_visible:
        img[40:50, 20:60] = 255
    img[10:30, 150:190] = spot_level
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class TestBrightnessFallback(unittest.TestCase):
    """The fallback only turns a miss into a hit; it never hides a real hit."""

    def setUp(self) -> None:
        self.config_dict: dict[str, Any] = {
            "objects": {
                "light": {
                    "color_variants": {
                        "white": {
                            "color_lower": "240, 240, 240",
                            "color_upper": "255, 255, 255",
                        },
                    },
                    "min_area": 50,
                    "max_area": 1000,
                    "min_ratio": 1.0,
                    "max_ratio": 10.0,
                },
            },
            "cameras": {
                "cam": {
                    "snapshot_config": {
                        "url": "http://localhost/snap.jpg",
                        "save_detections": False,
                        "save_misses": False,
                        "mode": "mask",
                    },
                    "zones": {
                        "hood": {
                            "coordinates": "0, 0, 100, 100",
                            "objects": ["light"],
                            "brightness_fallback": {
                                "coordinates": "150, 10, 190, 30",
                                "min_brightness": 120,
                            },
                        },
                    },
                },
            },
        }

    def _detect(self, frame: bytes) -> dict[str, Any]:
        config = SwatchConfig(**self.config_dict).runtime_config
        processor = ImageProcessor(config, SnapshotProcessor(config))
        with patch("swatch.image.fetch_snapshot_bytes", return_value=frame):
            return processor.detect("cam", "http://localhost/snap.jpg")["hood"]["light"]

    def test_visible_light_is_a_colour_hit(self) -> None:
        result = self._detect(_frame(80, light_visible=True))
        self.assertTrue(result["result"])
        self.assertEqual(result["variant"], "white")
        self.assertEqual(result["brightness"], 80.0)

    def test_hidden_light_with_bright_region_is_a_brightness_hit(self) -> None:
        result = self._detect(_frame(160, light_visible=False))
        self.assertTrue(result["result"])
        self.assertEqual(result["variant"], "brightness")
        self.assertEqual(result["brightness"], 160.0)

    def test_hidden_light_with_dark_region_is_a_miss(self) -> None:
        result = self._detect(_frame(100, light_visible=False))
        self.assertFalse(result["result"])
        self.assertEqual(result["brightness"], 100.0)

    def test_threshold_is_inclusive(self) -> None:
        self.assertTrue(self._detect(_frame(120, light_visible=False))["result"])

    def test_without_fallback_no_brightness_is_reported(self) -> None:
        del self.config_dict["cameras"]["cam"]["zones"]["hood"]["brightness_fallback"]
        result = self._detect(_frame(160, light_visible=False))
        self.assertFalse(result["result"])
        self.assertNotIn("brightness", result)

    def test_without_min_brightness_only_the_level_is_reported(self) -> None:
        zone = self.config_dict["cameras"]["cam"]["zones"]["hood"]
        del zone["brightness_fallback"]["min_brightness"]
        result = self._detect(_frame(250, light_visible=False))
        self.assertFalse(result["result"])
        self.assertEqual(result["brightness"], 250.0)

    def test_bad_coordinates_are_rejected(self) -> None:
        zone = self.config_dict["cameras"]["cam"]["zones"]["hood"]
        for bad in ("1, 2, 3", "10, 10, 5, 20", "a, b, c, d"):
            zone["brightness_fallback"]["coordinates"] = bad
            with self.assertRaises(ValidationError):
                SwatchConfig(**self.config_dict)

    def test_region_brightness_clips_and_handles_grey(self) -> None:
        grey = np.full((10, 10), 200, dtype=np.uint8)
        self.assertEqual(region_brightness(grey, "5, 5, 50, 50"), 200.0)
        self.assertEqual(region_brightness(grey, "20, 20, 30, 30"), 0.0)
