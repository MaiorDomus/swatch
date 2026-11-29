"""Hand gestures as a voice satellite trigger.

A GestureWatcher reads a camera's video with ffmpeg at a few frames per
second, cuts the configured zones out of each frame, enlarges them, and runs
MediaPipe's Gesture Recognizer on each. A gesture held in one zone for
hold_frames frames in a row calls on_gesture(zone).

Zones are needed because MediaPipe's palm detector works on a downscaled
image: in a whole wide-angle room view, a hand a few metres away is too
small to be found at all. Cut out and scaled up to zone_width, the same
hand is big enough.
"""

from __future__ import annotations

import logging
import multiprocessing
import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from swatch.audio import rtsp_has_tls_verify
from swatch.config import GestureConfig

logger = logging.getLogger(__name__)

BUILTIN_MODEL = Path(__file__).parent / "voice_models" / "gesture_recognizer.task"
RECONNECT_BACKOFF_SECONDS = 5.0


class Recognizer(Protocol):
    def score(self, rgb: np.ndarray) -> float:
        """The best score of the wanted gesture in rgb (0 if absent)."""


class MediaPipeRecognizer:
    """MediaPipe's Gesture Recognizer, scoring one gesture."""

    def __init__(self, config: GestureConfig) -> None:
        # Imported here: mediapipe is large and only needed with gestures.
        import mediapipe as mp
        from mediapipe.tasks import python as mp_tasks
        from mediapipe.tasks.python import vision

        self._mp = mp
        self.gesture = config.gesture
        options = vision.GestureRecognizerOptions(
            base_options=mp_tasks.BaseOptions(
                model_asset_path=str(config.model_path or BUILTIN_MODEL)
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=4,
            min_hand_detection_confidence=config.min_hand_confidence,
            min_hand_presence_confidence=config.min_hand_confidence,
            min_tracking_confidence=config.min_hand_confidence,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)

    def score(self, rgb: np.ndarray) -> float:
        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
        )
        result = self._recognizer.recognize(image)
        best = 0.0

        for categories in result.gestures:
            top = categories[0]

            if top.category_name == self.gesture:
                best = max(best, top.score)

        return best

    def close(self) -> None:
        self._recognizer.close()


class GestureWatcher(threading.Thread):
    """Watches a video stream for a held gesture, while active.

    Inactive (Home Assistant not connected, or active_entities off), no ffmpeg
    runs at all. While busy() (a run is already going), frames are read but
    not checked, so nothing triggers mid-run and the held count starts over.
    """

    def __init__(
        self,
        config: GestureConfig,
        stop_event: multiprocessing.Event,
        on_gesture: Callable[[str], None],
        name: str | None = None,
        busy: Callable[[], bool] = lambda: False,
        recognizer: Recognizer | None = None,
        zone_active: Callable[[str], bool] = lambda zone: True,
    ) -> None:
        threading.Thread.__init__(self, daemon=True)
        self.name = f"gesture_{name}" if name else "gesture"
        self.config = config
        self.stop_event = stop_event
        self.on_gesture = on_gesture
        self.busy = busy
        self.zone_active = zone_active
        self._recognizer = recognizer
        self._active = threading.Event()
        self._wake = threading.Event()

        zones = config.zones.values()
        # ffmpeg crops to the box around every zone, so far less than a
        # whole 4K frame goes through the pipe.
        self.crop_x = min(z.x for z in zones)
        self.crop_y = min(z.y for z in zones)
        self.crop_width = max(z.x + z.width for z in zones) - self.crop_x
        self.crop_height = max(z.y + z.height for z in zones) - self.crop_y
        self.hold_frames = config.hold_frames
        self._streaks = {zone: 0 for zone in config.zones}
        self._last_trigger = -float("inf")

    # -- control (any thread) ------------------------------------------------

    @property
    def active(self) -> bool:
        return self._active.is_set()

    def set_active(self, active: bool) -> None:
        if active == self._active.is_set():
            return

        logger.info("%s %s", self.name, "watching" if active else "paused")

        if active:
            self._active.set()
        else:
            self._active.clear()

        self._wake.set()

    # -- frames --------------------------------------------------------------

    def _zone_image(self, frame: np.ndarray, zone: Any) -> np.ndarray:
        x = zone.x - self.crop_x
        y = zone.y - self.crop_y
        crop = frame[y : y + zone.height, x : x + zone.width]
        scale = self.config.zone_width / crop.shape[1]

        if scale == 1:
            return crop

        return cv2.resize(
            crop,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
        )

    def process_frame(self, frame: np.ndarray, now: float | None = None) -> str | None:
        """Check one (cropped, RGB) frame; the zone the gesture was just held
        in for hold_frames frames, else None."""
        now = time.monotonic() if now is None else now

        if self.busy() or now - self._last_trigger < self.config.cooldown_seconds:
            self._reset_streaks()
            return None

        assert self._recognizer is not None

        for name, zone in self.config.zones.items():
            if not self.zone_active(name):
                self._streaks[name] = 0
                continue

            score = self._recognizer.score(self._zone_image(frame, zone))

            if score >= self.config.min_score and score > 0:
                self._streaks[name] += 1
            else:
                self._streaks[name] = 0

            if self._streaks[name] >= self.hold_frames:
                logger.info(
                    "%s: %s held in zone %s (score %.2f)",
                    self.name,
                    self.config.gesture,
                    name,
                    score,
                )
                self._last_trigger = now
                self._reset_streaks()
                return name

        return None

    def _reset_streaks(self) -> None:
        for name in self._streaks:
            self._streaks[name] = 0

    # -- stream --------------------------------------------------------------

    def _build_ffmpeg_cmd(self) -> list[str]:
        url = self.config.rtsp_url
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]

        if url.startswith("rtsps") and rtsp_has_tls_verify():
            cmd += ["-tls_verify", "0"]

        if url.startswith("rtsp"):
            cmd += [
                "-rtsp_transport",
                "tcp",
                "-allowed_media_types",
                "video",
                "-timeout",
                "15000000",
            ]
        else:
            cmd += ["-re"]  # a local file (tests): pace it like a live stream

        cmd += [
            "-i",
            url,
            "-an",
            "-vf",
            f"fps={self.config.fps},crop={self.crop_width}:{self.crop_height}"
            f":{self.crop_x}:{self.crop_y}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        return cmd

    def process_stream(self) -> None:
        """One ffmpeg session, until it ends, stop_event is set, or the
        watcher is paused."""
        frame_bytes = self.crop_width * self.crop_height * 3
        process = subprocess.Popen(
            self._build_ffmpeg_cmd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

        try:
            assert process.stdout is not None

            while not self.stop_event.is_set() and self.active:
                raw = process.stdout.read(frame_bytes)

                if len(raw) < frame_bytes:
                    break

                frame = np.frombuffer(raw, np.uint8).reshape(
                    self.crop_height, self.crop_width, 3
                )
                zone = self.process_frame(frame)

                if zone is not None:
                    try:
                        self.on_gesture(zone)
                    except Exception:
                        logger.exception("%s: gesture handler failed", self.name)
        finally:
            process.terminate()

            try:
                _, stderr = process.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                _, stderr = process.communicate()

            self._reset_streaks()

            if process.returncode not in (0, None, -15, 255):
                logger.warning(
                    "ffmpeg for %s exited with code %s: %s",
                    self.name,
                    process.returncode,
                    (stderr or b"").decode(errors="replace").strip()[-500:],
                )

    def run(self) -> None:
        logger.info("Starting %s", self.name)

        while not self.stop_event.is_set():
            if not self.active:
                self._wake.wait(1.0)
                self._wake.clear()
                continue

            try:
                if self._recognizer is None:
                    self._recognizer = MediaPipeRecognizer(self.config)

                self.process_stream()
            except Exception:
                logger.exception("%s crashed, retrying", self.name)

            if self.active and self.stop_event.wait(RECONNECT_BACKOFF_SECONDS):
                break

        close = getattr(self._recognizer, "close", None)

        if close is not None:
            close()

        logger.info("Stopping %s", self.name)
