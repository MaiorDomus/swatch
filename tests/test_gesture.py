"""Tests for voice satellite gestures."""

import asyncio
import multiprocessing
import unittest
from typing import Any

import numpy as np
import pydantic
from aioesphomeapi import APIClient

from swatch.config import GestureConfig, VoiceSatelliteConfig
from swatch.gesture import GestureWatcher
from swatch.voice import VoiceSatellite, VoiceSatelliteServer


def gesture_config(**overrides: Any) -> GestureConfig:
    return GestureConfig.model_validate(
        {
            "rtsp_url": "unused",
            "zones": {
                "chair": {"x": 100, "y": 200, "width": 40, "height": 30},
                "kitchen": {"x": 300, "y": 50, "width": 20, "height": 20},
            },
            **overrides,
        }
    )


class FakeRecognizer:
    """Scores a zone image by its top-left pixel's red value / 255."""

    def __init__(self) -> None:
        self.shapes: list[tuple[int, ...]] = []

    def score(self, rgb: np.ndarray) -> float:
        self.shapes.append(rgb.shape)
        return float(rgb[0, 0, 0]) / 255


class FakeWatcher:
    def __init__(self) -> None:
        self.active: list[bool] = []

    def set_active(self, active: bool) -> None:
        self.active.append(active)


class TestGestureConfig(unittest.TestCase):
    def test_hold_frames(self) -> None:
        assert gesture_config().hold_frames == 3
        assert gesture_config(fps=2, hold_seconds=1).hold_frames == 2
        assert gesture_config(hold_seconds=0).hold_frames == 1

    def test_needs_a_zone(self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            gesture_config(zones={})

    def test_unknown_gesture(self) -> None:
        with self.assertRaises(pydantic.ValidationError):
            gesture_config(gesture="Wave")

    def test_satellite_has_no_gesture_by_default(self) -> None:
        config = VoiceSatelliteConfig.model_validate(
            {"name": "x", "rtsp_url": "unused"}
        )
        assert config.gesture is None


class TestGestureWatcher(unittest.TestCase):
    def setUp(self) -> None:
        self.recognizer = FakeRecognizer()
        self.busy = False
        self.watcher = GestureWatcher(
            gesture_config(),
            multiprocessing.Event(),
            lambda zone: None,
            busy=lambda: self.busy,
            recognizer=self.recognizer,
        )
        # The frame ffmpeg delivers: the box around both zones.
        self.shape = (self.watcher.crop_height, self.watcher.crop_width, 3)

    def frame(self, chair: int = 0, kitchen: int = 0) -> np.ndarray:
        frame = np.zeros(self.shape, np.uint8)
        # Zone positions relative to the crop box at (100, 50).
        frame[150:180, 0:40, 0] = chair
        frame[0:20, 200:220, 0] = kitchen
        return frame

    def test_crop_box_covers_every_zone(self) -> None:
        w = self.watcher
        assert (w.crop_x, w.crop_y) == (100, 50)
        assert (w.crop_width, w.crop_height) == (220, 180)
        assert "crop=220:180:100:50" in " ".join(w._build_ffmpeg_cmd())

    def test_zones_are_scaled_to_zone_width(self) -> None:
        self.watcher.process_frame(self.frame(), now=0)
        assert self.recognizer.shapes == [(480, 640, 3), (640, 640, 3)]

    def test_triggers_after_held_frames(self) -> None:
        results = [
            self.watcher.process_frame(self.frame(chair=255), now=t) for t in range(4)
        ]
        assert results == [None, None, "chair", None]

    def test_a_missed_frame_starts_over(self) -> None:
        w = self.watcher
        assert w.process_frame(self.frame(chair=255), now=0) is None
        assert w.process_frame(self.frame(chair=255), now=0.25) is None
        assert w.process_frame(self.frame(), now=0.5) is None
        assert w.process_frame(self.frame(chair=255), now=0.75) is None
        assert w.process_frame(self.frame(chair=255), now=1.0) is None
        assert w.process_frame(self.frame(chair=255), now=1.25) == "chair"

    def test_frames_in_different_zones_dont_add_up(self) -> None:
        w = self.watcher
        assert w.process_frame(self.frame(chair=255), now=0) is None
        assert w.process_frame(self.frame(kitchen=255), now=0.25) is None
        assert w.process_frame(self.frame(chair=255), now=0.5) is None

    def test_low_scores_dont_count(self) -> None:
        for t in range(5):
            assert self.watcher.process_frame(self.frame(kitchen=100), now=t) is None

    def test_cooldown(self) -> None:
        w = self.watcher
        for t in (0, 0.25, 0.5):
            result = w.process_frame(self.frame(chair=255), now=t)
        assert result == "chair"
        for t in (1, 1.25, 1.5, 4, 4.25, 4.5):
            assert w.process_frame(self.frame(chair=255), now=t) is None
        assert w.process_frame(self.frame(chair=255), now=5.75) is None
        assert w.process_frame(self.frame(chair=255), now=6.0) is None
        assert w.process_frame(self.frame(chair=255), now=6.25) == "chair"

    def test_nothing_while_busy(self) -> None:
        self.busy = True
        for t in range(5):
            assert self.watcher.process_frame(self.frame(chair=255), now=t) is None
        assert self.recognizer.shapes == []  # not even checked

    def test_set_active(self) -> None:
        assert not self.watcher.active
        self.watcher.set_active(True)
        assert self.watcher.active
        self.watcher.set_active(False)
        assert not self.watcher.active


class TestSatelliteGestures(unittest.IsolatedAsyncioTestCase):
    """The satellite's side, against aioesphomeapi's client as Home
    Assistant."""

    async def asyncSetUp(self) -> None:
        self.stop_event = multiprocessing.Event()
        config = VoiceSatelliteConfig.model_validate(
            {
                "name": "living_room",
                "rtsp_url": "unused",
                "port": 0,
                "gesture": gesture_config(
                    active_entities=[
                        "binary_sensor.living_room_occupancy",
                        "binary_sensor.kitchen_occupancy",
                    ]
                ).model_dump(),
            }
        )
        self.satellite = VoiceSatellite(config)
        self.watcher = FakeWatcher()
        self.satellite.attach_gesture_watcher(self.watcher)
        self.server = VoiceSatelliteServer([self.satellite], self.stop_event)
        self.server.start()
        assert self.server.ready.wait(10)

        self.client = APIClient("127.0.0.1", self.satellite.port, None)
        await self.client.connect(login=True)
        self.starts: list[str | None] = []

        async def handle_start(
            conversation_id: str, flags: int, audio_settings: Any, phrase: str | None
        ) -> int:
            self.starts.append(phrase)
            return 0

        async def handle_stop(abort: bool) -> None:
            pass

        self.client.subscribe_voice_assistant(
            handle_start=handle_start, handle_stop=handle_stop
        )
        self.subscribed: list[tuple[str, str | None]] = []
        self.client.subscribe_home_assistant_states(
            lambda entity_id, attribute: self.subscribed.append((entity_id, attribute))
        )
        await asyncio.sleep(0.2)

    async def asyncTearDown(self) -> None:
        await self.client.disconnect()
        self.stop_event.set()
        self.server.join(10)

    async def test_follows_the_active_entity(self) -> None:
        assert self.subscribed == [
            ("binary_sensor.living_room_occupancy", ""),
            ("binary_sensor.kitchen_occupancy", ""),
        ]
        assert self.watcher.active[-1] is False  # until HA says it's on

        self.client.send_home_assistant_state(
            "binary_sensor.living_room_occupancy", None, "on"
        )
        await asyncio.sleep(0.2)
        assert self.watcher.active[-1] is True

        self.client.send_home_assistant_state(
            "binary_sensor.living_room_occupancy", None, "off"
        )
        await asyncio.sleep(0.2)
        assert self.watcher.active[-1] is False

    async def test_any_entity_on_is_enough(self) -> None:
        send = self.client.send_home_assistant_state
        send("binary_sensor.living_room_occupancy", None, "on")
        send("binary_sensor.kitchen_occupancy", None, "on")
        send("binary_sensor.living_room_occupancy", None, "off")
        await asyncio.sleep(0.2)
        assert self.watcher.active[-1] is True

        send("binary_sensor.kitchen_occupancy", None, "unavailable")
        await asyncio.sleep(0.2)
        assert self.watcher.active[-1] is False

    async def test_other_entities_are_ignored(self) -> None:
        self.client.send_home_assistant_state("binary_sensor.other", None, "on")
        await asyncio.sleep(0.2)
        assert self.watcher.active[-1] is False

    async def test_paused_when_home_assistant_disconnects(self) -> None:
        self.client.send_home_assistant_state(
            "binary_sensor.living_room_occupancy", None, "on"
        )
        await asyncio.sleep(0.2)
        await self.client.disconnect()
        await asyncio.sleep(0.2)
        assert self.watcher.active[-1] is False

    async def test_gesture_starts_a_run(self) -> None:
        self.satellite.on_gesture("chair")
        await asyncio.sleep(0.2)
        assert self.starts == [None]
        assert self.satellite.pipeline_active

        self.satellite.on_gesture("chair")  # ignored mid-run
        await asyncio.sleep(0.2)
        assert self.starts == [None]


class TestSatelliteGesturesWithoutEntity(unittest.TestCase):
    def test_active_once_home_assistant_subscribes(self) -> None:
        config = VoiceSatelliteConfig.model_validate(
            {
                "name": "x",
                "rtsp_url": "unused",
                "gesture": gesture_config().model_dump(),
            }
        )
        satellite = VoiceSatellite(config)
        watcher = FakeWatcher()
        satellite.attach_gesture_watcher(watcher)
        assert watcher.active == [False]

        satellite._connection = object()  # type: ignore[assignment]
        satellite._va_subscribed = True
        satellite._update_gesture_active()
        assert watcher.active[-1] is True


class TestZoneEntities(unittest.TestCase):
    def setUp(self) -> None:
        zones = gesture_config().model_dump()["zones"]
        zones["kitchen"]["active_entities"] = ["binary_sensor.kitchen_person"]
        self.config = gesture_config(
            zones=zones, active_entities=["binary_sensor.living_room"]
        )

    def test_all_entities(self) -> None:
        assert self.config.all_entities == [
            "binary_sensor.living_room",
            "binary_sensor.kitchen_person",
        ]

    def test_inactive_zone_is_skipped(self) -> None:
        recognizer = FakeRecognizer()
        on = {"kitchen": False}
        watcher = GestureWatcher(
            self.config,
            multiprocessing.Event(),
            lambda zone: None,
            recognizer=recognizer,
            zone_active=lambda zone: on.get(zone, True),
        )
        frame = np.zeros((watcher.crop_height, watcher.crop_width, 3), np.uint8)
        frame[0:20, 200:220, 0] = 255  # kitchen zone
        assert [watcher.process_frame(frame, now=t) for t in range(4)] == [None] * 4
        assert recognizer.shapes == [(480, 640, 3)] * 4  # only the chair checked

        on["kitchen"] = True
        assert [watcher.process_frame(frame, now=t) for t in range(4, 7)] == [
            None,
            None,
            "kitchen",
        ]

    def test_satellite_zone_follows_its_entity(self) -> None:
        config = VoiceSatelliteConfig.model_validate(
            {"name": "x", "rtsp_url": "unused", "gesture": self.config.model_dump()}
        )
        satellite = VoiceSatellite(config)
        satellite.attach_gesture_watcher(FakeWatcher())
        satellite._connection = object()  # type: ignore[assignment]
        satellite._va_subscribed = True
        satellite.handle_entity_state("binary_sensor.living_room", "", "on")
        assert satellite.gesture_zone_active("chair")
        assert not satellite.gesture_zone_active("kitchen")

        satellite.handle_entity_state("binary_sensor.kitchen_person", "", "on")
        assert satellite.gesture_zone_active("kitchen")
        satellite.handle_entity_state("binary_sensor.kitchen_person", "", "off")
        assert not satellite.gesture_zone_active("kitchen")
        assert not satellite.gesture_zone_active("nope")
