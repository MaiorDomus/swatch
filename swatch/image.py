"""ImageProcessor for getting detectable info from images."""

import datetime
import logging
from typing import Any
import cv2
import numpy as np

from swatch.util import (
    detect_objects,
    fetch_snapshot_bytes,
    mask_image,
    region_brightness,
)
from swatch.config import ObjectConfig, SnapshotModeEnum, SwatchConfig
from swatch.snapshot import SnapshotProcessor

logger = logging.getLogger(__name__)


class ImageProcessor:
    """Processing images with swatch config data."""

    def __init__(
        self,
        config: SwatchConfig,
        snapshot_processor: SnapshotProcessor,
    ) -> None:
        """Create Image Processor"""
        self.config: SwatchConfig = config
        self.snapshot_processor: SnapshotProcessor = snapshot_processor
        self.latest_results: dict[str, Any] = {}

    def __check_image__(
        self,
        crop: Any,
        camera_name: str,
        file_name: str,
        obj_config: ObjectConfig,
    ) -> dict[str, Any]:
        """Check specific image for known color values."""
        snapshot_config = self.config.cameras[camera_name].snapshot_config
        # area=-1 is a sentinel guaranteed to lose to any real match count
        # (including zero), so a variant that matches nothing still produces
        # a well-formed "result": False response instead of a bare {} --
        # which downstream (the HTTP API, then the HA integration) can't
        # distinguish from "no data at all" and would leave callers unable
        # to tell "confirmed off" from "unknown".
        best_fail: dict[str, Any] = {
            "result": False,
            "area": -1,
            "camera_name": camera_name,
        }

        for variant_name, color_variant in obj_config.color_variants.items():
            now_time = datetime.datetime.now().strftime("%H:%M")
            after, before = (
                color_variant.time_range.after,
                color_variant.time_range.before,
            )
            # after > before means the window spans midnight (e.g. 22:00-06:00):
            # valid outside the [before, after) gap rather than inside [after, before].
            in_range = (
                after <= now_time <= before
                if after <= before
                else now_time >= after or now_time <= before
            )

            if not in_range:
                continue

            # A variant can override the object's geometry thresholds (e.g. a
            # night variant needs a larger max_area than the day variant for
            # the same physical light, since camera exposure/gain changes how
            # large it blooms in-frame) -- fall back to the object default for
            # any threshold the variant doesn't override.
            overrides = {
                field: value
                for field in (
                    "min_area",
                    "max_area",
                    "min_ratio",
                    "max_ratio",
                    "min_solidity",
                    "max_solidity",
                )
                if (value := getattr(color_variant, field)) is not None
            }
            effective_obj_config = (
                obj_config.model_copy(update=overrides) if overrides else obj_config
            )

            mask, matches = mask_image(crop, color_variant)
            detected_objects = detect_objects(mask, effective_obj_config)

            if detected_objects:
                # draw bounding boxes on image if enabled
                if snapshot_config.bounding_box:
                    for obj in detected_objects:
                        cv2.rectangle(
                            crop,
                            (obj["box"][0], obj["box"][1]),
                            (obj["box"][2], obj["box"][3]),
                            (0, 255, 0),
                            2,
                        )
                        cv2.rectangle(
                            mask,
                            (obj["box"][0], obj["box"][1]),
                            (obj["box"][2], obj["box"][3]),
                            (0, 255, 0),
                            2,
                        )

                # save the snapshot if enabled
                if snapshot_config.save_detections and snapshot_config.mode in [
                    SnapshotModeEnum.ALL,
                    SnapshotModeEnum.MASK,
                ]:
                    self.snapshot_processor.save_snapshot(
                        camera_name,
                        "",
                        f"detected_{variant_name}_{file_name}_{datetime.datetime.now().strftime('%f')}.jpg",
                        mask,
                    )

                return {
                    "result": True,
                    "variant": variant_name,
                    "camera_name": camera_name,
                    "objects": detected_objects,
                }

            if matches > best_fail.get("area", 0):
                best_fail = {
                    "result": False,
                    "area": matches,
                    "variant": variant_name,
                    "camera_name": camera_name,
                }

            if snapshot_config.save_misses and snapshot_config.mode in [
                SnapshotModeEnum.ALL,
                SnapshotModeEnum.MASK,
            ]:
                self.snapshot_processor.save_snapshot(
                    camera_name,
                    "",
                    f"missed_{variant_name}_{file_name}_{datetime.datetime.now().strftime('%f')}.jpg",
                    mask,
                )

        return best_fail

    def detect(self, camera_name: str, image_url: str) -> dict[str, Any]:
        """Use the default image or $image_url to detect known objects."""
        response: dict[str, Any] = {}

        camera_config = self.config.cameras[camera_name]

        img_bytes = fetch_snapshot_bytes(image_url)

        if img_bytes is None:
            return response

        img = cv2.imdecode(np.asarray(bytearray(img_bytes), dtype=np.uint8), -1)

        for zone_name, zone in camera_config.zones.items():
            response[zone_name] = {}

            coordinates = zone.coordinates.split(", ")

            if img is not None and img.size > 0:
                crop = img[
                    int(coordinates[1]) : int(coordinates[3]),
                    int(coordinates[0]) : int(coordinates[2]),
                ]
            else:
                continue

            # Measured before the object checks: those draw bounding boxes on
            # the crop, which is a view into img.
            brightness = (
                region_brightness(img, zone.brightness_fallback.coordinates)
                if zone.brightness_fallback is not None
                else None
            )

            for object_name in zone.objects:
                snapshot_config = camera_config.snapshot_config
                result = self.__check_image__(
                    crop,
                    camera_name,
                    f"{zone_name}_{object_name}",
                    self.config.objects[object_name],
                )

                if brightness is not None:
                    assert zone.brightness_fallback is not None
                    result["brightness"] = brightness

                    min_brightness = zone.brightness_fallback.min_brightness
                    if (
                        not result.get("result")
                        and min_brightness is not None
                        and brightness >= min_brightness
                    ):
                        result["result"] = True
                        result["variant"] = "brightness"

                if snapshot_config.mode in [
                    SnapshotModeEnum.ALL,
                    SnapshotModeEnum.CROP,
                ]:
                    self.snapshot_processor.save_snapshot(
                        camera_name,
                        zone_name,
                        f"{zone_name}_{datetime.datetime.now().strftime('%f')}.jpg",
                        crop,
                    )

                self.latest_results[object_name] = result
                response[zone_name][object_name] = result

        return response

    def get_latest_result(self, label: str) -> dict[str, Any]:
        """Return latest results for label."""
        if label == "all":
            return self.latest_results

        latest_result: dict[str, Any] | None = self.latest_results.get(label)

        if latest_result:
            return latest_result

        return {"result": False, "area": -1}
