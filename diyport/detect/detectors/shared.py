# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Detector backend served by the local diy-key daemon.

The key owns the model and NPU context. This backend sends the frame to its Unix
socket and maps the returned COCO labels to AI Port's object types. It falls back
to the normal local backends when the socket is absent.
"""
import logging
import os

from .. import modeld
from . import postprocess
from .base import Detector

log = logging.getLogger("aiport-detector")


def _map_results(found, min_score=None):
    results = []
    for item in found:
        label = str(item.get("label") or "")
        mapped = postprocess.map_object_type(label) if label else None
        if not mapped:
            continue
        score = float(item.get("score") or 0.0)
        box = item.get("box") or [0, 0, 0, 0]
        results.append({"objectType": mapped, "label": label, "score": score,
                        "box": tuple(float(v) for v in box)})
    results.sort(key=lambda r: -r["score"])
    if min_score is not None:
        results = [r for r in results if r["score"] >= min_score]
    return results


class SharedDetector(Detector):
    NAME = "shared"
    DEFAULT_MODEL = ""

    @classmethod
    def available(cls, model_path=None):
        if modeld.available():
            return True, ""
        return False, "no local diy-key inference daemon found"

    def __init__(self, model_path=None):
        super().__init__(model_path)
        # The service does its own letterboxing; this size only tells ffmpeg what to decode.
        try:
            self.input_size = int(os.environ.get("AIPORT_MODELD_INPUT_SIZE", "320"))
        except ValueError:
            self.input_size = 320
        if self.input_size <= 0:
            self.input_size = 320
        self._fallback = None

    def _local(self):
        """Load the normal local backend only after the daemon disappears."""
        if self._fallback is None:
            from .. import detectors
            cls = detectors.resolve("auto", None)
            if cls is SharedDetector or cls is RemoteDetector:
                raise OSError("inference daemon is unavailable; no local backend")
            self._fallback = cls(None)
            log.warning("shared detector unavailable; using the local %s backend", cls.NAME)
        return self._fallback

    def detect(self, frame_rgb, min_score=None):
        try:
            found = modeld.detect(frame_rgb)
        except OSError as e:
            log.warning("shared detector request failed: %s", e)
            return self._local().detect(frame_rgb, min_score)
        return _map_results(found, min_score)


class RemoteDetector(SharedDetector):
    NAME = "remote"

    @classmethod
    def available(cls, model_path=None):
        if modeld.remote_available():
            return True, ""
        return False, f"remote inference daemon is not healthy at {modeld.remote_url() or '(unset)'}"

    def detect(self, frame_rgb, min_score=None):
        try:
            found = modeld.detect_remote(frame_rgb)
        except OSError as e:
            log.warning("remote detector request failed: %s", e)
            return self._local().detect(frame_rgb, min_score)
        return _map_results(found, min_score)
