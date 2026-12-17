# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Detector backend served by the local diy-key daemon.

The key owns the model and NPU context. This backend sends the frame to its Unix
socket and maps the returned COCO labels to AI Port's object types. It falls back
to the normal local backends when the socket is absent.
"""
import logging
import math
import os
import threading
import time

from .. import modeld, remote_infer
from . import postprocess
from .base import Detector

log = logging.getLogger("aiport-detector")

# Seconds between looks for a daemon that is away or has not appeared yet.
RETRY_S = 30.0


def _map_results(found, min_score=None):
    results = []
    for item in found:
        label = str(item.get("label") or "")
        mapped = postprocess.map_object_type(label) if label else None
        if not mapped:
            continue
        score = float(item.get("score") or 0.0)
        box = item.get("box") or [0, 0, 0, 0]
        try:
            coords = tuple(float(v) for v in box)
        except (TypeError, ValueError) as e:
            raise ValueError(f"invalid detection box: {box!r}") from e
        if len(coords) != 4 or not all(math.isfinite(v) for v in coords):
            raise ValueError(f"invalid detection box: {box!r}")
        results.append({"objectType": mapped, "label": label, "score": score,
                        "box": coords})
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

    def __init__(self, model_path=None, local=None):
        """`local` is a loaded backend to run until a daemon appears."""
        super().__init__(model_path)
        # The service does its own letterboxing; this size only tells ffmpeg what to decode.
        # It stays fixed: the local backends stretch any frame to their own input.
        try:
            self.input_size = int(os.environ.get("AIPORT_MODELD_INPUT_SIZE", "320"))
        except ValueError:
            self.input_size = 320
        if self.input_size <= 0:
            self.input_size = 320
        if local is not None:
            self.input_size = local.input_size
        self._fallback = local
        self._daemon = None
        self._next_look = time.monotonic() + RETRY_S if local is not None else 0.0
        self._switch = threading.Lock()
        self.remote_only = False

    def _find(self):
        return modeld.discover(wait=0)

    def _send(self, daemon, frame_rgb):
        configured = modeld.remote_url().rstrip("/")
        token = modeld.remote_token() if configured and daemon[1].rstrip("/") == configured else ""
        return modeld.send(daemon, frame_rgb, token=token)

    def _local(self):
        """The local backend, loaded only while the daemon is away."""
        with self._switch:
            if self._fallback is None:
                from .. import detectors
                try:
                    self._fallback = detectors.resolve_local()(None)
                except RuntimeError as e:
                    raise OSError(f"inference daemon is unavailable; {e}") from e
                log.warning("no usable diy-key daemon; using the local %s backend",
                            self._fallback.NAME)
            return self._fallback

    def detect(self, frame_rgb, min_score=None):
        daemon = self._daemon
        if daemon is None and time.monotonic() >= self._next_look:
            self._next_look = time.monotonic() + RETRY_S
            daemon = self._daemon = self._find()
        if daemon:
            try:
                found = self._send(daemon, frame_rgb)
                results = _map_results(found, min_score)
            except (OSError, ValueError, TypeError, AttributeError) as e:
                log.warning("detector daemon at %s failed: %s", daemon[1], e)
                self._daemon = None
                self._next_look = time.monotonic() + RETRY_S
            else:
                if self._fallback is not None:
                    # Only once it has answered a frame: a healthy daemon can refuse them.
                    with self._switch:
                        self._fallback = None
                    log.info("detector now at %s", daemon[1])
                return results
        if self.remote_only:
            return []
        return self._local().detect(frame_rgb, min_score)


class RemoteDetector(SharedDetector):
    NAME = "remote"

    @classmethod
    def available(cls, model_path=None):
        if modeld.remote_url():
            return True, ""
        return False, "remote inference URL is unset"

    def __init__(self, model_path=None, local=None):
        super().__init__(model_path, local)
        self.remote_only = not remote_infer.detector_fallback()

    def _find(self):
        url = modeld.remote_url()
        return ("url", url) if url else None

    def _send(self, daemon, frame_rgb):
        return modeld.send(daemon, frame_rgb, token=modeld.remote_token())
