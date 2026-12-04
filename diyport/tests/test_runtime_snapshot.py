# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the avclient runtime snapshot."""
import json
import os
import stat
import sys
import tempfile
import time
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import avclient  # noqa: E402
import runtime_snapshot  # noqa: E402


class TestRuntimeFile(unittest.TestCase):
    def test_build_and_write(self):
        with tempfile.TemporaryDirectory() as d:
            path = runtime_snapshot.write(d, {"cam-1": {"online": True}})
            self.assertEqual(path, os.path.join(d, "runtime.json"))
            self.assertEqual(stat.S_IMODE(os.stat(path).st_mode), 0o600)
            with open(path) as f:
                data = json.load(f)
            self.assertIn("written_at", data)
            self.assertEqual(data["cameras"]["cam-1"]["online"], True)


class TestCameraSnapshot(unittest.TestCase):
    def test_online_and_offline_cameras(self):
        now = time.monotonic()
        active = {
            "cam-1": object(),
        }
        counters = {
            "cam-1": {"t0": now - 60, "first_seq": 100, "last_seq": 160,
                      "analysed": 30, "busy_s": 1.5},
        }
        with mock.patch.object(avclient, "_active_streams", active), \
                mock.patch.object(avclient, "_stream_points", {"cam-1": 1, "cam-2": 1}), \
                mock.patch.object(avclient, "_stream_probe", {
                    "cam-1": {"codec": "h264", "width": 1920, "height": 1080, "fps": 30},
                }), \
                mock.patch.object(avclient, "_stream_dims", {"cam-1": (1920, 1080)}), \
                mock.patch.object(avclient, "_camera_ip", {"cam-1": "192.0.2.61"}), \
                mock.patch.object(avclient, "_last_frame_at", {"cam-1": now - 1.0}), \
                mock.patch.object(avclient, "_frame_stats", counters):
            snapshot = avclient._camera_snapshot()

        self.assertEqual(set(snapshot), {"cam-1", "cam-2"})
        cam = snapshot["cam-1"]
        self.assertTrue(cam["online"])
        self.assertEqual(cam["frames"], 60)
        self.assertEqual(cam["analysed"], 30)
        self.assertEqual(cam["skipped"], 30)
        self.assertEqual(cam["inference_ms"], 50.0)
        self.assertEqual((cam["width"], cam["height"], cam["codec"]), (1920, 1080, "h264"))
        self.assertEqual(cam["ip"], "192.0.2.61")
        self.assertFalse(snapshot["cam-2"]["online"])
        self.assertIsNone(snapshot["cam-2"]["ip"])
        self.assertIsNone(snapshot["cam-2"]["last_frame_age"])


if __name__ == "__main__":
    unittest.main()
