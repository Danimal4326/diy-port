# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 The DIY-Port project
"""The bounded activity log the web UI reads."""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from diyport.host import activity


class TestActivity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def test_record_and_read(self):
        activity.record(self.d, "detections", camera="cam-1", detail="person", total_ms=12.5)
        events, counters, stages = activity.read(self.d)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["cap"], "detections")
        self.assertEqual(events[0]["camera"], "cam-1")
        self.assertEqual(events[0]["detail"], "person")
        self.assertEqual(counters["detections"], {"ok": 1, "failed": 0})
        self.assertEqual(stages, {})
        self.assertEqual(os.stat(os.path.join(self.d, activity.FILE_NAME)).st_mode & 0o777,
                         0o600)

    def test_failed_and_stage_average(self):
        activity.record(self.d, "plates_read", ok=False, camera="cam-1")
        activity.record(self.d, "detections", stages={"detect": 10.0, "enrich": 4.0})
        activity.record(self.d, "detections", stages={"detect": 20.0, "enrich": 6.0})
        _, counters, stages = activity.read(self.d)
        self.assertEqual(counters["plates"], {"ok": 0, "failed": 1})
        self.assertEqual(counters["detections"], {"ok": 2, "failed": 0})
        self.assertEqual(stages["detect"], 15.0)
        self.assertEqual(stages["enrich"], 5.0)

    def test_events_older_than_the_window_are_not_counted(self):
        old = datetime.now(timezone.utc) - timedelta(hours=25)
        activity.record(self.d, "faces_matched", at=old)
        events, counters, _ = activity.read(self.d)
        self.assertEqual(len(events), 1)
        self.assertEqual(counters, {})

    def test_capability_map(self):
        self.assertEqual(activity.capability("plates_read"), "plates")
        self.assertEqual(activity.capability("faces_matched"), "faces")
        self.assertEqual(activity.capability("other"), "other")

    def test_clear(self):
        activity.record(self.d, "detections")
        activity.clear(self.d)
        self.assertEqual(activity.read(self.d), ([], {}, {}))
        activity.clear(self.d)  # missing is a no-op

    def test_trim_keeps_the_newest(self):
        with mock.patch.object(activity, "MAX_BYTES", 1), \
                mock.patch.object(activity, "KEEP_LINES", 2):
            for i in range(5):
                activity.record(self.d, "detections", detail=str(i))
        events, _, _ = activity.read(self.d)
        self.assertEqual([e["detail"] for e in events], ["4", "3"])

    def test_record_never_raises(self):
        activity.record("/proc/does-not-exist", "detections")
        activity.record("", "detections")


if __name__ == "__main__":
    unittest.main()
