# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 The DIY-Port project
"""The instance/systemd target adapter."""
import os
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from diyport.targets import targets


class ImmediateThread:
    def __init__(self, target=None, **_kwargs):
        self._target = target

    def start(self):
        self._target()


class TestTargets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        targets._CACHE.clear()

    def test_systemd_instance(self):
        with mock.patch.object(targets, "_which", return_value="/bin/systemctl"), \
                mock.patch.object(targets, "_unit_exists", return_value=True):
            info = targets.detect(self.d, instance="main")
        self.assertEqual(info["kind"], "systemd")
        self.assertEqual(info["unit"], "aiport-instance-main.service")
        self.assertEqual(info["env_file"], os.path.join(self.d, "diyport.env"))
        self.assertEqual(info["restart"], "systemd")

    def test_default_instance_has_no_unit(self):
        info = targets.detect(self.d, instance="default")
        self.assertEqual(info["unit"], "")
        self.assertEqual(info["kind"], "standalone")

    def test_docker(self):
        with mock.patch.dict(os.environ, {"DIYPORT_CONTAINER": "1"}):
            info = targets.detect(self.d, instance="main")
        self.assertEqual(info["kind"], "docker")
        self.assertEqual(info["restart"], "recreate")

    def test_darwin(self):
        info = targets.detect(self.d, instance="main", platform="darwin")
        self.assertEqual(info["kind"], "launchd")
        self.assertEqual(info["env_file"], os.path.join(self.d, "diyport.env"))

    def test_restart_systemd(self):
        with mock.patch.object(targets, "_which", return_value="/bin/systemctl"), \
                mock.patch.object(targets, "_unit_exists", return_value=True), \
                mock.patch.object(targets.threading, "Thread", ImmediateThread), \
                mock.patch.object(targets.time, "sleep"), \
                mock.patch.object(targets.subprocess, "run") as run:
            out = targets.restart(self.d, instance="main")
        self.assertTrue(out["scheduled"])
        run.assert_called_once_with(["systemctl", "restart", "aiport-instance-main.service"],
                                    capture_output=True, timeout=30)

    def test_restart_darwin_touches_the_file(self):
        with mock.patch.object(targets.threading, "Thread", ImmediateThread), \
                mock.patch.object(targets.time, "sleep"):
            out = targets.restart(self.d, instance="main", platform="darwin")
        self.assertTrue(out["scheduled"])
        self.assertTrue(os.path.exists(os.path.join(self.d, "restart")))

    def test_restart_docker_asks_for_compose(self):
        with mock.patch.dict(os.environ, {"DIYPORT_CONTAINER": "1"}):
            out = targets.restart(self.d, instance="main")
        self.assertFalse(out["scheduled"])
        self.assertIn("docker compose", out["message"])

    def test_logs_use_journalctl_and_redact(self):
        done = mock.Mock(returncode=0, stdout="rtsp://user:pass@camera/stream\n")
        with mock.patch.object(targets, "_which", return_value="/bin/journalctl"), \
                mock.patch.object(targets, "_unit_exists", return_value=True), \
                mock.patch.object(targets.subprocess, "run", return_value=done):
            out = targets.logs(self.d, "instance", 20, instance="main")
        self.assertTrue(out["ok"])
        self.assertIn("<redacted>@", out["text"])
        self.assertIn("journalctl -u aiport-instance-main.service", out["source"])

    def test_service_rows(self):
        with mock.patch.object(targets, "_which", return_value="/bin/systemctl"), \
                mock.patch.object(targets, "_unit_exists", return_value=True), \
                mock.patch.object(targets, "_unit_stats",
                                  return_value={"state": "active/running", "uptime_s": 60,
                                                "rss_bytes": 1024}), \
                mock.patch.object(targets, "_service_unit_state", return_value="active"):
            rows = targets.service_rows(
                self.d, {"AIPORT_DETECTOR": "cpu"},
                orchestrator={"endpoint": "http://orch.example"}, instance="main")
        ids = [row["id"] for row in rows]
        self.assertEqual(ids, ["instance", "webui", "detector", "orchestrator"])
        self.assertEqual(rows[2]["state"], "configured")

    def test_test_path(self):
        path = os.path.join(self.d, "model.onnx")
        with open(path, "w") as f:
            f.write("x")
        out = targets.test_path(path)
        self.assertTrue(out["ok"])
        self.assertEqual(out["kind"], "file")
        self.assertFalse(targets.test_path(os.path.join(self.d, "missing"))["ok"])

    def test_test_endpoint_rejects_bad_urls(self):
        self.assertFalse(targets.test_endpoint("")["ok"])
        self.assertFalse(targets.test_endpoint("file:///etc/passwd")["ok"])

    def test_hours_minutes(self):
        self.assertEqual(targets.hours_minutes(None), "")
        self.assertEqual(targets.hours_minutes(0), "0 m")
        self.assertEqual(targets.hours_minutes(90), "1 m")
        self.assertEqual(targets.hours_minutes(3700), "1 h 1 m")
        self.assertEqual(targets.hours_minutes(90000), "1 d 1 h")


    def test_instance_unit_loads_its_env_file(self):
        from diyport.targets import instance_manager
        unit = instance_manager._build_unit({
            "name": "main", "mode": "physical", "iface": "eth0",
            "mac": "FCECDA000001", "device_id": "id", "hostname": "h",
            "state_dir": "/tmp/state",
        })
        self.assertIn("EnvironmentFile=-/tmp/state/diyport.env", unit)


if __name__ == "__main__":
    unittest.main()
