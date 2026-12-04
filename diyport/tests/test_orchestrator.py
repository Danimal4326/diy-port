# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for the diy-port orchestrator payload, settings and actions."""
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, os.path.join(_ROOT, "stage6_orchestrator")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import client  # noqa: E402
import control  # noqa: E402
import payload  # noqa: E402
import settings  # noqa: E402

for _key in [k for k in os.environ if k.startswith("DIY_ORCHESTRATOR_")]:
    os.environ.pop(_key, None)


def runtime(now, online=True):
    return {
        "written_at": now.isoformat().replace("+00:00", "Z"),
        "cameras": {
            "cam-1": {
                "online": online, "fps": 30, "inference_ms": 38, "frames": 100,
                "analysed": 50, "skipped": 50, "width": 1920, "height": 1080,
                "codec": "h264", "ip": "192.0.2.61",
                "last_frame_age": 1.0 if online else 40.0,
            },
        },
    }


def host():
    return {
        "cpu_percent": 33.3, "mem_used_mb": 1024, "mem_total_mb": 2048,
        "gpu_percent": 10.0, "npu": {"average": 62.0}, "temp": 61.2,
        "storage": {"total_bytes": 1000, "used_bytes": 500},
    }


class TestPayload(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)

    def build(self, rt=None, adopted=True, outage=None):
        return payload.build_report(
            runtime=rt, host=host(),
            identity={"id": "dev", "name": "AI Port", "address": "192.0.2.10",
                      "version": "5.1.12.67"},
            adopted=adopted, console="console.example",
            capabilities=control.CAPABILITIES,
            started_epoch=self.now.timestamp() - 60, now=self.now, outage=outage)

    def test_ok_report(self):
        report = self.build(runtime(self.now))
        self.assertEqual(report["schema"], "diy.info/v1")
        self.assertEqual(report["kind"], "diy-port")
        self.assertEqual(report["instance"]["model"], "UVC AI Port")
        self.assertEqual(report["instance"]["health"], "ok")
        keys = {m["key"] for m in report["metrics"]}
        for key in ("cpu.percent", "gpu.percent", "npu.percent", "mem.used_bytes",
                    "mem.total_bytes", "temp.celsius", "storage.used_bytes",
                    "cameras.online", "cameras.total"):
            self.assertIn(key, keys)
        kinds = [e["kind"] for e in report["entities"]]
        self.assertEqual(kinds.count("camera"), 1)
        self.assertEqual(kinds.count("stream"), 1)
        camera = [e for e in report["entities"] if e["kind"] == "camera"][0]
        states = {s["key"]: s["value"] for s in camera["states"]}
        self.assertEqual(states["ip"], "192.0.2.61")
        self.assertEqual(report["capabilities"], control.CAPABILITIES)

    def test_outage_summary_is_included(self):
        outage = {"start": "2026-12-04T06:00:00Z", "end": "2026-12-04T10:00:00Z",
                  "failures": 12, "last_error": "connection refused", "restarted": True}
        report = self.build(runtime(self.now), outage=outage)
        self.assertEqual(report["outage"], outage)

    def test_offline_camera_degrades(self):
        report = self.build(runtime(self.now, online=False))
        self.assertEqual(report["instance"]["health"], "degraded")
        camera = [e for e in report["entities"] if e["kind"] == "camera"][0]
        self.assertEqual(camera["health"], "error")
        states = {s["key"]: s["value"] for s in camera["states"]}
        self.assertIn("offline", states)
        self.assertEqual(states["ip"], "192.0.2.61")

    def test_camera_detection_metrics_and_totals(self):
        rt = runtime(self.now)
        rt["cameras"]["cam-1"].update({
            "detections": {"person": 4, "vehicle": 2, "animal": 1, "face": 3,
                           "licensePlate": 1},
            "plates_read": 2, "faces_matched": 1,
        })
        rt["cameras"]["cam-2"] = dict(
            rt["cameras"]["cam-1"],
            detections={"person": 1, "vehicle": 0, "animal": 0, "face": 0,
                        "licensePlate": 0},
            plates_read=1, faces_matched=0)
        report = self.build(rt)

        cameras = {e["id"]: e for e in report["entities"] if e["kind"] == "camera"}
        cam = {m["key"]: m for m in cameras["cam-1"]["metrics"]}
        self.assertEqual(cam["detections.person"]["value"], 4)
        self.assertEqual(cam["detections.vehicle"]["value"], 2)
        self.assertEqual(cam["detections.animal"]["value"], 1)
        self.assertEqual(cam["detections.face"]["value"], 3)
        self.assertEqual(cam["detections.license_plate"]["value"], 1)
        self.assertEqual(cam["plates.read"]["value"], 2)
        self.assertEqual(cam["faces.matched"]["value"], 1)
        self.assertEqual(cam["detections.person"]["label"], "Person detections")
        self.assertEqual(cam["plates.read"]["label"], "License plates read")
        for key in ("fps", "inference_ms", "frames", "analysed", "skipped"):
            self.assertIn(key, cam)

        totals = {m["key"]: m for m in report["metrics"]}
        self.assertEqual(totals["detections.total"]["value"], 12)
        self.assertEqual(totals["detections.total"]["label"], "Detections (since start)")
        self.assertEqual(totals["plates.read"]["value"], 3)
        self.assertEqual(totals["faces.matched"]["value"], 1)

    def test_missing_runtime_is_error_when_not_adopted(self):
        report = self.build(None, adopted=False)
        self.assertEqual(report["instance"]["health"], "error")
        self.assertEqual(report["entities"], [])
        states = {s["key"]: s for s in report["states"]}
        self.assertEqual(states["runtime"]["value"], "missing")

    def test_stale_runtime_omits_cameras(self):
        old = self.now - timedelta(seconds=60)
        report = self.build(runtime(old))
        self.assertEqual(report["entities"], [])
        self.assertNotIn("cameras.total", {m["key"] for m in report["metrics"]})


class TestClientConfig(unittest.TestCase):
    def test_url_rejects_credentials_and_queries(self):
        with self.assertRaises(ValueError):
            client.validate_url("https://" + "u:p" + "@orch.example/api/v1/report")
        with self.assertRaises(ValueError):
            client.validate_url("https://orch.example/api/v1/report?x=1")

    def test_url_accepts_plain_http_off_loopback(self):
        client.validate_url("http://orch.example:8080/api/v1/report")
        client.validate_url("http://192.0.2.10:8080/api/v1/report")

    def test_url_rejects_other_schemes_and_missing_hosts(self):
        for bad in ("", "orch.example/api/v1/report", "ftp://orch.example/x",
                    "http:///api/v1/report"):
            with self.assertRaises(ValueError):
                client.validate_url(bad)

    def test_reported_camera_names_normalizes_macs_and_drops_bad_entries(self):
        names = client.reported_camera_names({"camera_names": {
            "02:00:00:00:00:01": "Driveway",
            "02-00-00-00-00-02": "Side gate",
            "020000000003": "  ",
            "020000000004": 7,
        }})
        self.assertEqual(names, {"020000000001": "Driveway",
                                 "020000000002": "Side gate"})
        self.assertEqual(client.reported_camera_names({}), {})
        self.assertEqual(client.reported_camera_names({"camera_names": []}), {})

    def test_post_report_returns_the_response_body(self):
        class Response:
            status = 202
            headers = {}

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self, _n):
                return json.dumps({"accepted": True,
                                   "camera_names": {"020000000001": "Driveway"}}).encode()

        status, body = client.post_report(
            {"endpoint": "http://orch.example/api/v1/report", "key": "diyo_x", "ca": None},
            {"schema": "diy.info/v1"},
            urlopen=lambda *a, **k: Response())
        self.assertEqual(status, 202)
        self.assertEqual(client.reported_camera_names(body), {"020000000001": "Driveway"})


class TestSettings(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name

    def save(self, **kw):
        base = {
            "endpoint": "https://orch.example/api/v1/report",
            "report_key": "diyo_report",
            "control_key": "",
            "interval": 30,
            "ca": "",
        }
        base.update(kw)
        return settings.save(self.d, **base)

    def test_save_file_only_and_summary(self):
        _, err = self.save(control_key="diyo_control")
        self.assertEqual(err, "")
        cfg, err = settings.load(self.d)
        self.assertEqual(err, "")
        self.assertEqual(cfg["source"], "file")
        self.assertEqual(cfg["commands_url"], "https://orch.example/api/v1/commands")
        summary = settings.summary(self.d, allow_env=False)
        self.assertTrue(summary["report_key_set"])
        self.assertTrue(summary["control_key_set"])
        self.assertNotIn("diyo_report", json.dumps(summary))
        self.assertNotIn("diyo_control", json.dumps(summary))

    def test_blank_keys_keep_existing(self):
        self.save(control_key="diyo_control")
        cfg, err = self.save(report_key="", control_key="")
        self.assertEqual(err, "")
        self.assertEqual(cfg["report_key"], "diyo_report")
        self.assertEqual(cfg["control_key"], "diyo_control")

    def test_file_only_save_ignores_environment(self):
        with mock.patch.dict(os.environ, {
                "DIY_ORCHESTRATOR_ENDPOINT": "https://env.example/api/v1/report",
                "DIY_ORCHESTRATOR_KEY": "diyo_env"}):
            _, err = settings.save(
                self.d, endpoint="https://orch.example/api/v1/report",
                report_key="", control_key="", interval=30, ca="", allow_env=False)
            self.assertIn("report key", err)


class TestActions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.instances = [{"name": "main", "state_dir": self.d, "mode": "macvlan"}]
        self.patch = mock.patch.object(control.instance_manager, "list_instances",
                                       return_value=self.instances)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def runner(self):
        return control.Runner(self.d)

    def test_create_passes_parameters_and_warns(self):
        runner = self.runner()
        posts = []
        with mock.patch.object(control.instance_manager, "create_instance",
                               return_value={"name": "lab2", "ip": "192.0.2.20"}) as create:
            runner.handle({"id": "c1", "action": "instance.create",
                           "params": {"name": "lab2", "iface": "eth0", "mac": "fixture-mac"}},
                          lambda *p: posts.append(p))
        create.assert_called_once_with("lab2", parent_iface="eth0", mac="fixture-mac")
        self.assertEqual(posts[0][1], "succeeded")
        self.assertTrue(posts[0][2]["warnings"])

    def test_restart_posts_before_restarting(self):
        runner = self.runner()
        order = []
        with mock.patch.object(control.instance_manager, "refresh_instance",
                               side_effect=lambda name: order.append(("restart", name))):
            runner.handle({"id": "c2", "action": "instance.restart",
                           "params": {"name": "main"}},
                          lambda *p: order.append(("post", p[1])))
        self.assertEqual(order, [("post", "succeeded"), ("restart", "main")])

    def test_restart_happens_even_if_result_post_fails(self):
        runner = self.runner()
        calls = []
        with mock.patch.object(control.instance_manager, "refresh_instance",
                               side_effect=lambda name: calls.append(name)):
            runner.handle({"id": "c2b", "action": "instance.restart",
                           "params": {"name": "main"}},
                          lambda *p: (_ for _ in ()).throw(OSError("offline")))
        self.assertEqual(calls, ["main"])

    def test_wrong_instance_refused(self):
        runner = self.runner()
        posts = []
        runner.handle({"id": "c3", "action": "instance.restart",
                       "params": {"name": "other"}}, lambda *p: posts.append(p))
        self.assertEqual(posts[0][1], "failed")
        self.assertIn("wrong_instance", posts[0][3])

    def test_rename_refused_with_camera(self):
        runner = self.runner()
        posts = []
        with mock.patch.object(control, "_camera_count", return_value=1):
            runner.handle({"id": "c4", "action": "instance.rename",
                           "params": {"name": "main", "new_name": "lab"}},
                          lambda *p: posts.append(p))
        self.assertEqual(posts[0][1], "failed")
        self.assertIn("camera is paired", posts[0][3])

    def test_rename_posts_before_restart(self):
        runner = self.runner()
        order = []
        with mock.patch.object(control, "_camera_count", return_value=0), \
                mock.patch.object(control.config, "set_device_name",
                                  side_effect=lambda *a: order.append(("name", a[1]))), \
                mock.patch.object(control.instance_manager, "refresh_instance",
                                  side_effect=lambda name: order.append(("restart", name))):
            runner.handle({"id": "c5", "action": "instance.rename",
                           "params": {"name": "main", "new_name": "lab"}},
                          lambda *p: order.append(("post", p[1])))
        self.assertEqual(order, [("name", "lab"), ("post", "succeeded"), ("restart", "main")])

    def test_destroy_requires_confirm_and_posts_before(self):
        runner = self.runner()
        posts = []
        runner.handle({"id": "c6", "action": "instance.destroy",
                       "params": {"name": "main", "confirm_name": "wrong"}},
                      lambda *p: posts.append(p))
        self.assertEqual(posts[0][1], "failed")

        order = []
        with mock.patch.object(control.instance_manager, "destroy_instance",
                               side_effect=lambda name, keep_state=False:
                               order.append(("destroy", name, keep_state))):
            runner.handle({"id": "c7", "action": "instance.destroy",
                           "params": {"name": "main", "confirm_name": "main"}},
                          lambda *p: order.append(("post", p[1])))
        self.assertEqual(order, [("post", "succeeded"), ("destroy", "main", True)])

    def test_duplicate_posts_same_result_without_redoing(self):
        runner = self.runner()
        posts = []
        calls = []
        with mock.patch.object(control.instance_manager, "refresh_instance",
                               side_effect=lambda name: calls.append(name)):
            runner.handle({"id": "c8", "action": "instance.restart",
                           "params": {"name": "main"}}, lambda *p: posts.append(p))
            runner.handle({"id": "c8", "action": "instance.restart",
                           "params": {"name": "main"}}, lambda *p: posts.append(p))
        self.assertEqual(calls, ["main"])
        self.assertEqual([p[1] for p in posts], ["succeeded", "succeeded"])

    def test_list_is_host_level(self):
        runner = self.runner()
        posts = []
        runner.handle({"id": "c9", "action": "instance.list", "params": {}},
                      lambda *p: posts.append(p))
        self.assertEqual(posts[0][1], "succeeded")
        self.assertIn("instances", posts[0][2])


if __name__ == "__main__":
    unittest.main()
