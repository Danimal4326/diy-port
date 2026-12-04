# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 The DIY-Port project
"""sysinfo_server bind defaults and per-instance orchestrator settings."""
import io
import json
import os
import re
import shutil
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from unittest import mock
from urllib import request

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
_ORCH = os.path.join(_ROOT, "stage6_orchestrator")
for _path in (_ROOT, _ORCH):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import sysinfo_server  # noqa: E402
import settings as orch_settings  # noqa: E402


class TestBindDefault(unittest.TestCase):
    def _bind(self, *argv):
        with mock.patch.object(sysinfo_server, "ThreadingHTTPServer") as server, \
                mock.patch.object(sys, "argv", ["sysinfo_server.py", *argv]):
            sysinfo_server.main()
        return server.call_args[0][0]

    def test_default_is_loopback(self):
        self.assertEqual(self._bind(), ("127.0.0.1", 8090))

    def test_explicit_lan_bind_is_kept(self):
        self.assertEqual(self._bind("--bind-ip", "0.0.0.0", "--port", "9000"),
                         ("0.0.0.0", 9000))


class TestOrchestratorTargets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.default = os.path.join(self.d, "default")
        os.makedirs(self.default)
        with open(os.path.join(self.d, "adopt_state.json"), "w") as f:
            json.dump({"hosts": ["console.example:7442"], "token": "x"}, f)
        with open(os.path.join(self.d, "runtime.json"), "w") as f:
            json.dump({"written_at": "2026-12-03T12:00:00Z",
                       "cameras": {"cam-1": {"online": True}}}, f)
        orch_settings.save(self.d, endpoint="https://orch.example/api/v1/report",
                           report_key="diyo_report", control_key="",
                           interval=30, ca="", allow_env=False)

    def _targets(self):
        with mock.patch.object(sysinfo_server, "list_instances", return_value=[
                {"name": "main", "state_dir": self.d, "mode": "macvlan",
                 "running": True, "ip": "192.0.2.10"}]), \
                mock.patch.object(sysinfo_server.config, "default_state_dir",
                                  return_value=self.default):
            return sysinfo_server.orchestrator_targets()

    def test_registry_and_default_are_both_listed(self):
        targets = self._targets()
        by_name = {t["name"]: t for t in targets}
        self.assertEqual(set(by_name), {"main", "default"})
        main = by_name["main"]
        self.assertTrue(main["adopted"])
        self.assertEqual(main["console"], "console.example:7442")
        self.assertEqual((main["cameras"], main["cameras_online"]), (1, 1))
        self.assertTrue(main["orchestrator"]["report_key_set"])
        self.assertNotIn("diyo_report", json.dumps(main))

    def test_target_state_dir(self):
        with mock.patch.object(sysinfo_server, "list_instances", return_value=[
                {"name": "main", "state_dir": self.d, "mode": "macvlan"}]), \
                mock.patch.object(sysinfo_server.config, "default_state_dir",
                                  return_value=self.default):
            self.assertEqual(sysinfo_server._target_state_dir("main"), self.d)
            self.assertIsNone(sysinfo_server._target_state_dir("missing"))


class TestSettingsHTTP(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.target = {"name": "main", "state_dir": self.d, "ip": "192.0.2.10"}
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), sysinfo_server.Handler)
        self.server.daemon_threads = True
        self.patch = mock.patch.object(sysinfo_server, "orchestrator_targets",
                                       return_value=[self.target])
        self.patch.start()
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.patch.stop()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)

    def test_status_hides_local_paths_and_addresses(self):
        with request.urlopen(self.base + "/api/orchestrator", timeout=5) as r:
            data = json.load(r)
        blob = json.dumps(data)
        self.assertNotIn("state_dir", blob)
        self.assertNotIn("192.0.2.10", blob)

    def test_page_and_save_require_csrf(self):
        with request.urlopen(self.base + "/", timeout=5) as r:
            page = r.read()
        token = re.search(rb'name="csrf" content="([^"]+)"', page).group(1).decode()
        self.assertIn(b"diy-orchestrator", page)

        req = request.Request(self.base + "/api/orchestrator/main",
                              data=b"{}", method="POST",
                              headers={"Content-Type": "application/json"})
        with self.assertRaises(request.HTTPError) as ctx:
            request.urlopen(req, timeout=5)
        self.assertEqual(ctx.exception.code, 403)

        body = json.dumps({
            "endpoint": "https://orch.example/api/v1/report",
            "report_key": "diyo_report", "control_key": "", "interval": 30, "ca": "",
        }).encode()
        req = request.Request(self.base + "/api/orchestrator/main", data=body,
                              method="POST",
                              headers={"Content-Type": "application/json",
                                       "X-CSRF-Token": token})
        with request.urlopen(req, timeout=5) as r:
            out = json.load(r)
        self.assertTrue(out["ok"])
        self.assertTrue(out["summary"]["report_key_set"])
        self.assertNotIn("diyo_report", json.dumps(out))

    def test_save_accepts_a_non_loopback_client(self):
        # Containers and port forwards reach the server from a bridge address, not
        # loopback; the CSRF token is the only request gate.
        token = sysinfo_server._new_token()
        body = json.dumps({
            "endpoint": "https://orch.example/api/v1/report",
            "report_key": "diyo_report", "control_key": "", "interval": 30, "ca": "",
        }).encode()
        handler = object.__new__(sysinfo_server.Handler)
        handler.path = "/api/orchestrator/main"
        handler.headers = {"X-CSRF-Token": token, "Content-Length": str(len(body))}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        handler.client_address = ("192.0.2.50", 4321)
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()

        handler.do_POST()

        handler.send_response.assert_called_once_with(200)
        out = json.loads(handler.wfile.getvalue())
        self.assertTrue(out["ok"])
        self.assertTrue(out["summary"]["report_key_set"])


if __name__ == "__main__":
    unittest.main()
