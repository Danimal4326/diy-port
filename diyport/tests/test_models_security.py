# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regression tests for shared-inference URL policy and command safety."""
import json
import os
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock
from urllib import error, request

from diyport.core import catalog
from diyport.orchestrator import control, settings


class _Handler(BaseHTTPRequestHandler):
    status = 404
    location = ""
    hits = None

    def do_GET(self):  # noqa: N802
        if self.hits is not None:
            self.hits.append((self.path, self.headers.get("Authorization")))
        self.send_response(self.status)
        if self.location:
            self.send_header("Location", self.location)
        self.end_headers()

    def log_message(self, *args):
        pass


def _serve(status, location="", hits=None):
    handler = type("Handler", (_Handler,), {
        "status": status, "location": location, "hits": hits,
    })
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


class TestRemoteInferenceSafety(unittest.TestCase):
    def test_redirect_is_refused_and_token_not_forwarded(self):
        from diyport.detect import remote_infer
        target_hits = []
        target, target_url = _serve(200, hits=target_hits)
        first, first_url = _serve(302, location=target_url + "/steal")
        self.addCleanup(target.shutdown)
        self.addCleanup(target.server_close)
        self.addCleanup(first.shutdown)
        self.addCleanup(first.server_close)
        req = request.Request(first_url + "/faces", headers={"Authorization": "Bearer secret"})
        with self.assertRaises(error.HTTPError) as caught:
            remote_infer._open(req, 2.0)
        self.assertEqual(caught.exception.code, 302)
        self.assertEqual(target_hits, [])
        with mock.patch.dict(os.environ, {
                "AIPORT_FACE_MODE": "remote", "AIPORT_FACE_MODELD_URL": first_url}):
            self.assertFalse(remote_infer._health("face"))
        self.assertEqual(target_hits, [])


class TestCatalogUrlAndDetectorPolicy(unittest.TestCase):
    def test_model_urls_require_safe_http_policy(self):
        for good in ("https://infer.example:8092", "http://192.0.2.20:8092"):
            self.assertEqual(catalog.validate("AIPORT_MODELD_URL", good), (good, ""))
        for bad in ("http://8.8.8.8:8092", "http://134744072:8092",
                    "http://0x08080808:8092", "https://user:pass@infer.example",
                    "https://infer.example/path?x=1", "https://infer.example/path#frag",
                    "ftp://infer.example"):
            self.assertTrue(catalog.validate("AIPORT_MODELD_URL", bad)[1], bad)
        self.assertEqual(catalog.validate("AIPORT_DETECTOR", "local"), ("local", ""))

    def test_local_detector_mode_never_uses_shared(self):
        try:
            from diyport.detect import detectors
            from diyport.detect.detectors.shared import SharedDetector
        except Exception as exc:  # noqa: BLE001
            self.skipTest(f"detectors unavailable ({exc})")
        sentinel = object()
        with mock.patch.object(detectors, "_first_available", return_value=sentinel) as first:
            self.assertIs(detectors.resolve("local"), sentinel)
        names, _model_path = first.call_args.args
        self.assertNotIn(SharedDetector.NAME, names)


class TestControlFailClosed(unittest.TestCase):
    def test_corrupt_outcomes_file_refuses_redelivered_command(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, control.OUTCOMES_FILE), "w") as f:
                f.write("{not json")
            runner = control.Runner(d)
            runner.dispatch = mock.Mock()
            posts = []
            runner.handle({"id": "cmd-1", "action": "settings.restart"},
                          lambda cid, status, result=None, error=None:
                          posts.append((cid, status, error)))
            runner.dispatch.assert_not_called()
            self.assertEqual(posts[0][1], "failed")
            self.assertIn("state_unreadable", posts[0][2])

    def test_bad_outcome_entry_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, control.OUTCOMES_FILE), "w") as f:
                json.dump({"cmd-1": ["succeeded"]}, f)
            runner = control.Runner(d)
            runner.dispatch = mock.Mock()
            posts = []
            runner.handle({"id": "cmd-2", "action": "settings.restart"},
                          lambda cid, status, result=None, error=None:
                          posts.append((status, error)))
            runner.dispatch.assert_not_called()
            self.assertEqual(posts[0][0], "failed")
            self.assertIn("state_unreadable", posts[0][1])


class TestIntervalBound(unittest.TestCase):
    def test_interval_has_an_upper_bound(self):
        with self.assertRaises(ValueError):
            settings._normalize("https://orch.example/api/v1/report", "diyo_r", "",
                                10 ** 12, "")


if __name__ == "__main__":
    unittest.main()
