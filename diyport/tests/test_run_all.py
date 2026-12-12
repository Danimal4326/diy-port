# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Unit tests for run_all.py's reporter wiring (no child processes are started)."""
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from diyport import run_all  # noqa: E402


class TestReporterWiring(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(lambda: shutil.rmtree(self.d, True))

    def _run(self, env=None):
        proc = mock.MagicMock()
        proc.pid = 1234
        proc.poll.return_value = 1  # one supervised-exit pass
        argv = ["run_all.py", "--iface", "eth0", "--mac", "fixture-mac",
                "--state-dir", self.d]
        base_env = {"DIYPORT_ORCHESTRATOR": "1"}
        base_env.update(env or {})
        with mock.patch.dict(os.environ, base_env, clear=False), \
                mock.patch.object(run_all.os, "geteuid", return_value=0), \
                mock.patch.object(run_all.config, "load_config_and_logging",
                                  return_value=dict(run_all.config.DEFAULTS)), \
                mock.patch.object(run_all.config, "resolve_ip", return_value="192.0.2.10"), \
                mock.patch.object(run_all.subprocess, "Popen", return_value=proc) as popen, \
                mock.patch.object(run_all.time, "sleep"), \
                mock.patch.object(run_all.sys, "argv", argv):
            rc = run_all.main()
        return rc, [c.args[0] for c in popen.call_args_list]

    def test_reporter_starts_by_default(self):
        rc, cmds = self._run()
        self.assertEqual(rc, 1)
        names = [c[2] for c in cmds]
        self.assertEqual(names, ["diyport.protocol.discovery", "diyport.protocol.adopt_http",
                                 "diyport.protocol.ucp4.client", "diyport.protocol.avclient",
                                 "diyport.orchestrator.reporter"])
        reporter = cmds[-1]
        self.assertEqual(reporter[reporter.index("--state-dir") + 1], self.d)
        self.assertIn("--device-id", reporter)
        self.assertIn("--hostname", reporter)

    def test_reporter_can_be_disabled(self):
        _, cmds = self._run({"DIYPORT_ORCHESTRATOR": "0"})
        names = [c[2] for c in cmds]
        self.assertNotIn("diyport.orchestrator.reporter", names)


if __name__ == "__main__":
    unittest.main()
