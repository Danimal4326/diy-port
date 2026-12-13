# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Docker entrypoint's fixed protocol MAC."""
import importlib.util
import json
import os
import tempfile
import unittest
from unittest import mock

_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "deploy", "docker", "entrypoint.py")
_spec = importlib.util.spec_from_file_location("diyport_entrypoint", _PATH)
entrypoint = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(entrypoint)


class IdentityTest(unittest.TestCase):
    def test_normalizes_colons_and_dashes(self):
        self.assertEqual(entrypoint.normalize_mac("fc:ec:da:00:00:01"), "FCECDA000001")
        self.assertEqual(entrypoint.normalize_mac("fc-ec-da-00-00-01"), "FCECDA000001")
        with self.assertRaises(ValueError):
            entrypoint.normalize_mac("nope")

    def test_environment_mac_overrides_identity(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "identity.json")
            with open(path, "w") as f:
                json.dump({"device_id": "dev", "mac": "OLD"}, f)
            with mock.patch.object(entrypoint, "IDENTITY", path), \
                    mock.patch.dict(os.environ, {"AIPORT_MAC": "fc:ec:da:00:00:01"}):
                ident = entrypoint.load_identity()
            self.assertEqual(ident["mac"], "FCECDA000001")
            with open(path) as f:
                self.assertEqual(json.load(f)["mac"], "FCECDA000001")


if __name__ == "__main__":
    unittest.main()
