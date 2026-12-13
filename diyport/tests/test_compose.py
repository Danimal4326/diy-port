# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The Compose files around the shared detector service (text checks, no YAML library)."""
import os
import re
import unittest

DOCKER = os.path.join(os.path.dirname(__file__), "..", "..", "deploy", "docker")


def read(name):
    with open(os.path.join(DOCKER, name)) as f:
        return f.read()


class ComposeTest(unittest.TestCase):
    def test_the_inference_network_need_not_exist_first(self):
        for name in ("compose.macvlan.yaml", "docker-compose.yml", "compose.macos.yaml"):
            text = read(name)
            self.assertIn("  diy-inference:\n    name: diy-inference\n", text, name)
            self.assertNotIn("external: true", text, name)

    def test_macvlan_pins_the_lan_interface_and_one_mac(self):
        text = read("compose.macvlan.yaml")
        for line in ('mac_address: "${AIPORT_MAC}"', "interface_name: eth0",
                     "interface_name: eth1", "gw_priority: 1"):
            self.assertIn(line, text)
        self.assertNotRegex(text, r'AIPORT_MAC: "[0-9A-Fa-f]{12}"')

    def test_status_page_leaves_the_inference_port_free(self):
        port = re.search(r'"--port", "\$\{AIPORT_WEBUI_PORT:-(\d+)\}"', read("compose.yaml"))
        self.assertIsNotNone(port)
        self.assertNotEqual(port.group(1), "8090")


if __name__ == "__main__":
    unittest.main()
