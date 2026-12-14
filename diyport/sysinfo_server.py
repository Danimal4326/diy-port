#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Compatibility launcher for units and compose files that still run this path.

The console lives in diyport/webui/server.py; keep this thin shim so an installed
systemd unit, the Docker compose override and macOS launchd keep working.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from diyport.webui.server import main  # noqa: E402

if __name__ == "__main__":
    main()
