# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Cross-process runtime snapshot for the orchestrator reporter.

The avclient stage owns the camera counters; the reporter is a separate process
and can only see files. This module owns the shape and the atomic 0600 write.
"""
import os
from datetime import datetime, timezone

from diyport.core import config


def build(cameras, now=None):
    now = now or datetime.now(timezone.utc)
    return {
        "written_at": now.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "cameras": cameras or {},
    }


def write(state_dir, cameras):
    path = os.path.join(state_dir, "runtime.json")
    config.atomic_write_json(path, build(cameras))
    return path
