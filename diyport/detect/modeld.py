# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Client for the diy-key detector service.

The wire format is deliberately the same as diykey/ai/modeld.py. The key owns the loaded
detector; this module lets diy-port use it over a Unix socket instead of loading a second copy.
"""
import json
import os
import socket
import struct

import numpy as np

DEFAULT_SOCKET = "/run/diy-modeld.sock"


def socket_path():
    return (os.environ.get("AIPORT_MODELD_SOCKET") or DEFAULT_SOCKET).strip()


def available(path=None, timeout=0.3):
    path = path or socket_path()
    if not path or not os.path.exists(path):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(path)
        return True
    except OSError:
        return False


def _recv_exact(conn, size):
    chunks = []
    while size:
        block = conn.recv(min(size, 1 << 20))
        if not block:
            raise OSError("modeld: connection closed")
        chunks.append(block)
        size -= len(block)
    return b"".join(chunks)


def detect(image_rgb, *, path=None, timeout=10.0):
    """Return [{"label", "score", "box": [x1,y1,x2,y2]}] from the key's detector."""
    path = path or socket_path()
    image = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    height, width = image.shape[:2]
    header = json.dumps({"width": width, "height": height, "format": "rgb24"}).encode()
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(path)
        conn.sendall(struct.pack(">I", len(header)) + header + image.tobytes())
        size = struct.unpack(">I", _recv_exact(conn, 4))[0]
        body = json.loads(_recv_exact(conn, size))
    if "error" in body:
        raise OSError(body["error"])
    return body.get("detections") or []
