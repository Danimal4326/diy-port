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
import time
from http.client import HTTPException
from urllib import error, request as urlrequest

import numpy as np

DEFAULT_SOCKET = "/run/diy-modeld.sock"


class _NoRedirect(urlrequest.HTTPRedirectHandler):
    """urllib follows a redirect with the token attached; keep it at the set address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(req, timeout):
    return urlrequest.build_opener(_NoRedirect).open(req, timeout=timeout)


def socket_path():
    return (os.environ.get("AIPORT_MODELD_SOCKET") or DEFAULT_SOCKET).strip()


def remote_url():
    return (os.environ.get("AIPORT_MODELD_URL") or "").strip()


def remote_token():
    return (os.environ.get("AIPORT_MODELD_TOKEN") or "").strip()


def http_healthy(remote, timeout=1.5):
    if not remote:
        return False
    try:
        with _open(remote.rstrip("/") + "/health", timeout) as resp:
            body = json.loads(resp.read())
    except (OSError, ValueError, HTTPException):
        return False  # nothing there, or something that isn't this service
    if not isinstance(body, dict) or body.get("ok") is not True:
        return False
    service = body.get("service")
    api = body.get("api")
    if service is None and api is None:
        return True  # legacy key-bundled modeld
    if service != "diy-inference" or type(api) is not int or api != 1:
        return False
    return True


def _socket_healthy(path, timeout=0.3):
    if not path or not os.path.exists(path):
        return False
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(path)
        return True
    except OSError:
        return False


def discover(wait=None):
    """Find an existing local daemon. Returns (kind, value) or None.

    In Docker, retry briefly so the separate inference stack can finish starting. On bare
    metal, check once; the local fallback is immediate.
    """
    if wait is None:
        wait = 10.0 if os.path.exists("/.dockerenv") else 0.0
    deadline = time.monotonic() + wait
    while True:
        configured = remote_url()
        if configured and http_healthy(configured, timeout=0.5):
            return "url", configured
        for candidate in ("http://127.0.0.1:8090", "http://127.0.0.1:8091", "http://127.0.0.1:8092",
                          "http://host.docker.internal:8090",
                          "http://inference:8090", "http://inference:8091", "http://inference:8092",
                          "http://diy-inference:8090", "http://diy-inference:8091", "http://diy-inference:8092"):
            if http_healthy(candidate, timeout=0.5):
                return "url", candidate
        path = socket_path()
        if _socket_healthy(path):
            return "socket", path
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.5, remaining))


def available(path=None, timeout=0.3):
    return discover() is not None


def remote_available(timeout=1.5):
    return http_healthy(remote_url(), timeout)


def http_request(remote, image_rgb, *, token=None, timeout=30.0):
    image = np.ascontiguousarray(image_rgb, dtype=np.uint8)
    height, width = image.shape[:2]
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Frame-Width": str(width),
        "X-Frame-Height": str(height),
        "X-Frame-Format": "rgb24",
    }
    token = token if token is not None else remote_token()
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urlrequest.Request(remote.rstrip("/") + "/infer", data=image.tobytes(),
                             headers=headers, method="POST")
    try:
        with _open(req, timeout) as resp:
            body = json.loads(resp.read())
    except error.HTTPError as e:
        raise OSError(e.read().decode("utf-8", "replace") or str(e)) from e
    except (ValueError, HTTPException) as e:
        raise OSError(f"modeld: unusable answer ({e})") from e
    if not isinstance(body, dict):
        raise OSError("modeld: unexpected answer")
    if "error" in body:
        raise OSError(body["error"])
    return body.get("detections") or []


def _recv_exact(conn, size):
    chunks = []
    while size:
        block = conn.recv(min(size, 1 << 20))
        if not block:
            raise OSError("modeld: connection closed")
        chunks.append(block)
        size -= len(block)
    return b"".join(chunks)


def _socket_request(path, image_rgb, timeout=10.0):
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


def send(daemon, image_rgb, *, token=""):
    """Detections from `daemon`, a pair as discover() returns it. Raises OSError."""
    kind, value = daemon
    if kind == "url":
        return http_request(value, image_rgb, token=token)
    try:
        return _socket_request(value, image_rgb)
    except (ValueError, struct.error) as e:
        raise OSError(f"modeld: unusable answer ({e})") from e
