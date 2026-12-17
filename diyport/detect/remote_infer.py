# SPDX-License-Identifier: AGPL-3.0-or-later
"""Optional HTTP face and LPR calls to a shared diy-inference daemon."""
import json
import os
from urllib import error, request

import numpy as np


class _NoRedirect(request.HTTPRedirectHandler):
    """Keep the bearer token and frame bytes at the configured inference address."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _open(req, timeout):
    return request.build_opener(_NoRedirect).open(req, timeout=timeout)


def _setting(kind, suffix, fallback_env=""):
    value = (os.environ.get(f"AIPORT_{kind.upper()}_{suffix}") or "").strip()
    if value:
        return value
    return (os.environ.get(fallback_env) or "").strip()


def _url(kind):
    return _setting(kind, "MODELD_URL", "AIPORT_MODELD_URL").rstrip("/")


def _token(kind):
    return _setting(kind, "MODELD_TOKEN", "AIPORT_MODELD_TOKEN")


def _enabled(kind):
    mode = (os.environ.get(f"AIPORT_{kind.upper()}_MODE") or "local").strip().lower()
    return mode == "remote" and bool(_url(kind))


def _fallback(kind):
    return (os.environ.get(f"AIPORT_{kind.upper()}_FALLBACK") or "").strip().lower() == "local"


def detector_fallback():
    return (os.environ.get("AIPORT_MODELD_FALLBACK") or "").strip().lower() == "local"


def face_fallback():
    return _fallback("face")


def lpr_fallback():
    return _fallback("lpr")


def face_enabled():
    return _enabled("face")


def lpr_enabled():
    return _enabled("lpr")


def _request(path, image_bgr, kind, timeout=30.0):
    import cv2
    rgb = cv2.cvtColor(np.ascontiguousarray(image_bgr), cv2.COLOR_BGR2RGB)
    headers = {
        "Content-Type": "application/octet-stream",
        "X-Frame-Width": str(rgb.shape[1]),
        "X-Frame-Height": str(rgb.shape[0]),
        "X-Frame-Format": "rgb24",
    }
    token = _token(kind)
    if token:
        headers["Authorization"] = "Bearer " + token
    req = request.Request(_url(kind) + path, data=rgb.tobytes(), headers=headers,
                          method="POST")
    try:
        with _open(req, timeout) as resp:
            body = json.loads(resp.read())
    except error.HTTPError as e:
        raise OSError(e.read().decode("utf-8", "replace") or str(e)) from e
    if not isinstance(body, dict):
        raise OSError("remote inference: unexpected answer")
    if body.get("error"):
        raise OSError(body["error"])
    return body


def _health(kind):
    try:
        with _open(_url(kind) + "/health", 2.0) as resp:
            body = json.loads(resp.read())
    except Exception:  # noqa: BLE001 - a missing service means local fallback
        return False
    return bool(body.get("ok") is True and body.get(kind) is True)


def face_healthy():
    return face_enabled() and _health("face")


def lpr_healthy():
    return lpr_enabled() and _health("lpr")


def faces(crop_bgr):
    return _request("/faces", crop_bgr, "face").get("faces") or []


def embed(crop_bgr):
    return _request("/face-embed", crop_bgr, "face").get("embedding") or []


def plates(crop_bgr):
    return _request("/lpr", crop_bgr, "lpr").get("plates") or []
