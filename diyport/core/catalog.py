# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""The settings the local web UI may read and write in aiport.env.

One place lists every editable key, its type and its limits. The UI renders this
catalog; the env writer validates against it, so a browser cannot invent a key or
write a value the target's env parser would read differently.

The shape is deliberately the same as diy-key's stage7_webui/catalog.py so the two
can be extracted into one module later. Only the data below is diy-port specific.
"""
import ipaddress
import math
import re
import socket
from urllib import parse as urlparse

OFF_VALUES = {"0", "false", "no", "off"}
DETECTORS = ("auto", "shared", "remote", "local", "rknn", "edgetpu", "openvino",
             "cpu", "none")
_HOME_SUFFIXES = (".local", ".lan", ".home.arpa", ".internal")
AUTO_FLAGS = ("auto", "1", "0")
HWDEC = ("auto", "rkmpp", "v4l2m2m", "videotoolbox", "none")
OV_DEVICES = ("auto", "CPU", "GPU", "NPU")
COREML_UNITS = ("auto", "ane", "gpu", "cpu", "all")
ORT_PROVIDERS = ("auto", "coreml", "cpu")
_SAFE_TEXT = re.compile(r"^[^\x00-\x1f\x7f#\"'\\]*$")
_TOKEN = re.compile(r"^[A-Za-z0-9_.:/@+=-]*$")
_CSV = re.compile(r"^[A-Za-z0-9_.:,-]*$")


def setting(key, label, kind, default="", help="", choices=None, minimum=None,
            maximum=None, secret=False, advanced=False, placeholder="", unit=""):
    return {
        "key": key, "label": label, "kind": kind, "default": default, "help": help,
        "choices": list(choices or []), "min": minimum, "max": maximum,
        "secret": bool(secret or kind == "secret"), "advanced": advanced,
        "placeholder": placeholder, "unit": unit,
    }


def module(id, name, what, code, runs="", needs="", enable=None, settings=(),
           build_note="", follows=None):
    return {
        "id": id, "name": name, "what": what, "code": code, "runs": runs, "needs": needs,
        "enable": enable or {"control": "none"}, "settings": list(settings),
        "build_note": build_note, "follows": follows,
    }


MODULES = [
    module(
        "detector", "Object detection",
        "Person, vehicle and animal boxes from the selected detector backend.",
        "avclient.py, detectors/", "The selected backend", "A model and runtime",
        enable={"control": "select", "key": "AIPORT_DETECTOR", "kind": "backend",
                "choices": list(DETECTORS), "default": "auto"},
        settings=[
            setting("AIPORT_MODEL_PATH", "Model path", "path",
                    help="Blank uses the backend's default model in models/."),
            setting("AIPORT_MODELD_URL", "Remote inference URL", "url",
                    help="Only with detector=remote; auto/shared discover a local daemon; "
                         "local never uses shared inference."),
            setting("AIPORT_MODELD_TOKEN", "Remote inference token", "secret",
                    help="Bearer token for the remote inference URL."),
            setting("AIPORT_MODELD_INPUT_SIZE", "Shared frame size", "int", 640,
                    minimum=64, maximum=4096, unit="px",
                    help="Frame size decoded for a shared or remote detector."),
            setting("AIPORT_MODELD_FALLBACK", "Remote detector fallback", "select", "",
                    choices=["", "local"],
                    help="Set to local to load a local detector when remote is unavailable."),
            setting("AIPORT_DETECT_SIZE", "Input size", "int", 1280, minimum=64,
                    maximum=4096, unit="px"),
            setting("AIPORT_DETECT_FPS", "Analysed frames", "float", "", minimum=0.1,
                    maximum=30, unit="fps",
                    help="Blank uses one per tick (1.5 s on Linux, 0.33 s on macOS; "
                         "macOS defaults to 10 fps)."),
            setting("AIPORT_OBJ_THRESH", "Object floor", "float", 0.5, minimum=0,
                    maximum=1),
            setting("AIPORT_TRUE_THRESH", "Per-type floors", "text",
                    help="e.g. 0.7,vehicle=0.6"),
            setting("AIPORT_MISS_S", "Track miss time", "float", 3, minimum=0, unit="s"),
            setting("AIPORT_CONFIRM_MS", "Confirmation time", "text",
                    help="Per-camera override, e.g. 1500,D=1800."),
            setting("AIPORT_BOX_DELAY_MS", "Box delay", "text",
                    help="Per-camera override, e.g. 1500,D=1800."),
            setting("AIPORT_MIN_INITIALIZED", "Minimum hits", "text",
                    help="Per-camera override."),
            setting("AIPORT_RESUME_S", "Resume window", "float", 60, minimum=0, unit="s"),
            setting("AIPORT_CROSS_TYPE_IOU", "Cross-type IoU", "float", 0.5, minimum=0,
                    maximum=1, advanced=True),
            setting("AIPORT_CROSS_TYPE_TRACK_SCORE", "Cross-type score", "float", 0.8,
                    minimum=0, maximum=1, advanced=True),
            setting("AIPORT_MULTI_LEAVE_DESCRIPTORS", "Per-track leave descriptors",
                    "bool", True, advanced=True),
        ]),
    module(
        "faces", "Faces",
        "Face detection, embedding and matching against the local face library.",
        "enrich.py, avclient.py", "Protect's snapshot and face DB",
        enable={"control": "select", "key": "AIPORT_FACE", "kind": "backend",
                "choices": list(AUTO_FLAGS), "default": "auto"},
        settings=[
            setting("AIPORT_FACE_MODE", "Face model mode", "select", "local",
                    choices=["local", "remote"],
                    help="remote uses the shared inference /faces endpoint."),
            setting("AIPORT_FACE_MODELD_URL", "Face inference URL", "url",
                    help="Blank uses AIPORT_MODELD_URL."),
            setting("AIPORT_FACE_MODELD_TOKEN", "Face inference token", "secret",
                    help="Blank uses AIPORT_MODELD_TOKEN."),
            setting("AIPORT_FACE_FALLBACK", "Remote face fallback", "select", "",
                    choices=["", "local"],
                    help="Set to local to load local face models when remote is unavailable."),
            setting("AIPORT_FACE_THRESH", "Detector floor", "float", 0.8, minimum=0,
                    maximum=1),
            setting("AIPORT_FACE_MATCH_THRESH", "Match floor", "float", 0.363,
                    minimum=0, maximum=1),
            setting("AIPORT_FACE_MATCH_MIN_PX", "Smallest matched face", "int", 40,
                    minimum=0, unit="px"),
            setting("AIPORT_FACE_EMBED_MIN_PX", "Smallest embedded face", "int", 60,
                    minimum=0, unit="px"),
            setting("AIPORT_FACE_EMBED_MIN_NORM", "Embedding floor", "float", 7.0,
                    minimum=0, advanced=True),
            setting("AIPORT_FACE_DROP_NORM", "Drop weak embeddings below", "float", 6.0,
                    minimum=0, advanced=True),
            setting("AIPORT_FACE_DB_THRESH", "Face DB similarity", "float", 0.45,
                    minimum=0, maximum=1),
            setting("AIPORT_FACE_DB_MARGIN", "Face DB margin", "float", 0.05, minimum=0,
                    maximum=1),
            setting("AIPORT_FACES_DIR", "Face library", "path",
                    help="Blank uses <state-dir>/faces."),
            setting("AIPORT_FACES_SEEN_DIR", "Seen faces", "path",
                    help="Blank uses <state-dir>/faces-seen.", advanced=True),
        ]),
    module(
        "lpr", "Licence plates",
        "Plate reads on vehicle tracks, with the camera's own type and colour.",
        "enrich.py, avclient.py", "Protect's snapshot", "An LPR model",
        enable={"control": "select", "key": "AIPORT_LPR", "kind": "backend",
                "choices": list(AUTO_FLAGS), "default": "auto"},
        settings=[
            setting("AIPORT_LPR_MODE", "Plate model mode", "select", "local",
                    choices=["local", "remote"],
                    help="remote uses the shared inference /lpr endpoint."),
            setting("AIPORT_LPR_MODELD_URL", "Plate inference URL", "url",
                    help="Blank uses AIPORT_MODELD_URL."),
            setting("AIPORT_LPR_MODELD_TOKEN", "Plate inference token", "secret",
                    help="Blank uses AIPORT_MODELD_TOKEN."),
            setting("AIPORT_LPR_FALLBACK", "Remote plate fallback", "select", "",
                    choices=["", "local"],
                    help="Set to local to load local plate models when remote is unavailable."),
            setting("AIPORT_LPR_THRESH", "Detector floor", "float", 0.5, minimum=0,
                    maximum=1),
            setting("AIPORT_LPR_MIN_PX", "Smallest plate", "int", 60, minimum=0,
                    unit="px"),
            setting("AIPORT_LPR_AGREE_READS", "Reads that must agree", "int", 3,
                    minimum=1, maximum=20),
        ]),
    module(
        "onvif", "ONVIF bridge",
        "Publishes paired third-party cameras through the ONVIF endpoint.",
        "onvif_media.py, onvif_push.py", "A paired camera", "",
        enable={"control": "none"},
        settings=[
            setting("AIPORT_ONVIF_MODE", "Default mode", "text", "copy",
                    help="copy, transcode, isolated or go; per-camera exceptions are "
                         "allowed, e.g. copy,<deviceID>=transcode."),
            setting("AIPORT_ONVIF_HTTP_PORT", "HTTP port", "int", 0, minimum=0,
                    maximum=65535, help="0 uses the default."),
            setting("AIPORT_ONVIF_SCHEME", "Scheme", "select", "http",
                    choices=["http", "https"]),
            setting("AIPORT_ONVIF_AUDIO_OFF", "No-audio cameras", "csv",
                    help="Protect camera ids; 1 for all, 0 for none."),
            setting("AIPORT_ONVIF_AUDIO_SHARE", "Share audio decode", "select", "on",
                    choices=["on", "off"], advanced=True,
                    help="One audio pipeline per camera URL; passed to the Go sidecar."),
            setting("AIPORT_ONVIF_G711", "G.711 handling", "select", "copy",
                    choices=["copy", "aac"]),
            setting("AIPORT_ONVIF_OPUS", "Opus live view", "select", "on",
                    choices=["on", "off"],
                    help="Protect's browser live-view Opus track; passed to the Go sidecar."),
            setting("AIPORT_ONVIF_OPUS_RATE", "Opus rate", "select", "0",
                    choices=["0", "8000", "12000", "16000", "24000", "48000"],
                    unit="Hz", advanced=True,
                    help="0 keeps the rate Protect asks for per channel."),
            setting("AIPORT_ONVIF_PACE_MS", "Send buffer", "int", 1000, minimum=0,
                    unit="ms", advanced=True),
            setting("AIPORT_ONVIF_SHARED_DECODE", "Shared decode", "bool", True,
                    advanced=True),
            setting("AIPORT_ONVIF_STALL_S", "Stall timeout", "float", 30, minimum=0,
                    unit="s", advanced=True),
            setting("AIPORT_ONVIF_CAMERA_TIMESTAMPS", "Camera-timestamp cameras", "csv",
                    advanced=True,
                    help="Keep these cameras' own frame timestamps; 1 for all, 0 for none."),
            setting("AIPORT_ONVIF_ALLOW_HOSTS", "Allowed source hosts", "text",
                    help="Comma-separated hosts or addresses.", advanced=True),
        ]),
    module(
        "motion", "Motion gate",
        "Skips inference on a static scene until something changes.",
        "avclient.py, motion.py", "Key core only",
        enable={"control": "flag", "key": "AIPORT_MOTION_GATE", "kind": "flag"},
        settings=[
            setting("AIPORT_MOTION_GATE_THRESH", "Change floor", "float", 0.02,
                    minimum=0, maximum=1),
            setting("AIPORT_MOTION_CONTOUR_AREA", "Contour area", "text",
                    help="Per-camera override, e.g. 10,D=100."),
            setting("AIPORT_MOTION_THRESHOLD", "Motion threshold", "int", "",
                    minimum=0,
                    help="Blank uses the camera's Protect motion level; 0 is the most "
                         "sensitive."),
        ]),
    module(
        "enrich", "Enrichment",
        "Runs the face and plate stages on the snapshots diy-port already fetches.",
        "enrich.py, avclient.py", "Faces or Licence plates", "",
        enable={"control": "none"},
        settings=[
            setting("AIPORT_ENRICH_INTERVAL_S", "Minimum interval", "float", 0.25,
                    minimum=0, unit="s"),
        ]),
    module(
        "clock", "Camera clock",
        "Aligns the timestamps Protect sees with the camera's own clock.",
        "camera_clock.py, avclient.py", "Key core only",
        enable={"control": "none"},
        settings=[
            setting("AIPORT_CAMERA_CLOCK", "Cameras", "csv",
                    help="Protect camera ids. Empty leaves every camera on the host clock."),
            setting("AIPORT_CLOCK_WALL_SKEW_MS", "Wall skew", "text",
                    help="Per-camera override, e.g. 0,D=250."),
            setting("AIPORT_RESET_GRACE_S", "Reset grace", "float", 15, minimum=0,
                    unit="s", advanced=True),
        ]),
    module(
        "video", "Video path",
        "Hardware decode and the snapshot/frame limits the streams use.",
        "avclient.py", "The board", "",
        enable={"control": "select", "key": "AIPORT_HWDEC", "kind": "backend",
                "choices": list(HWDEC), "default": "auto"},
        build_note="auto picks rkmpp on RK3588, v4l2m2m on Raspberry Pi, "
                   "videotoolbox on macOS.",
        settings=[
            setting("AIPORT_HW_SCALE", "Hardware scaling", "bool", False,
                    help="VideoToolbox on macOS; ignored elsewhere."),
            setting("AIPORT_FRAME_JPEG_FPS", "Snapshot rate", "float", 5, minimum=0.1,
                    maximum=30, unit="fps"),
            setting("AIPORT_STREAM_STALL_S", "Stall timeout", "float", 30, minimum=0,
                    unit="s", advanced=True),
            setting("AIPORT_RTSP_TIMEOUT_S", "RTSP timeout", "float", 15, minimum=1,
                    unit="s", advanced=True),
            setting("AIPORT_SNAPSHOT_URL_GUARD", "Snapshot URL guard", "bool", True,
                    advanced=True),
        ]),
    module(
        "filters", "Camera filters",
        "Per-camera regions, lens masking and vehicle attributes.",
        "avclient.py, regions.py", "Key core only",
        enable={"control": "none"},
        settings=[
            setting("AIPORT_REGIONS", "Region detection", "bool", False,
                    help="Square crops around motion and tracks instead of the whole "
                         "frame. On by default on macOS."),
            setting("AIPORT_LENS_FILTER", "Lens-filtered cameras", "csv",
                    help="Protect camera ids whose lens mask is applied."),
            setting("AIPORT_LENS_MIN_HEIGHT", "Lens mask height", "int", 900, minimum=0,
                    unit="px", advanced=True),
            setting("AIPORT_VEHICLE_ATTRS", "Vehicle attributes", "select", "auto",
                    choices=list(AUTO_FLAGS)),
            setting("AIPORT_VEHICLE_FM", "Apple vehicle model", "select", "auto",
                    choices=list(AUTO_FLAGS), advanced=True,
                    help="macOS only; auto follows vehicle attributes."),
        ]),
    module(
        "backend", "Runtime backend",
        "ONNX Runtime, OpenVINO and Core ML device choices.",
        "detectors/", "The selected backend", "",
        enable={"control": "none"},
        settings=[
            setting("AIPORT_ORT_PROVIDER", "ONNX provider", "select", "auto",
                    choices=list(ORT_PROVIDERS),
                    help="Only when the detector backend is cpu; coreml is macOS."),
            setting("AIPORT_ORT_INTRA_THREADS", "ONNX threads", "int", 0, minimum=0,
                    maximum=256, advanced=True,
                    help="0 uses all cores; only the cpu backend."),
            setting("AIPORT_OV_DEVICE", "OpenVINO device", "select", "auto",
                    choices=list(OV_DEVICES),
                    help="Only with the openvino backend (Intel GPU/NPU/CPU)."),
            setting("AIPORT_OV_CACHE_DIR", "OpenVINO cache", "path", advanced=True,
                    help="Only with the openvino backend."),
            setting("AIPORT_COREML_UNITS", "Core ML units", "select", "auto",
                    choices=list(COREML_UNITS), advanced=True,
                    help="Only with the cpu backend on macOS."),
        ]),
]

SYSTEM = [
    setting("AIPORT_DEBUG", "Debug logging", "bool", False,
            help="Verbose logs; changes apply on the next restart."),
    setting("AIPORT_TICK_S", "Classification tick", "float", 1.5, minimum=0.05,
            maximum=10, unit="s",
            help="Linux 1.5 s; macOS 0.33 s."),
    setting("AIPORT_POINTS_SCALE", "Capacity points scale", "float", 1.0, minimum=0.01,
            maximum=10, help="Below 1 makes more cameras pair."),
    setting("AIPORT_HOST_STATS", "Host statistics", "select", "auto",
            choices=list(AUTO_FLAGS),
            help="Send CPU, memory and disk in the report."),
    setting("AIPORT_REFUSED_WARN_S", "Refused-stream warning interval", "float", 180,
            minimum=0, unit="s", advanced=True),
]

MODULE_BY_ID = {m["id"]: m for m in MODULES}
SETTINGS = {}
for _module in MODULES:
    for _setting in _module["settings"]:
        SETTINGS[_setting["key"]] = _setting
for _setting in SYSTEM:
    SETTINGS[_setting["key"]] = _setting
# The enable controls are written by the same form, so they must validate too.
for _module in MODULES:
    _enable = _module["enable"]
    _key = _enable.get("key")
    if not _key or _key in SETTINGS:
        continue
    if _enable.get("kind") == "flag":
        SETTINGS[_key] = setting(_key, _module["name"], "bool", True)
    elif _enable.get("kind") == "path":
        SETTINGS[_key] = setting(_key, _module["name"], "path", "")
    elif _enable.get("kind") == "backend":
        SETTINGS[_key] = setting(_key, _module["name"], "select",
                                 _enable.get("default", "off"),
                                 choices=_enable.get("choices") or [])

GROUPS = {
    "modules": [m["id"] for m in MODULES],
    "system": [s["key"] for s in SYSTEM],
}


def is_off(value):
    return str(value or "").strip().lower() in OFF_VALUES


def as_bool(value, default=False):
    if value is None or str(value).strip() == "":
        return default
    return not is_off(value)


def _enable(module, values, on_by_id):
    control = module["enable"]
    kind = control.get("kind")
    key = control.get("key")
    if control["control"] == "follow":
        return bool(on_by_id.get(module.get("follows"), False))
    if control["control"] == "none":
        return True
    value = values.get(key)
    if kind == "flag":
        # Flags are on unless explicitly off, matching envutil.env_bool.
        return not is_off(value)
    if kind == "path":
        return bool(str(value or "").strip())
    if kind == "backend":
        choices = control.get("choices") or []
        text = str(value or "").strip() or str(control.get("default", "")).strip()
        return text in choices and not is_off(text) and text != "none"
    return bool(value)


def _ready(module, values):
    mid = module["id"]
    if mid == "detector":
        backend = str(values.get("AIPORT_DETECTOR") or "auto").strip().lower()
        if backend == "none":
            return False
        if backend in ("shared", "remote"):
            return True  # the shared daemon owns the model; runtime probes refine this
        model = str(values.get("AIPORT_MODEL_PATH") or "").strip()
        return backend == "auto" or bool(model) or backend in ("rknn", "edgetpu", "openvino",
                                                               "cpu")
    if mid == "faces":
        return not is_off(values.get("AIPORT_FACE") or "auto")
    if mid == "lpr":
        return not is_off(values.get("AIPORT_LPR") or "auto")
    if mid == "onvif":
        return bool(str(values.get("AIPORT_ONVIF_MODE") or "copy").strip())
    if mid == "enrich":
        return (not is_off(values.get("AIPORT_FACE") or "auto")
                or not is_off(values.get("AIPORT_LPR") or "auto"))
    return True


def describe_modules(values, exists=None):
    """Render-ready module rows. `exists` maps a path to a bool, for a model hint."""
    rows = []
    on_by_id = {}
    for module in MODULES:
        on_by_id[module["id"]] = _enable(module, values, on_by_id)
    for module in MODULES:
        settings = []
        for spec in module["settings"]:
            value = values.get(spec["key"], "")
            if spec["kind"] == "bool":
                present = as_bool(value, bool(spec["default"]))
            else:
                present = bool(str(value or "").strip())
            display = "" if value is None else str(value)
            if spec["kind"] == "select" and not display.strip():
                display = str(spec["default"])
            settings.append({
                **spec,
                "value": "" if spec["secret"] else display,
                "set": present,
                "source": "env",
            })
        enable = dict(module["enable"])
        if enable.get("key") and not enable.get("label"):
            enable["label"] = module["name"]
        row = {
            "id": module["id"], "name": module["name"], "what": module["what"],
            "code": module["code"], "runs": module["runs"], "needs": module["needs"],
            "build_note": module["build_note"], "settings": settings,
            "on": bool(on_by_id[module["id"]]),
            "ready": bool(_ready(module, values)),
            "enable": enable,
        }
        if module.get("follows"):
            row["follows"] = module["follows"]
        if module["enable"].get("key"):
            value = values.get(module["enable"]["key"], "")
            if not str(value or "").strip() and module["enable"].get("default"):
                value = module["enable"]["default"]
            row["enable"]["value"] = str(value or "")
        rows.append(row)
    return rows


def validate(key, value):
    """(normalized string or None to clear, error). Values are stored unquoted."""
    spec = SETTINGS.get(key)
    if spec is None:
        return None, f"unknown setting {key}"
    if value is None:
        return "", ""
    if isinstance(value, bool):
        value = "1" if value else "0"
    text = str(value).strip()
    kind = spec["kind"]
    if text == "":
        return "", ""
    if not _SAFE_TEXT.match(text) or len(text) > 4096:
        return None, f"{key} contains a character the env files cannot carry safely"
    if kind == "bool":
        if text.lower() not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            return None, f"{key} must be on or off"
        return ("1" if text.lower() not in OFF_VALUES else "0"), ""
    if kind == "int":
        try:
            number = int(text, 10)
        except ValueError:
            return None, f"{key} must be a whole number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return str(number), ""
    if kind == "float":
        try:
            number = float(text)
        except ValueError:
            return None, f"{key} must be a number"
        if not math.isfinite(number):
            return None, f"{key} must be a finite number"
        if spec["min"] is not None and number < spec["min"]:
            return None, f"{key} must be at least {spec['min']}"
        if spec["max"] is not None and number > spec["max"]:
            return None, f"{key} must be at most {spec['max']}"
        return ("%g" % number), ""
    if kind == "select":
        if text not in spec["choices"]:
            return None, f"{key} must be one of {', '.join(spec['choices'])}"
        return text, ""
    if kind == "url":
        parts = urlparse.urlsplit(text)
        if parts.scheme.lower() not in ("http", "https") or not parts.hostname:
            return None, f"{key} must be an http(s) URL"
        if "@" in parts.netloc:
            return None, f"{key} must not carry a user name or password"
        if parts.query or parts.fragment:
            return None, f"{key} must not carry a query or fragment"
        if parts.scheme.lower() == "http":
            host = parts.hostname.lower()
            try:
                addr = ipaddress.ip_address(host)
            except ValueError:
                try:
                    addr = ipaddress.IPv4Address(socket.inet_aton(host))
                except (OSError, ValueError):
                    addr = None
            if addr is not None:
                at_home = addr.is_private or addr.is_loopback
            else:
                at_home = "." not in host or host.endswith(_HOME_SUFFIXES)
            if not at_home:
                return None, f"{key} may use plain http:// only for a host on your own network"
        return text, ""
    if kind == "csv":
        if not _CSV.match(text):
            return None, f"{key} must be comma-separated ids"
        return text, ""
    if kind == "secret":
        if not _TOKEN.match(text):
            return None, f"{key} contains a character a token cannot carry"
        return text, ""
    if kind == "path":
        if not _SAFE_TEXT.match(text):
            return None, f"{key} is not a usable path"
        return text, ""
    # text
    if not _SAFE_TEXT.match(text):
        return None, f"{key} contains a character the env files cannot carry safely"
    return text, ""
