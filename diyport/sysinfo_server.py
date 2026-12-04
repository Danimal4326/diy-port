#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Minimal dev-box system monitor for the board running this emulator
(NOT part of the AI Port protocol). Shows CPU/memory/GPU/accelerator usage in
a browser. Stdlib-only (http.server).

Sources (board-specific ones are simply n/a elsewhere):
  CPU:   /proc/stat
  Mem:   /proc/meminfo
  GPU:   /sys/devices/platform/fb000000.gpu/utilisation (RK3588 Mali, 0-100)
  NPU:   /sys/kernel/debug/rknpu/load (RK3588, three cores, needs root)
  Coral: USB ids / /dev/apex_0 -- presence and link speed only; the Edge TPU
         exposes no load counter
  Board: /proc/device-tree/model
"""
import argparse
import glob
import html
import json
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

HERE = os.path.dirname(os.path.abspath(__file__))
# Shelled out to (not imported) so this stays stdlib-only; also inherits this process's root privileges.
INSTANCE_MANAGER = os.path.join(HERE, "instance_manager.py")
_ORCH_DIR = os.path.join(HERE, "stage6_orchestrator")
if _ORCH_DIR not in sys.path:
    sys.path.insert(0, _ORCH_DIR)
import client as orchestrator_client  # noqa: E402
import config  # noqa: E402
import settings as orchestrator_settings  # noqa: E402

GPU_UTIL_PATH = "/sys/devices/platform/fb000000.gpu/utilisation"
NPU_LOAD_PATH = "/sys/kernel/debug/rknpu/load"

_NPU_CORE_RE = re.compile(r"Core\d+:\s*(\d+)%")
BOARD_MODEL_PATH = "/proc/device-tree/model"
_THERMAL_TYPES = {}
# Same ids as detectors/edgetpu.py (not imported: that pulls in numpy).
_CORAL_USB_IDS = {("1a6e", "089a"): False, ("18d1", "9302"): True}  # -> firmware loaded

# Two /proc/stat samples needed for a CPU delta; keep previous across requests.
_prev_cpu_total = None
_prev_cpu_idle = None
# Per-core prev samples, keyed by /proc/stat's "cpuN" label so the core count isn't hardcoded.
_prev_core_total = {}
_prev_core_idle = {}


def _read_file(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return None


def _cpu_percent():
    global _prev_cpu_total, _prev_cpu_idle
    line = _read_file("/proc/stat")
    if not line:
        return None
    first_line = line.splitlines()[0]  # aggregate "cpu ..." line, all cores
    fields = [int(x) for x in first_line.split()[1:]]
    idle = fields[3] + fields[4]  # idle + iowait
    total = sum(fields)
    pct = None
    if _prev_cpu_total is not None:
        dt = total - _prev_cpu_total
        di = idle - _prev_cpu_idle
        if dt > 0:
            pct = round(100.0 * (dt - di) / dt, 1)
    _prev_cpu_total, _prev_cpu_idle = total, idle
    return pct


def _cpu_core_percents():
    text = _read_file("/proc/stat")
    if not text:
        return None
    percents = []
    for line in text.splitlines():
        if not line.startswith("cpu") or line[3] not in "0123456789":
            continue
        label, *rest = line.split()
        fields = [int(x) for x in rest]
        idle = fields[3] + fields[4]
        total = sum(fields)
        prev_total = _prev_core_total.get(label)
        prev_idle = _prev_core_idle.get(label)
        pct = None
        if prev_total is not None:
            dt = total - prev_total
            di = idle - prev_idle
            if dt > 0:
                pct = round(100.0 * (dt - di) / dt, 1)
        _prev_core_total[label] = total
        _prev_core_idle[label] = idle
        percents.append(pct)
    return percents or None


def _mem_stats():
    text = _read_file("/proc/meminfo")
    if not text:
        return None, None, None
    values = {}
    for line in text.splitlines():
        parts = line.split(":")
        if len(parts) == 2:
            values[parts[0].strip()] = int(parts[1].strip().split()[0])  # kB
    total_kb = values.get("MemTotal")
    avail_kb = values.get("MemAvailable")
    if total_kb is None or avail_kb is None:
        return None, None, None
    used_kb = total_kb - avail_kb
    pct = round(100.0 * used_kb / total_kb, 1) if total_kb else None
    return round(used_kb / 1024), round(total_kb / 1024), pct  # MB, MB, %


def _gpu_percent():
    text = _read_file(GPU_UTIL_PATH)
    if text is None:
        return None
    try:
        return int(text.strip())
    except ValueError:
        return None


def _npu_percent():
    text = _read_file(NPU_LOAD_PATH)
    if not text:
        return None
    cores = [int(m) for m in _NPU_CORE_RE.findall(text)]
    if not cores:
        return None
    return {"average": round(sum(cores) / len(cores), 1), "cores": cores}


def _coral_status():
    """{"bus", "speed_mbps", "firmware_loaded"} for the first Coral found, or None."""
    for dev in glob.glob("/sys/bus/usb/devices/*"):
        vendor = _read_file(os.path.join(dev, "idVendor"))
        product = _read_file(os.path.join(dev, "idProduct"))
        if vendor is None or product is None:
            continue
        loaded = _CORAL_USB_IDS.get((vendor.strip(), product.strip()))
        if loaded is None:
            continue
        speed = (_read_file(os.path.join(dev, "speed")) or "").strip()
        return {"bus": "usb", "speed_mbps": int(float(speed)) if speed else None,
                "firmware_loaded": loaded}
    if os.path.exists("/dev/apex_0"):
        return {"bus": "pcie", "speed_mbps": None, "firmware_loaded": True}
    return None


def _board_model():
    text = _read_file(BOARD_MODEL_PATH)
    return text.strip("\0\n ") if text else None


def _thermal_zone_paths():
    """{zone type: temp path} for this board; cached because it changes at boot only."""
    global _THERMAL_TYPES
    if not _THERMAL_TYPES:
        zones = {}
        for type_path in glob.glob("/sys/class/thermal/thermal_zone*/type"):
            name = _read_file(type_path)
            if name:
                zones[name] = os.path.join(os.path.dirname(type_path), "temp")
        _THERMAL_TYPES = zones
    return _THERMAL_TYPES


def _temp_c(zone_type):
    path = _thermal_zone_paths().get(zone_type)
    if not path:
        return None
    text = _read_file(path)
    try:
        return round(int(text) / 1000.0, 1) if text is not None else None
    except ValueError:
        return None


def _storage_stats():
    """{total_bytes, used_bytes} for /, or {} when statvfs is unavailable."""
    try:
        st = os.statvfs("/")
    except OSError:
        return {}
    total = st.f_frsize * st.f_blocks
    free = st.f_frsize * st.f_bavail
    return {"total_bytes": total, "used_bytes": total - free}


def collect_stats():
    mem_used_mb, mem_total_mb, mem_pct = _mem_stats()
    return {
        "timestamp": time.time(),
        "cpu_percent": _cpu_percent(),
        "cpu_cores": _cpu_core_percents(),
        "mem_used_mb": mem_used_mb,
        "mem_total_mb": mem_total_mb,
        "mem_percent": mem_pct,
        "gpu_percent": _gpu_percent(),
        "npu": _npu_percent(),
        "coral": _coral_status(),
        "board": _board_model(),
    }


def collect_web_stats():
    """collect_stats() plus the storage and thermal fields the local page shows.

    Kept separate so the orchestrator report keeps its own storage/temperature
    handling and does not silently gain a root-filesystem fallback.
    """
    stats = collect_stats()
    temps = {name: _temp_c(name) for name in _thermal_zone_paths()}
    temps = {name: value for name, value in temps.items() if value is not None}
    stats.update({
        "cpu_temp_c": temps.get("soc-thermal"),
        "gpu_temp_c": temps.get("gpu-thermal"),
        "npu_temp_c": temps.get("npu-thermal"),
        "temp": max(temps.values()) if temps else None,
        "storage": _storage_stats(),
    })
    return stats


def list_instances():
    try:
        out = subprocess.run([sys.executable, INSTANCE_MANAGER, "list"],
                              capture_output=True, text=True, timeout=10)
        return json.loads(out.stdout or "[]")
    except (subprocess.SubprocessError, json.JSONDecodeError):
        return []


def create_instance(name):
    """Blocks up to ~20s for the DHCP lease; safe because each request runs
    on its own thread."""
    proc = subprocess.run([sys.executable, INSTANCE_MANAGER, "create", name],
                           capture_output=True, text=True, timeout=35)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "unknown error").strip())
    return json.loads(proc.stdout)


def destroy_instance(name):
    proc = subprocess.run([sys.executable, INSTANCE_MANAGER, "destroy", name],
                           capture_output=True, text=True, timeout=15)
    if proc.returncode != 0:
        raise RuntimeError((proc.stderr or proc.stdout or "unknown error").strip())


def _load_page():
    """Read the static web UI (webui.html, kept beside this module)."""
    with open(os.path.join(HERE, "webui.html"), encoding="utf-8") as f:
        return f.read()


PAGE_HTML = _load_page()


def _webui_hostname():
    """Board model for the page header, else the configured device hostname."""
    return _board_model() or str(config.load_config().get("hostname") or "diy-port")


# Management is reachable from any client that can reach the port: containers and
# port-forwarded deployments never present a loopback peer. There is no auth, so
# binding stays loopback-only unless the operator asks for more.
MAX_BODY_BYTES = 64 * 1024
CSRF_TOKENS = set()
CSRF_LOCK = threading.Lock()


def _new_token():
    token = secrets.token_urlsafe(24)
    with CSRF_LOCK:
        if len(CSRF_TOKENS) >= 64:
            CSRF_TOKENS.clear()
        CSRF_TOKENS.add(token)
    return token


def _check_token(token):
    with CSRF_LOCK:
        return token in CSRF_TOKENS


def _read_runtime(state_dir):
    try:
        with open(os.path.join(state_dir, "runtime.json")) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _runtime_age(runtime):
    """Seconds since the runtime snapshot was written, or None when unparseable."""
    raw = runtime.get("written_at") if isinstance(runtime, dict) else None
    if not isinstance(raw, str):
        return None
    try:
        written = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    if written.tzinfo is None:
        written = written.replace(tzinfo=timezone.utc)
    age = (datetime.now(timezone.utc) - written.astimezone(timezone.utc)).total_seconds()
    return max(0.0, age)


def _camera_list(cameras, names=None):
    names = names if isinstance(names, dict) else {}
    out = []
    for device_id in sorted(cameras):
        cam = cameras.get(device_id)
        if not isinstance(cam, dict):
            continue
        name = names.get(orchestrator_client.normalize_mac(device_id))
        out.append({
            "id": device_id,
            "name": name if isinstance(name, str) else "",
            "online": bool(cam.get("online")),
            "fps": cam.get("fps"),
            "inference_ms": cam.get("inference_ms"),
            "frames": cam.get("frames"),
            "width": cam.get("width"),
            "height": cam.get("height"),
            "codec": cam.get("codec"),
            "last_frame_age": cam.get("last_frame_age"),
        })
    return out


def _instance_status(inst):
    state_dir = str(inst.get("state_dir") or "")
    runtime = _read_runtime(state_dir) if state_dir else {}
    cameras = runtime.get("cameras") or {}
    if not isinstance(cameras, dict):
        cameras = {}
    online = sum(1 for cam in cameras.values()
                 if isinstance(cam, dict) and cam.get("online"))
    last = orchestrator_settings.read_status(state_dir) if state_dir else {}
    raw_names = last.get("camera_names")
    names = ({orchestrator_client.normalize_mac(k): v for k, v in raw_names.items()
              if isinstance(v, str)} if isinstance(raw_names, dict) else {})
    cfg = config.load_config()
    return {
        "name": inst.get("name"),
        "state_dir": state_dir,
        "mode": inst.get("mode"),
        "running": bool(inst.get("running")),
        "ip": inst.get("ip"),
        "device_id": str(inst.get("device_id") or cfg.get("device_id") or ""),
        "firmware": (config.effective_fw_version(cfg.get("fw_version", ""), state_dir)
                     if state_dir else ""),
        "adopted": config.is_adopted(state_dir) if state_dir else False,
        "console": config.console_host(state_dir) if state_dir else "",
        "cameras": len(cameras),
        "cameras_online": online,
        "camera_list": _camera_list(cameras, names),
        "runtime_age": _runtime_age(runtime),
        "orchestrator": (orchestrator_settings.summary(state_dir, allow_env=False)
                         if state_dir else {}),
        "last": last,
    }


def orchestrator_targets():
    """Every instance the UI can configure, deduplicated by state dir."""
    out = []
    seen = set()
    for inst in list_instances():
        state_dir = os.path.abspath(str(inst.get("state_dir") or ""))
        if not state_dir or state_dir in seen:
            continue
        seen.add(state_dir)
        out.append(_instance_status(inst))
    default = os.path.abspath(config.default_state_dir())
    if default not in seen:
        name = "default"
        used = {item["name"] for item in out}
        while name in used:
            name = "manual"
        out.append(_instance_status({
            "name": name, "state_dir": default, "mode": "default",
            "running": False, "ip": None,
        }))
    return out


def _target_state_dir(name):
    for item in orchestrator_targets():
        if item["name"] == name:
            return item["state_dir"]
    return None


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def log_message(self, *args):
        pass  # polled every second, not worth logging

    def _headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
            "connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'")

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self._headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self._headers()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            page = (PAGE_HTML.replace("{{CSRF}}", _new_token())
                    .replace("{{HOSTNAME}}", html.escape(_webui_hostname())))
            self._send_html(page.encode())
        elif self.path == "/favicon.ico":
            self.send_response(204)
            self.send_header("Content-Type", "image/x-icon")
            self.end_headers()
        elif self.path == "/api/stats":
            self._send_json(collect_web_stats())
        elif self.path == "/api/instances":
            # Hide physical-mode instances (permanent, systemd-managed): no misleading "Tear down" button.
            self._send_json([i for i in list_instances() if i.get("mode") != "physical"])
        elif self.path == "/api/orchestrator":
            # The browser needs the status, not local state paths or addresses.
            self._send_json([
                {k: v for k, v in item.items() if k not in ("state_dir", "ip")}
                for item in orchestrator_targets()
            ])
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if not _check_token(self.headers.get("X-CSRF-Token", "")):
            self._send_json({"error": "invalid CSRF token"}, status=403)
            return
        try:
            length = int(self.headers.get("Content-Length", 0) or 0)
            if length < 0 or length > MAX_BODY_BYTES:
                raise ValueError("request body too large")
            payload = json.loads(self.rfile.read(length) or b"{}")
            if not isinstance(payload, dict):
                raise ValueError("invalid payload")
            if self.path in ("/api/instances/create", "/api/instances/destroy"):
                name = str(payload.get("name", "")).strip()
                if not name:
                    raise ValueError("name is required")
                if self.path == "/api/instances/create":
                    result = create_instance(name)
                else:
                    destroy_instance(name)
                    result = {"ok": True}
                self._send_json(result)
                return

            parts = [unquote(p) for p in self.path.strip("/").split("/")]
            if len(parts) not in (3, 4) or parts[:2] != ["api", "orchestrator"]:
                self.send_response(404)
                self.end_headers()
                return
            name = parts[2]
            state_dir = _target_state_dir(name)
            if not state_dir:
                self._send_json({"error": "unknown instance"}, status=404)
                return
            if len(parts) == 4:
                if parts[3] != "clear":
                    self.send_response(404)
                    self.end_headers()
                    return
                orchestrator_settings.clear(state_dir)
                self._send_json({"ok": True, "summary": orchestrator_settings.summary(
                    state_dir, allow_env=False)})
                return
            _, err = orchestrator_settings.save(
                state_dir,
                endpoint=payload.get("endpoint", ""),
                report_key=payload.get("report_key", ""),
                control_key=payload.get("control_key", ""),
                interval=payload.get("interval", orchestrator_settings.DEFAULT_INTERVAL),
                ca=payload.get("ca", ""),
                clear_control_key=bool(payload.get("clear_control_key")),
                allow_env=False,
            )
            summary = orchestrator_settings.summary(state_dir, allow_env=False)
            if err:
                self._send_json({"error": err, "summary": summary}, status=400)
                return
            self._send_json({"ok": True, "summary": summary})
        except Exception as e:
            self._send_json({"error": str(e)}, status=400)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bind-ip", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.bind_ip, args.port), Handler)
    print(f"sysinfo server listening on {args.bind_ip}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
