# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Deployment-target adapter for the local web UI.

diy-port runs one systemd unit per instance, plus macOS launchd and Docker paths.
Each target keeps diyport.env somewhere else and applies it differently; this
module owns those differences so the UI never guesses. Restarts are best effort and
never escalate: systemd is asked to restart the instance unit; launchd is asked by
touching the wrapper's restart file; Docker is told to recreate the container.

The shape is deliberately the same as diy-key's stage7_webui/targets.py so the two
can be extracted into one module later. The target resolver is the diy-port part.
"""
import logging
import os
import re
import socket
import subprocess
import sys
import threading
import time
from urllib import error as urlerror
from urllib import parse as urlparse
from urllib import request as urlrequest

from diyport.core import config

log = logging.getLogger("webui-targets")
_CACHE_LOCK = threading.Lock()
_CACHE = {}
_CACHE_TTL = 4.0
_WEBUI_UNITS = ("diyport-webui.service", "piport-webui.service")


def _env(environ):
    return os.environ if environ is None else environ


def _state_dir(state_dir):
    return os.path.abspath(state_dir or ".")


def _instance_name(state_dir, environ, instance=None):
    if instance:
        return str(instance)
    name = (environ.get("AIPORT_INSTANCE") or "").strip()
    if name:
        return name
    path = _state_dir(state_dir)
    if os.path.basename(os.path.dirname(path)) == "instances":
        return os.path.basename(path) or "default"
    return os.path.basename(path) or "default"


def _unit_name(name):
    if not name or name == "default":
        return ""
    return f"aiport-instance-{name}.service"


def _instance_base(state_dir):
    path = _state_dir(state_dir)
    if os.path.basename(path) == "state":
        return os.path.dirname(path)
    return path


def detect(state_dir, environ=None, platform=None, instance=None, unit=None):
    """Describe this install: target kind, env file, and how a restart is applied."""
    env = _env(environ)
    platform = platform or sys.platform
    name = _instance_name(state_dir, env, instance)
    unit = unit if unit is not None else _unit_name(name)
    explicit = (env.get("DIYPORT_ENV_FILE") or "").strip()
    forced_docker = env.get("DIYPORT_CONTAINER") == "1"
    docker = forced_docker or (platform != "darwin" and os.path.exists("/.dockerenv"))

    if explicit:
        env_file = os.path.expanduser(explicit)
    elif docker:
        env_file = "/config/diyport.env"
        if not os.path.exists(env_file):
            env_file = os.path.join(_state_dir(state_dir), "diyport.env")
    elif platform == "darwin":
        env_file = os.path.join(_instance_base(state_dir), "diyport.env")
    else:
        env_file = os.path.join(_state_dir(state_dir), "diyport.env")

    if docker:
        kind, label = "docker", "Docker"
        restart, note = "recreate", ("Saving writes the mounted diyport.env. The container "
                                     "recreates with docker compose up -d.")
    elif platform == "darwin":
        kind, label = "launchd", "macOS launchd"
        restart, note = "launchd", ("Saving writes the instance env file and asks the "
                                    "wrapper to restart.")
    elif unit and _which("systemctl") and _unit_exists(unit):
        kind, label = "systemd", "Linux systemd"
        restart, note = "systemd", "Saving writes the unit's EnvironmentFile and restarts it."
    else:
        kind, label = "standalone", "Standalone"
        restart, note = "manual", ("Saving writes the env file. Restart the process to "
                                   "apply it.")
    writable = os.access(env_file, os.W_OK) if os.path.exists(env_file) else \
        os.access(os.path.dirname(env_file) or ".", os.W_OK)
    if docker and not explicit and not os.path.exists("/config/diyport.env"):
        # Without the single-file mount, writing here only changes the container layer.
        writable = False
        note = ("diyport.env is not mounted at /config; set DIYPORT_ENV_FILE to a mounted "
                "path.")
    return {
        "kind": kind,
        "label": label,
        "env_file": env_file,
        "env_writable": bool(writable),
        "restart": restart,
        "note": note,
        "unit": unit or "",
        "instance": name,
    }


def _which(name):
    for directory in (os.environ.get("PATH") or "").split(os.pathsep):
        candidate = os.path.join(directory, name)
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
            return candidate
    return ""


def _unit_exists(unit):
    if not unit or not _which("systemctl"):
        return False
    try:
        out = subprocess.run(["systemctl", "cat", unit], capture_output=True, text=True,
                             timeout=4)
        return out.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def restart(state_dir, environ=None, platform=None, instance=None, unit=None, delay=0.8):
    """Ask the supervisor to restart this instance. Returns {ok, message, scheduled}."""
    env = _env(environ)
    info = detect(state_dir, env, platform, instance, unit)
    kind = info["kind"]
    if kind == "systemd":
        name = info["unit"]
        if not name or not _which("systemctl"):
            return {"ok": False, "scheduled": False,
                    "message": "systemd unit not found; restart it manually"}

        def run():
            time.sleep(delay)
            subprocess.run(["systemctl", "restart", name], capture_output=True,
                           timeout=30)

        threading.Thread(target=run, daemon=True, name="diyport-webui-restart").start()
        return {"ok": True, "scheduled": True, "message": f"restarting {name}"}
    if kind == "launchd":
        trigger = (env.get("DIY_RESTART_FILE") or
                   os.path.join(_instance_base(state_dir), "restart"))
        try:
            os.makedirs(os.path.dirname(trigger), exist_ok=True)
        except OSError as e:
            return {"ok": False, "scheduled": False,
                    "message": f"cannot reach {trigger}: {e}"}

        def touch():
            time.sleep(delay)
            try:
                with open(trigger, "a"):
                    os.utime(trigger, None)
            except OSError as e:
                log.warning("cannot touch %s: %s", trigger, e)

        threading.Thread(target=touch, daemon=True, name="diyport-webui-restart").start()
        return {"ok": True, "scheduled": True, "message": "asked the launchd wrapper to restart"}
    if kind == "docker":
        return {"ok": True, "scheduled": False,
                "message": "saved; run docker compose up -d to recreate the container"}
    return {"ok": False, "scheduled": False,
            "message": "saved; restart the process to apply"}


def _cached(key, fn):
    now = time.monotonic()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        if hit and now - hit[0] < _CACHE_TTL:
            return hit[1]
    value = fn()
    with _CACHE_LOCK:
        _CACHE[key] = (now, value)
    return value


def _tcp(host, port, timeout=1.0):
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True, ""
    except OSError as e:
        return False, str(e)


def _url_host(url):
    try:
        parsed = urlparse.urlsplit(url or "")
    except ValueError:
        return "", None
    return parsed.hostname or "", parsed.port or (443 if parsed.scheme == "https" else 80)


def endpoint_state(url):
    if not url:
        return "off", "no URL"
    host, port = _url_host(url)
    if not host:
        return "bad", "not an http(s) URL"
    ok, detail = _tcp(host, port)
    return ("reachable" if ok else "unreachable"), (f"{host}:{port}" +
                                                    ("" if ok else f" ({detail})"))


def _systemctl_show(unit, props):
    if not unit or not _which("systemctl"):
        return {}
    try:
        out = subprocess.run(["systemctl", "show", unit, "-p", props, "--no-pager"],
                             capture_output=True, text=True, timeout=4)
    except (OSError, subprocess.SubprocessError):
        return {}
    values = {}
    for line in out.stdout.splitlines():
        key, _, value = line.partition("=")
        if key:
            values[key] = value.strip()
    return values


def _service_unit_state(unit):
    if not unit or not _which("systemctl"):
        return ""
    try:
        out = subprocess.run(["systemctl", "is-active", unit], capture_output=True,
                             text=True, timeout=4)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _monotonic_uptime():
    try:
        with open("/proc/uptime", encoding="utf-8") as f:
            return float(f.read().split()[0])
    except (OSError, ValueError):
        return None


def _unit_stats(unit):
    """{state, detail, uptime_s, rss_bytes} for a systemd unit, best effort."""
    shown = _systemctl_show(unit, "ActiveState,SubState,MainPID,MemoryCurrent,"
                                  "ActiveEnterTimestampMonotonic")
    if not shown:
        return {}
    state = shown.get("ActiveState") or "unknown"
    if shown.get("SubState"):
        state += "/" + shown["SubState"]
    pid = shown.get("MainPID") or ""
    stats = {"state": state, "detail": unit, "uptime_s": None, "rss_bytes": None}
    try:
        stats["rss_bytes"] = int(shown.get("MemoryCurrent") or "")
    except ValueError:
        pass
    try:
        started = int(shown.get("ActiveEnterTimestampMonotonic") or "") / 1_000_000
        uptime = _monotonic_uptime()
        if uptime is not None:
            stats["uptime_s"] = max(0, round(uptime - started))
    except ValueError:
        pass
    if stats["rss_bytes"] is None and pid.isdigit() and int(pid) > 0:
        proc = process_stats(int(pid))
        stats["rss_bytes"] = proc.get("rss_bytes")
        if stats["uptime_s"] is None:
            stats["uptime_s"] = proc.get("uptime_s")
    if pid.isdigit():
        stats["pid"] = int(pid)
    return stats


def process_stats(pid=None):
    """Uptime and RSS for a process. Best effort on Linux and macOS."""
    pid = pid or os.getppid()
    if not pid or pid <= 0:
        return {}
    if sys.platform == "darwin":
        try:
            out = subprocess.run(["ps", "-o", "etime=,rss=", "-p", str(pid)],
                                 capture_output=True, text=True, timeout=3).stdout.split()
            return {"uptime": out[0] if out else "", "rss_bytes": int(out[1]) * 1024
                    if len(out) > 1 and out[1].isdigit() else None}
        except (OSError, subprocess.SubprocessError, ValueError):
            return {}
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            fields = f.read().split()
        start_ticks = int(fields[21])
        with open("/proc/uptime", encoding="utf-8") as f:
            uptime = float(f.read().split()[0])
        hz = os.sysconf("SC_CLK_TCK")
        rss = None
        try:
            with open(f"/proc/{pid}/status", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss = int(line.split()[1]) * 1024
                        break
        except OSError:
            pass
        seconds = max(0, uptime - start_ticks / float(hz))
        return {"uptime_s": round(seconds), "rss_bytes": rss}
    except (OSError, ValueError, IndexError):
        return {}


def hours_minutes(seconds):
    if seconds is None:
        return ""
    seconds = int(seconds)
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days:
        return f"{days} d {hours} h"
    if hours:
        return f"{hours} h {minutes} m"
    return f"{minutes} m"


def _detector_row(values, info):
    backend = str(values.get("AIPORT_DETECTOR") or "auto").strip()
    model = str(values.get("AIPORT_MODEL_PATH") or "").strip()
    if backend == "none":
        return {"id": "detector", "name": "Object detector", "state": "off",
                "detail": "AIPORT_DETECTOR=none", "actions": []}
    detail = backend
    if model:
        detail += f"; {model}"
    return {"id": "detector", "name": "Object detector", "state": "configured",
            "detail": detail, "actions": []}


def service_rows(state_dir, values, orchestrator=None, environ=None, platform=None,
                 instance=None, unit=None):
    """Rows for the Services tab, from what this host can actually observe."""
    env = _env(environ)
    info = detect(state_dir, env, platform, instance, unit)
    rows = []
    if info["kind"] == "systemd":
        stats = _cached(("unit", info["unit"]), lambda: _unit_stats(info["unit"]))
        rows.append({
            "id": "instance", "name": f"Instance {info['instance']}",
            "note": "Discovery, adoption, ucp4, AV and the reporter.",
            "state": stats.get("state", "unknown"),
            "detail": info["unit"],
            "uptime": hours_minutes(stats.get("uptime_s")),
            "memory": stats.get("rss_bytes"),
            "actions": ["restart", "logs"],
        })
    else:
        rows.append({
            "id": "instance", "name": f"Instance {info['instance']}",
            "note": "Discovery, adoption, ucp4, AV and the reporter.",
            "state": info["kind"],
            "detail": info["label"],
            "uptime": "",
            "memory": None,
            "actions": ["logs"],
        })
    webui = _cached("webui", lambda: next(
        (u for u in _WEBUI_UNITS if _unit_exists(u)), ""))
    if webui:
        rows.append({
            "id": "webui", "name": "Web UI",
            "note": "This console and the instance manager.",
            "state": _cached(("webui-state", webui),
                             lambda: _service_unit_state(webui)) or "unknown",
            "detail": webui,
            "actions": ["logs"],
        })
    rows.append(_detector_row(values, info))
    if orchestrator:
        rows.append({
            "id": "orchestrator", "name": "diy-orchestrator",
            "note": "Outbound report and command channel.",
            "state": "configured" if orchestrator.get("endpoint") else "idle",
            "detail": orchestrator.get("endpoint") or "no endpoint",
            "actions": [],
        })
    return rows


def test_endpoint(url, timeout=4):
    if not url:
        return {"ok": False, "error": "no URL"}
    parsed = urlparse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return {"ok": False, "error": "not an http(s) URL"}
    try:
        req = urlrequest.Request(url, method="GET", headers={"User-Agent": "diy-port-webui"})
        with urlrequest.urlopen(req, timeout=timeout) as response:
            return {"ok": True, "status": response.status, "detail": response.reason or ""}
    except urlerror.HTTPError as e:
        # A 401/404/405 still proves the server is there and answering.
        return {"ok": True, "status": e.code, "detail": e.reason or ""}
    except (urlerror.URLError, OSError, ValueError) as e:
        return {"ok": False, "error": str(e)}


def test_path(path):
    path = os.path.expanduser((path or "").strip())
    if not path:
        return {"ok": False, "error": "no path"}
    if not os.path.exists(path):
        return {"ok": False, "error": "not found"}
    try:
        stat = os.stat(path)
    except OSError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "kind": "dir" if os.path.isdir(path) else "file",
            "size": stat.st_size, "readable": os.access(path, os.R_OK)}


def _log_path(state_dir, environ, platform=None):
    explicit = (environ.get("DIY_LOG") or "").strip()
    if explicit:
        return os.path.expanduser(explicit)
    if (platform or sys.platform) == "darwin":
        return os.path.join(_instance_base(state_dir), "logs", "diyport.log")
    return os.path.join(_state_dir(state_dir), "logs", "diyport.log")


def logs(state_dir, name="instance", lines=120, environ=None, platform=None,
         instance=None, unit=None):
    env = _env(environ)
    try:
        lines = max(1, min(int(lines), 500))
    except (TypeError, ValueError):
        lines = 120
    info = detect(state_dir, env, platform, instance, unit)
    if name == "webui":
        webui = next((u for u in _WEBUI_UNITS if _unit_exists(u)), "")
        if webui and _which("journalctl"):
            return _journal(webui, lines)
        return {"ok": False, "text": "", "source": "",
                "note": "no web UI unit found; use the service log"}
    if name not in ("instance", "core"):
        return {"ok": False, "text": "", "source": "",
                "note": f"{name} is controlled outside this UI"}
    if info["kind"] == "systemd" and info["unit"] and _which("journalctl"):
        return _journal(info["unit"], lines)
    path = _log_path(state_dir, env, platform)
    if path and os.path.exists(path):
        try:
            with open(path, "rb") as f:
                f.seek(0, os.SEEK_END)
                f.seek(max(0, f.tell() - 64000))
                text = f.read().decode("utf-8", "replace")
            tail = "\n".join(text.splitlines()[-lines:])
            return {"ok": True, "text": config.redact(tail), "source": path}
        except OSError as e:
            return {"ok": False, "text": "", "source": path, "note": str(e)}
    if info["kind"] == "docker":
        return {"ok": False, "text": "", "source": "",
                "note": "container logs: docker compose logs -f diy-port"}
    return {"ok": False, "text": "", "source": "",
            "note": "no log file on this target; use journalctl or run in the foreground"}


def _journal(unit, lines):
    try:
        out = subprocess.run(["journalctl", "-u", unit, "-n", str(lines), "--no-pager",
                              "-o", "cat"], capture_output=True, text=True, timeout=6)
        text = config.redact(out.stdout[-64000:])
        return {"ok": out.returncode == 0, "text": text,
                "source": f"journalctl -u {unit}"}
    except (OSError, subprocess.SubprocessError) as e:
        return {"ok": False, "text": "", "source": "",
                "note": f"journalctl failed: {e}"}
