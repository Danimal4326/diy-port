#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Report a diy-port instance to diy-orchestrator and run its control loop.

Started by run_all.py as a separate process. Settings come from
<state-dir>/orchestrator.json (written by the local web UI) or
DIY_ORCHESTRATOR_* in the environment; the file is reloaded every cycle.
Keys are never logged.
"""
import argparse
import glob
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime, timezone

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
for _path in (_ROOT, _HERE):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import config  # noqa: E402
import client  # noqa: E402
import control  # noqa: E402
import payload  # noqa: E402
import settings  # noqa: E402
import sysinfo_server  # noqa: E402

log = logging.getLogger("orchestrator")


def _now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def read_runtime(state_dir):
    try:
        with open(os.path.join(state_dir, "runtime.json")) as f:
            data = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _storage(state_dir):
    try:
        st = os.statvfs(state_dir)
    except OSError:
        return None
    total = st.f_blocks * st.f_frsize
    used = (st.f_blocks - st.f_bfree) * st.f_frsize
    return {"total_bytes": total, "used_bytes": used}


def _temperature():
    best = None
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(path) as f:
                value = int(f.read().strip()) / 1000.0
        except (OSError, ValueError):
            continue
        best = value if best is None else max(best, value)
    return best


def _host_metrics(state_dir):
    host = sysinfo_server.collect_stats()
    storage = _storage(state_dir)
    if storage:
        host["storage"] = storage
    temp = _temperature()
    if temp is not None:
        host["temp"] = temp
    return host


def _identity(cfg, args, state_dir):
    device_id = (args.device_id or cfg.get("device_id") or "").strip()
    name = config.device_name(state_dir, args.hostname or cfg.get("hostname"))
    address = "" if not args.bind_ip or args.bind_ip == "0.0.0.0" else args.bind_ip
    return {
        "id": device_id or name,
        "name": name,
        "address": address,
        "version": config.effective_fw_version(cfg["fw_version"], state_dir),
    }


def _post_cfg(cfg):
    return {"endpoint": cfg["endpoint"], "key": cfg["report_key"], "ca": cfg.get("ca")}


def _outage_summary(status, now):
    if not status.get("outage_active"):
        return None
    return {
        "start": status.get("outage_start") or now,
        "end": now,
        "failures": int(status.get("outage_failures") or 0),
        "last_error": str(status.get("outage_last_error") or "")[:300],
        "restarted": bool(status.get("outage_restarted")),
    }


def _record_outage_failure(state_dir, err):
    status = settings.read_status(state_dir)
    fields = {
        "outage_active": True,
        "outage_failures": int(status.get("outage_failures") or 0) + 1,
        "outage_last_error": str(err)[:300],
    }
    if not status.get("outage_active"):
        fields["outage_start"] = _now()
        fields["outage_restarted"] = False
    settings.write_status(state_dir, **fields)


def _clear_outage(state_dir):
    settings.write_status(
        state_dir,
        outage_active=False,
        outage_start="",
        outage_failures=0,
        outage_last_error="",
        outage_restarted=False,
    )


def report_loop(state_dir, identity, console_host, started_epoch, stop):
    backoff = 30
    last_error = None
    persisted = settings.read_status(state_dir)
    if persisted.get("outage_active"):
        settings.write_status(state_dir, outage_restarted=True)
    while not stop.is_set():
        settings_cfg, err = settings.load(state_dir)
        if err:
            if err != last_error:
                log.warning("report: %s", err)
                last_error = err
            stop.wait(10)
            continue
        if not settings_cfg:
            stop.wait(10)
            continue
        last_error = None

        runtime = read_runtime(state_dir)
        try:
            host = _host_metrics(state_dir)
        except Exception as e:  # noqa: BLE001 - a metrics failure must not stop reports
            log.warning("host metrics unavailable: %s", e)
            host = {}
        capabilities = control.CAPABILITIES if settings_cfg.get("control_key") else []
        status = settings.read_status(state_dir)
        report = payload.build_report(
            runtime=runtime,
            host=host,
            identity=identity,
            adopted=config.is_adopted(state_dir),
            console=console_host,
            capabilities=capabilities,
            started_epoch=started_epoch,
            outage=_outage_summary(status, _now()),
        )
        settings.write_status(state_dir, last_attempt=_now(),
                              target=settings_cfg["endpoint"])
        try:
            _, response = client.post_report(_post_cfg(settings_cfg), report)
        except client.Unauthorized:
            log.warning("report: unauthorized; check the report key")
            settings.write_status(state_dir, last_status=401, last_error="unauthorized")
            stop.wait(300)
            continue
        except client.RateLimited as e:
            settings.write_status(state_dir, last_status=429, last_error="rate limited")
            stop.wait(e.retry_after or settings_cfg["interval"])
            continue
        except client.Invalid as e:
            log.warning("report: rejected: %s", e)
            settings.write_status(state_dir, last_status=400, last_error=str(e))
            stop.wait(settings_cfg["interval"])
            continue
        except Exception as e:  # noqa: BLE001 - network/TLS errors
            log.warning("report: post failed: %s", e)
            _record_outage_failure(state_dir, e)
            settings.write_status(state_dir, last_status=0, last_error=str(e))
            stop.wait(max(30, min(300, backoff)))
            backoff = min(backoff * 2, 300)
            continue

        backoff = 30
        settings.write_status(state_dir, last_success=_now(), last_status=202, last_error="",
                              camera_names=client.reported_camera_names(response))
        if status.get("outage_active"):
            _clear_outage(state_dir)
        stop.wait(settings_cfg["interval"])


def main():
    cfg = config.load_config_and_logging(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    config.add_common_flags(ap)
    ap.add_argument("--state-dir", default=None,
                    help="instance state directory; runtime.json and orchestrator.json live here")
    ap.add_argument("--bind-ip", default="0.0.0.0")
    ap.add_argument("--hostname", default=cfg["hostname"])
    ap.add_argument("--device-id", default=cfg["device_id"])
    args = ap.parse_args()

    state_dir = args.state_dir or config.default_state_dir()
    os.makedirs(state_dir, exist_ok=True)
    identity = _identity(cfg, args, state_dir)
    console_host = config.console_host(state_dir, cfg)
    started_epoch = time.time()
    stop = threading.Event()

    def _stop(*_):
        stop.set()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    loaded, err = settings.load(state_dir)
    if err:
        log.warning("orchestrator settings: %s", err)
    elif not loaded:
        log.info("orchestrator settings are empty; configure them in the local web UI")

    threads = [
        threading.Thread(target=report_loop,
                         args=(state_dir, identity, console_host, started_epoch, stop),
                         name="orchestrator-report", daemon=True),
        threading.Thread(target=control.run_loop,
                         args=(lambda: settings.load(state_dir), control.Runner(state_dir), stop),
                         name="orchestrator-control", daemon=True),
    ]
    for thread in threads:
        thread.start()
    try:
        while not stop.is_set():
            if not any(thread.is_alive() for thread in threads):
                break
            stop.wait(1)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stop.set()
        for thread in threads:
            thread.join(timeout=5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
