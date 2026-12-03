# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""Execute orchestrator commands for diy-port.

The actions that restart or destroy the current instance kill this process, so
their success result is posted *before* the action runs, matching host.reboot.
The command ID and result are recorded first, so a redelivery posts the same
result without repeating the action.
"""
import json
import logging
import os
import random
import time
from datetime import datetime, timezone

import client
import config
import instance_manager
import payload

log = logging.getLogger("orchestrator")

CAPABILITIES = [
    "instance.create", "instance.restart", "instance.rename",
    "instance.destroy", "instance.list",
]


def _jitter(seconds):
    return max(1.0, seconds * random.uniform(0.8, 1.2))


def _current_instance(state_dir):
    try:
        instances = instance_manager.list_instances()
    except Exception as e:  # noqa: BLE001 - the registry must not crash the loop
        log.warning("instance registry unavailable: %s", e)
        return None
    target = os.path.abspath(state_dir)
    for inst in instances:
        if os.path.abspath(str(inst.get("state_dir") or "")) == target:
            return inst.get("name")
    return None


def _camera_count(state_dir):
    """Number of known cameras, or None when the runtime snapshot is not trustworthy."""
    try:
        with open(os.path.join(state_dir, "runtime.json")) as f:
            runtime = json.load(f)
    except (OSError, json.JSONDecodeError):
        return None
    if not payload.runtime_fresh(runtime, datetime.now(timezone.utc)):
        return None
    cameras = runtime.get("cameras")
    return len(cameras) if isinstance(cameras, dict) else None


def _failed(error):
    return "failed", None, error, None


class Runner:
    """Dispatch one command, recording its outcome for redelivery."""

    def __init__(self, state_dir):
        self.state_dir = state_dir
        self.outcomes = {}

    def handle(self, command, post):
        command = command or {}
        cid = str(command.get("id") or "")
        if not cid:
            log.warning("control: command without an id; ignoring")
            return
        if cid in self.outcomes:
            status, result, error = self.outcomes[cid]
            post(cid, status, result, error)
            return

        status, result, error, after = self.dispatch(command)
        self.outcomes[cid] = (status, result, error)
        try:
            post(cid, status, result, error)
        except Exception as e:  # noqa: BLE001 - the action may still need to run
            log.warning("control: result post for %s failed: %s", cid, e)
        if after is not None:
            try:
                after()
            except Exception as e:  # noqa: BLE001 - the result is already recorded
                log.error("control: deferred action for %s failed: %s", cid, e)

    def dispatch(self, command):
        action = command.get("action")
        params = command.get("params") or {}
        if not isinstance(params, dict):
            return _failed("invalid params")
        name = str(params.get("name") or "").strip()

        if action == "instance.list":
            try:
                return "succeeded", {"instances": instance_manager.list_instances()}, "", None
            except Exception as e:  # noqa: BLE001
                return _failed(str(e))

        if action == "instance.create":
            if not name:
                return _failed("name is required")
            try:
                data = instance_manager.create_instance(
                    name, parent_iface=params.get("iface") or None,
                    mac=params.get("mac") or None)
            except Exception as e:  # noqa: BLE001 - the manager raises InstanceError
                return _failed(str(e))
            return "succeeded", {
                "name": name,
                "created": True,
                "ip": data.get("ip"),
                "warnings": [
                    "the new instance is not enrolled in diy-orchestrator; "
                    "create a separate project and key for it",
                ],
            }, "", None

        current = _current_instance(self.state_dir)
        if not current:
            return _failed("not_managed: this instance is not in the instance registry")
        if not name:
            return _failed("name is required")
        if name != current:
            return _failed(f"wrong_instance: this key belongs to {current!r}")

        if action == "instance.restart":
            return "succeeded", {"name": name, "restarted": True}, "", (
                lambda: instance_manager.refresh_instance(name))

        if action == "instance.rename":
            new_name = str(params.get("new_name") or "").strip()
            if not new_name or len(new_name) > 64 or any(ord(c) < 32 for c in new_name):
                return _failed("new_name must be 1 to 64 printable characters")
            cameras = _camera_count(self.state_dir)
            if cameras is None:
                return _failed("precondition_failed: camera state unavailable")
            if cameras:
                return _failed("precondition_failed: a camera is paired")
            try:
                config.set_device_name(self.state_dir, new_name)
            except OSError as e:
                return _failed(f"cannot write the device name: {e}")
            return "succeeded", {
                "name": name, "new_name": new_name, "renamed": True,
            }, "", (lambda: instance_manager.refresh_instance(name))

        if action == "instance.destroy":
            confirm = str(params.get("confirm_name") or "")
            if confirm != name:
                return _failed("confirm_name must match the instance name")
            return "succeeded", {"name": name, "destroyed": True}, "", (
                lambda: instance_manager.destroy_instance(name, keep_state=True))

        return _failed(f"unsupported_action: {action}")


def run_loop(load_config, runner, stop, interval=5,
             timeout=client.DEFAULT_TIMEOUT, urlopen=None):
    """Poll until stop is set, reloading settings each cycle."""
    urlopen = urlopen or client.request.urlopen
    backoff = interval

    while not stop.is_set():
        cfg, err = load_config()
        if err:
            log.warning("control: %s", err)
            stop.wait(interval)
            continue
        if not cfg or not cfg.get("control_key"):
            stop.wait(interval)
            continue

        def post(cid, status, result=None, error_text=None):
            client.post_result(cfg["commands_url"], cfg["control_key"], cid, status,
                               result, error_text, ca_file=cfg.get("ca"),
                               timeout=timeout, urlopen=urlopen)

        try:
            command = client.get_command(cfg["commands_url"], cfg["control_key"],
                                         ca_file=cfg.get("ca"), timeout=timeout,
                                         urlopen=urlopen)
        except client.Unauthorized:
            log.warning("control: unauthorized; check the control key")
            stop.wait(300)
            continue
        except client.RateLimited as e:
            stop.wait(e.retry_after or interval)
            continue
        except client.OrchestratorError as e:
            log.warning("control: poll: %s", e)
            stop.wait(_jitter(backoff))
            backoff = min(backoff * 2, 60)
            continue
        except Exception as e:  # noqa: BLE001 - network/TLS errors
            log.warning("control: poll: %s", e)
            stop.wait(_jitter(backoff))
            backoff = min(backoff * 2, 60)
            continue

        backoff = interval
        if command is None:
            stop.wait(interval)
            continue
        try:
            runner.handle(command, post)
        except Exception as e:  # noqa: BLE001 - keep the loop alive
            log.error("control: command %s failed: %s", command.get("id"), e)
        stop.wait(1)
