# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 hutchx86
"""HTTP client for the diy-orchestrator report and command endpoints.

The retrievals never log the key, the Authorization header or the body. Each
call takes an injectable urlopen so the tests do not need a network.
"""
import ipaddress
import json
import logging
import os
import re
import ssl
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from urllib import error, parse, request

log = logging.getLogger("diyport.orchestrator")

DEFAULT_TIMEOUT = 10
MAX_RETRY_AFTER = 900
ENV_PREFIX = "DIYPORT_ORCHESTRATOR_"
LEGACY_ENV_PREFIX = "DIY_ORCHESTRATOR_"
_legacy_warned = False
LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost"}
SHARED_NETWORK = ipaddress.ip_network("100.64.0.0/10")
PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)


class OrchestratorError(Exception):
    def __init__(self, message, status=None, retry_after=None, code=""):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after
        self.code = code or ""


class Unauthorized(OrchestratorError):
    pass


class RateLimited(OrchestratorError):
    pass


class Invalid(OrchestratorError):
    pass


class UnknownIntegration(OrchestratorError):
    """The orchestrator does not have this kind installed."""


class IntegrationUnavailable(OrchestratorError):
    """The kind is installed but not loaded on the orchestrator."""


def _warn_legacy():
    global _legacy_warned
    if not _legacy_warned:
        log.warning("DIY_ORCHESTRATOR_* is deprecated; use DIYPORT_ORCHESTRATOR_*")
        _legacy_warned = True


def _env(name):
    """Read a DIYPORT_ORCHESTRATOR_* value, falling back to the old prefix."""
    value = os.environ.get(ENV_PREFIX + name)
    if value is not None:
        return value
    value = os.environ.get(LEGACY_ENV_PREFIX + name)
    if value is not None:
        _warn_legacy()
    return value


def reporter_enabled():
    """The reporter starts unless DIYPORT_ORCHESTRATOR=0 is set."""
    raw = os.environ.get("DIYPORT_ORCHESTRATOR")
    if raw is None:
        raw = os.environ.get("DIY_ORCHESTRATOR")
        if raw is not None:
            _warn_legacy()
    return (raw if raw is not None else "1") != "0"


def ssl_context(ca_file=None):
    if ca_file:
        return ssl.create_default_context(cafile=ca_file)
    return ssl.create_default_context()


class _NoRedirect(request.HTTPRedirectHandler):
    """Refuse redirects: urllib forwards the Authorization header to any new
    host (https -> http included), which would hand the bearer key away."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # urllib then raises HTTPError with the 3xx status


def urlopen(req, timeout=DEFAULT_TIMEOUT, context=None):
    """urllib.request.urlopen without redirect following."""
    opener = request.build_opener(request.HTTPSHandler(context=context), _NoRedirect())
    return opener.open(req, timeout=timeout)


def _http_allowed(hostname):
    """Plain HTTP is acceptable only on localhost or a literal loopback,
    RFC 1918, IPv6 private or 100.64.0.0/10 address. Hostnames, link-local and
    public addresses need HTTPS or DIYPORT_ORCHESTRATOR_ALLOW_HTTP=1."""
    if not hostname:
        return False
    if hostname.lower() in LOOPBACK_HOSTS:
        return True
    if _env("ALLOW_HTTP") in ("1", "true", "yes", "on"):
        return True
    try:
        addr = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    if addr.version == 6 and addr.ipv4_mapped:
        addr = addr.ipv4_mapped
    return (addr.is_loopback or addr in SHARED_NETWORK
            or any(addr in network for network in PRIVATE_NETWORKS))


def validate_url(raw):
    """An absolute URL without credentials, a query or a fragment. HTTPS is
    accepted anywhere; plain HTTP only on literal loopback/private/CGNAT
    addresses, or with DIYPORT_ORCHESTRATOR_ALLOW_HTTP=1."""
    parts = parse.urlsplit(raw or "")
    if parts.username or parts.password:
        raise ValueError("orchestrator URL must not contain credentials")
    if parts.query or parts.fragment:
        raise ValueError("orchestrator URL must not contain a query or fragment")
    if parts.scheme == "https" and parts.hostname:
        return
    if parts.scheme == "http" and _http_allowed(parts.hostname):
        return
    raise ValueError(
        "orchestrator URL must use https (plain http only on a literal "
        "loopback/private address; set DIYPORT_ORCHESTRATOR_ALLOW_HTTP=1 to override)")


def report_config_from_env():
    """Return {endpoint, key, interval, ca} or None when the reporter is off."""
    endpoint = (_env("ENDPOINT") or "").strip()
    key = (_env("KEY") or "").strip()
    if not endpoint and not key:
        return None
    if not endpoint:
        raise ValueError("DIYPORT_ORCHESTRATOR_ENDPOINT is required when DIYPORT_ORCHESTRATOR_KEY is set")
    if not key:
        raise ValueError("DIYPORT_ORCHESTRATOR_KEY is required when DIYPORT_ORCHESTRATOR_ENDPOINT is set")
    validate_url(endpoint)
    raw_interval = (_env("INTERVAL") or "").strip()
    interval = 30
    if raw_interval:
        try:
            interval = int(raw_interval)
        except ValueError as e:
            raise ValueError(f"DIYPORT_ORCHESTRATOR_INTERVAL must be a positive integer, got {raw_interval!r}") from e
        if interval <= 0:
            raise ValueError("DIYPORT_ORCHESTRATOR_INTERVAL must be positive")
    return {
        "endpoint": endpoint,
        "key": key,
        "interval": interval,
        "ca": (_env("CA") or "").strip(),
    }


def control_key_from_env():
    key = (_env("CONTROL_KEY") or "").strip()
    if not key:
        return None
    if not key.startswith("diyo_"):
        raise ValueError("DIYPORT_ORCHESTRATOR_CONTROL_KEY does not look like a control key")
    return key


def commands_url(report_endpoint, explicit=None):
    """Return the commands URL from an explicit value or the report URL."""
    raw = (explicit or "").strip()
    if raw:
        validate_url(raw)
        return raw
    parts = parse.urlsplit(report_endpoint)
    path = parts.path.rstrip("/")
    if not path.endswith("/api/v1/report"):
        raise ValueError("DIYPORT_ORCHESTRATOR_ENDPOINT must end in /api/v1/report")
    path = path[: -len("/report")] + "/commands"
    return parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def commands_endpoint_from_env():
    return _env("COMMANDS_ENDPOINT")


def commands_url_from_env(report_endpoint):
    """Derive the commands URL from the report URL, or use an explicit one."""
    return commands_url(report_endpoint, commands_endpoint_from_env())


def enroll_url(report_endpoint):
    """Derive the one-time enrollment URL from a report endpoint."""
    validate_url(report_endpoint)
    parts = parse.urlsplit(report_endpoint)
    path = parts.path.rstrip("/")
    if not path.endswith("/api/v1/report"):
        raise ValueError("DIY_ORCHESTRATOR_ENDPOINT must end in /api/v1/report")
    path = path[: -len("/report")] + "/enroll"
    return parse.urlunsplit((parts.scheme, parts.netloc, path, "", ""))


def post_enroll(report_endpoint, token, ca_file=None, timeout=DEFAULT_TIMEOUT,
                urlopen=None):
    """Redeem a one-time adoption token. The token is never logged."""
    token = (token or "").strip()
    if not re.fullmatch(r"diyoe_[A-Za-z0-9_-]+", token):
        raise ValueError("adoption token must start with diyoe_ and contain only URL-safe characters")
    body = json.dumps({"token": token}, separators=(",", ":")).encode()
    req = request.Request(enroll_url(report_endpoint), data=body, method="POST", headers={
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    status, response, headers = _call(req, ca_file, timeout, urlopen)
    _raise_for_status(status, response, headers)
    try:
        decoded = json.loads(response or b"{}")
    except (ValueError, UnicodeDecodeError) as e:
        raise Invalid("invalid enrollment response") from e
    if not isinstance(decoded, dict) or decoded.get("schema") != "diy.enroll/v1":
        raise Invalid("invalid enrollment response")
    project = decoded.get("project") or {}
    kind = project.get("kind")
    if kind and kind != "diy-port":
        raise Invalid("enrollment token belongs to %s, not diy-port" % kind)
    if not decoded.get("report_endpoint") or not decoded.get("report_key"):
        raise Invalid("enrollment response is missing the report endpoint or key")
    return decoded


def _retry_after(headers):
    raw = headers.get("Retry-After") if headers else None
    if not raw:
        return None
    try:
        return min(MAX_RETRY_AFTER, max(1, int(raw)))
    except (TypeError, ValueError):
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    seconds = int((when - datetime.now(timezone.utc)).total_seconds())
    return min(MAX_RETRY_AFTER, max(1, seconds)) if seconds > 0 else None


def _error_code(body):
    try:
        decoded = json.loads((body or b"").decode("utf-8", "replace"))
    except (ValueError, UnicodeDecodeError):
        return ""
    error = decoded.get("error") if isinstance(decoded, dict) else None
    return str(error.get("code") or "") if isinstance(error, dict) else ""


def _raise_for_status(status, body, headers=None):
    if 200 <= status < 300:
        return
    text = (body or b"").decode("utf-8", "replace")[:512]
    code = _error_code(body)
    if 300 <= status < 400:
        location = (headers or {}).get("Location") if headers else None
        raise OrchestratorError(
            f"HTTP {status}: redirect to {location or 'another URL'} refused; "
            "set the endpoint to the final URL", status, code=code)
    if status == 401:
        raise Unauthorized("unauthorized", status, code=code)
    if status == 429:
        raise RateLimited("rate limited", status, _retry_after(headers), code=code)
    if status == 422 and code == "unknown_integration":
        raise UnknownIntegration(text or "unknown integration", status, code=code)
    if status == 503 and code == "integration_not_loaded":
        raise IntegrationUnavailable("integration not loaded", status,
                                     _retry_after(headers), code=code)
    if status in (400, 409):
        raise Invalid(text or "invalid request", status, code=code)
    raise OrchestratorError(f"HTTP {status}: {text}", status, code=code)


def _call(req, ca_file, timeout, opener):
    opener = opener or urlopen
    try:
        with opener(req, timeout=timeout, context=ssl_context(ca_file)) as resp:
            body = resp.read(1 << 20)
            return resp.status, body, resp.headers
    except error.HTTPError as e:
        body = e.read(1 << 16)
        _raise_for_status(e.code, body, e.headers)
        return e.code, body, e.headers


def normalize_mac(value):
    """Camera IDs are MACs; compare them the way the orchestrator does."""
    return str(value or "").replace(":", "").replace("-", "").upper()


def reported_camera_names(response):
    """The optional MAC -> name map in a report response; {} when absent."""
    raw = (response or {}).get("camera_names") if isinstance(response, dict) else None
    if not isinstance(raw, dict):
        return {}
    names = {}
    for mac, name in raw.items():
        if isinstance(name, str) and name.strip():
            names[normalize_mac(mac)] = name.strip()
    return names


def post_report(cfg, payload, timeout=DEFAULT_TIMEOUT, urlopen=None):
    body = json.dumps(payload, separators=(",", ":")).encode()
    req = request.Request(cfg["endpoint"], data=body, method="POST", headers={
        "Authorization": "Bearer " + cfg["key"],
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    status, response, headers = _call(req, cfg.get("ca"), timeout, urlopen)
    _raise_for_status(status, response, headers)
    try:
        decoded = json.loads(response or b"{}")
    except (ValueError, UnicodeDecodeError):
        decoded = {}
    return status, decoded if isinstance(decoded, dict) else {}


def get_command(commands_url, key, ca_file=None, timeout=DEFAULT_TIMEOUT,
                urlopen=None):
    req = request.Request(commands_url, method="GET", headers={
        "Authorization": "Bearer " + key,
        "Accept": "application/json",
    })
    status, body, headers = _call(req, ca_file, timeout, urlopen)
    if status == 204:
        return None
    _raise_for_status(status, body, headers)
    try:
        decoded = json.loads(body or b"{}")
    except (ValueError, UnicodeDecodeError) as e:
        raise Invalid("invalid command response") from e
    if not isinstance(decoded, dict):
        raise Invalid("invalid command response: not an object")
    if "command" in decoded:
        decoded = decoded.get("command")
        if decoded is None:
            return None
        if not isinstance(decoded, dict):
            raise Invalid("invalid command response: command is not an object")
    return decoded or None


def post_result(commands_url, key, command_id, status, result=None, error_text=None,
                ca_file=None, timeout=DEFAULT_TIMEOUT, urlopen=None):
    url = commands_url.rstrip("/") + "/" + parse.quote(str(command_id), safe="") + "/result"
    body = json.dumps({
        "status": status,
        "result": result or {},
        "error": error_text or "",
    }, separators=(",", ":")).encode()
    req = request.Request(url, data=body, method="POST", headers={
        "Authorization": "Bearer " + key,
        "Content-Type": "application/json",
        "Accept": "application/json",
    })
    code, payload, headers = _call(req, ca_file, timeout, urlopen)
    _raise_for_status(code, payload, headers)
    return code
