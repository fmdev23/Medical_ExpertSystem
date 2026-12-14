"""Credential-scoped, bounded HTTPS transport for official API origins."""

import http.client
import json
import re
import ssl
import threading
from dataclasses import dataclass
from time import monotonic
from urllib.parse import urlsplit


API_ORIGINS = {
    "groq": ("api.groq.com", "/openai/v1"),
    "openrouter": ("openrouter.ai", "/api/v1"),
    "tokenrouter": ("api.tokenrouter.com", "/v1"),
    "github": ("api.github.com", ""),
    "cloudflare": ("api.cloudflare.com", "/client/v4"),
}
_CONNECTIONS = threading.local()
_TLS = ssl.create_default_context()
_RATE_HEADER = re.compile(r"(?:x-)?ratelimit(?:-[a-z]+){0,3}|retry-after")
_PUBLIC_HEADER = re.compile(r"[a-zA-Z0-9 ,.=:;_+\-]{1,96}")


@dataclass(frozen=True)
class ApiReply:
    status: int | None
    latency_ms: float
    data: object = None
    limits: dict | None = None
    failure: str | None = None
    hint: str | None = None


def official_base(provider):
    host, prefix = API_ORIGINS[provider]
    return f"https://{host}{prefix}"


def _safe_limits(headers):
    return {name.lower(): value for name, value in headers
            if _RATE_HEADER.fullmatch(name.lower()) and _PUBLIC_HEADER.fullmatch(value)}


def _error_hint(response):
    size = response.getheader("Content-Length")
    if not size or not size.isdecimal() or int(size) > 8192:
        return None
    try:
        error = (json.loads(response.read(int(size))).get("error") or {})
        message = str(error.get("message", "")).lower()
        for field in ("include_reasoning", "reasoning_format", "reasoning_effort", "response_format", "schema"):
            if error.get("param") == field or field in message:
                return field
        if "no endpoints" in message:
            return "no_compatible_upstream"
        if "permission" in message or "insufficient" in message:
            return "permission_or_quota"
    except (OSError, ValueError, AttributeError, http.client.HTTPException):
        pass
    return None


def api_request(provider, path, token, *, body=None, timeout=5, max_bytes=131072):
    """Keep one verified HTTPS connection per host and worker. Never redirect credentials."""
    start = monotonic()
    host, prefix = API_ORIGINS[provider]
    parsed = urlsplit(path)
    if not path.startswith("/") or parsed.netloc or parsed.scheme or parsed.fragment or any(ord(c) < 32 for c in path):
        raise ValueError("Invalid API path")
    if not token:
        return ApiReply(None, 0, failure="missing_credential")
    state = getattr(_CONNECTIONS, "by_host", None)
    if state is None:
        state = _CONNECTIONS.by_host = {}
    connection = state.get(host)
    if connection is None:
        connection = state[host] = http.client.HTTPSConnection(host, timeout=timeout, context=_TLS)
    connection.timeout = timeout
    if connection.sock is not None:
        connection.sock.settimeout(timeout)
    headers = {"Authorization": "Bearer " + token, "Accept": "application/json", "User-Agent": "Y-AI-Lab/5.2"}
    if provider == "github":
        headers["X-GitHub-Api-Version"] = "2026-03-10"
    data = None if body is None else json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if data is not None:
        headers["Content-Type"] = "application/json"
    status, limits = None, {}
    try:
        connection.request("GET" if data is None else "POST", prefix + path, body=data, headers=headers)
        with connection.getresponse() as response:
            status = response.status
            limits = _safe_limits(response.getheaders())
            if not 200 <= status < 300:
                hint = _error_hint(response) if status in {400, 404} else None
                connection.close()
                return ApiReply(status, (monotonic() - start) * 1000, limits=limits,
                                failure=f"http_{status}", hint=hint)
            response_data = bytearray()
            while len(response_data) <= max_bytes:
                remaining = timeout - (monotonic() - start)
                if remaining <= 0:
                    raise TimeoutError
                if connection.sock is not None:
                    connection.sock.settimeout(remaining)
                chunk = response.read1(min(65536, max_bytes + 1 - len(response_data)))
                if not chunk:
                    break
                response_data.extend(chunk)
            if len(response_data) > max_bytes:
                raise ValueError("API response too large")
        return ApiReply(status, (monotonic() - start) * 1000, json.loads(response_data), limits)
    except (OSError, ValueError, http.client.HTTPException) as error:
        connection.close()
        if isinstance(error, TimeoutError):
            failure = "timeout"
        elif isinstance(error, ValueError):
            failure = "invalid_response"
        else:
            failure = "connection_error"
        return ApiReply(status, (monotonic() - start) * 1000, limits=limits, failure=failure)
