"""Postiz public API client (documented API only).

Postiz is AGPL-3.0. Bread does not embed or copy any Postiz source: this module
is an independent HTTP client of the documented public API
(https://docs.postiz.com/public-api). Requests use `Authorization: <api key>`,
`POST /upload` (multipart, field `file`), `POST /posts`, `GET /posts` and
`DELETE /posts/:id`.

The API key is supplied by the desktop host on stdin and never appears in an
argument list, a URL or an error message.
"""

from __future__ import annotations

import json
import mimetypes
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode, urlsplit, urlunsplit
from urllib.request import Request, urlopen

CLOUD_BASE = "https://api.postiz.com/public/v1"
ALLOWED_UPLOAD_SUFFIXES = {".mp4", ".mov", ".m4v", ".webm", ".mkv", ".jpg", ".jpeg", ".png", ".webp", ".gif"}
MAX_UPLOAD_BYTES = 500 * 1024 * 1024
POST_STATES = {
    "QUEUE": "scheduled",
    "PUBLISHED": "published",
    "ERROR": "failed",
    "DRAFT": "draft",
}


class PostizError(Exception):
    def __init__(self, code: str, message: str, status: int | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status


def _host_is_local(host: str) -> bool:
    lowered = host.lower().rstrip(".")
    if lowered in {"localhost", "127.0.0.1", "::1", "[::1]"} or lowered.endswith(".localhost"):
        return True
    import ipaddress

    try:
        address = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    return address.is_loopback or address.is_private


def normalize_base_url(raw: str) -> str:
    """Validate and normalize a user-provided Postiz API base URL.

    Accepts either the API base (`.../public/v1`) or a server origin, which is
    completed to the documented self-hosted path `.../api/public/v1`.
    """
    text = (raw or "").strip()
    if not text:
        raise PostizError("invalid_url", "Enter the Postiz address first.")
    if len(text) > 2048:
        raise PostizError("invalid_url", "That Postiz address is too long.")
    try:
        parts = urlsplit(text)
    except ValueError as exc:
        raise PostizError("invalid_url", "That Postiz address is not a valid URL.") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise PostizError("invalid_url", "Only http:// and https:// Postiz addresses are supported.")
    if not parts.hostname:
        raise PostizError("invalid_url", "That Postiz address has no host.")
    if parts.username or parts.password:
        raise PostizError("invalid_url", "Do not put credentials in the Postiz address.")
    local = _host_is_local(parts.hostname)
    if scheme == "http" and not local:
        raise PostizError("invalid_url", "Use https:// for a Postiz server, or http:// only for a local one.")
    host = parts.hostname.lower().rstrip(".")
    try:
        port = parts.port
    except ValueError as exc:
        raise PostizError("invalid_url", "That Postiz address has an invalid port.") from exc
    netloc = f"{host}:{port}" if port else host
    path = (parts.path or "").rstrip("/")
    if path.endswith("/public/v1"):
        pass
    elif host == "api.postiz.com":
        path = "/public/v1"
    else:
        path = f"{path}/api/public/v1" if path else "/api/public/v1"
    return urlunsplit((scheme, netloc, path, "", ""))


def api_url(base_url: str, path: str) -> str:
    if not path.startswith("/"):
        path = f"/{path}"
    return f"{normalize_base_url(base_url)}{path}"


def redact(text: str, secret: str | None = None) -> str:
    value = str(text or "")
    if secret:
        value = value.replace(secret, "[redacted]")
    for marker in ("Authorization", "authorization"):
        while marker in value:
            start = value.index(marker)
            end = value.find("\n", start)
            value = value[:start] + "[redacted]" + (value[end:] if end != -1 else "")
    return value[:800]


def _decode(response) -> Any:
    body = response.read()
    if not body:
        return {}
    try:
        return json.loads(body.decode("utf-8", errors="replace"))
    except json.JSONDecodeError as exc:
        raise PostizError("invalid_response", "The Postiz server returned a response Bread could not read.") from exc


def request_json(method: str, url: str, api_key: str, body: Any = None,
                 timeout: int = 30, headers: dict | None = None) -> Any:
    if not api_key:
        raise PostizError("authentication", "The Postiz API key is missing.")
    data = None
    request_headers = {"Accept": "application/json", "Authorization": api_key}
    if body is not None and not isinstance(body, bytes):
        data = json.dumps(body).encode("utf-8")
        request_headers["Content-Type"] = "application/json"
    elif isinstance(body, bytes):
        data = body
    if headers:
        request_headers.update(headers)
    request = Request(url, data=data, headers=request_headers, method=method)
    try:
        with urlopen(request, timeout=timeout) as response:
            return _decode(response)
    except HTTPError as exc:
        status = exc.code
        try:
            payload = json.loads(exc.read().decode("utf-8", errors="replace"))
        except Exception:
            payload = {}
        message = payload.get("msg") or payload.get("message") or ""
        code = {
            400: "invalid_request",
            401: "authentication",
            403: "permission",
            404: "not_found",
            413: "too_large",
            429: "rate_limited",
        }.get(status, "server_error" if status >= 500 else "request_failed")
        fallback = {
            "invalid_request": "Postiz rejected the request. Check the channel and settings.",
            "authentication": "Postiz rejected the API key. Reconnect Postiz.",
            "permission": "This Postiz API key is not allowed to do that.",
            "not_found": "Postiz could not find that item.",
            "too_large": "The clip is too large for Postiz.",
            "rate_limited": "Postiz rate limit reached. Try again later.",
            "server_error": "The Postiz server reported an error. Try again later.",
            "request_failed": "Postiz could not complete the request.",
        }[code]
        raise PostizError(code, redact(message, api_key) or fallback, status) from exc
    except URLError as exc:
        reason = getattr(exc, "reason", exc)
        raise PostizError("network_error", redact(f"Could not reach the Postiz server: {reason}", api_key)) from exc
    except TimeoutError as exc:
        raise PostizError("network_error", "The Postiz server did not answer in time.") from exc


def verify_connection(base_url: str, api_key: str) -> dict:
    data = request_json("GET", api_url(base_url, "/me"), api_key)
    organization = data.get("organization") if isinstance(data, dict) else None
    if not isinstance(organization, dict) or not organization.get("id"):
        raise PostizError("invalid_response", "Postiz did not return an organization for this key.")
    return {"organization": {"id": str(organization.get("id")), "name": str(organization.get("name") or "")}}


def list_channels(base_url: str, api_key: str) -> list[dict]:
    data = request_json("GET", api_url(base_url, "/integrations"), api_key)
    if not isinstance(data, list):
        raise PostizError("invalid_response", "Postiz did not return a channel list.")
    channels = []
    for item in data:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        channels.append({
            "id": str(item["id"]),
            "name": str(item.get("name") or item.get("identifier") or "Channel"),
            "identifier": str(item.get("identifier") or ""),
            "picture": item.get("picture"),
            "disabled": bool(item.get("disabled")),
        })
    return channels


def validate_media(path: str) -> Path:
    candidate = Path(path or "").expanduser()
    if not candidate.is_file():
        raise PostizError("media_missing", "The rendered clip could not be found on disk.")
    if candidate.suffix.lower() not in ALLOWED_UPLOAD_SUFFIXES:
        raise PostizError("media_unsupported", "That file type cannot be published to Postiz.")
    size = candidate.stat().st_size
    if size <= 0:
        raise PostizError("media_invalid", "The rendered clip is empty.")
    if size > MAX_UPLOAD_BYTES:
        raise PostizError("too_large", "The rendered clip is too large for Postiz.")
    return candidate


def _multipart(file_path: Path) -> tuple[bytes, str]:
    boundary = f"bread-{uuid.uuid4().hex}"
    mime = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    filename = file_path.name.replace('"', "")
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: {mime}\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    body = head + file_path.read_bytes() + tail
    return body, f"multipart/form-data; boundary={boundary}"


def upload_media(base_url: str, api_key: str, path: str) -> dict:
    file_path = validate_media(path)
    body, content_type = _multipart(file_path)
    data = request_json("POST", api_url(base_url, "/upload"), api_key, body=body,
                        headers={"Content-Type": content_type}, timeout=180)
    if not isinstance(data, dict) or not data.get("id") or not data.get("path"):
        raise PostizError("invalid_response", "Postiz did not confirm the upload.")
    return {"id": str(data["id"]), "path": str(data["path"])}


def to_utc_iso(value: str) -> str:
    """Convert a schedule time to the UTC ISO string Postiz expects.

    A time without an offset is rejected: guessing the user's timezone is how
    posts land at the wrong hour.
    """
    text = (value or "").strip()
    if not text:
        raise PostizError("invalid_schedule", "Choose a schedule time.")
    normalized = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise PostizError("invalid_schedule", "That schedule time is not a valid date and time.") from exc
    if parsed.tzinfo is None:
        raise PostizError("invalid_schedule", "The schedule time must include a timezone offset.")
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
        f"{parsed.astimezone(timezone.utc).microsecond // 1000:03d}Z"


def build_create_payload(mode: str, date_iso: str, caption: str, channel_id: str,
                         provider_identifier: str, media: dict | None,
                         settings: dict | None = None) -> dict:
    if mode not in ("draft", "schedule", "now"):
        raise PostizError("invalid_mode", "Choose draft, schedule, or publish now.")
    if not channel_id:
        raise PostizError("invalid_channel", "Choose a Postiz channel first.")
    content = (caption or "").strip()
    if not content and not media:
        raise PostizError("invalid_content", "Add a caption or a clip before publishing.")
    if mode == "schedule":
        when = to_utc_iso(date_iso)
    elif mode == "now":
        when = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    else:
        when = to_utc_iso(date_iso) if date_iso else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.000Z")
    merged_settings = {"__type": provider_identifier or "x"}
    if settings:
        if not isinstance(settings, dict):
            raise PostizError("invalid_settings", "Channel settings must be a JSON object.")
        merged_settings.update(settings)
        if provider_identifier:
            merged_settings["__type"] = provider_identifier
    images = []
    if media:
        if not media.get("id") or not media.get("path"):
            raise PostizError("invalid_media", "The uploaded media reference is incomplete.")
        images.append({"id": str(media["id"]), "path": str(media["path"])})
    return {
        "type": mode,
        "date": when,
        "shortLink": False,
        "tags": [],
        "posts": [{
            "integration": {"id": str(channel_id)},
            "value": [{"content": content[:2000], "image": images}],
            "settings": merged_settings,
        }],
    }


def create_post(base_url: str, api_key: str, payload: dict) -> dict:
    data = request_json("POST", api_url(base_url, "/posts"), api_key, body=payload, timeout=90)
    if isinstance(data, list):
        first = data[0] if data else {}
    else:
        first = data
    if not isinstance(first, dict):
        raise PostizError("invalid_response", "Postiz did not return the created post.")
    post_id = first.get("id") or first.get("postId")
    group = first.get("group") or first.get("groupId")
    return {
        "id": str(post_id) if post_id else None,
        "group": str(group) if group else None,
        "state": str(first.get("state") or "QUEUE"),
    }


def parse_posts(data: Any) -> list[dict]:
    posts = data.get("posts") if isinstance(data, dict) else data
    if not isinstance(posts, list):
        return []
    parsed = []
    for item in posts:
        if not isinstance(item, dict):
            continue
        integration = item.get("integration") if isinstance(item.get("integration"), dict) else {}
        raw_state = str(item.get("state") or "").upper()
        parsed.append({
            "id": str(item.get("id") or ""),
            "state": raw_state,
            "status": POST_STATES.get(raw_state, "unknown"),
            "content": str(item.get("content") or "")[:500],
            "publish_date": item.get("publishDate"),
            "release_url": item.get("releaseURL"),
            "error": item.get("error"),
            "channel_id": str(integration.get("id") or "") or None,
            "channel_name": integration.get("name"),
            "provider": integration.get("providerIdentifier"),
        })
    return parsed


def list_posts(base_url: str, api_key: str, start_iso: str, end_iso: str) -> list[dict]:
    query = urlencode({"startDate": to_utc_iso(start_iso), "endDate": to_utc_iso(end_iso)})
    return parse_posts(request_json("GET", f"{api_url(base_url, '/posts')}?{query}", api_key))


def delete_post(base_url: str, api_key: str, post_id: str) -> None:
    if not post_id:
        raise PostizError("invalid_post", "No Postiz post was selected.")
    request_json("DELETE", api_url(base_url, f"/posts/{quote(post_id, safe='')}"), api_key)


def handle(request: dict) -> dict:
    """Dispatch one CLI request. The API key only travels in this mapping."""
    action = str(request.get("action") or "")
    api_key = str(request.get("api_key") or "")
    base_url = normalize_base_url(str(request.get("base_url") or ""))
    params = request.get("params") or {}
    if action == "me":
        return verify_connection(base_url, api_key)
    if action == "channels":
        return {"channels": list_channels(base_url, api_key)}
    if action == "upload":
        return {"media": upload_media(base_url, api_key, str(params.get("path") or ""))}
    if action == "create":
        payload = build_create_payload(
            str(params.get("mode") or ""),
            str(params.get("date") or ""),
            str(params.get("caption") or ""),
            str(params.get("channel_id") or ""),
            str(params.get("provider_identifier") or ""),
            params.get("media") if isinstance(params.get("media"), dict) else None,
            params.get("settings") if isinstance(params.get("settings"), dict) else None,
        )
        return {"post": create_post(base_url, api_key, payload), "payload": payload}
    if action == "posts":
        return {"posts": list_posts(base_url, api_key, str(params.get("start") or ""),
                                    str(params.get("end") or ""))}
    if action == "delete":
        delete_post(base_url, api_key, str(params.get("post_id") or ""))
        return {"deleted": True}
    raise PostizError("invalid_action", "Unknown Postiz operation.")
