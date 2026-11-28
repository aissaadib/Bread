"""URL media acquisition through yt-dlp.

yt-dlp is used strictly as an extraction/download engine: metadata first, an
explicit user choice, then a managed download into a staging folder that Bread
owns. It is never used for highlight detection or editing.

The module has no import-time dependency on yt-dlp so Bread still starts, and
reports a clear `dependency_missing` state, when the optional package is absent.
"""

from __future__ import annotations

import ipaddress
import re
import shutil
import threading
from pathlib import Path
from typing import Callable
from urllib.parse import urlsplit, urlunsplit

from . import media
from .protocol import log

MAX_URL_LENGTH = 2048
MAX_TITLE_LENGTH = 80
# yt-dlp solves YouTube's player challenges with a JavaScript runtime. Without
# one it falls back to a client whose media URLs YouTube rejects with a 403, so
# every runtime that happens to be installed is offered, highest priority first.
JS_RUNTIMES = ("deno", "node", "quickjs", "bun")
# Only these containers are offered to the user; anything else is merged or
# remuxed by FFmpeg into MP4 before Bread registers the source.
ALLOWED_EXTENSIONS = ("mp4", "webm", "mkv")
_RESERVED_WINDOWS_NAMES = {
    "con", "prn", "aux", "nul",
    *(f"com{index}" for index in range(1, 10)),
    *(f"lpt{index}" for index in range(1, 10)),
}
_UNSAFE_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')
_HOSTNAME = re.compile(r"[a-z0-9]([a-z0-9-]*[a-z0-9])?(\.[a-z0-9]([a-z0-9-]*[a-z0-9])?)*")


class DownloadError(Exception):
    """A classified acquisition failure that is safe to show to the user."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


class DownloadCancelled(DownloadError):
    def __init__(self, message: str = "Download cancelled."):
        super().__init__("cancelled", message)


def _is_loopback_or_private(host: str) -> bool:
    lowered = host.lower().rstrip(".")
    if lowered in {"localhost", "localhost.localdomain"} or lowered.endswith(".localhost"):
        return True
    if lowered.endswith(".local") or lowered.endswith(".internal") or lowered.endswith(".home.arpa"):
        return True
    try:
        address = ipaddress.ip_address(lowered)
    except ValueError:
        # A single-label host name (no dot, not an IP literal) is not a public
        # website address and is rejected instead of resolved.
        return "." not in lowered
    return not address.is_global


def normalize_url(raw: str) -> str:
    """Validate a user-supplied URL and return its canonical form.

    Only public http(s) URLs are accepted. Credentials embedded in the URL,
    non-web schemes, local/private targets and malformed input are rejected
    before yt-dlp ever sees the string.
    """
    text = (raw or "").strip()
    if not text:
        raise DownloadError("invalid_url", "Paste a video link first.")
    if len(text) > MAX_URL_LENGTH:
        raise DownloadError("invalid_url", "That link is too long to import.")
    if any(character.isspace() for character in text) or any(ord(character) < 0x20 for character in text):
        raise DownloadError("invalid_url", "That link is not a valid web address.")
    try:
        parts = urlsplit(text)
    except ValueError as exc:
        raise DownloadError("invalid_url", "That link is not a valid web address.") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise DownloadError("invalid_url", "Only http:// and https:// links can be imported.")
    if not parts.hostname:
        raise DownloadError("invalid_url", "That link has no website address.")
    if parts.username or parts.password:
        raise DownloadError("invalid_url", "Links containing embedded credentials are not accepted.")
    if _is_loopback_or_private(parts.hostname):
        raise DownloadError("invalid_url", "Local, private-network and loopback addresses cannot be imported.")
    try:
        port = parts.port
    except ValueError as exc:
        raise DownloadError("invalid_url", "That link has an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise DownloadError("invalid_url", "That link has an invalid port.")
    host = parts.hostname.lower().rstrip(".")
    try:
        host = host.encode("idna").decode("ascii")
    except UnicodeError as exc:
        raise DownloadError("invalid_url", "That link has an invalid website address.") from exc
    if not _HOSTNAME.fullmatch(host):
        raise DownloadError("invalid_url", "That link has an invalid website address.")
    # Only the scheme's own default port is redundant; dropping any other
    # explicit port would change the address the user gave.
    default_port = 80 if scheme == "http" else 443
    netloc = host if port in (None, default_port) else f"{host}:{port}"
    path = parts.path or "/"
    return urlunsplit((scheme, netloc, path, parts.query, ""))


def sanitize_filename(title: str, fallback: str = "downloaded-video") -> str:
    """Turn remote metadata into a safe file stem.

    The result never contains a path separator, a control character, a Windows
    reserved device name, a trailing dot/space or more than 80 characters.
    """
    cleaned = _UNSAFE_CHARS.sub(" ", str(title or ""))
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._-")
    if not cleaned:
        return fallback
    if cleaned.split(".")[0].strip().lower() in _RESERVED_WINDOWS_NAMES:
        cleaned = f"{cleaned}-video"
    cleaned = cleaned[:MAX_TITLE_LENGTH].strip(" ._-")
    return cleaned or fallback


def choose_format(height: int | None) -> str:
    """Build a deterministic yt-dlp selector for a requested maximum height.

    A merged video+audio stream is preferred, then a progressive stream, then
    the best available. Nothing here accepts a raw selector from the renderer.
    """
    if height and height > 0:
        limit = min(int(height), 4320)
        return (
            f"bestvideo[height<={limit}][ext=mp4]+bestaudio[ext=m4a]/"
            f"bestvideo[height<={limit}]+bestaudio/"
            f"best[height<={limit}]/best"
        )
    return "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best"


def summarize_formats(info: dict) -> list[dict]:
    """Reduce yt-dlp's format list to the heights a person can actually pick."""
    seen: dict[int, dict] = {}
    for item in info.get("formats") or []:
        if not isinstance(item, dict):
            continue
        height = item.get("height")
        if not isinstance(height, int) or height <= 0:
            continue
        if item.get("vcodec") in (None, "none"):
            continue
        extension = str(item.get("ext") or "").lower()
        if extension not in ALLOWED_EXTENSIONS:
            continue
        size = item.get("filesize") or item.get("filesize_approx")
        candidate = {
            "height": height,
            "ext": extension,
            "fps": item.get("fps"),
            "vcodec": item.get("vcodec"),
            "acodec": item.get("acodec"),
            "filesize": int(size) if isinstance(size, (int, float)) and size > 0 else None,
            "format_id": item.get("format_id"),
        }
        previous = seen.get(height)
        if previous is None or (candidate["filesize"] or 0) > (previous["filesize"] or 0):
            seen[height] = candidate
    return sorted(seen.values(), key=lambda item: item["height"], reverse=True)


def available_js_runtimes() -> dict[str, dict]:
    """JavaScript runtimes yt-dlp can use here, in its priority order."""
    return {name: {} for name in JS_RUNTIMES if shutil.which(name)}


def is_youtube(url: str) -> bool:
    """True for YouTube hosts, where a 403 usually means a stale signed URL."""
    host = (urlsplit(url).hostname or "").lower()
    return host == "youtu.be" or host == "youtube.com" or host.endswith(".youtube.com") \
        or host.endswith(".youtube-nocookie.com")


def is_forbidden(exc: Exception) -> bool:
    """True when yt-dlp reports the media server refusing the transfer."""
    lowered = str(exc).lower()
    return any(marker in lowered for marker in
               ("http error 403", "forbidden", "unable to download video data"))


def probe_metadata(url: str) -> dict:
    """Extract metadata only. No media is downloaded."""
    canonical = normalize_url(url)
    ytdlp = _load_ytdlp()
    options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 20,
        "nocheckcertificate": False,
        "js_runtimes": available_js_runtimes(),
    }
    try:
        with ytdlp.YoutubeDL(options) as downloader:
            info = downloader.extract_info(canonical, download=False)
    except Exception as exc:  # yt-dlp raises its own broad error hierarchy
        raise classify_error(exc) from exc
    if not isinstance(info, dict):
        raise DownloadError("unsupported_url", "This link did not resolve to a single video.")
    if info.get("_type") in ("playlist", "multi_video"):
        raise DownloadError("unsupported_url", "Playlists are not supported. Import one video at a time.")
    if info.get("is_live"):
        raise DownloadError("unsupported_url", "Live streams cannot be imported. Import the recording instead.")
    duration = info.get("duration")
    return {
        "url": canonical,
        "title": str(info.get("title") or "Untitled video")[:300],
        "uploader": (str(info.get("uploader") or info.get("channel") or "")[:200] or None),
        "extractor": str(info.get("extractor_key") or info.get("extractor") or "")[:100] or None,
        "duration_seconds": float(duration) if isinstance(duration, (int, float)) and duration > 0 else None,
        "thumbnail": str(info.get("thumbnail") or "")[:2048] or None,
        "webpage_url": str(info.get("webpage_url") or canonical)[:MAX_URL_LENGTH],
        "formats": summarize_formats(info),
        "description_available": bool(info.get("description")),
    }


def _load_ytdlp():
    try:
        import yt_dlp  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised through the error path
        raise DownloadError(
            "dependency_missing",
            "URL import needs the optional yt-dlp package. Install worker/requirements-download.txt.",
        ) from exc
    return yt_dlp


def classify_error(exc: Exception) -> DownloadError:
    """Map yt-dlp failures onto Bread's stable error codes.

    Only genuinely transient failures are marked retryable; cancellation is
    never retried and neither are unsupported or unavailable sources.
    """
    if isinstance(exc, DownloadError):
        return exc
    name = type(exc).__name__
    text = str(exc)
    lowered = text.lower()
    if name == "UnsupportedError" or "unsupported url" in lowered:
        return DownloadError("unsupported_url", "This website is not supported by the extractor.")
    # yt-dlp reports these states inside several exception classes (ExtractorError,
    # DownloadError, generic wrapper errors), so they are matched on the message
    # instead of the class name. A 404 on a plain webpage is still "unavailable"
    # rather than a generic download failure.
    if any(marker in lowered for marker in ("private video", "sign in", "login", "members-only",
                                           "age-restricted", "confirm your age", "authentication")):
        return DownloadError("authentication_required",
                             "This video requires signing in. Bread does not use cookies or accounts.")
    if any(marker in lowered for marker in ("http error 403", "forbidden")):
        return DownloadError("unavailable", "The website refused the request (403).")
    if "http error 404" in lowered or "not found" in lowered:
        return DownloadError("unavailable", "This video was not found (404).")
    if any(marker in lowered for marker in ("not available", "removed", "deleted", "no longer available",
                                           "unavailable", "does not exist")):
        return DownloadError("unavailable", "This video is not available.")
    if any(marker in lowered for marker in ("timed out", "timeout", "temporary failure", "connection reset",
                                            "connection aborted", "network is unreachable", "getaddrinfo",
                                            "ssl", "http error 5")):
        return DownloadError("network_error", "The download failed because of a network problem. Try again.")
    if "no space left" in lowered or "disk full" in lowered:
        return DownloadError("disk_error", "There is not enough free disk space for this download.")
    return DownloadError("download_failed", "The download could not be completed.")


def _job_folder(staging_root: str, job_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", job_id or ""):
        raise DownloadError("invalid_input", "The download job identifier is invalid.")
    root = Path(staging_root).expanduser().resolve()
    folder = (root / job_id).resolve()
    if root != folder.parent:
        raise DownloadError("invalid_input", "The download staging folder is invalid.")
    return folder


def _locate_output(folder: Path, info: dict) -> Path | None:
    requested = info.get("requested_downloads") or []
    for item in requested:
        candidate = item.get("filepath") if isinstance(item, dict) else None
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    merged = folder / "source.mp4"
    if merged.is_file():
        return merged
    files = [path for path in folder.iterdir() if path.is_file() and not path.name.endswith(".part")]
    if not files:
        return None
    return max(files, key=lambda path: path.stat().st_size)


def download(url: str, job_id: str, staging_root: str, height: int | None,
             cancelled: threading.Event, emit: Callable[..., None]) -> dict:
    """Download one video into a Bread-managed staging folder and validate it.

    The caller is responsible for atomically promoting the returned file into
    the managed media location and for registering the source.
    """
    canonical = normalize_url(url)
    ytdlp = _load_ytdlp()
    folder = _job_folder(staging_root, job_id)
    folder.mkdir(parents=True, exist_ok=True)
    output_template = str(folder / "source.%(ext)s")
    def progress_hook(data: dict) -> None:
        if cancelled.is_set():
            raise DownloadCancelled()
        status = data.get("status")
        if status == "downloading":
            downloaded = data.get("downloaded_bytes") or 0
            total = data.get("total_bytes") or data.get("total_bytes_estimate") or 0
            percent = int(downloaded / total * 90) if total else 0
            emit(
                "progress",
                stage="downloading",
                progress=max(1, min(90, percent)),
                downloaded_bytes=int(downloaded),
                total_bytes=int(total),
                speed=data.get("speed"),
                eta=data.get("eta"),
            )
        elif status == "finished":
            emit("progress", stage="merging", progress=92)

    options = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "format": choose_format(height),
        "merge_output_format": "mp4",
        "outtmpl": output_template,
        "restrictfilenames": False,
        "windowsfilenames": True,
        "progress_hooks": [progress_hook],
        "socket_timeout": 30,
        "retries": 3,
        "fragment_retries": 3,
        "noprogress": True,
        "js_runtimes": available_js_runtimes(),
    }
    # YouTube signs each media URL for a short window; a 403 means that window
    # closed or the session was rejected, so it is worth one fresh extraction.
    attempts = 2 if is_youtube(canonical) else 1
    info: dict = {}
    try:
        for attempt in range(attempts):
            try:
                with ytdlp.YoutubeDL(options) as downloader:
                    info = downloader.extract_info(canonical, download=True) or {}
                break
            except DownloadCancelled:
                raise
            except Exception as exc:
                if attempt + 1 >= attempts or not is_forbidden(exc):
                    raise
                for leftover in folder.iterdir() if folder.is_dir() else []:
                    if leftover.is_file():
                        leftover.unlink(missing_ok=True)
                emit("stage", stage="starting", progress=0)
        if cancelled.is_set():
            raise DownloadCancelled()
        emit("stage", stage="validating", progress=95)
        output = _locate_output(folder, info)
        if output is None:
            raise DownloadError("media_invalid", "The download finished but no media file was produced.")
        if output.stat().st_size <= 0:
            raise DownloadError("media_invalid", "The downloaded file is empty.")
        try:
            inspected = media.inspect_media(str(output))
        except Exception as exc:
            raise DownloadError("media_invalid", "The downloaded file is not playable media.") from exc
        if not inspected.get("width") or float(inspected.get("duration_seconds") or 0) <= 0:
            raise DownloadError("media_invalid", "The downloaded file has no usable video stream.")
        return {
            "path": str(output),
            "size_bytes": output.stat().st_size,
            "media": inspected,
            "url": canonical,
            "title": str(info.get("title") or output.stem)[:300],
            "uploader": (str(info.get("uploader") or info.get("channel") or "")[:200] or None),
            "extractor": str(info.get("extractor_key") or info.get("extractor") or "")[:100] or None,
            "webpage_url": str(info.get("webpage_url") or canonical)[:MAX_URL_LENGTH],
            "format_id": str(info.get("format_id") or "")[:100] or None,
            "height": inspected.get("height"),
        }
    except DownloadCancelled:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except DownloadError:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    except Exception as exc:
        classified = classify_error(exc)
        log(f"URL download failed: {type(exc).__name__}")
        shutil.rmtree(folder, ignore_errors=True)
        raise classified from exc
