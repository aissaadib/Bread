"""Worker entry point for URL metadata probing and managed downloads."""

from __future__ import annotations

import argparse
import json
import sys
import threading

from bread_worker import download
from bread_worker.protocol import emit, log


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--mode", choices=("probe", "download"), required=True)
    parser.add_argument("--staging-dir")
    parser.add_argument("--height", type=int)
    args = parser.parse_args()

    raw = sys.stdin.readline()
    try:
        request = json.loads(raw)
        url = str(request.get("url") or "")
    except (json.JSONDecodeError, AttributeError):
        print(json.dumps({"ok": False, "code": "invalid_request",
                          "message": "Bread sent an invalid URL request."}), flush=True)
        return 1

    cancelled = threading.Event()

    def read_controls() -> None:
        for line in sys.stdin:
            try:
                command = json.loads(line)
            except json.JSONDecodeError:
                continue
            if command.get("command") == "cancel":
                cancelled.set()
                return
        cancelled.set()

    threading.Thread(target=read_controls, daemon=True).start()

    def send(event_type: str, **data) -> None:
        emit(args.job_id, event_type, **data)

    try:
        if args.mode == "probe":
            metadata = download.probe_metadata(url)
            send("metadata", metadata=metadata)
            return 0
        if not args.staging_dir:
            raise download.DownloadError("invalid_input", "A staging folder is required for downloads.")
        result = download.download(url, args.job_id, args.staging_dir, args.height, cancelled, send)
        send("complete", result=result, progress=100)
        return 0
    except download.DownloadCancelled as exc:
        send("cancelled", message=exc.message)
        return 2
    except download.DownloadError as exc:
        send("error", code=exc.code, message=exc.message)
        return 1
    except Exception as exc:
        log(f"URL worker failure: {type(exc).__name__}")
        send("error", code="download_failed", message="The download could not be completed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
