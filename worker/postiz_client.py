"""CLI bridge between the desktop host and the Postiz public API.

One JSON request is read from stdin (it carries the API key, so it is never an
argument), one JSON response is written to stdout. Diagnostics go to stderr and
never include the key.
"""

from __future__ import annotations

import json
import sys

from bread_worker import postiz
from bread_worker.protocol import log


def main() -> int:
    raw = sys.stdin.readline()
    try:
        request = json.loads(raw)
        if not isinstance(request, dict):
            raise ValueError("request must be an object")
    except (json.JSONDecodeError, ValueError):
        print(json.dumps({"ok": False, "code": "invalid_request",
                          "message": "Bread sent an invalid Postiz request."}), flush=True)
        return 1
    try:
        result = postiz.handle(request)
        print(json.dumps({"ok": True, **result}), flush=True)
        return 0
    except postiz.PostizError as exc:
        log(f"Postiz {exc.code} (status {exc.status})")
        print(json.dumps({"ok": False, "code": exc.code, "message": exc.message,
                          "status": exc.status}), flush=True)
        return 2
    except Exception as exc:  # never echo the request payload here
        log(f"Postiz client failure: {type(exc).__name__}")
        print(json.dumps({"ok": False, "code": "internal_error",
                          "message": "The Postiz request failed inside Bread."}), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
