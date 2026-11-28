"""Locate Bread's local model directories without any network access.

Models are never downloaded by the analysis worker. Bread looks for them under
``.models`` next to the source checkout or next to the packaged worker, and
honours ``BREAD_MODELS_DIR`` for a custom location.
"""

from __future__ import annotations

import os
from pathlib import Path

# Smart-reframe face detection ships one MediaPipe Tasks model. The directory
# name is listed with both spellings so a hand-unpacked archive still resolves.
FACE_DETECTOR_DIRNAMES = ("face-detector", "face_detector")
FACE_DETECTOR_MODEL = "blaze_face_short_range.tflite"


def search_roots() -> list[Path]:
    roots: list[Path] = []
    explicit = os.environ.get("BREAD_MODELS_DIR", "").strip()
    if explicit:
        roots.append(Path(explicit))
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        current = start
        while True:
            roots.append(current / ".models")
            if current.parent == current:
                break
            current = current.parent

    unique: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        key = str(root).casefold()
        if key not in seen:
            seen.add(key)
            unique.append(root)
    return unique


def find_model_dir(names: list[str], required_file: str) -> Path | None:
    """Return the first ``.models/<name>`` directory containing ``required_file``."""
    for root in search_roots():
        for name in names:
            candidate = root / name
            if (candidate / required_file).is_file():
                return candidate
    return None


def find_face_detector_model() -> Path | None:
    """Return the bundled MediaPipe face-detector model, or ``None``.

    Resolution is identical to the other bundled models: ``BREAD_MODELS_DIR``
    first, then a ``.models`` directory next to the checkout or the packaged
    worker. No absolute development path is involved and nothing is downloaded.
    """
    directory = find_model_dir(list(FACE_DETECTOR_DIRNAMES), FACE_DETECTOR_MODEL)
    return None if directory is None else directory / FACE_DETECTOR_MODEL
