"""Regression tests proving the legacy analysis stack is gone.

Every removed algorithm must stay removed: no module, no configuration key, no
import and no signal name may survive, so no hidden fallback can influence
candidate selection.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

REMOVED_MODULES = [
    "audio", "video", "ranking", "segmentation", "transcription",
    "ai", "evidence", "frames", "gemini", "providers",
]

REMOVED_FILES = [
    "worker/bread_worker/audio.py",
    "worker/bread_worker/video.py",
    "worker/bread_worker/ranking.py",
    "worker/bread_worker/segmentation.py",
    "worker/bread_worker/transcription.py",
    "worker/bread_worker/ai.py",
    "worker/bread_worker/evidence.py",
    "worker/bread_worker/frames.py",
    "worker/bread_worker/gemini.py",
    "worker/ai_worker.py",
    "worker/evaluate_local_highlights.py",
    "worker/verify_local_ai.py",
    "src-tauri/src/ai.rs",
    "src/ui/AiProviders.tsx",
]

REMOVED_SIGNALS = [
    "audio_anomaly",
    "visual_activity",
    "speech_reaction",
    "narrative_segments",
    "boundary_scores",
]

SCANNED_SUFFIXES = {".py", ".rs", ".ts", ".tsx", ".json"}


class LegacyRemovalTests(unittest.TestCase):
    def test_removed_modules_cannot_be_imported(self):
        for name in REMOVED_MODULES:
            with self.subTest(module=name):
                self.assertIsNone(importlib.util.find_spec(f"bread_worker.{name}"))

    def test_removed_files_are_deleted(self):
        for relative in REMOVED_FILES:
            with self.subTest(file=relative):
                self.assertFalse((ROOT / relative).exists(), relative)

    def test_configuration_no_longer_contains_legacy_sections(self):
        config = json.loads((ROOT / "worker/config.json").read_text(encoding="utf-8"))
        for key in ("audio", "video", "ranking", "narrative", "ai"):
            self.assertNotIn(key, config)
        self.assertIn("clipsai", config)
        self.assertIn("transcription", config)
        self.assertEqual(config["clipsai"]["model"], "sentence-transformers/all-MiniLM-L6-v2")

    def test_no_source_references_a_removed_signal_or_algorithm(self):
        offenders: list[str] = []
        for base in (ROOT / "worker", ROOT / "src", ROOT / "src-tauri/src"):
            for path in base.rglob("*"):
                if not path.is_file() or path.suffix not in SCANNED_SUFFIXES:
                    continue
                if "clipsai" in path.parts or "nltk_data" in path.parts:
                    continue
                if "tests" in path.parts:
                    continue
                if path.name.startswith("test_legacy_removed"):
                    continue
                text = path.read_text(encoding="utf-8", errors="ignore")
                for token in REMOVED_SIGNALS:
                    if re.search(rf"\b{token}\b", text):
                        offenders.append(f"{path.relative_to(ROOT)}: {token}")
        self.assertEqual(offenders, [])

    def test_pipeline_has_no_fallback_candidate_source(self):
        source = (ROOT / "worker/bread_worker/pipeline.py").read_text(encoding="utf-8")
        self.assertIn("analysis.find_clips", source)
        self.assertIn("analysis.build_candidates", source)
        for name in REMOVED_MODULES:
            self.assertNotRegex(source, rf"import .*\b{name}\b")

    def test_frontend_no_longer_offers_ai_review(self):
        source = (ROOT / "src/ui/App.tsx").read_text(encoding="utf-8")
        self.assertNotIn("AiProviders", source)
        self.assertNotIn("aiStatus", source)
        self.assertIn("analysis_detail", source)


if __name__ == "__main__":
    unittest.main()
