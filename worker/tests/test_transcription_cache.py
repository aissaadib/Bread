from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bread_worker import transcription  # noqa: E402

TRANSCRIPT = [{"start_seconds": 0.0, "end_seconds": 2.0, "text": "hello", "words": []}]


class TranscriptCacheTests(unittest.TestCase):
    def setUp(self):
        self.models = Path(tempfile.mkdtemp(prefix="bread-models-"))
        self.cache = Path(tempfile.mkdtemp(prefix="bread-cache-"))
        self.media = Path(tempfile.mkdtemp(prefix="bread-media-")) / "clip.mp4"
        self.media.write_bytes(b"media-bytes")
        self.env = mock.patch.dict(os.environ, {"BREAD_TRANSCRIPT_CACHE": str(self.cache)})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def test_transcript_is_reused_until_the_source_changes(self):
        calls = []

        def fake_transcribe(path, progress):
            calls.append(path)
            return list(TRANSCRIPT), None

        with mock.patch.object(transcription, "_resolve_model_path", return_value=self.models), \
             mock.patch.object(transcription, "transcribe", side_effect=fake_transcribe):
            first, notice = transcription.transcribe_cached(str(self.media), lambda message: None)
            second, _ = transcription.transcribe_cached(str(self.media), lambda message: None)
            self.assertEqual(first, TRANSCRIPT)
            self.assertEqual(second, TRANSCRIPT)
            self.assertIsNone(notice)
            self.assertEqual(len(calls), 1)

            os.utime(self.media, (1_900_000_000, 1_900_000_000))
            transcription.transcribe_cached(str(self.media), lambda message: None)
            self.assertEqual(len(calls), 2)

    def test_failed_transcription_is_not_cached(self):
        calls = []

        def failing(path, progress):
            calls.append(path)
            return [], "Transcription skipped: no model."

        with mock.patch.object(transcription, "_resolve_model_path", return_value=self.models), \
             mock.patch.object(transcription, "transcribe", side_effect=failing):
            transcription.transcribe_cached(str(self.media), lambda message: None)
            transcription.transcribe_cached(str(self.media), lambda message: None)
        self.assertEqual(len(calls), 2)
        self.assertEqual(list(self.cache.glob("*.json")), [])

    def test_corrupt_cache_is_ignored(self):
        transcript, _ = (list(TRANSCRIPT), None)
        with mock.patch.object(transcription, "_resolve_model_path", return_value=self.models), \
             mock.patch.object(transcription, "transcribe", side_effect=lambda path, progress: (transcript, None)):
            transcription.transcribe_cached(str(self.media), lambda message: None)
        for entry in self.cache.glob("*.json"):
            entry.write_text("{not json", encoding="utf-8")
        calls = []

        def counting(path, progress):
            calls.append(path)
            return transcript, None

        with mock.patch.object(transcription, "_resolve_model_path", return_value=self.models), \
             mock.patch.object(transcription, "transcribe", side_effect=counting):
            result, _ = transcription.transcribe_cached(str(self.media), lambda message: None)
        self.assertEqual(result, TRANSCRIPT)
        self.assertEqual(len(calls), 1)


if __name__ == "__main__":
    unittest.main()
