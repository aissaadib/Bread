"""NLTK data discovery must survive Windows extended-length paths.

NLTK joins its data roots with forward slashes. Windows rejects that inside a
``\\\\?\\`` path, so a prefix inherited from the worker script path or from
``BREAD_NLTK_DATA`` used to make ClipsAI sentence segmentation fail with
``[Errno 22]``. These tests exercise the real bundled punkt data and real NLTK
tokenization instead of stubbing either.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import nltk  # noqa: E402

from bread_worker import analysis  # noqa: E402
from bread_worker.clipsai.transcribe import transcription as transcription_module  # noqa: E402
from bread_worker.clipsai_adapter import build_transcription  # noqa: E402
from bread_worker.embeddings import create_embedder  # noqa: E402
from support import embedding_model_available  # noqa: E402

BUNDLED = ROOT / "worker" / "nltk_data"
SAMPLE = "Welcome back to the stream. Today we test clips."
TOPICS = [
    [f"Rocket League ranked match overtime goal number {number}." for number in range(6)],
    [f"Graphics card driver benchmark thermals number {number}." for number in range(6)],
    [f"Cooking pasta sauce recipe kitchen ingredients number {number}." for number in range(6)],
]


def clear_tokenizer_cache() -> None:
    cached = getattr(nltk.tokenize, "_get_punkt_tokenizer", None)
    if cached is not None and hasattr(cached, "cache_clear"):
        cached.cache_clear()


def copy_punkt_data(destination: Path) -> Path:
    shutil.copytree(BUNDLED, destination)
    return destination


def segments_for(blocks, seconds_per_sentence: float = 5.0) -> list[dict]:
    segments = []
    index = 0
    for block in blocks:
        for sentence in block:
            start = index * seconds_per_sentence
            end = start + seconds_per_sentence * 0.8
            words = []
            cursor = start
            for token in sentence.split():
                words.append({"word": token, "start_seconds": cursor,
                              "end_seconds": min(end, cursor + 0.3)})
                cursor += 0.32
            segments.append({
                "start_seconds": start,
                "end_seconds": end,
                "text": sentence,
                "language": "en",
                "words": words,
            })
            index += 1
    return segments


class NltkRootTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._original_path = list(nltk.data.path)
        self._original_env = os.environ.get("BREAD_NLTK_DATA")
        transcription_module._NLTK_READY = False
        clear_tokenizer_cache()

    def tearDown(self) -> None:
        nltk.data.path[:] = self._original_path
        if self._original_env is None:
            os.environ.pop("BREAD_NLTK_DATA", None)
        else:
            os.environ["BREAD_NLTK_DATA"] = self._original_env
        transcription_module._NLTK_READY = False
        clear_tokenizer_cache()

    def use_root(self, root: Path, prefixed: bool) -> Path:
        value = str(root)
        if prefixed:
            value = transcription_module._EXTENDED_PREFIX + value
        os.environ["BREAD_NLTK_DATA"] = value
        return root


class ExtendedPathTests(unittest.TestCase):
    def test_ordinary_paths_are_not_changed(self):
        value = str(BUNDLED)
        self.assertEqual(transcription_module._strip_extended_prefix(value), value)

    def test_spaces_and_mixed_separators_are_not_rewritten(self):
        value = r"C:\Program Files\Bread/nltk_data"
        self.assertEqual(transcription_module._strip_extended_prefix(value), value)

    def test_extended_drive_path_is_unwrapped_once(self):
        value = transcription_module._EXTENDED_PREFIX + str(BUNDLED)
        self.assertEqual(
            transcription_module._strip_extended_prefix(value), str(BUNDLED)
        )

    def test_repeated_prefixes_are_all_unwrapped(self):
        value = transcription_module._EXTENDED_PREFIX * 2 + "D:\\Bread"
        self.assertEqual(transcription_module._strip_extended_prefix(value), "D:\\Bread")

    def test_extended_unc_path_becomes_a_plain_share(self):
        value = r"\\?\UNC\server\share\nltk_data"
        self.assertEqual(
            transcription_module._strip_extended_prefix(value),
            r"\\server\share\nltk_data",
        )

    def test_unwrapping_is_idempotent(self):
        once = transcription_module._strip_extended_prefix(
            transcription_module._EXTENDED_PREFIX + str(BUNDLED)
        )
        self.assertEqual(transcription_module._strip_extended_prefix(once), once)


class RootRegistrationTests(NltkRootTestCase):
    def test_explicit_root_wins_over_the_bundled_copy_and_cwd(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = copy_punkt_data(Path(temporary) / "Bread Data With Spaces")
            self.use_root(root, prefixed=False)
            transcription_module.ensure_nltk_data()
            self.assertEqual(
                transcription_module._path_key(nltk.data.path[0]),
                transcription_module._path_key(root),
            )
            self.assertFalse(str(nltk.data.path[0]).startswith("\\\\?\\"))
            self.assertEqual(
                nltk.tokenize.sent_tokenize(SAMPLE),
                ["Welcome back to the stream.", "Today we test clips."],
            )

    def test_extended_drive_root_is_registered_without_the_prefix(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = copy_punkt_data(Path(temporary) / "extended")
            self.use_root(root, prefixed=True)
            transcription_module.ensure_nltk_data()
            self.assertTrue(nltk.data.path)
            self.assertFalse(any(str(entry).startswith("\\\\?\\") for entry in nltk.data.path))
            self.assertEqual(
                transcription_module._path_key(nltk.data.path[0]),
                transcription_module._path_key(root),
            )

    def test_extended_root_with_spaces_is_registered(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = copy_punkt_data(Path(temporary) / "Bread Data With Spaces")
            self.use_root(root, prefixed=True)
            transcription_module.ensure_nltk_data()
            self.assertEqual(
                transcription_module._path_key(nltk.data.path[0]),
                transcription_module._path_key(root),
            )

    def test_repeated_initialization_registers_the_root_once(self):
        self.use_root(BUNDLED, prefixed=False)
        for _ in range(3):
            transcription_module.ensure_nltk_data()
        key = transcription_module._path_key(BUNDLED)
        matches = [
            entry for entry in nltk.data.path
            if transcription_module._path_key(entry) == key
        ]
        self.assertEqual(len(matches), 1)
        self.assertTrue(transcription_module._NLTK_READY)

    def test_inherited_extended_entries_are_sanitized(self):
        self.use_root(BUNDLED, prefixed=False)
        nltk.data.path.insert(0, transcription_module._EXTENDED_PREFIX + str(BUNDLED))
        transcription_module.ensure_nltk_data()
        self.assertFalse(any(str(entry).startswith("\\\\?\\") for entry in nltk.data.path))

    def test_incomplete_explicit_root_falls_back_to_the_bundled_copy(self):
        with tempfile.TemporaryDirectory() as temporary:
            incomplete = Path(temporary) / "incomplete"
            (incomplete / "tokenizers" / "punkt_tab" / "english").mkdir(parents=True)
            self.use_root(incomplete, prefixed=False)
            transcription_module.ensure_nltk_data()
            self.assertTrue(nltk.tokenize.sent_tokenize(SAMPLE))
            self.assertNotEqual(
                transcription_module._path_key(nltk.data.path[0]),
                transcription_module._path_key(incomplete),
            )


class ResourceDiscoveryTests(NltkRootTestCase):
    def test_collocations_tab_is_discovered_and_readable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = copy_punkt_data(Path(temporary) / "Bread Data With Spaces")
            self.use_root(root, prefixed=True)
            transcription_module.ensure_nltk_data()
            found = nltk.data.find("tokenizers/punkt_tab/english/collocations.tab")
            self.assertTrue(str(found).startswith(str(root)))
            self.assertNotIn("\\\\?\\", str(found))
            with open(str(found), "rb") as handle:
                self.assertTrue(handle.read(1))

    def test_bundled_resource_is_used_when_no_override_is_set(self):
        os.environ.pop("BREAD_NLTK_DATA", None)
        transcription_module.ensure_nltk_data()
        found = nltk.data.find("tokenizers/punkt_tab/english/collocations.tab")
        self.assertTrue(Path(str(found)).is_file())
        self.assertTrue(nltk.tokenize.sent_tokenize(SAMPLE))


class PrefixedSegmentationTests(NltkRootTestCase):
    def test_clipsai_sentence_info_works_with_an_extended_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = copy_punkt_data(Path(temporary) / "Bread Data With Spaces")
            self.use_root(root, prefixed=True)
            transcription = build_transcription(segments_for([[SAMPLE]]), "en")
            self.assertEqual(
                [item["sentence"] for item in transcription.get_sentence_info()],
                ["Welcome back to the stream.", "Today we test clips."],
            )
            self.assertEqual(transcription.get_sentence_info()[0]["start_time"], 0.0)

    @unittest.skipUnless(
        embedding_model_available(), "local sentence-embedding model is required"
    )
    def test_candidates_are_generated_with_an_extended_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = copy_punkt_data(Path(temporary) / "Bread Data With Spaces")
            self.use_root(root, prefixed=True)
            segments = segments_for(TOPICS)
            transcription = build_transcription(segments, "en")
            embedder, _ = create_embedder({})
            clips = analysis.find_clips(transcription, None, embedder)
            candidates = analysis.build_candidates(clips, transcription, 180_000)
            self.assertTrue(candidates)
            for candidate in candidates:
                self.assertLess(candidate["start_ms"], candidate["end_ms"])
                self.assertLessEqual(candidate["end_ms"], 180_000)
