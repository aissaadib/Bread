"""Reel duration rules: the 60 second limit and coherent window selection."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

from bread_worker import duration  # noqa: E402


def sentences_every(step_ms: int, count: int, text: str = "Spoken sentence.") -> list[dict]:
    return [
        {"start_ms": index * step_ms, "end_ms": index * step_ms + int(step_ms * 0.8), "text": text}
        for index in range(count)
    ]


def words_in(start_ms: int, end_ms: int, per_second: float = 2.5) -> list[tuple[int, int]]:
    """Continuous word intervals covering ``start..end`` at a natural pace."""
    words = []
    step = int(1000 / per_second)
    cursor = start_ms
    while cursor + step <= end_ms:
        words.append((cursor, cursor + int(step * 0.75)))
        cursor += step
    return words


class TrimDurationTests(unittest.TestCase):
    def test_fifteen_second_candidate_is_kept_untouched(self):
        words = words_in(0, 15_000)
        result = duration.trim_to_limit(0, 15_000, 60_000, words)
        self.assertFalse(result.trimmed)
        self.assertEqual((result.start_ms, result.end_ms), (0, 15_000))

    def test_exactly_sixty_seconds_is_kept(self):
        result = duration.trim_to_limit(10_000, 70_000, 60_000)
        self.assertFalse(result.trimmed)
        self.assertEqual(result.duration_ms, 60_000)

    def test_longer_than_sixty_seconds_is_trimmed_inside_the_limit(self):
        words = words_in(0, 150_000)
        result = duration.trim_to_limit(0, 150_000, 60_000, words, focus_ms=75_000)
        self.assertTrue(result.trimmed)
        self.assertLessEqual(result.duration_ms, 60_000)
        self.assertGreater(result.duration_ms, 0)
        self.assertGreater(result.speech_coverage, 0.5)

    def test_trimming_does_not_blindly_take_the_first_sixty_seconds(self):
        # Speech only exists at the end of a two minute topic; the strongest
        # portion is there, not at the beginning.
        words = words_in(95_000, 120_000)
        result = duration.trim_to_limit(0, 120_000, 60_000, words, focus_ms=110_000)
        self.assertLessEqual(result.duration_ms, 60_000)
        self.assertGreaterEqual(result.start_ms, 55_000)
        self.assertGreater(result.speech_coverage, 0.5)

    def test_sentence_boundaries_are_preserved(self):
        sentences = sentences_every(10_000, 12)  # 0..120 s of 8 s sentences
        result = duration.trim_to_limit(0, 120_000, 60_000, None, sentences)
        self.assertLessEqual(result.duration_ms, 60_000)
        starts = {item["start_ms"] for item in sentences}
        ends = {item["end_ms"] for item in sentences}
        self.assertTrue(
            any(start <= result.start_ms <= start + 200 for start in starts)
            or result.start_ms == 0,
            result.start_ms,
        )
        self.assertTrue(
            any(end <= result.end_ms <= end + 200 for end in ends)
            or result.end_ms == 120_000,
            result.end_ms,
        )

    def test_a_single_overlong_sentence_is_split_on_words(self):
        words = words_in(0, 90_000)
        sentence = [{"start_ms": 0, "end_ms": 90_000, "text": "One very long spoken sentence."}]
        result = duration.trim_to_limit(0, 90_000, 60_000, words, sentence)
        self.assertLessEqual(result.duration_ms, 60_000)
        self.assertGreater(result.duration_ms, 8_000)

    def test_candidate_without_transcript_is_centred_on_the_peak(self):
        result = duration.trim_to_limit(0, 140_000, 60_000, [], [], focus_ms=100_000)
        self.assertLessEqual(result.duration_ms, 60_000)
        self.assertLessEqual(result.start_ms, 100_000)
        self.assertGreaterEqual(result.end_ms, 100_000)
        self.assertLess(abs((result.start_ms + result.end_ms) / 2 - 100_000), 2_000)

    def test_very_short_source_is_not_stretched(self):
        result = duration.trim_to_limit(0, 4_000, 60_000, words_in(0, 4_000))
        self.assertFalse(result.trimmed)
        self.assertEqual(result.duration_ms, 4_000)

    def test_trim_never_returns_a_too_short_clip(self):
        words = words_in(0, 100_000)
        result = duration.trim_to_limit(0, 100_000, 8_000, words)
        self.assertIsNotNone(result)
        self.assertGreaterEqual(result.duration_ms, 8_000)
        self.assertLessEqual(result.duration_ms, 8_000)

    def test_unusable_ranges_are_rejected(self):
        self.assertIsNone(duration.trim_to_limit(5_000, 5_000, 60_000))
        self.assertIsNone(duration.trim_to_limit(0, 10_000, 0))

    def test_word_dicts_from_the_transcript_json_are_accepted(self):
        words = [{"start_seconds": 1.0, "end_seconds": 1.4, "word": "hello"}]
        result = duration.trim_to_limit(0, 5_000, 60_000, words)
        self.assertEqual(result.speech_seconds, 0.4)

    def test_configured_limit_can_never_exceed_sixty_seconds(self):
        self.assertEqual(duration.max_reel_ms({"reels": {"max_duration_seconds": 300}}), 60_000)
        self.assertEqual(duration.max_reel_ms({"reels": {"max_duration_seconds": 45}}), 45_000)
        self.assertEqual(duration.max_reel_ms({}), 60_000)
        self.assertEqual(duration.max_reel_ms({"reels": {"max_duration_seconds": "nope"}}), 60_000)


class WindowSelectionTests(unittest.TestCase):
    def test_denser_speech_wins_between_two_equal_length_windows(self):
        sparse = words_in(0, 10_000, per_second=0.5)
        dense = words_in(50_000, 80_000, per_second=4.0)
        result = duration.trim_to_limit(0, 90_000, 60_000, sparse + dense)
        self.assertGreaterEqual(result.start_ms, 30_000)

    def test_result_always_sits_inside_the_requested_range(self):
        result = duration.trim_to_limit(30_000, 200_000, 60_000, words_in(0, 200_000), focus_ms=190_000)
        self.assertGreaterEqual(result.start_ms, 30_000)
        self.assertLessEqual(result.end_ms, 200_000)


if __name__ == "__main__":
    unittest.main()
