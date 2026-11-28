"""The vendored ClipsAI engine produces Bread's candidates.

These tests exercise the real upstream TextTiling implementation with the real
local sentence-embedding model; nothing here fabricates a segmentation result.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bread_worker import analysis  # noqa: E402
from bread_worker.clipsai_adapter import build_char_info, build_transcription  # noqa: E402
from bread_worker.embeddings import create_embedder  # noqa: E402
from support import embedding_model_available  # noqa: E402

TOPICS = [
    [f"Rocket League ranked match overtime goal number {number}." for number in range(6)],
    [f"Graphics card driver benchmark thermals number {number}." for number in range(6)],
    [f"Cooking pasta sauce recipe kitchen ingredients number {number}." for number in range(6)],
]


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


def transcription_for(blocks) -> tuple:
    segments = segments_for(blocks)
    transcription = build_transcription(segments, "en")
    return segments, transcription


class TranscriptionContractTests(unittest.TestCase):
    def test_char_info_is_built_from_word_timestamps(self):
        segments = segments_for([["Hello there, stream."]])
        chars = build_char_info(segments)
        self.assertEqual("".join(item["char"] for item in chars).strip(), "Hello there, stream.")
        timed = [item for item in chars if item["char"] != " "]
        self.assertTrue(all(item["start_time"] is not None for item in timed))
        self.assertTrue(all(item["end_time"] >= item["start_time"] for item in timed))

    def test_sentences_come_from_the_upstream_nltk_split(self):
        _, transcription = transcription_for([["Welcome back to the stream. Today we test clips."]])
        sentences = [item["sentence"] for item in transcription.get_sentence_info()]
        self.assertEqual(sentences, ["Welcome back to the stream.", "Today we test clips."])
        info = transcription.get_sentence_info()
        self.assertEqual(info[0]["start_time"], 0.0)
        self.assertGreater(info[1]["start_time"], 0.0)
        self.assertGreater(info[0]["end_char"], info[0]["start_char"])

    def test_word_info_is_monotonic_and_bounded(self):
        _, transcription = transcription_for(TOPICS)
        words = transcription.get_word_info()
        self.assertGreater(len(words), 50)
        previous = -1.0
        for word in words:
            self.assertGreaterEqual(word["start_time"], previous - 0.001)
            previous = word["start_time"]
            self.assertLessEqual(word["end_time"], transcription.end_time + 0.001)

    def test_empty_transcription_produces_no_clips(self):
        transcription = build_transcription([], "en")
        self.assertEqual(transcription.get_sentence_info(), [])
        embedder, _ = create_embedder({})
        self.assertEqual(analysis.find_clips(transcription, None, embedder), [])


@unittest.skipUnless(embedding_model_available(), "local sentence-embedding model is required")
class TopicBoundaryTests(unittest.TestCase):
    def _clips(self, blocks, config=None):
        _, transcription = transcription_for(blocks)
        embedder, _ = create_embedder({})
        return analysis.find_clips(transcription, config, embedder), transcription

    def test_topic_shift_produces_a_boundary_near_the_topic_change(self):
        clips, _ = self._clips(TOPICS)
        self.assertTrue(clips)
        starts = sorted(clip.start_time for clip in clips)
        # The first topic ends at 30 seconds; ClipsAI's multi-round tiling must
        # place at least one clip start near that boundary.
        self.assertTrue(any(22 <= start <= 38 for start in starts), starts)

    def test_clips_respect_the_configured_duration_limits(self):
        config = {"clipsai": {"min_clip_seconds": 20, "max_clip_seconds": 45}}
        clips, _ = self._clips(TOPICS * 3, config)
        self.assertTrue(clips)
        for clip in clips:
            duration = clip.end_time - clip.start_time
            self.assertLessEqual(duration, 46)
        self.assertTrue(any(18 <= clip.end_time - clip.start_time <= 46 for clip in clips))

    def test_candidates_are_word_aligned_and_inside_the_recording(self):
        clips, transcription = self._clips(TOPICS * 2)
        candidates = analysis.build_candidates(clips, transcription, 180_000)
        self.assertTrue(candidates)
        word_starts = {int(round(word["start_time"] * 1000)) for word in transcription.get_word_info()}
        word_ends = {int(round(word["end_time"] * 1000)) for word in transcription.get_word_info()}
        for candidate in candidates:
            self.assertLess(candidate["start_ms"], candidate["end_ms"])
            self.assertLessEqual(candidate["start_ms"], candidate["peak_ms"])
            self.assertLessEqual(candidate["peak_ms"], candidate["end_ms"])
            self.assertGreaterEqual(candidate["end_ms"] - candidate["start_ms"], 8_000)
            self.assertLessEqual(candidate["end_ms"] - candidate["start_ms"], 120_000)
            self.assertLessEqual(candidate["end_ms"], 180_000)
            self.assertTrue(candidate["start_ms"] in word_starts or candidate["start_ms"] == 0)
            end_ok = (
                candidate["end_ms"] in word_ends
                or candidate["end_ms"] == min(180_000, candidate["start_ms"] + 8_000)
                or candidate["end_ms"] == candidate["start_ms"] + 120_000
                or candidate["end_ms"] == 180_000
            )
            self.assertTrue(end_ok, candidate)

    def test_candidate_metadata_explains_the_selection(self):
        clips, transcription = self._clips(TOPICS)
        candidates = analysis.build_candidates(clips, transcription, 90_000)
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertEqual(candidate["origin"], "clipsai")
            self.assertEqual(candidate["engine"], "clipsai")
            self.assertEqual(candidate["boundary_source"], "clipsai")
            self.assertIn("clipsai_topic_segment", candidate["signals"])
            self.assertIn("ClipsAI topic segment", candidate["explanation"])
            self.assertTrue(candidate["segment_text"])
            self.assertGreater(candidate["word_count"], 0)
            self.assertGreater(candidate["speech_coverage"], 0)
            self.assertTrue(candidate["evidence"])

    def test_candidates_do_not_overlap_more_than_half(self):
        clips, transcription = self._clips(TOPICS * 3)
        candidates = analysis.build_candidates(clips, transcription, 270_000)
        for previous, current in zip(candidates, candidates[1:]):
            shared = min(previous["end_ms"], current["end_ms"]) - max(
                previous["start_ms"], current["start_ms"])
            shorter = min(previous["end_ms"] - previous["start_ms"],
                          current["end_ms"] - current["start_ms"])
            self.assertLessEqual(shared / max(1, shorter), 0.5)

    def test_whole_recording_placeholder_is_not_proposed_over_topic_segments(self):
        clips, transcription = self._clips(TOPICS * 2)
        whole = [clip for clip in clips
                 if clip.start_time <= 0.001 and clip.end_time >= transcription.end_time - 0.5]
        self.assertTrue(whole, "ClipsAI should offer the full-recording clip for short media")
        candidates = analysis.build_candidates(clips, transcription, 180_000)
        self.assertGreaterEqual(len(candidates), 2)
        self.assertTrue(all(
            item["end_ms"] - item["start_ms"] < 60_000 for item in candidates
        ), [(item["start_ms"], item["end_ms"]) for item in candidates])

    def test_short_recording_without_topic_boundaries_still_yields_a_clip(self):
        clips, transcription = self._clips([["One short spoken sentence about the match."]])
        candidates = analysis.build_candidates(clips, transcription, 10_000)
        self.assertEqual(len(candidates), 1)

    def test_overlong_topic_is_trimmed_to_a_coherent_reel_window(self):
        from types import SimpleNamespace

        segments = segments_for([[f"Late topic sentence number {number}." for number in range(8)]])
        shifted = []
        for segment in segments:
            shifted.append({
                **segment,
                "start_seconds": segment["start_seconds"] + 60,
                "end_seconds": segment["end_seconds"] + 60,
                "words": [
                    {**word, "start_seconds": word["start_seconds"] + 60,
                     "end_seconds": word["end_seconds"] + 60}
                    for word in segment["words"]
                ],
            })
        transcription = build_transcription(shifted, "en")
        clip = SimpleNamespace(start_time=0.0, end_time=120.0, start_char=None, end_char=None)
        candidates = analysis.build_candidates([clip], transcription, 120_000)
        self.assertEqual(len(candidates), 1)
        candidate = candidates[0]
        self.assertLessEqual(candidate["end_ms"] - candidate["start_ms"], 60_000)
        self.assertGreaterEqual(candidate["end_ms"] - candidate["start_ms"], 8_000)
        self.assertTrue(candidate["duration_trimmed"])
        self.assertEqual(candidate["original_end_ms"], 120_000)
        # The speech only exists after 60 s, so a blind first-60-seconds cut
        # would have produced an empty Reel.
        self.assertGreaterEqual(candidate["start_ms"], 50_000)
        self.assertIn("Reel limit", candidate["explanation"])

    def test_segmentation_is_deterministic(self):
        _, transcription = transcription_for(TOPICS)
        embedder, _ = create_embedder({})
        first = analysis.find_clips(transcription, None, embedder)
        second = analysis.find_clips(transcription, None, embedder)
        self.assertEqual([clip.to_dict() for clip in first], [clip.to_dict() for clip in second])

    def test_segment_without_speech_is_not_proposed(self):
        # One spoken sentence inside a long, otherwise silent stretch.
        segments = segments_for([[f"Ranked overtime goal number {number}." for number in range(6)]])
        transcription = build_transcription(segments, "en")
        clip = type("Clip", (), {
            "start_time": 80.0, "end_time": 120.0, "start_char": 0, "end_char": 10,
        })()
        candidates = analysis.build_candidates([clip], transcription, 130_000)
        self.assertEqual(candidates, [])

    def test_long_recording_is_segmented_into_bounded_candidates(self):
        blocks = [TOPICS[index % 3] for index in range(30)]
        clips, transcription = self._clips(blocks)
        duration_ms = int(transcription.end_time * 1000)
        candidates = analysis.build_candidates(clips, transcription, duration_ms)
        self.assertTrue(candidates)
        self.assertLessEqual(len(candidates), 12)
        for candidate in candidates:
            self.assertLessEqual(candidate["end_ms"], duration_ms)


if __name__ == "__main__":
    unittest.main()
