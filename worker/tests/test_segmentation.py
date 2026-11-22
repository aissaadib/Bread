from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bread_worker import segmentation  # noqa: E402


def transcript_for(blocks, sentence_seconds=5.0):
    segments = []
    index = 0
    for block in blocks:
        for sentence in block:
            segments.append({
                "start_seconds": index * sentence_seconds,
                "end_seconds": (index + 1) * sentence_seconds,
                "text": sentence,
                "words": [],
            })
            index += 1
    return segments


SPEECH = transcript_for([
    [f"Rocket League ranked match overtime goal number {number}" for number in range(6)],
    [f"Graphics card driver install benchmark thermals number {number}" for number in range(6)],
    [f"Cooking pasta sauce recipe kitchen ingredients number {number}" for number in range(6)],
])


class BoundaryTests(unittest.TestCase):
    def test_a_topic_shift_produces_a_boundary(self):
        self.assertEqual(len(segmentation.boundary_scores(SPEECH)), len(SPEECH) - 1)
        starts = segmentation.find_boundaries(SPEECH)
        boundary_seconds = [SPEECH[index]["start_seconds"] for index in starts]
        self.assertIn(30.0, boundary_seconds)

    def test_narrative_segments_cover_the_media_once(self):
        segments = segmentation.narrative_segments(SPEECH, duration_seconds=90.0)
        self.assertGreaterEqual(len(segments), 2)
        self.assertEqual(segments[0]["start_ms"], 0)
        self.assertEqual(segments[-1]["end_ms"], 90_000)
        for previous, current in zip(segments, segments[1:]):
            self.assertLessEqual(previous["end_ms"], current["start_ms"])
        self.assertTrue(all(segment["text"] for segment in segments))

    def test_short_or_empty_transcripts_report_no_segments(self):
        self.assertEqual(segmentation.narrative_segments(SPEECH[:5], 25.0), [])
        self.assertEqual(segmentation.narrative_segments([], 0.0), [])

    def test_identical_speech_has_no_topic_boundary(self):
        repeated = transcript_for([["same exact sentence about nothing"] * 12])
        self.assertEqual(segmentation.narrative_segments(repeated, 60.0), [])

    def test_boundary_scores_are_deterministic(self):
        self.assertEqual(segmentation.boundary_scores(SPEECH), segmentation.boundary_scores(SPEECH))


class SnapTests(unittest.TestCase):
    def test_boundaries_snap_to_nearby_sentences(self):
        candidate = {"start_ms": 10_400, "peak_ms": 15_000, "end_ms": 23_000, "score": 80,
                     "signals": ["audio_anomaly"], "evidence": [], "explanation": "x"}
        snapped = segmentation.snap_candidate(candidate, SPEECH)
        self.assertEqual(snapped["start_ms"], 10_000)
        self.assertEqual(snapped["end_ms"], 25_000)
        self.assertEqual(snapped["boundary_source"], "transcript")
        self.assertEqual(snapped["score"], 80)
        self.assertEqual(snapped["signals"], ["audio_anomaly"])
        self.assertEqual(candidate["start_ms"], 10_400)

    def test_distant_sentences_do_not_move_the_clip(self):
        candidate = {"start_ms": 15_000, "peak_ms": 17_000, "end_ms": 18_000}
        snapped = segmentation.snap_candidate(candidate, SPEECH, max_shift_ms=1000)
        self.assertEqual(snapped["start_ms"], 15_000)
        self.assertEqual(snapped["end_ms"], 18_000)
        self.assertNotIn("boundary_source", snapped)

    def test_peak_always_stays_inside_the_clip(self):
        candidate = {"start_ms": 9_000, "peak_ms": 10_500, "end_ms": 24_000}
        snapped = segmentation.snap_candidate(candidate, SPEECH, max_shift_ms=5000)
        self.assertLessEqual(snapped["start_ms"], snapped["peak_ms"])
        self.assertGreaterEqual(snapped["end_ms"], snapped["peak_ms"])

    def test_snapping_is_a_no_op_without_a_transcript(self):
        candidate = {"start_ms": 1000, "peak_ms": 1500, "end_ms": 2000}
        self.assertEqual(segmentation.snap_candidate(candidate, []), candidate)


if __name__ == "__main__":
    unittest.main()
