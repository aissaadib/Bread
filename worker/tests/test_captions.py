"""Caption timing, wrapping, styling and FFmpeg path handling."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

from bread_worker import captions  # noqa: E402


def segment(start, end, text, words=None):
    return {
        "start_seconds": start,
        "end_seconds": end,
        "text": text,
        "words": words or [],
    }


def word(text, start, end):
    return {"word": text, "start_seconds": start, "end_seconds": end}


class CueTimingTests(unittest.TestCase):
    def test_source_timestamps_are_converted_to_clip_time(self):
        cues = captions.build_cues(
            [segment(10.0, 12.0, "hello there", [word("hello", 10.0, 10.4), word("there", 10.5, 10.9)])],
            10_000, 20_000,
        )
        self.assertEqual(len(cues), 1)
        self.assertAlmostEqual(cues[0].start, 0.0, delta=0.01)
        self.assertAlmostEqual(cues[0].end, 0.9, delta=0.01)

    def test_words_outside_the_clip_are_dropped(self):
        cues = captions.build_cues(
            [
                segment(0.0, 3.0, "before", [word("before", 0.0, 0.8)]),
                segment(12.0, 14.0, "inside", [word("inside", 12.0, 12.6)]),
            ],
            10_000, 20_000,
        )
        self.assertEqual([cue.lines for cue in cues], [("inside",)])
        self.assertAlmostEqual(cues[0].start, 2.0, delta=0.01)

    def test_no_cue_starts_before_it_is_spoken(self):
        cues = captions.build_cues(
            [segment(10.5, 11.5, "later", [word("later", 10.5, 11.0)])], 10_000, 20_000)
        self.assertGreaterEqual(cues[0].start, 0.49)

    def test_cues_never_overlap(self):
        cues = captions.build_cues([
            segment(10.0, 12.0, "one", [word("one", 10.0, 10.5), word("two", 11.6, 11.9)]),
            segment(11.0, 13.0, "three", [word("three", 11.0, 11.4)]),
        ], 10_000, 20_000)
        ordered = sorted(cues, key=lambda cue: cue.start)
        for previous, current in zip(ordered, ordered[1:]):
            self.assertLessEqual(previous.end, current.start + 1e-6)

    def test_cues_stay_inside_the_clip(self):
        cues = captions.build_cues(
            [segment(0.0, 30.0, "long", [word("long", 0.0, 0.5), word("tail", 29.9, 30.0)])],
            10_000, 20_000,
        )
        for cue in cues:
            self.assertGreaterEqual(cue.start, 0.0)
            self.assertLessEqual(cue.end, 10.0 + 1e-6)

    def test_sentence_level_timing_is_used_without_words(self):
        cues = captions.build_cues([segment(2.0, 4.0, "no word timings here")], 0, 10_000)
        self.assertEqual(len(cues), 1)
        self.assertAlmostEqual(cues[0].start, 2.0, delta=0.01)
        self.assertAlmostEqual(cues[0].end, 4.0, delta=0.01)

    def test_punctuation_ends_a_cue(self):
        cues = captions.build_cues([segment(0.0, 4.0, "first. second", [
            word("first.", 0.0, 0.4), word("second", 0.8, 1.2),
        ])], 0, 5_000)
        self.assertEqual(cues[0].lines, ("first.",))

    def test_long_phrases_wrap_to_at_most_two_lines(self):
        words = [word(token, index * 0.25, index * 0.25 + 0.2)
                 for index, token in enumerate("this is a fairly long spoken phrase for one cue".split())]
        cues = captions.build_cues([segment(0.0, 3.0, "x", words)], 0, 5_000)
        self.assertTrue(cues)
        for cue in cues:
            self.assertLessEqual(len(cue.lines), 2)
            for line in cue.lines:
                self.assertLessEqual(len(line), captions.MAX_LINE_CHARS + 2)

    def test_empty_transcript_produces_no_cues(self):
        self.assertEqual(captions.build_cues([], 0, 5_000), [])
        self.assertEqual(captions.build_cues(None, 0, 5_000), [])


class AssFileTests(unittest.TestCase):
    def setUp(self):
        self.temp = Path(tempfile.mkdtemp(prefix="bread-ass-"))
        self.addCleanup(shutil.rmtree, self.temp, True)

    def _write(self, text_lines, style="bold"):
        cues = [captions.Cue(0.2, 2.0, text_lines)]
        destination = self.temp / "captions.ass"
        captions.write_ass(cues, 1080, 1920, destination, style)
        return destination.read_text(encoding="utf-8")

    def test_header_places_captions_in_the_lower_middle_safe_area(self):
        content = self._write(("readable caption",))
        self.assertIn("PlayResX: 1080", content)
        self.assertIn("PlayResY: 1920", content)
        self.assertIn("WrapStyle: 0", content)
        style = next(line for line in content.splitlines() if line.startswith("Style: Bread"))
        fields = style.split(",")
        self.assertIn("Arial", fields[1])
        self.assertEqual(fields[18], "2")  # bottom-centred
        margin_v = int(fields[21])
        self.assertGreaterEqual(margin_v, int(1920 * 0.15))
        self.assertLessEqual(margin_v, int(1920 * 0.25))

    def test_apostrophes_unicode_and_markup_are_preserved(self):
        content = self._write(("It's déjà vu — «ok»", "& <fine> {braces}"))
        self.assertIn("It's déjà vu — «ok»", content)
        self.assertIn("\\{braces\\}", content)
        self.assertIn("\\N", content)

    def test_clean_style_uses_a_contrast_box(self):
        content = self._write(("boxed",), style="clean")
        style = next(line for line in content.splitlines() if line.startswith("Style: Bread"))
        self.assertEqual(style.split(",")[15], "3")

    def test_unknown_style_falls_back_to_bold(self):
        content = self._write(("fallback",), style="nonsense")
        style = next(line for line in content.splitlines() if line.startswith("Style: Bread"))
        self.assertEqual(style.split(",")[15], "1")

    @unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required")
    def test_captions_burn_in_from_a_folder_with_spaces_and_symbols(self):
        folder = self.temp / "out folder & more"
        folder.mkdir()
        cues = [captions.Cue(0.1, 1.2, ("special chars: 100% & <ok>",))]
        captions.write_ass(cues, 1080, 1920, folder / "captions.ass", "bold")
        result = subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
             "-f", "lavfi", "-i", "color=c=black:s=540x960:r=15:d=1.5",
             "-vf", "subtitles=filename=captions.ass", "-c:v", "libx264",
             "-pix_fmt", "yuv420p", "burned.mp4"],
            cwd=folder, capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr[-600:])
        self.assertTrue((folder / "burned.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
