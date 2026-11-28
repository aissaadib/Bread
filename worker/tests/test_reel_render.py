"""End-to-end Reel export.

A real 66 second recording with a face moving across the frame and real spoken
audio is rendered through the production path: Smart Reframe analyses the clip,
writes a crop trajectory, FFmpeg renders 1080x1920 with burned captions, and the
result is verified with FFprobe and by inspecting the rendered pixels.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bread_worker import captions, export, media, models, vision  # noqa: E402
import support  # noqa: E402

ARTIFACTS = ROOT / ".test-output" / "reels"
PORTRAIT = ROOT / "worker" / "tests" / "fixtures" / "portrait.jpg"
SECONDS = 66
SPEECH = (
    "Welcome back everyone, today we are testing the automatic reel renderer. "
    "It finds the face, follows it across the frame and burns captions into the video. "
    "The clip stays vertical, the audio is preserved and the result is a real MP4 file. "
)


def run_ffmpeg(arguments: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments],
                   check=True, capture_output=True)


def probe(path: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    )
    return json.loads(result.stdout)


def decode_frame(path: Path, seconds: float, width: int, height: int) -> bytes:
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-ss", f"{seconds:.3f}", "-i", str(path),
         "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        check=True, capture_output=True,
    )
    if len(result.stdout) < width * height * 3:
        raise AssertionError("the rendered frame could not be decoded")
    return result.stdout[: width * height * 3]


def face_center_x(path: Path, seconds: float) -> float | None:
    """Where the detector finds the face inside a rendered vertical frame."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        return None
    height, width = frame.shape[:2]
    small = cv2.resize(frame, (width // 3, height // 3), interpolation=cv2.INTER_AREA)
    with vision.face_detector(running_mode="IMAGE") as detector:
        boxes = vision.detect_faces(detector, small)
    if not boxes:
        return None
    return (boxes[0].x + boxes[0].width / 2) / small.shape[1]


@unittest.skipUnless(support.have_ffmpeg(), "FFmpeg is required")
@unittest.skipUnless(vision.vision_available(), "the MediaPipe/OpenCV stack is required")
@unittest.skipUnless(models.find_face_detector_model() is not None, "the face model is required")
@unittest.skipUnless(support.whisper_model_available(), "the local Whisper model is required")
class ReelExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        cls.root = ARTIFACTS
        cls.wav = ARTIFACTS / "speech.wav"
        if not cls.wav.is_file():
            if not support.synthesize_speech(cls.wav, SPEECH):
                raise unittest.SkipTest("the Windows speech synthesizer is unavailable")
        cls.source = ARTIFACTS / "moving-face.mp4"
        if not cls.source.is_file():
            cls._build_source()
        cls.no_face = ARTIFACTS / "no-face.mp4"
        if not cls.no_face.is_file():
            run_ffmpeg([
                "-f", "lavfi", "-i", "testsrc2=size=960x540:rate=30:duration=4",
                "-f", "lavfi", "-i", "sine=frequency=330:sample_rate=48000:duration=4",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(cls.no_face),
            ])
        cls.tiny = ARTIFACTS / "tiny.mp4"
        if not cls.tiny.is_file():
            run_ffmpeg([
                "-f", "lavfi", "-i", "color=c=0x223344:s=640x360:rate=30:duration=2",
                "-f", "lavfi", "-i", "sine=frequency=220:sample_rate=48000:duration=2",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(cls.tiny),
            ])
        cls.transcript = cls._transcribe()

    @classmethod
    def _build_source(cls) -> None:
        run_ffmpeg([
            "-f", "lavfi", "-i", f"testsrc2=size=1280x720:rate=30:duration={SECONDS}",
            "-loop", "1", "-i", str(PORTRAIT),
            "-stream_loop", "-1", "-i", str(cls.wav),
            "-filter_complex",
            "[1:v]crop=340:340:230:80,scale=380:380[face];"
            f"[0:v][face]overlay=x='40+(1280-380)*t/{SECONDS}':y=170:shortest=1[v]",
            "-map", "[v]", "-map", "2:a", "-t", str(SECONDS),
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k", str(cls.source),
        ])

    @classmethod
    def _transcribe(cls) -> list[dict]:
        from bread_worker import speech

        audio = ARTIFACTS / "reel-audio-16k.wav"
        if not audio.is_file():
            run_ffmpeg(["-i", str(cls.source), "-vn", "-ac", "1", "-ar", "16000", str(audio)])
        # CPU only: the test asserts the vision stack, not a GPU transcription
        # path, and a CUDA attempt after other in-process model loads can stall.
        result = speech.transcribe(
            audio, threading.Event(), lambda _percent, _message: None,
            {"model": "base.en", "device": "cpu", "compute_type": "int8"},
        )
        segments = result.get("segments") or []
        if not segments:
            raise unittest.SkipTest("the local transcriber produced no words")
        return segments

    def render(self, source: Path, name: str, start_ms: int, end_ms: int,
               smart_reframe: bool = True,
               captions_enabled: bool = True) -> tuple[export.RenderedClip, Path]:
        output = self.root / name
        shutil.rmtree(output, ignore_errors=True)
        output.mkdir(parents=True)
        info = media.inspect_media(str(source))
        rendered = export.render_clip(
            str(source), info, str(output), name, 1, start_ms, end_ms,
            export.RenderOptions(
                aspect="vertical", mode="crop", captions=captions_enabled,
                smart_reframe=smart_reframe, max_duration_seconds=export.MAX_REEL_SECONDS,
            ),
            self.transcript, lambda _fraction: None, threading.Event(),
        )
        return rendered, Path(rendered.path)

    def test_reel_is_capped_framed_captioned_and_playable(self) -> None:
        rendered, path = self.render(self.source, "reel", 0, SECONDS * 1000)
        data = probe(path)
        video = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
        self.assertEqual((video["width"], video["height"]), (1080, 1920))
        duration = float(data["format"]["duration"])
        self.assertLessEqual(duration, 60.0 + 0.001, "a Reel must never exceed 60 seconds")
        self.assertGreater(duration, 55.0)
        self.assertTrue(any(stream["codec_type"] == "audio" for stream in data["streams"]))

        self.assertEqual(rendered.framing_mode, "face")
        self.assertGreater(rendered.framing_faces, 0)
        self.assertTrue(rendered.captions_rendered)

        # The subject really is kept inside the vertical frame while it travels
        # across the source. A plain centre crop would leave it at the edge.
        positions = [face_center_x(path, moment) for moment in (2.0, 30.0, 56.0)]
        for position in positions:
            self.assertIsNotNone(position, positions)
            self.assertGreater(position, 0.20, positions)
            self.assertLess(position, 0.80, positions)

    def test_captions_are_burned_into_the_safe_area(self) -> None:
        _, path = self.render(self.source, "caption-band", 0, 40_000, smart_reframe=False)
        cues = captions.build_cues(self.transcript, 0, 40_000)
        self.assertTrue(cues)
        moment = (cues[len(cues) // 2].start + cues[len(cues) // 2].end) / 2
        frame = decode_frame(path, moment, 1080, 1920)
        bright = 0
        for y in range(int(1920 * 0.62), int(1920 * 0.90), 4):
            row = y * 1080 * 3
            for x in range(120, 960, 4):
                index = row + x * 3
                if frame[index] > 200 and frame[index + 1] > 200 and frame[index + 2] > 200:
                    bright += 1
        self.assertGreater(bright, 120, "captions should be visible in the lower-middle band")

    def test_no_face_falls_back_to_centre_framing(self) -> None:
        rendered, path = self.render(self.no_face, "no-face", 0, 3_500, captions_enabled=False)
        self.assertEqual(rendered.framing_mode, "center")
        self.assertEqual(rendered.fallback_reason, "no_face_detected")
        data = probe(path)
        video = next(stream for stream in data["streams"] if stream["codec_type"] == "video")
        self.assertEqual((video["width"], video["height"]), (1080, 1920))
        self.assertLessEqual(float(data["format"]["duration"]), 3.6)

    def test_short_source_is_not_stretched(self) -> None:
        rendered, path = self.render(self.tiny, "tiny", 0, 5_000, captions_enabled=False)
        data = probe(path)
        duration = float(data["format"]["duration"])
        self.assertLessEqual(duration, 2.6)
        self.assertGreaterEqual(duration, 1.5)
        self.assertLessEqual(rendered.duration_ms, 2_600)


if __name__ == "__main__":
    unittest.main()
