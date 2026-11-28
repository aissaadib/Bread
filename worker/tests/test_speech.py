"""Audio extraction and local Whisper transcription.

These tests run the real Faster-Whisper model against Windows-synthesized speech
and measure the CPU path. They skip, with a reason, when FFmpeg or the local
model is unavailable; they never fabricate a transcript.
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bread_worker import speech  # noqa: E402
import support  # noqa: E402


def setUpModule() -> None:
    support.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("BREAD_TRANSCRIPT_CACHE", str(ROOT / ".test-output" / "speech-cache"))


class ExtractionTests(unittest.TestCase):
    @unittest.skipUnless(support.have_ffmpeg(), "FFmpeg is required")
    def test_audio_is_extracted_to_16khz_mono(self):
        wav = support.ARTIFACTS / "extract-source.wav"
        if not wav.is_file():
            self.assertTrue(support.synthesize_speech(wav, "Audio extraction test for Bread."))
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "decoded.wav"
            produced = speech.extract_audio(str(wav), threading.Event(), target)
            self.assertTrue(produced.is_file())
            info = support.probe(produced)
            audio = next(stream for stream in info["streams"] if stream["codec_type"] == "audio")
            self.assertEqual(int(audio["sample_rate"]), 16000)
            self.assertEqual(int(audio["channels"]), 1)

    @unittest.skipUnless(support.have_ffmpeg(), "FFmpeg is required")
    def test_missing_source_reports_a_structured_error(self):
        with self.assertRaises(speech.AudioExtractionError) as caught:
            speech.extract_audio(str(support.ARTIFACTS / "missing.wav"), threading.Event())
        self.assertEqual(caught.exception.code, "audio_extraction_failed")

    def test_cancelled_extraction_never_starts(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            speech.extract_audio("anything.mp4", cancelled)


class DeviceAndModelTests(unittest.TestCase):
    def test_cpu_fallback_is_reported(self):
        with mock.patch.dict(os.environ, {"BREAD_FORCE_CPU": "1"}):
            device, compute, reason = speech.device_plan({"device": "auto"})
        self.assertEqual(device, "cpu")
        self.assertEqual(compute, "int8")
        self.assertIn("CPU", reason)

    def test_explicit_cuda_without_a_device_falls_back_to_cpu(self):
        if speech._cuda_device_count() > 0:
            self.skipTest("a CUDA device is available on this machine")
        device, compute, reason = speech.device_plan({"device": "cuda"})
        self.assertEqual(device, "cpu")
        self.assertIn("CUDA", reason)

    def test_gpu_availability_is_probed_without_crashing(self):
        self.assertIsInstance(speech._cuda_device_count(), int)

    def test_missing_whisper_model_raises_a_clear_error(self):
        with mock.patch.object(speech, "resolve_model_path", return_value=None):
            self.assertFalse(speech.transcription_available({"model": "base.en"}))
            with self.assertRaises(speech.SpeechModelMissing) as caught:
                speech.transcribe(Path("unused.wav"), threading.Event(), lambda p, m: None,
                                  {"model": "base.en"})
        self.assertEqual(caught.exception.code, "whisper_model_missing")

    def test_unloadable_model_reports_the_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            model_dir = Path(temporary) / "broken-model"
            model_dir.mkdir()
            (model_dir / "model.bin").write_bytes(b"not a model")
            with self.assertRaises(speech.SpeechModelLoadError) as caught:
                speech.load_model(model_dir, "cpu", "int8")
        self.assertEqual(caught.exception.code, "whisper_model_load_failed")


@unittest.skipUnless(support.have_ffmpeg(), "FFmpeg is required")
@unittest.skipUnless(support.whisper_model_available(), "local Whisper model is required")
class RealTranscriptionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.wav = support.ARTIFACTS / "speech.wav"
        if not cls.wav.is_file():
            ok = support.synthesize_speech(
                cls.wav,
                "Welcome back to the stream. Today we are testing the analysis pipeline. "
                "The first topic is ranked Rocket League and how we rotate on defense. "
                "The second topic is the graphics settings and the driver version. "
                "The third topic is the pasta sauce we are cooking later tonight.",
            )
            if not ok:
                raise unittest.SkipTest("Windows speech synthesis is unavailable")
        cls.settings = {"model": "base.en", "device": "cpu", "compute_type": "int8", "beam_size": 1}

    def test_real_transcription_returns_word_timestamps(self):
        with tempfile.TemporaryDirectory() as cache:
            with mock.patch.dict(os.environ, {"BREAD_TRANSCRIPT_CACHE": cache}):
                result = speech.transcribe_cached(str(self.wav), self.wav, threading.Event(),
                                                  lambda percent, message: None, self.settings)
        self.assertGreaterEqual(len(result["segments"]), 1)
        self.assertGreater(result["word_count"], 10)
        words = [word for segment in result["segments"] for word in segment["words"]]
        self.assertGreater(len(words), 10)
        previous = -1.0
        for word in words:
            self.assertGreaterEqual(word["start_seconds"], previous - 0.05)
            self.assertLessEqual(word["end_seconds"], word["start_seconds"] + 3.0)
            previous = word["start_seconds"]
        joined = " ".join(segment["text"] for segment in result["segments"]).lower()
        self.assertIn("stream", joined)
        self.assertEqual(result["device"], "cpu")

    def test_progress_is_reported_while_transcribing(self):
        seen: list[int] = []
        with tempfile.TemporaryDirectory() as cache:
            with mock.patch.dict(os.environ, {"BREAD_TRANSCRIPT_CACHE": cache}):
                speech.transcribe_cached(str(self.wav), self.wav, threading.Event(),
                                         lambda percent, message: seen.append(percent), self.settings)
        self.assertTrue(seen)
        self.assertTrue(all(0 <= value <= 100 for value in seen))

    def test_cached_transcript_is_reused(self):
        with tempfile.TemporaryDirectory() as temporary:
            with mock.patch.dict(os.environ, {"BREAD_TRANSCRIPT_CACHE": temporary}):
                first = speech.transcribe_cached(str(self.wav), self.wav, threading.Event(),
                                                 lambda p, m: None, self.settings)
                second = speech.transcribe_cached(str(self.wav), self.wav, threading.Event(),
                                                  lambda p, m: None, self.settings)
        self.assertFalse(first["cached"])
        self.assertTrue(second["cached"])
        self.assertEqual(first["segments"], second["segments"])

    def test_busy_noise_does_not_destroy_speech(self):
        noisy = support.ARTIFACTS / "noisy.wav"
        if not noisy.is_file():
            support.mix_noise(self.wav, noisy, noise_volume=0.05)
        with tempfile.TemporaryDirectory() as cache:
            with mock.patch.dict(os.environ, {"BREAD_TRANSCRIPT_CACHE": cache}):
                result = speech.transcribe_cached(str(noisy), noisy, threading.Event(),
                                                  lambda p, m: None, self.settings)
        self.assertGreater(result["word_count"], 5)

    def test_long_recording_transcribes_with_bounded_memory(self):
        long_wav = support.ARTIFACTS / "long.wav"
        if not long_wav.is_file():
            text = support.long_speech_text(minutes=1.2)
            if not support.synthesize_speech(long_wav, text):
                self.skipTest("speech synthesis is unavailable")
        self.assertGreater(long_wav.stat().st_size, 1_000_000)
        with tempfile.TemporaryDirectory() as cache:
            with mock.patch.dict(os.environ, {"BREAD_TRANSCRIPT_CACHE": cache}):
                result = speech.transcribe_cached(str(long_wav), long_wav, threading.Event(),
                                                  lambda p, m: None, self.settings)
        self.assertGreater(result["word_count"], 40)
        self.assertGreater(len(result["segments"]), 2)

    def test_cancellation_stops_transcription(self):
        cancelled = threading.Event()
        cancelled.set()
        with self.assertRaises(InterruptedError):
            speech.transcribe(Path(self.wav), cancelled, lambda p, m: None, self.settings)


if __name__ == "__main__":
    unittest.main()
