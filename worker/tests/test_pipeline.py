"""End-to-end worker tests for the ClipsAI pipeline.

A real recording is synthesized, written as an MP4, and analyzed by the real
worker process. Assertions cover the transcript, segmentation, candidates and
the removal of the legacy engines.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from bread_worker import DEFAULT_CONFIG, media, pipeline  # noqa: E402
import support  # noqa: E402

ARTIFACTS = ROOT / ".test-output" / "pipeline"


def run_worker(path: Path, job_id: str, config: dict, output_dir: str | None = None,
               cancel_immediately: bool = False, timeout: int = 300) -> tuple[int, list[dict]]:
    command = [
        sys.executable, str(ROOT / "worker" / "clipper_worker.py"),
        "--path", str(path), "--job-id", job_id,
        "--config-json", json.dumps(config),
    ]
    if output_dir:
        command += ["--output-dir", output_dir]
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", env=os.environ.copy(),
    )
    events: list[dict] = []
    reader = threading.Thread(
        target=lambda: events.extend(json.loads(line) for line in process.stdout), daemon=True)
    reader.start()
    if cancel_immediately:
        assert process.stdin is not None
        process.stdin.write(json.dumps({"command": "cancel", "job_id": job_id}) + "\n")
        process.stdin.flush()
    exit_code = process.wait(timeout=timeout)
    if process.stdin:
        process.stdin.close()
    reader.join(timeout=10)
    if process.stdout:
        process.stdout.close()
    if process.stderr:
        process.stderr.close()
    return exit_code, events


@unittest.skipUnless(support.have_ffmpeg(), "FFmpeg is required")
@unittest.skipUnless(support.whisper_model_available(), "local Whisper model is required")
@unittest.skipUnless(support.embedding_model_available(), "local embedding model is required")
class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        cls.wav = ARTIFACTS / "pipeline.wav"
        if not cls.wav.is_file():
            ok = support.synthesize_speech(
                cls.wav,
                "Welcome back to the stream, today we start with ranked Rocket League. "
                "We rotate early, we keep possession, and we defend the back post. "
                "Now let us talk about the graphics settings and the driver version. "
                "Shadows are on medium and the frame rate stays locked at sixty. "
                "Later we are cooking pasta for dinner with garlic, tomatoes and olive oil. "
                "Let the sauce simmer while the water boils and the pasta cooks.",
            )
            if not ok:
                raise unittest.SkipTest("Windows speech synthesis is unavailable")
        cls.recording = support.build_recording(cls.wav, ARTIFACTS / "recording.mp4")
        cls.silent_video = support.build_silent_video(ARTIFACTS / "silent.mp4")
        cls.silent_audio = support.build_silent_audio_video(ARTIFACTS / "silent-audio.mp4")
        os.environ.setdefault("BREAD_TRANSCRIPT_CACHE", str(ROOT / ".test-output" / "pipeline-cache"))

    def test_worker_completes_with_clipsai_transcript_and_candidates(self):
        exit_code, events = run_worker(self.recording, "clipsai-e2e", DEFAULT_CONFIG)
        self.assertEqual(exit_code, 0, events[-1] if events else None)
        completed = events[-1]
        self.assertEqual(completed["type"], "complete")
        self.assertEqual(completed["stats"]["engine"], "clipsai")
        self.assertEqual(completed["segmentation"]["engine"], "clipsai")
        self.assertGreater(completed["segmentation"]["sentence_count"], 2)
        self.assertTrue(completed["transcript"])
        self.assertGreater(completed["stats"]["word_count"], 20)
        self.assertTrue(all(event["job_id"] == "clipsai-e2e" for event in events))
        candidates = [event["candidate"] for event in events if event["type"] == "candidate"]
        self.assertEqual(completed["candidate_count"], len(candidates))
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertEqual(candidate["origin"], "clipsai")
            self.assertIn("clipsai_topic_segment", candidate["signals"])
            self.assertTrue(candidate["title"])
            self.assertEqual(candidate["title_source"], "transcript")
            self.assertLessEqual(candidate["start_ms"], candidate["peak_ms"])
            self.assertLessEqual(candidate["peak_ms"], candidate["end_ms"])

    def test_worker_saves_named_mp4_clips(self):
        output_dir = ARTIFACTS / "clips"
        output_dir.mkdir(exist_ok=True)
        exit_code, events = run_worker(self.recording, "clipsai-render", DEFAULT_CONFIG,
                                       output_dir=str(output_dir))
        self.assertEqual(exit_code, 0)
        candidates = [event["candidate"] for event in events if event["type"] == "candidate"]
        self.assertTrue(candidates)
        for candidate in candidates:
            self.assertTrue(Path(candidate["clip_path"]).is_file())
            self.assertEqual(Path(candidate["clip_path"]).suffix, ".mp4")
            self.assertIn(candidate["title"].split("…")[0][:20], Path(candidate["clip_path"]).name)

    def test_recording_without_audio_reports_no_speech(self):
        exit_code, events = run_worker(self.silent_video, "clipsai-noaudio", DEFAULT_CONFIG)
        self.assertEqual(exit_code, 0)
        completed = events[-1]
        self.assertEqual(completed["candidate_count"], 0)
        self.assertTrue(any("no audio track" in notice.lower() for notice in completed["notices"]))

    def test_digitally_silent_audio_reports_no_speech(self):
        exit_code, events = run_worker(self.silent_audio, "clipsai-silent", DEFAULT_CONFIG)
        self.assertEqual(exit_code, 0)
        completed = events[-1]
        self.assertEqual(completed["candidate_count"], 0)
        self.assertTrue(any("no speech" in notice.lower() for notice in completed["notices"]))

    def test_cancellation_terminates_the_worker_cleanly(self):
        exit_code, events = run_worker(self.recording, "clipsai-cancel", DEFAULT_CONFIG,
                                       cancel_immediately=True)
        self.assertEqual(exit_code, 2)
        self.assertEqual(events[-1]["type"], "cancelled")

    def test_missing_recording_reports_a_structured_error(self):
        exit_code, events = run_worker(ARTIFACTS / "missing.mp4", "clipsai-missing", DEFAULT_CONFIG)
        self.assertEqual(exit_code, 1)
        self.assertEqual(events[-1]["type"], "error")
        self.assertEqual(events[-1]["code"], "source_missing")

    def test_legacy_analyzers_are_never_imported(self):
        emitted: list[tuple[str, dict]] = []
        pipeline.analyze(str(self.recording), threading.Event(),
                         lambda kind, **data: emitted.append((kind, data)))
        for module in ("audio", "video", "ranking", "segmentation", "transcription"):
            self.assertNotIn(f"bread_worker.{module}", sys.modules)
        candidates = [data["candidate"] for kind, data in emitted if kind == "candidate"]
        self.assertTrue(candidates)
        self.assertTrue(all(item["origin"] == "clipsai" for item in candidates))
        self.assertTrue(all("audio_anomaly" not in item["signals"] for item in candidates))
        self.assertTrue(all("visual_activity" not in item["signals"] for item in candidates))

    def test_analysis_fails_clearly_when_the_whisper_model_is_absent(self):
        from bread_worker import speech

        with mock.patch.object(speech, "resolve_model_path", return_value=None):
            with self.assertRaises(Exception) as caught:
                pipeline.analyze(str(self.recording), threading.Event(), lambda kind, **data: None)
        self.assertEqual(getattr(caught.exception, "code", None), "whisper_model_missing")

    def test_invalid_media_has_a_structured_error(self):
        corrupt = ARTIFACTS / "corrupt.mp4"
        corrupt.write_bytes(b"not a video")
        with self.assertRaises(media.MediaError) as caught:
            media.inspect_media(str(corrupt))
        self.assertEqual(caught.exception.code, "invalid_media")


if __name__ == "__main__":
    unittest.main()
