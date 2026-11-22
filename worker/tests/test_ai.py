"""AI layer tests. No network access and no real API key are used.

The parsing, planning and fusion tests cover the shared normalization schema.
The worker tests drive ``ai_worker.run`` with a fake adapter per provider kind,
so orchestration, modes, cancellation and failure reporting are exercised
without any real provider.
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

import ai_worker
from bread_worker import ai, media
from bread_worker.gemini import GeminiClient, GeminiError, MissingKeyError
from bread_worker.providers.base import RateLimitedError as ProviderRateLimited
from bread_worker.providers.base import (
    IMAGE_INPUT,
    NATIVE_VIDEO_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    ProviderError,
    ProviderProfile,
)

ARTIFACTS = ROOT / ".test-output" / "ai"


def run_ffmpeg(arguments: list[str]) -> None:
    subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *arguments],
                   check=True, capture_output=True)


def valid_reply(**overrides):
    payload = {
        "is_highlight": True,
        "event_type": "goal",
        "interest_score": 91,
        "peak_offset_seconds": 12.4,
        "reason": "A goal is scored after a strong offensive play.",
        "mostly_menu": False,
        "visual_focus": {"x": 0.52, "y": 0.48},
    }
    payload.update(overrides)
    return json.dumps(payload)


WINDOW = {"start_ms": 100_000, "end_ms": 122_000, "index": 0,
          "origin": "candidate", "candidate_id": 7, "local_score": 31,
          "local_signals": ["visual_activity"]}


class AssessmentParsingTests(unittest.TestCase):
    def test_valid_reply_becomes_absolute_timestamps(self) -> None:
        parsed = ai.parse_assessment(valid_reply(), WINDOW)
        self.assertTrue(parsed["is_highlight"])
        self.assertEqual(parsed["event_type"], "goal")
        self.assertEqual(parsed["interest_score"], 91)
        self.assertEqual(parsed["peak_ms"], 112_400)
        self.assertAlmostEqual(parsed["focus_x"], 0.52)

    def test_fenced_json_is_accepted(self) -> None:
        parsed = ai.parse_assessment(f"```json\n{valid_reply()}\n```", WINDOW)
        self.assertEqual(parsed["peak_ms"], 112_400)

    def test_invalid_json_is_rejected(self) -> None:
        with self.assertRaises(ai.AssessmentError) as caught:
            ai.parse_assessment("not json at all", WINDOW)
        self.assertEqual(caught.exception.code, "invalid_json")

    def test_missing_timestamp_on_a_highlight_is_rejected(self) -> None:
        with self.assertRaises(ai.AssessmentError) as caught:
            ai.parse_assessment(valid_reply(peak_offset_seconds=None), WINDOW)
        self.assertEqual(caught.exception.code, "missing_peak")

    def test_impossible_timestamps_are_rejected_not_clamped(self) -> None:
        for offset in (9999, -50):
            with self.assertRaises(ai.AssessmentError) as caught:
                ai.parse_assessment(valid_reply(peak_offset_seconds=offset), WINDOW)
            self.assertEqual(caught.exception.code, "peak_out_of_bounds")

    def test_nearby_timestamps_are_clamped_to_the_segment(self) -> None:
        late = ai.parse_assessment(valid_reply(peak_offset_seconds=23.0), WINDOW)
        early = ai.parse_assessment(valid_reply(peak_offset_seconds=-0.4), WINDOW)
        self.assertEqual(late["peak_ms"], WINDOW["end_ms"])
        self.assertEqual(early["peak_ms"], WINDOW["start_ms"])

    def test_out_of_range_interest_score_is_clamped(self) -> None:
        parsed = ai.parse_assessment(valid_reply(interest_score=10_000), WINDOW)
        self.assertEqual(parsed["interest_score"], 100)

    def test_bad_focus_is_dropped_not_trusted(self) -> None:
        parsed = ai.parse_assessment(valid_reply(visual_focus={"x": 4.2, "y": -1}), WINDOW)
        self.assertIsNone(parsed["focus_x"])
        self.assertIsNone(parsed["focus_y"])

    def test_unknown_event_type_becomes_other(self) -> None:
        parsed = ai.parse_assessment(valid_reply(event_type="rocket_league_goal"), WINDOW)
        self.assertEqual(parsed["event_type"], "other")

    def test_non_highlight_keeps_no_peak(self) -> None:
        parsed = ai.parse_assessment(
            valid_reply(is_highlight=False, event_type="none", interest_score=4,
                        peak_offset_seconds=None),
            WINDOW,
        )
        self.assertFalse(parsed["is_highlight"])
        self.assertIsNone(parsed["peak_ms"])
        self.assertIsNone(ai.build_title(parsed))

    def test_titles_come_only_from_model_output(self) -> None:
        parsed = ai.parse_assessment(valid_reply(), WINDOW)
        title = ai.build_title(parsed)
        self.assertIn("Goal", title)
        self.assertIn("strong offensive play", title)

    def test_normalized_result_carries_provenance(self) -> None:
        parsed = ai.parse_assessment(valid_reply(), WINDOW)
        item = ai.normalized_result(parsed, WINDOW, provider="Groq",
                                    model="openai/gpt-oss-120b",
                                    input_mode="text_assisted",
                                    models=["openai/gpt-oss-120b"])
        self.assertEqual(item["provider"], "Groq")
        self.assertEqual(item["model"], "openai/gpt-oss-120b")
        self.assertEqual(item["inputMode"], "text_assisted")
        self.assertEqual(item["models"], ["openai/gpt-oss-120b"])
        self.assertEqual(item["visualFocus"], {"x": 0.52, "y": 0.48})
        self.assertEqual(item["peakOffsetSeconds"], 12.4)
        self.assertTrue(item["assessedAt"])


class FusionTests(unittest.TestCase):
    def test_local_score_is_untouched_without_ai(self) -> None:
        self.assertEqual(ai.fuse(31, None), 31)

    def test_ai_highlight_raises_a_strong_local_candidate(self) -> None:
        parsed = ai.parse_assessment(valid_reply(interest_score=90), WINDOW)
        self.assertEqual(ai.fuse(60, parsed), 72)

    def test_visual_only_highlight_is_not_discarded(self) -> None:
        parsed = ai.parse_assessment(valid_reply(interest_score=80), WINDOW)
        self.assertGreater(ai.fuse(31, parsed), 31)

    def test_ai_rejection_demotes_but_keeps_the_local_candidate(self) -> None:
        parsed = ai.parse_assessment(
            valid_reply(is_highlight=False, event_type="none", interest_score=5,
                        peak_offset_seconds=None),
            WINDOW,
        )
        self.assertEqual(ai.fuse(80, parsed), 36)


class WindowPlanningTests(unittest.TestCase):
    def test_candidates_are_prioritised_and_windows_are_bounded(self) -> None:
        candidates = [
            {"id": index + 1, "start_ms": index * 60_000, "peak_ms": index * 60_000 + 30_000,
             "end_ms": index * 60_000 + 45_000, "score": 80 - index, "signals": ["visual_activity"]}
            for index in range(8)
        ]
        windows = ai.plan_windows(candidates, 600_000, {"ai": {"max_windows": 4,
                                                               "max_sample_windows": 1}})
        self.assertLessEqual(len(windows), 4)
        self.assertTrue(all(window["end_ms"] > window["start_ms"] for window in windows))
        self.assertEqual(len({window["index"] for window in windows}), len(windows))
        self.assertEqual(windows[0]["origin"], "candidate")

    def test_sampled_windows_reach_beyond_detected_candidates(self) -> None:
        windows = ai.plan_windows([], 900_000, {"ai": {"max_windows": 3,
                                                       "max_sample_windows": 2}})
        self.assertEqual(len(windows), 2)
        self.assertTrue(all(window["origin"] == "sample" for window in windows))
        self.assertGreater(windows[1]["start_ms"], windows[0]["start_ms"])

    def test_overlapping_candidates_do_not_produce_duplicate_windows(self) -> None:
        candidates = [
            {"id": 1, "start_ms": 10_000, "peak_ms": 20_000, "end_ms": 30_000, "score": 70},
            {"id": 2, "start_ms": 11_000, "peak_ms": 21_000, "end_ms": 31_000, "score": 69},
        ]
        windows = ai.plan_windows(candidates, 120_000, {"ai": {"max_windows": 5,
                                                               "max_sample_windows": 0}})
        self.assertEqual(len(windows), 1)

    def test_host_camel_case_candidates_keep_their_real_timestamps(self) -> None:
        windows = ai.plan_windows(
            [{"id": 4, "startMs": 25_000, "peakMs": 35_000, "endMs": 36_733,
              "score": 31, "signals": ["visual_activity"]}],
            36_733,
            {"ai": {"max_windows": 1, "max_sample_windows": 0, "window_seconds": 22}},
        )
        self.assertEqual(len(windows), 1)
        self.assertEqual(windows[0]["candidate_id"], 4)
        self.assertEqual(windows[0]["local_score"], 31)
        self.assertEqual(windows[0]["end_ms"], 36_733)
        self.assertGreater(windows[0]["start_ms"], 24_000)
        self.assertLessEqual(windows[0]["peak_ms"], 36_733)

    def test_flat_options_are_not_silently_replaced_by_defaults(self) -> None:
        options = ai.settings({"ai": {"max_windows": 3, "max_sample_windows": 0}})
        self.assertEqual(options["max_windows"], 3)
        self.assertEqual(ai.settings(options)["max_windows"], 3)
        self.assertEqual(ai.settings(options)["max_sample_windows"], 0)
        windows = ai.plan_windows(
            [{"id": index, "start_ms": index * 60_000, "peak_ms": index * 60_000 + 5_000,
              "end_ms": index * 60_000 + 20_000, "score": 90 - index}
             for index in range(6)],
            696_000,
            options,
        )
        self.assertEqual(len(windows), 3)

    def test_window_settings_are_sanitised(self) -> None:
        options = ai.settings({"ai": {"max_windows": 999, "window_seconds": -5,
                                      "max_retries": 99, "frames_per_window": 40}})
        self.assertEqual(options["max_windows"], 12)
        self.assertEqual(options["window_seconds"], 6.0)
        self.assertEqual(options["max_retries"], 6)
        self.assertEqual(options["frames_per_window"], 8)


class GeminiClientTests(unittest.TestCase):
    def test_key_is_never_placed_in_the_url_or_repr(self) -> None:
        seen: list[str] = []

        def transport(method, url, headers, body):
            seen.append(url)
            self.assertEqual(headers.get("x-goog-api-key"), "secret-key")
            return 200, {}, b'{"name":"models/gemini-3.8-flash","displayName":"Gemini"}'

        client = GeminiClient("secret-key", "gemini-3.8-flash", transport=transport)
        self.assertNotIn("secret-key", repr(client))
        result = client.test_connection()
        self.assertTrue(result["ok"])
        self.assertNotIn("secret-key", " ".join(seen))

    def test_missing_key_is_reported_before_any_request(self) -> None:
        with self.assertRaises(MissingKeyError):
            GeminiClient("   ")

    def test_rate_limit_is_retried_with_backoff(self) -> None:
        calls: list[str] = []

        def transport(method, url, headers, body):
            calls.append(url)
            if len(calls) == 1:
                return 429, {"Retry-After": "0"}, b'{"error":{"message":"rate limit"}}'
            return 200, {}, b'{"candidates":[{"content":{"parts":[{"text":"{}"}]}}]}'

        client = GeminiClient("k", transport=transport, max_retries=2, sleep=lambda _s: None)
        self.assertEqual(client.assess("uri", "video/mp4", "prompt"), "{}")
        self.assertEqual(len(calls), 2)

    def test_exhausted_rate_limit_raises_rate_limited(self) -> None:
        def transport(method, url, headers, body):
            return 429, {}, b'{"error":{"message":"resource exhausted"}}'

        client = GeminiClient("k", transport=transport, max_retries=1, sleep=lambda _s: None)
        with self.assertRaises(GeminiError) as caught:
            client.assess("uri", "video/mp4", "prompt")
        self.assertIn(caught.exception.code, ("rate_limited", "quota_exceeded"))

    def test_quota_exhaustion_does_not_crash(self) -> None:
        def transport(method, url, headers, body):
            return 429, {}, b'{"error":{"message":"quota exceeded for free tier"}}'

        from bread_worker.gemini import RateLimitedError

        client = GeminiClient("k", transport=transport, max_retries=3, sleep=lambda _s: None)
        with self.assertRaises(RateLimitedError):
            client.assess("uri", "video/mp4", "prompt")

    def test_bad_key_is_reported_clearly(self) -> None:
        def transport(method, url, headers, body):
            return 403, {}, b'{"error":{"message":"API key not valid"}}'

        client = GeminiClient("k", transport=transport, max_retries=2, sleep=lambda _s: None)
        with self.assertRaises(GeminiError) as caught:
            client.test_connection()
        self.assertEqual(caught.exception.code, "invalid_key")

    def test_upload_uses_the_documented_resumable_flow(self) -> None:
        upload_url = "https://upload.example.invalid/session"
        calls: list[tuple[str, str]] = []

        def transport(method, url, headers, body):
            calls.append((method, url))
            if url.endswith("/upload/v1beta/files"):
                self.assertEqual(headers.get("X-Goog-Upload-Command"), "start")
                return 200, {"X-Goog-Upload-URL": upload_url}, b""
            if url == upload_url:
                self.assertEqual(headers.get("X-Goog-Upload-Command"), "upload, finalize")
                return 200, {}, b'{"file":{"name":"files/abc","uri":"files/abc","state":"ACTIVE"}}'
            return 200, {}, b'{"name":"files/abc","state":"ACTIVE"}'

        temporary = ARTIFACTS / "upload.mp4"
        temporary.parent.mkdir(parents=True, exist_ok=True)
        temporary.write_bytes(b"0123456789")
        client = GeminiClient("k", transport=transport)
        info = client.upload_file(str(temporary), "video/mp4", "segment.mp4")
        self.assertEqual(info["name"], "files/abc")
        self.assertEqual([call[0] for call in calls], ["POST", "POST"])

    def test_delete_failure_is_not_fatal(self) -> None:
        def transport(method, url, headers, body):
            return 500, {}, b"{}"

        client = GeminiClient("k", transport=transport, max_retries=0, sleep=lambda _s: None)
        self.assertFalse(client.delete_file("files/abc"))

    def test_model_list_is_parsed(self) -> None:
        def transport(method, url, headers, body):
            return 200, {}, b'{"models":[{"name":"models/gemini-3.8-flash"}]}'

        client = GeminiClient("k", transport=transport)
        self.assertEqual(client.list_models(), ["gemini-3.8-flash"])


PROFILE = {
    "id": "profile-test",
    "name": "Test Provider",
    "kind": "custom",
    "base_url": "https://api.example.test/v1",
    "model": "test-model",
    "capabilities": [TEXT_INPUT, IMAGE_INPUT, NATIVE_VIDEO_INPUT, STRUCTURED_JSON],
    "maxImages": 3,
}


class FakeAdapter:
    """Deterministic stand-in for a real provider adapter."""

    def __init__(self, replies=None, *, provider="Test Provider", model="test-model",
                 error: Exception | None = None, frame_error: Exception | None = None,
                 video_error: Exception | None = None, capabilities=None):
        self.profile = ProviderProfile.from_dict(
            {**PROFILE, "capabilities": capabilities or PROFILE["capabilities"]})
        self.display_name = provider
        self.model = model
        self.text_calls: list[str] = []
        self.frame_calls: list[tuple[int, str]] = []
        self.video_calls: list[str] = []
        self.models_used: list[str] = []
        self._replies = replies if replies is not None else [valid_reply()]
        self._error = error
        self._frame_error = frame_error
        self._video_error = video_error

    def _reply(self):
        index = min(len(self.text_calls) + len(self.frame_calls) - 1,
                    len(self._replies) - 1)
        return self._replies[max(0, index)]

    def assess_text(self, prompt: str) -> str:
        self.text_calls.append(prompt)
        if self._error:
            raise self._error
        return self._reply()

    def assess_frames(self, frames, prompt: str) -> str:
        self.frame_calls.append((len(frames), prompt))
        if self._frame_error:
            raise self._frame_error
        return self._reply()

    def assess_video(self, path: str, prompt: str) -> str:
        self.video_calls.append(prompt)
        if self._video_error:
            raise self._video_error
        return self._reply()

    def with_model(self, model: str):
        clone = FakeAdapter(self._replies, provider=self.display_name, model=model)
        clone.text_calls = self.text_calls
        clone.models_used = self.models_used
        return clone


class WorkerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        cls.source = ARTIFACTS / "segment-source.mp4"
        if not cls.source.is_file():
            run_ffmpeg([
                "-f", "lavfi", "-i", "testsrc2=size=640x360:rate=30:duration=40",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=40",
                "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest", str(cls.source),
            ])

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(ARTIFACTS, ignore_errors=True)

    def request(self, **overrides):
        payload = {
            "jobId": "job-ai-test",
            "source": str(self.source),
            "durationMs": 40_000,
            "provider": PROFILE,
            "inputMode": "text_assisted",
            "ai": {"max_windows": 1, "max_sample_windows": 0, "window_seconds": 10,
                   "segment_seconds": 12, "frames_per_window": 3},
            "transcript": [
                {"start_seconds": 5.0, "end_seconds": 8.0, "text": "no way, that was insane"},
            ],
            "candidates": [{"id": 3, "start_ms": 5_000, "peak_ms": 12_000,
                            "end_ms": 20_000, "score": 55, "signals": ["visual_activity"]}],
        }
        payload.update(overrides)
        return payload

    def run_worker(self, request, key="test-key", client=None, cancelled=None):
        cancelled = cancelled or threading.Event()
        factory = (lambda profile, api_key: client) if client is not None else None
        with self._capture() as events:
            code = ai_worker.run(request, key, cancelled, adapter_factory=factory)
        return code, events

    class _capture:
        def __enter__(self):
            self.events: list[dict] = []
            self.original = ai_worker.send

            def fake(event_type, **data):
                self.events.append({"type": event_type, **data})

            ai_worker.send = fake
            return self.events

        def __exit__(self, *_exc):
            ai_worker.send = self.original
            return False

    def test_text_assisted_run_normalizes_evidence_and_provenance(self) -> None:
        client = FakeAdapter()
        code, events = self.run_worker(self.request(), client=client)
        self.assertEqual(code, 0)
        item = next(event for event in events if event["type"] == "ai_item")["item"]
        self.assertEqual(item["candidateId"], 3)
        self.assertTrue(item["isHighlight"])
        self.assertEqual(item["eventType"], "goal")
        self.assertEqual(item["provider"], "Test Provider")
        self.assertEqual(item["model"], "test-model")
        self.assertEqual(item["inputMode"], "text_assisted")
        self.assertGreater(item["combinedScore"], 0)
        self.assertGreaterEqual(item["peakMs"], item["windowStartMs"])
        self.assertLessEqual(item["peakMs"], item["windowEndMs"])
        self.assertTrue(item["reason"])
        self.assertEqual(client.frame_calls, [])
        self.assertEqual(client.video_calls, [])
        # Text-assisted prompts must state that the model cannot see the video.
        self.assertIn("cannot see or hear", client.text_calls[0])
        self.assertIn("insane", client.text_calls[0])
        for event in events:
            self.assertEqual(event.get("jobId"), "job-ai-test", event)
        started = next(event for event in events if event["type"] == "ai_started")
        self.assertEqual(started["inputModeLabel"], "Text-assisted analysis")
        self.assertEqual(started["provider"], "Test Provider")

    def test_sampled_frame_run_sends_bounded_frames(self) -> None:
        client = FakeAdapter()
        code, events = self.run_worker(self.request(inputMode="sampled_frames"), client=client)
        self.assertEqual(code, 0)
        item = next(event for event in events if event["type"] == "ai_item")["item"]
        self.assertEqual(item["inputMode"], "sampled_frames")
        self.assertEqual(len(client.frame_calls), 1)
        count, prompt = client.frame_calls[0]
        self.assertEqual(count, 3)
        self.assertIn("still frames", prompt)
        self.assertIn("not continuous video", prompt)
        self.assertEqual(client.text_calls, [])

    def test_native_video_run_cuts_a_segment_and_uploads_it(self) -> None:
        client = FakeAdapter()
        code, events = self.run_worker(self.request(inputMode="native_video"), client=client)
        self.assertEqual(code, 0)
        item = next(event for event in events if event["type"] == "ai_item")["item"]
        self.assertEqual(item["inputMode"], "native_video")
        self.assertEqual(len(client.video_calls), 1)
        self.assertEqual(list(ARTIFACTS.glob("window-*.mp4")), [])

    def test_combined_vision_then_reasoning_uses_both_models(self) -> None:
        client = FakeAdapter()
        code, events = self.run_worker(
            self.request(inputMode="sampled_frames",
                         reasoningModel="openai/gpt-oss-120b"),
            client=client,
        )
        self.assertEqual(code, 0)
        self.assertEqual(len(client.frame_calls), 1)
        self.assertEqual(len(client.text_calls), 1)
        self.assertIn("Visual observation", client.text_calls[0])
        item = next(event for event in events if event["type"] == "ai_item")["item"]
        self.assertEqual(item["models"], ["test-model", "openai/gpt-oss-120b"])

    def test_invalid_json_is_recorded_as_a_rejection(self) -> None:
        client = FakeAdapter(replies=["this is not json"])
        _, events = self.run_worker(self.request(), client=client)
        item = next(event for event in events if event["type"] == "ai_item")["item"]
        self.assertTrue(item["rejected"])
        self.assertEqual(item["code"], "invalid_json")
        self.assertEqual(item["provider"], "Test Provider")
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertEqual(complete["assessed"], 0)

    def test_provider_failure_is_reported_without_a_silent_fallback(self) -> None:
        client = FakeAdapter(error=ProviderError("provider rejected the request",
                                                 code="http_error", status=500))
        code, events = self.run_worker(self.request(), client=client)
        self.assertEqual(code, 0)
        item = next(event for event in events if event["type"] == "ai_item")["item"]
        self.assertTrue(item["rejected"])
        self.assertEqual(item["code"], "http_error")
        self.assertIn("provider rejected", item["message"])
        # Text was requested explicitly: no image or video fallback may happen.
        self.assertEqual(client.frame_calls, [])
        self.assertEqual(client.video_calls, [])
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertEqual(complete["assessed"], 0)
        self.assertIn("Test Provider", complete["message"])

    def test_asking_for_frames_without_image_capability_fails_before_requests(self) -> None:
        client = FakeAdapter(capabilities=[TEXT_INPUT, STRUCTURED_JSON])
        code, events = self.run_worker(
            self.request(inputMode="sampled_frames",
                         provider={**PROFILE, "capabilities": [TEXT_INPUT,
                                                               STRUCTURED_JSON]}),
            client=client,
        )
        self.assertEqual(code, 1)
        self.assertEqual(events[-1]["code"], "unsupported_capability")
        self.assertEqual(client.frame_calls, [])

    def test_rate_limit_stops_early_and_is_flagged(self) -> None:
        client = FakeAdapter(error=ProviderRateLimited("quota used up"))
        code, events = self.run_worker(self.request(), client=client)
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertTrue(complete["rateLimited"])
        self.assertEqual(code, 1)

    def test_missing_key_reports_the_provider(self) -> None:
        code, events = self.run_worker(self.request(), key="")
        self.assertEqual(code, 1)
        self.assertEqual(events[-1]["code"], "missing_key")
        self.assertIn("Test Provider", events[-1]["message"])

    def test_disabled_analysis_never_runs_a_provider(self) -> None:
        client = FakeAdapter()
        code, events = self.run_worker(self.request(enabled=False), client=client)
        self.assertEqual(code, 1)
        self.assertEqual(events[-1]["code"], "cloud_disabled")
        self.assertEqual(client.text_calls, [])

    def test_cancellation_emits_no_assessment(self) -> None:
        cancelled = threading.Event()
        cancelled.set()
        client = FakeAdapter()
        code, events = self.run_worker(self.request(), client=client, cancelled=cancelled)
        self.assertEqual(code, 2)
        self.assertFalse(any(event["type"] == "ai_item" for event in events))
        self.assertEqual(client.text_calls, [])
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertTrue(complete["cancelled"])

    def test_no_candidates_completes_without_requests(self) -> None:
        client = FakeAdapter()
        code, events = self.run_worker(
            self.request(candidates=[], ai={"max_windows": 2,
                                            "max_sample_windows": 0}),
            client=client,
        )
        self.assertEqual(code, 0)
        self.assertEqual(client.text_calls, [])
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertEqual(complete["total"], 0)

    def test_segment_extraction_produces_a_playable_mp4(self) -> None:
        info = media.inspect_media(str(self.source))
        window = {"start_ms": 2_000, "end_ms": 8_000, "index": 0}
        with tempfile.TemporaryDirectory() as temporary:
            destination = Path(temporary) / "window-00.mp4"
            ai_worker.extract_segment(str(self.source), info, window, destination, 480)
            self.assertTrue(destination.is_file())
            probed = media.inspect_media(str(destination))
            self.assertLessEqual(probed["display_width"], 480)
            self.assertTrue(probed["has_audio"])
            self.assertAlmostEqual(probed["duration_seconds"], 6.0, delta=0.4)


class DiagnosticEntryPointTests(unittest.TestCase):
    def _run(self, arguments: list[str], key: str = "SECRET-KEY-VALUE-1234567890"):
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "worker" / "ai_worker.py"), *arguments],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        try:
            stdout, stderr = process.communicate(json.dumps({"apiKey": key}) + "\n",
                                                 timeout=60)
        finally:
            process.kill()
        return process.returncode, stdout, stderr

    def test_missing_request_file_reports_a_bad_request(self) -> None:
        code, stdout, stderr = self._run(["--request", str(ARTIFACTS / "missing.json")])
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        self.assertEqual(code, 1)
        self.assertEqual(events[0]["code"], "bad_request")
        self.assertNotIn("SECRET-KEY-VALUE-1234567890", stdout + stderr)

    def test_probe_without_a_provider_reports_configuration_cleanly(self) -> None:
        code, stdout, stderr = self._run(["--probe", "text"])
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        self.assertEqual(code, 1)
        self.assertFalse(events[0]["ok"])
        self.assertIn("base URL", events[0]["message"])
        self.assertNotIn("SECRET-KEY-VALUE-1234567890", stdout + stderr)

    def test_probe_without_a_key_is_reported_without_leaking_stdin(self) -> None:
        process = subprocess.Popen(
            [sys.executable, str(ROOT / "worker" / "ai_worker.py"), "--probe", "text"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        try:
            stdout, stderr = process.communicate("", timeout=60)
        finally:
            process.kill()
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        self.assertEqual(events[0]["code"], "missing_key")
        self.assertNotIn("Traceback", stderr)

    def test_models_without_a_session_is_a_clean_error(self) -> None:
        code, stdout, _ = self._run(["--models"])
        events = [json.loads(line) for line in stdout.splitlines() if line.strip()]
        self.assertEqual(code, 1)
        self.assertEqual(events[0]["type"], "models")
        self.assertFalse(events[0]["ok"])


if __name__ == "__main__":
    unittest.main()
