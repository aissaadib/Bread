"""Local (Ollama) provider tests: keyless auth, capability detection, timestamps.

No network access and no real model are used. Every Ollama request goes through
a stub transport, so the assertions are about Bread's own logic: what it sends,
what it refuses to send, and how it validates what comes back.
"""

from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

import ai_worker
from bread_worker import ai
from bread_worker.frames import frame_timestamps
from bread_worker.providers import create_adapter
from bread_worker.providers.base import (
    IMAGE_INPUT,
    STRUCTURED_JSON,
    TEXT_INPUT,
    LocalServiceUnavailableError,
    MissingKeyError,
    ModelUnavailableError,
    NetworkError,
    ProviderError,
    ProviderProfile,
    is_local_endpoint,
)
from bread_worker.providers.ollama import DEFAULT_BASE_URL, OllamaAdapter, native_root

LOCAL_PROFILE = {
    "id": "local", "name": "Ollama (local)", "kind": "ollama",
    "baseUrl": DEFAULT_BASE_URL, "model": "qwen2.5vl:3b",
    "protocol": "chat_completions",
    "capabilities": [TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON],
    "maxImages": 3,
}

CLOUD_PROFILE = {
    "id": "cloud", "name": "Groq", "kind": "groq",
    "baseUrl": "https://api.groq.com/openai/v1", "model": "openai/gpt-oss-120b",
    "protocol": "chat_completions",
    "capabilities": [TEXT_INPUT, STRUCTURED_JSON],
}


def tags(*models: tuple[str, list[str]]) -> bytes:
    return json.dumps({
        "models": [
            {
                "name": name,
                "size": 3_200_627_168,
                "details": {"family": "qwen25vl", "parameter_size": "3.8B",
                            "quantization_level": "Q4_K_M"},
                "capabilities": capabilities,
            }
            for name, capabilities in models
        ]
    }).encode("utf-8")


def chat_reply(content: str) -> bytes:
    return json.dumps({
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}]
    }).encode("utf-8")


def native_reply(content: str) -> bytes:
    return json.dumps({"message": {"role": "assistant", "content": content},
                       "done": True}).encode("utf-8")


class StubTransport:
    """Records every request and answers from a path -> (status, body) table."""

    def __init__(self, routes: dict[str, tuple[int, bytes]]):
        self.routes = routes
        self.calls: list[tuple[str, str, dict[str, str], bytes | None]] = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, dict(headers), body))
        for suffix, response in self.routes.items():
            if url.endswith(suffix):
                return response[0], {"content-type": "application/json"}, response[1]
        return 404, {}, b'{"error":"no route"}'

    def paths(self) -> list[str]:
        return [url for _, url, _, _ in self.calls]


class LocalEndpointTests(unittest.TestCase):
    def test_loopback_urls_are_local(self) -> None:
        for url in ("http://127.0.0.1:11434/v1", "http://localhost:11434/v1",
                    "http://[::1]:11434/v1"):
            self.assertTrue(is_local_endpoint(url), url)

    def test_remote_and_https_endpoints_are_not_local(self) -> None:
        for url in ("https://api.groq.com/openai/v1", "http://192.168.1.9:11434",
                    "http://localhost.evil.example", "ftp://127.0.0.1", ""):
            self.assertFalse(is_local_endpoint(url), url)

    def test_local_profile_needs_no_key_and_cloud_profile_does(self) -> None:
        self.assertFalse(ProviderProfile.from_dict(LOCAL_PROFILE).requires_key)
        self.assertTrue(ProviderProfile.from_dict(CLOUD_PROFILE).requires_key)

    def test_keyless_local_adapter_constructs(self) -> None:
        adapter = create_adapter(ProviderProfile.from_dict(LOCAL_PROFILE), "")
        self.assertIsInstance(adapter, OllamaAdapter)
        self.assertTrue(adapter.profile.is_local)

    def test_cloud_adapter_still_requires_a_key(self) -> None:
        with self.assertRaises(MissingKeyError):
            create_adapter(ProviderProfile.from_dict(CLOUD_PROFILE), "")
        with self.assertRaises(MissingKeyError):
            create_adapter(ProviderProfile.from_dict(CLOUD_PROFILE), "   ")

    def test_keyless_request_sends_no_authorization_header(self) -> None:
        transport = StubTransport({
            "/api/version": (200, b'{"version":"0.40.17"}'),
            "/api/chat": (200, native_reply('{"ok": true, "provider": "ready"}')),
        })
        adapter = create_adapter(ProviderProfile.from_dict(LOCAL_PROFILE), "",
                                 transport=transport)
        adapter.probe_text()
        chat_calls = [call for call in transport.calls if call[1].endswith("/api/chat")]
        self.assertEqual(len(chat_calls), 1)
        headers = chat_calls[0][2]
        self.assertNotIn("Authorization", headers)
        self.assertNotIn("authorization", {key.lower() for key in headers})

    def test_cloud_request_still_sends_the_bearer_token(self) -> None:
        transport = StubTransport({"/chat/completions": (200, chat_reply(
            '{"ok": true, "provider": "ready"}'))})
        adapter = create_adapter(ProviderProfile.from_dict(CLOUD_PROFILE), "secret-key",
                                 transport=transport)
        adapter.probe_text()
        self.assertEqual(transport.calls[0][2]["Authorization"], "Bearer secret-key")


class OllamaCapabilityTests(unittest.TestCase):
    def make(self, routes):
        transport = StubTransport(routes)
        adapter = OllamaAdapter(ProviderProfile.from_dict(LOCAL_PROFILE), "",
                                transport=transport)
        return adapter, transport

    def test_native_root_strips_the_openai_suffix(self) -> None:
        self.assertEqual(native_root("http://127.0.0.1:11434/v1"), "http://127.0.0.1:11434")
        self.assertEqual(native_root("http://127.0.0.1:11434/v1/"),
                         "http://127.0.0.1:11434")

    def test_installed_models_are_read_from_the_server(self) -> None:
        adapter, _ = self.make({
            "/api/tags": (200, tags(("qwen2.5vl:3b", ["completion", "vision"]),
                                    ("deepseek-coder:6.7b", ["completion"]))),
        })
        self.assertEqual(adapter.list_models(), ["deepseek-coder:6.7b", "qwen2.5vl:3b"])
        self.assertEqual(adapter.model_capabilities("qwen2.5vl:3b"),
                         ["completion", "vision"])
        self.assertEqual(adapter.model_capabilities("deepseek-coder:6.7b"), ["completion"])

    def test_a_text_model_is_never_treated_as_vision_capable(self) -> None:
        adapter, transport = self.make({
            "/api/version": (200, b'{"version":"0.40.17"}'),
            "/api/tags": (200, tags(("deepseek-coder:6.7b", ["completion"]))),
        })
        adapter.model = "deepseek-coder:6.7b"
        with self.assertRaises(ModelUnavailableError) as caught:
            adapter.probe_image()
        self.assertIn("text-only", str(caught.exception))
        # The decisive check: no image request was ever attempted.
        self.assertFalse(any("/api/chat" in path for path in transport.paths()))

    def test_vision_model_passes_the_image_probe(self) -> None:
        adapter, transport = self.make({
            "/api/version": (200, b'{"version":"0.40.17"}'),
            "/api/tags": (200, tags(("qwen2.5vl:3b", ["completion", "vision"]))),
            "/api/chat": (200, native_reply('{"ok": true, "dominant_color": "orange"}')),
        })
        result = adapter.probe_image()
        self.assertTrue(result["ok"])
        self.assertIn("vision capability", result["message"])
        self.assertTrue(any("/api/chat" in path for path in transport.paths()))

    def test_inference_uses_the_native_api_with_the_real_context_size(self) -> None:
        adapter, transport = self.make({
            "/api/chat": (200, native_reply('{"ok": true}')),
        })
        adapter.assess_frames(
            [{"timestampMs": 1000, "mime": "image/jpeg", "data": "QUJD",
              "width": 64, "height": 64}],
            "describe",
        )
        call = next(item for item in transport.calls if item[1].endswith("/api/chat"))
        payload = json.loads(call[3].decode("utf-8"))
        self.assertEqual(payload["format"], "json")
        self.assertEqual(payload["options"]["num_ctx"], 6144)
        self.assertIs(payload["stream"], False)
        images = payload["messages"][-1]["images"]
        self.assertEqual(images, ["QUJD"], "images use Ollama's native array")

    def test_a_stopped_server_is_reported_as_unavailable(self) -> None:
        def refused(method, url, headers, body):
            raise NetworkError("Network error contacting the provider: connection refused")

        adapter = OllamaAdapter(ProviderProfile.from_dict(LOCAL_PROFILE), "",
                                transport=refused)
        with self.assertRaises(LocalServiceUnavailableError) as caught:
            adapter.health()
        self.assertEqual(caught.exception.code, "local_service_unavailable")

    def test_an_unknown_model_is_named_in_the_error(self) -> None:
        adapter, _ = self.make({"/api/show": (404, b'{"error":"model not found"}')})
        adapter.model = "not-installed:1b"
        with self.assertRaises(ModelUnavailableError) as caught:
            adapter.model_metadata()
        self.assertIn("not-installed:1b", str(caught.exception))

    def test_model_metadata_reports_the_vision_tower(self) -> None:
        adapter, _ = self.make({
            "/api/show": (200, json.dumps({
                "details": {"family": "qwen25vl", "parameter_size": "3.8B",
                            "quantization_level": "Q4_K_M"},
                "model_info": {"qwen25vl.vision.block_count": 32,
                               "general.context_length": 128000},
            }).encode("utf-8")),
        })
        metadata = adapter.model_metadata()
        self.assertTrue(metadata["vision_tower"])
        self.assertEqual(metadata["context_length"], 128000)


class ClipValidationTests(unittest.TestCase):
    WINDOW = {"start_ms": 60_000, "end_ms": 82_000, "index": 0, "origin": "candidate",
              "candidate_id": 4, "local_score": 61, "peak_ms": 70_000}

    def reply(self, **overrides):
        payload = {
            "is_highlight": True, "event_type": "goal", "interest_score": 88,
            "peak_offset_seconds": 10.0, "start_offset_seconds": 7.0,
            "end_offset_seconds": 15.0, "reason": "The ball crosses the line.",
            "mostly_menu": False,
        }
        payload.update(overrides)
        return json.dumps(payload)

    def test_clip_offsets_become_absolute_timestamps(self) -> None:
        parsed = ai.parse_assessment(self.reply(), self.WINDOW, duration_ms=120_000)
        self.assertEqual(parsed["peak_ms"], 70_000)
        self.assertEqual(parsed["clip_start_ms"], 67_000)
        self.assertEqual(parsed["clip_end_ms"], 75_000)
        self.assertEqual(parsed["category"], "goal")
        self.assertEqual(parsed["confidence"], 88)

    def test_reversed_clip_is_rejected(self) -> None:
        with self.assertRaises(ai.AssessmentError) as caught:
            ai.parse_assessment(
                self.reply(start_offset_seconds=16.0, end_offset_seconds=9.0), self.WINDOW
            )
        self.assertEqual(caught.exception.code, "invalid_timestamps")

    def test_a_clip_beyond_the_recording_is_rejected(self) -> None:
        with self.assertRaises(ai.AssessmentError) as caught:
            ai.parse_assessment(self.reply(), self.WINDOW, duration_ms=70_000)
        self.assertEqual(caught.exception.code, "window_out_of_bounds")

    def test_a_clip_longer_than_the_configured_maximum_is_rejected(self) -> None:
        with self.assertRaises(ai.AssessmentError) as caught:
            ai.parse_assessment(
                self.reply(start_offset_seconds=0.0, end_offset_seconds=20.0),
                self.WINDOW, options={"max_clip_seconds": 12},
            )
        self.assertEqual(caught.exception.code, "clip_too_long")

    def test_a_zero_length_clip_is_rejected(self) -> None:
        with self.assertRaises(ai.AssessmentError) as caught:
            ai.parse_assessment(
                self.reply(start_offset_seconds=10.0, end_offset_seconds=10.0),
                self.WINDOW,
            )
        self.assertEqual(caught.exception.code, "zero_duration")

    def test_confidence_accepts_a_probability(self) -> None:
        parsed = ai.parse_assessment(self.reply(confidence=0.83), self.WINDOW)
        self.assertEqual(parsed["confidence"], 83)

    def test_category_token_wins_over_event_type(self) -> None:
        parsed = ai.parse_assessment(self.reply(category="clutch"), self.WINDOW)
        self.assertEqual(parsed["event_type"], "clutch")

    def test_non_numeric_confidence_falls_back_to_interest(self) -> None:
        parsed = ai.parse_assessment(self.reply(confidence="very sure"), self.WINDOW)
        self.assertEqual(parsed["confidence"], 88)

    def test_derived_clip_uses_the_configured_roll(self) -> None:
        parsed = ai.parse_assessment(
            self.reply(start_offset_seconds=None, end_offset_seconds=None),
            self.WINDOW, options={"pre_roll_seconds": 3, "post_roll_seconds": 5},
        )
        self.assertEqual(parsed["clip_start_ms"], 67_000)
        self.assertEqual(parsed["clip_end_ms"], 75_000)


class MergeTests(unittest.TestCase):
    def item(self, start, end, score, peak=None):
        return {"isHighlight": True, "clip_start_ms": start, "clip_end_ms": end,
                "combinedScore": score, "peakMs": peak if peak is not None else start,
                "windowStartMs": start}

    def test_overlap_ratio_uses_the_shorter_clip(self) -> None:
        left = {"clip_start_ms": 0, "clip_end_ms": 10_000}
        right = {"clip_start_ms": 5_000, "clip_end_ms": 20_000}
        self.assertAlmostEqual(ai.overlap_ratio(left, right), 0.5)
        self.assertEqual(ai.overlap_ratio(
            {"clip_start_ms": 0, "clip_end_ms": 1000},
            {"clip_start_ms": 5000, "clip_end_ms": 6000},
        ), 0.0)

    def test_duplicates_keep_the_highest_score_deterministically(self) -> None:
        items = [self.item(10_000, 20_000, 40), self.item(11_000, 19_500, 72),
                 self.item(60_000, 68_000, 51)]
        kept, merged = ai.merge_candidates(items)
        self.assertEqual(len(kept), 2)
        self.assertEqual(len(merged), 1)
        self.assertEqual([entry["combinedScore"] for entry in kept], [72, 51])
        self.assertEqual(kept[0]["peakMs"], 11_000)

    def test_merge_is_stable_for_identical_input(self) -> None:
        items = [self.item(0, 9000, 55), self.item(1000, 9500, 55)]
        first, _ = ai.merge_candidates(list(items))
        second, _ = ai.merge_candidates(list(items))
        self.assertEqual(first, second)


class WindowTimestampTests(unittest.TestCase):
    def test_the_same_offset_maps_to_different_absolute_times(self) -> None:
        first = {"start_ms": 10_000, "end_ms": 32_000}
        second = {"start_ms": 90_000, "end_ms": 112_000}
        reply = json.dumps({"is_highlight": True, "event_type": "goal",
                            "interest_score": 70, "peak_offset_seconds": 4.0,
                            "reason": "a goal"})
        low = ai.parse_assessment(reply, first)
        high = ai.parse_assessment(reply, second)
        self.assertEqual(low["peak_ms"], 14_000)
        self.assertEqual(high["peak_ms"], 94_000)

    def test_frames_stay_inside_the_window(self) -> None:
        window = {"start_ms": 20_000, "end_ms": 40_000}
        stamps = frame_timestamps(window, 4)
        self.assertEqual(len(stamps), 4)
        self.assertTrue(all(20_000 < stamp < 40_000 for stamp in stamps))

    def test_frames_cluster_around_the_peak(self) -> None:
        window = {"start_ms": 20_000, "end_ms": 40_000}
        peak = 33_000
        stamps = frame_timestamps(window, 4, peak_ms=peak)
        self.assertIn(peak, stamps)
        nearest = min(abs(stamp - peak) for stamp in stamps if stamp != peak)
        self.assertLess(nearest, 2_000)
        self.assertTrue(max(stamps) > peak and min(stamps) < peak)

    def test_transcript_cues_keep_absolute_and_relative_times(self) -> None:
        from bread_worker.evidence import transcript_cues

        window = {"start_ms": 60_000, "end_ms": 80_000}
        transcript = [
            {"start_seconds": 12.0, "end_seconds": 13.0, "text": "before the window"},
            {"start_seconds": 63.0, "end_seconds": 64.0, "text": "inside the window"},
        ]
        cues = transcript_cues(transcript, window, padding_seconds=0)
        self.assertEqual([cue["text"] for cue in cues], ["inside the window"])
        self.assertEqual(cues[0]["abs_seconds"], 63.0)
        self.assertEqual(cues[0]["at_seconds"], 3.0)


class PreferenceTests(unittest.TestCase):
    def test_settings_clamp_ranges_and_clean_filters(self) -> None:
        config = ai.settings({
            "max_clips": 500, "max_clip_seconds": 900, "sensitivity": 9,
            "include_events": ["goal", "Goal", "bogus", "clutch"],
            "exclude_events": ["reaction", "none"],
        })
        self.assertEqual(config["max_clips"], 20)
        self.assertLessEqual(config["max_clip_seconds"], 120)
        self.assertEqual(config["sensitivity"], 2)
        self.assertEqual(config["include_events"], ["goal", "clutch"])
        self.assertEqual(config["exclude_events"], ["reaction"])

    def test_the_prompt_carries_the_user_preferences(self) -> None:
        options = ai.settings({
            "game_category": "Rocket League", "sensitivity": 2,
            "include_events": ["goal"], "exclude_events": ["funny_moment"],
            "custom_instructions": "Ignore own goals.",
            "max_clips": 3, "max_clip_seconds": 18,
        })
        prompt = ai.build_frame_prompt(
            {"start_ms": 0, "end_ms": 20_000, "index": 0, "local_signals": []},
            [{"timestampMs": 8_000}], [], options,
        )
        self.assertIn("Rocket League", prompt)
        self.assertIn("Never return these event types", prompt)
        self.assertIn("Ignore own goals.", prompt)
        self.assertIn("at most 3 highlight", prompt)
        self.assertIn("recording 8.0s", prompt)

    def test_excluded_events_cannot_promote_a_candidate(self) -> None:
        options = ai.settings({"exclude_events": ["funny_moment"]})
        assessment = {"is_highlight": True, "event_type": "funny_moment"}
        self.assertFalse(ai.clipped_event_allowed(assessment, options))
        self.assertTrue(ai.clipped_event_allowed(
            {"is_highlight": True, "event_type": "goal"}, options))


class FakeLocalAdapter:
    """Stands in for OllamaAdapter: records prompts, returns fixed replies."""

    def __init__(self, replies=None, error=None, profile=None):
        self.profile = ProviderProfile.from_dict(profile or LOCAL_PROFILE)
        self.model = self.profile.model
        self.display_name = self.profile.name
        self.replies = list(replies) if replies is not None else None
        self.error = error
        self.prompts: list[str] = []

    def _next(self):
        if self.error is not None:
            raise self.error
        if self.replies:
            return self.replies.pop(0)
        return json.dumps({
            "is_highlight": True, "event_type": "goal", "interest_score": 81,
            "peak_offset_seconds": 6.0, "start_offset_seconds": 3.0,
            "end_offset_seconds": 9.0, "reason": "The ball goes in.",
        })

    def assess_text(self, prompt):
        self.prompts.append(prompt)
        return self._next()

    def assess_frames(self, frames, prompt):
        self.prompts.append(prompt)
        return self._next()

    def with_model(self, model):
        clone = FakeLocalAdapter(self.replies, self.error, LOCAL_PROFILE)
        clone.model = model
        return clone


class LocalWorkerTests(unittest.TestCase):
    WINDOW = {"start_ms": 20_000, "end_ms": 40_000, "index": 0, "origin": "candidate",
              "candidate_id": 2, "local_score": 61}

    def request(self, **overrides):
        payload = {
            "jobId": "job-local",
            "source": "C:/videos/gameplay.mp4",
            "durationMs": 120_000,
            "provider": LOCAL_PROFILE,
            "inputMode": "text_assisted",
            "ai": {"max_windows": 2, "max_sample_windows": 0, "max_clips": 1,
                   "window_seconds": 10, "segment_seconds": 10},
            "transcript": [],
            "candidates": [
                {"id": 2, "start_ms": 20_000, "peak_ms": 20_000, "end_ms": 40_000,
                 "score": 61, "signals": ["visual_activity"]},
                {"id": 9, "start_ms": 90_000, "peak_ms": 90_000, "end_ms": 110_000,
                 "score": 58, "signals": ["audio_onset"]},
            ],
        }
        payload.update(overrides)
        return payload

    def run_worker(self, request, adapter, key="", cancelled=None):
        cancelled = cancelled or threading.Event()
        factory_calls = []

        def factory(profile, api_key):
            factory_calls.append(api_key)
            return adapter

        with self.capture() as events:
            code = ai_worker.run(request, key, cancelled, adapter_factory=factory)
        return code, events, factory_calls

    class capture:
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

    def test_a_keyless_local_run_succeeds(self) -> None:
        adapter = FakeLocalAdapter()
        code, events, factory_calls = self.run_worker(self.request(), adapter)
        self.assertEqual(code, 0)
        self.assertEqual(factory_calls, [""])
        self.assertFalse(any(event["type"] == "error" for event in events))
        items = [event["item"] for event in events if event["type"] == "ai_item"]
        self.assertEqual(len(items), 2)
        self.assertTrue(items[0]["isHighlight"])
        self.assertTrue(items[0]["local"])
        # Window 16s-26s; +6s is the peak, +3s/+9s are the clip edges.
        self.assertEqual(items[0]["windowStartMs"], 16_000)
        self.assertEqual(items[0]["clipStartMs"], 19_000)
        self.assertEqual(items[0]["clipEndMs"], 25_000)

    def test_the_clip_cap_is_applied_strongest_first(self) -> None:
        adapter = FakeLocalAdapter()
        _, events, _ = self.run_worker(self.request(), adapter)
        items = [event["item"] for event in events if event["type"] == "ai_item"]
        self.assertTrue(items[0]["clipAllowed"])
        self.assertFalse(items[1]["clipAllowed"])
        self.assertEqual(items[1]["filtered"], "clip_limit")

    def test_a_cloud_provider_without_a_key_is_still_refused(self) -> None:
        adapter = FakeLocalAdapter(profile=CLOUD_PROFILE)
        code, events, factory_calls = self.run_worker(
            self.request(provider=CLOUD_PROFILE), adapter, key="")
        self.assertEqual(code, 1)
        self.assertEqual(factory_calls, [])
        error = next(event for event in events if event["type"] == "error")
        self.assertEqual(error["code"], "missing_key")

    def test_a_local_failure_never_falls_back_to_another_provider(self) -> None:
        adapter = FakeLocalAdapter(error=LocalServiceUnavailableError(
            "Ollama is not answering at http://127.0.0.1:11434."))
        code, events, factory_calls = self.run_worker(self.request(), adapter)
        self.assertEqual(code, 0)
        self.assertEqual(len(factory_calls), 1)
        items = [event["item"] for event in events if event["type"] == "ai_item"]
        self.assertEqual(len(items), 2, "both windows are reported, one by one")
        for item in items:
            self.assertTrue(item["rejected"])
            self.assertEqual(item["code"], "local_service_unavailable")
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertEqual(complete["assessed"], 0)
        self.assertIn("Ollama", complete["message"])

    def test_cancellation_stops_before_any_assessment(self) -> None:
        cancelled = threading.Event()
        cancelled.set()
        adapter = FakeLocalAdapter()
        code, events, _ = self.run_worker(self.request(), adapter, cancelled=cancelled)
        self.assertEqual(code, 2)
        self.assertEqual(adapter.prompts, [])
        complete = next(event for event in events if event["type"] == "ai_complete")
        self.assertTrue(complete["cancelled"])

    def test_invalid_json_is_retried_then_rejected(self) -> None:
        adapter = FakeLocalAdapter(replies=["not json"] * 8)
        _, events, _ = self.run_worker(self.request(), adapter)
        items = [event["item"] for event in events if event["type"] == "ai_item"]
        self.assertTrue(all(item["rejected"] for item in items))
        self.assertTrue(all(item["code"] == "invalid_json" for item in items))
        # Two windows, two bounded attempts each, and the retry says why.
        self.assertEqual(len(adapter.prompts), 4)
        self.assertIn("previous reply was rejected", adapter.prompts[1])

    def test_a_rejected_reply_does_not_become_a_candidate_on_the_retry(self) -> None:
        # First reply has an impossible peak, second is valid: the window is
        # assessed once, and the invalid attempt leaves no trace.
        bad = json.dumps({"is_highlight": True, "event_type": "goal",
                          "interest_score": 90, "peak_offset_seconds": 9000,
                          "reason": "bogus"})
        adapter = FakeLocalAdapter(replies=[bad, FakeLocalAdapter()._next()] * 2)
        request = self.request()
        request["ai"] = {**request["ai"], "max_windows": 1, "max_sample_windows": 0}
        _, events, _ = self.run_worker(request, adapter)
        items = [event["item"] for event in events if event["type"] == "ai_item"]
        self.assertEqual(len(items), 1)
        self.assertFalse(items[0].get("rejected", False))
        self.assertTrue(items[0]["isHighlight"])

    def test_missing_model_on_a_local_profile_is_a_configuration_error(self) -> None:
        broken = {**LOCAL_PROFILE, "model": ""}
        request = self.request(provider=broken)
        with self.capture() as events:
            # No factory: the real adapter registry builds the adapter and rejects
            # a profile with no model, exactly as the app does.
            code = ai_worker.run(request, "", threading.Event())
        self.assertEqual(code, 1)
        error = next(event for event in events if event["type"] == "error")
        self.assertEqual(error["code"], "bad_config")


if __name__ == "__main__":
    unittest.main()
