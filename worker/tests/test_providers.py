"""Provider adapter tests: every network call is mocked, no key is real.

Covered here: authentication shape, normalized 401/403/404/429/5xx/timeout
errors, malformed replies, structured text and image requests, image limits,
model discovery, capability honesty, adapter selection and credential redaction.
"""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

from bread_worker.providers import create_adapter, provider_catalog, resolve_input_mode
from bread_worker.providers.base import (
    IMAGE_INPUT,
    NATIVE_VIDEO,
    NATIVE_VIDEO_INPUT,
    SAMPLED_FRAMES,
    STRUCTURED_JSON,
    TEXT_ASSISTED,
    TEXT_INPUT,
    AuthError,
    MissingKeyError,
    ProviderError,
    ProviderProfile,
    RateLimitedError,
    UnsupportedCapabilityError,
)
from bread_worker.providers.gemini_adapter import GeminiAdapter
from bread_worker.providers.groq import GPT_OSS_120B, GPT_OSS_20B, QWEN_VISION, GroqAdapter
from bread_worker.providers.openai_compat import OpenAICompatAdapter

SECRET = "gsk_SECRET_VALUE_1234567890"


def openai_profile(**overrides) -> ProviderProfile:
    data = {
        "id": "profile-1",
        "name": "Test API",
        "kind": "custom",
        "base_url": "https://api.example.test/v1",
        "model": "test-model",
        "protocol": "chat_completions",
        "capabilities": [TEXT_INPUT, STRUCTURED_JSON],
        "max_images": 3,
        "max_retries": 0,
        "timeout_seconds": 30,
    }
    data.update(overrides)
    return ProviderProfile.from_dict(data)


class MockTransport:
    """Records requests and replays scripted responses."""

    def __init__(self, handler):
        self.handler = handler
        self.calls: list[tuple[str, str, dict[str, str], bytes | None]] = []

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, dict(headers), body))
        return self.handler(method, url, headers, body)


def chat_reply(text: str, status: int = 200):
    def handler(method, url, headers, body):
        return status, {}, json.dumps({
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}]
        }).encode()
    return handler


def client(handler, profile=None, sleep=lambda _seconds: None, **profile_overrides):
    transport = MockTransport(handler)
    adapter = OpenAICompatAdapter(profile or openai_profile(**profile_overrides),
                                  SECRET, transport=transport, sleep=sleep)
    return adapter, transport


class OpenAIAuthAndErrorTests(unittest.TestCase):
    def test_bearer_auth_is_used_and_the_key_never_reaches_the_url_or_repr(self) -> None:
        adapter, transport = client(chat_reply('{"ok": true, "provider": "ready"}'))
        self.assertNotIn(SECRET, repr(adapter))
        result = adapter.probe_text()
        self.assertTrue(result["ok"])
        self.assertNotIn(SECRET, transport.calls[0][1])
        self.assertEqual(transport.calls[0][2]["Authorization"], f"Bearer {SECRET}")
        self.assertIn(TEXT_INPUT, result["capabilities"])

    def test_missing_key_is_refused_before_any_request(self) -> None:
        with self.assertRaises(MissingKeyError):
            OpenAICompatAdapter(openai_profile(), "   ")

    def test_401_is_an_auth_error_and_redacts_the_key(self) -> None:
        def handler(method, url, headers, body):
            return 401, {}, json.dumps({
                "error": {"message": f"Incorrect API key provided: {SECRET}"}
            }).encode()

        adapter, _ = client(handler)
        with self.assertRaises(AuthError) as caught:
            adapter.probe_text()
        self.assertEqual(caught.exception.code, "invalid_key")
        self.assertEqual(caught.exception.status, 401)
        self.assertNotIn(SECRET, str(caught.exception))
        self.assertIn("[redacted]", str(caught.exception))

    def test_403_is_an_auth_error(self) -> None:
        adapter, _ = client(lambda *_: (403, {}, b'{"error":{"message":"denied"}}'))
        with self.assertRaises(AuthError):
            adapter.assess_text("prompt")

    def test_404_names_the_model(self) -> None:
        adapter, _ = client(lambda *_: (404, {}, b'{"error":{"message":"unknown model"}}'))
        with self.assertRaises(ProviderError) as caught:
            adapter.assess_text("prompt")
        self.assertEqual(caught.exception.code, "model_unavailable")
        self.assertIn("test-model", str(caught.exception))

    def test_exhausted_429_is_rate_limited_not_retried_forever(self) -> None:
        calls: list[int] = []

        def handler(method, url, headers, body):
            calls.append(1)
            return 429, {"Retry-After": "0"}, b'{"error":{"message":"rate limit"}}'

        adapter, _ = client(handler, max_retries=2)
        with self.assertRaises(RateLimitedError) as caught:
            adapter.assess_text("prompt")
        self.assertEqual(len(calls), 3)
        self.assertIn("rate limit", str(caught.exception).lower())

    def test_429_with_room_to_retry_succeeds(self) -> None:
        calls: list[int] = []

        def handler(method, url, headers, body):
            calls.append(1)
            if len(calls) == 1:
                return 429, {"Retry-After": "0"}, b'{"error":{"message":"slow down"}}'
            return 200, {}, json.dumps({
                "choices": [{"message": {"content": '{"ok": true}'}}]
            }).encode()

        adapter, _ = client(handler, max_retries=1)
        self.assertEqual(adapter.assess_text("prompt"), '{"ok": true}')
        self.assertEqual(len(calls), 2)

    def test_5xx_is_retried_then_reported_as_provider_error(self) -> None:
        adapter, transport = client(lambda *_: (503, {}, b'{"error":{"message":"down"}}'),
                                    max_retries=1)
        with self.assertRaises(ProviderError) as caught:
            adapter.assess_text("prompt")
        self.assertEqual(caught.exception.code, "provider_error")
        self.assertEqual(len(transport.calls), 2)

    def test_network_failure_is_normalized(self) -> None:
        def handler(*_args):
            from bread_worker.providers.base import NetworkError

            raise NetworkError("Network error contacting the provider: timed out")

        adapter, _ = client(handler)
        with self.assertRaises(ProviderError) as caught:
            adapter.assess_text("prompt")
        self.assertEqual(caught.exception.code, "network_error")

    def test_malformed_json_response_is_rejected(self) -> None:
        adapter, _ = client(lambda *_: (200, {}, b"<html>not json</html>"))
        with self.assertRaises(ProviderError) as caught:
            adapter.assess_text("prompt")
        self.assertEqual(caught.exception.code, "invalid_response")

    def test_empty_completion_is_rejected(self) -> None:
        adapter, _ = client(lambda *_: (200, {}, b'{"choices":[{"message":{"content":""}}]}'))
        with self.assertRaises(ProviderError) as caught:
            adapter.assess_text("prompt")
        self.assertEqual(caught.exception.code, "empty_response")

    def test_non_json_probe_reply_is_rejected(self) -> None:
        adapter, _ = client(chat_reply("Sure! The connection works."))
        with self.assertRaises(ProviderError) as caught:
            adapter.probe_text()
        self.assertEqual(caught.exception.code, "invalid_response")

    def test_bad_config_is_reported_without_network_access(self) -> None:
        with self.assertRaises(ProviderError) as caught:
            OpenAICompatAdapter(openai_profile(base_url=""), SECRET)
        self.assertEqual(caught.exception.code, "bad_config")


class OpenAIImageTests(unittest.TestCase):
    def test_text_only_profile_never_claims_image_input(self) -> None:
        adapter, transport = client(chat_reply('{"ok": true}'))
        with self.assertRaises(UnsupportedCapabilityError):
            adapter.probe_image()
        with self.assertRaises(UnsupportedCapabilityError):
            adapter.assess_frames([{"data": "abc", "mime": "image/jpeg"}], "prompt")
        self.assertEqual(transport.calls, [])

    def test_image_probe_sends_one_data_uri_image(self) -> None:
        adapter, transport = client(
            chat_reply('{"ok": true, "dominant_color": "amber"}'),
            capabilities=[TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON],
        )
        result = adapter.probe_image()
        self.assertTrue(result["ok"])
        self.assertIn(IMAGE_INPUT, result["capabilities"])
        body = json.loads(transport.calls[0][3])
        parts = body["messages"][-1]["content"]
        images = [part for part in parts if part.get("type") == "image_url"]
        self.assertEqual(len(images), 1)
        self.assertTrue(images[0]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_frame_request_carries_every_frame_with_metadata(self) -> None:
        adapter, transport = client(
            chat_reply('{"ok": true}'),
            capabilities=[TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON],
        )
        frames = [{"timestampMs": 1000 * index, "mime": "image/jpeg",
                   "data": "ZmFrZQ=="} for index in range(3)]
        adapter.assess_frames(frames, "Judge these frames.")
        body = json.loads(transport.calls[0][3])
        content = body["messages"][-1]["content"]
        self.assertEqual(len([part for part in content
                              if part.get("type") == "image_url"]), 3)
        self.assertEqual(body["response_format"], {"type": "json_object"})
        self.assertEqual(body["model"], "test-model")

    def test_image_limit_is_enforced_locally(self) -> None:
        adapter, transport = client(
            chat_reply('{"ok": true}'),
            capabilities=[TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON],
            max_images=2,
        )
        frames = [{"timestampMs": 0, "mime": "image/jpeg", "data": "ZmFrZQ=="}
                  for _ in range(3)]
        with self.assertRaises(ProviderError) as caught:
            adapter.assess_frames(frames, "prompt")
        self.assertEqual(caught.exception.code, "image_limit")
        self.assertEqual(transport.calls, [])


class ModelDiscoveryTests(unittest.TestCase):
    def test_models_are_parsed(self) -> None:
        adapter, _ = client(lambda *_: (200, {}, json.dumps(
            {"data": [{"id": "model-b"}, {"id": "model-a"}]}).encode()))
        self.assertEqual(adapter.list_models(), ["model-a", "model-b"])

    def test_missing_discovery_endpoint_is_reported(self) -> None:
        adapter, _ = client(lambda *_: (404, {}, b'{"error":{"message":"not found"}}'))
        with self.assertRaises(ProviderError) as caught:
            adapter.list_models()
        self.assertEqual(caught.exception.code, "model_unavailable")

    def test_empty_model_list_is_reported(self) -> None:
        adapter, _ = client(lambda *_: (200, {}, b'{"data": []}'))
        with self.assertRaises(ProviderError) as caught:
            adapter.list_models()
        self.assertEqual(caught.exception.code, "models_unsupported")


class GroqTests(unittest.TestCase):
    def test_defaults_point_at_groq_with_text_only_capabilities(self) -> None:
        profile = ProviderProfile.from_dict({"id": "g", "name": "Groq", "kind": "groq",
                                             "model": GPT_OSS_120B, "max_retries": 0})
        transport = MockTransport(chat_reply('{"ok": true}'))
        adapter = GroqAdapter(profile, SECRET, transport=transport, sleep=lambda _s: None)
        self.assertIsInstance(adapter, GroqAdapter)
        self.assertEqual(adapter.base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(resolve_input_mode(adapter.profile, "auto"), TEXT_ASSISTED)
        with self.assertRaises(UnsupportedCapabilityError):
            resolve_input_mode(adapter.profile, "sampled_frames")
        adapter.probe_text()
        self.assertTrue(transport.calls[0][1].endswith("/chat/completions"))

    def test_gpt_oss_models_are_never_advertised_as_vision(self) -> None:
        for model in (GPT_OSS_120B, GPT_OSS_20B):
            profile = ProviderProfile.from_dict({"id": "g", "name": "Groq",
                                                 "kind": "groq", "model": model})
            adapter = GroqAdapter(profile, SECRET, transport=MockTransport(chat_reply("{}")))
            self.assertNotIn(IMAGE_INPUT, adapter.profile.capabilities)
            self.assertNotIn(NATIVE_VIDEO_INPUT, adapter.profile.capabilities)

    def test_qwen_vision_gets_three_images_and_no_video(self) -> None:
        profile = ProviderProfile.from_dict({"id": "q", "name": "Groq Vision",
                                             "kind": "groq", "model": QWEN_VISION})
        adapter = GroqAdapter(profile, SECRET, transport=MockTransport(chat_reply("{}")))
        self.assertIn(IMAGE_INPUT, adapter.profile.capabilities)
        self.assertEqual(adapter.profile.max_images, 3)
        self.assertNotIn(NATIVE_VIDEO_INPUT, adapter.profile.capabilities)
        with self.assertRaises(ProviderError) as caught:
            adapter.probe_video()
        self.assertEqual(caught.exception.code, "unsupported_capability")

    def test_unknown_groq_model_stays_text_only(self) -> None:
        profile = ProviderProfile.from_dict({"id": "g", "name": "Groq", "kind": "groq",
                                             "model": "some/new-model"})
        adapter = GroqAdapter(profile, SECRET, transport=MockTransport(chat_reply("{}")))
        self.assertNotIn(IMAGE_INPUT, adapter.profile.capabilities)


def gemini_reply(text: str):
    def handler(method, url, headers, body):
        return 200, {}, json.dumps({
            "candidates": [{"content": {"parts": [{"text": text}]},
                            "finishReason": "STOP"}]
        }).encode()
    return handler


class GeminiAdapterTests(unittest.TestCase):
    def test_text_probe_uses_generate_content_with_the_api_key_header(self) -> None:
        transport = MockTransport(gemini_reply('{"ok": true}'))
        profile = ProviderProfile.from_dict({"id": "gem", "name": "Gemini",
                                             "kind": "gemini",
                                             "model": "gemini-3.8-flash",
                                             "max_retries": 0})
        adapter = GeminiAdapter(profile, SECRET, transport=transport)
        result = adapter.probe_text()
        self.assertTrue(result["ok"])
        method, url, headers, body = transport.calls[0]
        self.assertEqual(method, "POST")
        self.assertIn(":generateContent", url)
        self.assertEqual(headers["x-goog-api-key"], SECRET)
        self.assertNotIn(SECRET, url)
        self.assertNotIn("responseSchema", json.loads(body)["generationConfig"])

    def test_gemini_declares_native_video_and_resolves_to_it(self) -> None:
        profile = ProviderProfile.from_dict({"id": "gem", "name": "Gemini",
                                             "kind": "gemini",
                                             "model": "gemini-3.8-flash"})
        adapter = GeminiAdapter(profile, SECRET, transport=MockTransport(gemini_reply("{}")))
        self.assertIn(NATIVE_VIDEO_INPUT, adapter.declared_capabilities())
        self.assertEqual(resolve_input_mode(profile, "auto"), NATIVE_VIDEO)

    def test_image_and_structued_reply_validation(self) -> None:
        transport = MockTransport(gemini_reply('{"ok": true, "dominant_color": "amber"}'))
        profile = ProviderProfile.from_dict({"id": "gem", "name": "Gemini",
                                             "kind": "gemini",
                                             "model": "gemini-3.8-flash"})
        adapter = GeminiAdapter(profile, SECRET, transport=transport)
        result = adapter.probe_image()
        self.assertIn(IMAGE_INPUT, result["capabilities"])
        parts = json.loads(transport.calls[0][3])["contents"][0]["parts"]
        self.assertIn("inline_data", parts[0])


class InputModeTests(unittest.TestCase):
    def test_modes_follow_declared_capabilities(self) -> None:
        text_only = openai_profile()
        vision = openai_profile(capabilities=[TEXT_INPUT, IMAGE_INPUT, STRUCTURED_JSON])
        video = openai_profile(capabilities=[TEXT_INPUT, NATIVE_VIDEO_INPUT])
        self.assertEqual(resolve_input_mode(text_only, "auto"), TEXT_ASSISTED)
        self.assertEqual(resolve_input_mode(vision, "auto"), SAMPLED_FRAMES)
        self.assertEqual(resolve_input_mode(video, "auto"), NATIVE_VIDEO)

    def test_asking_for_a_missing_modality_is_an_error_not_a_fallback(self) -> None:
        text_only = openai_profile()
        with self.assertRaises(UnsupportedCapabilityError):
            resolve_input_mode(text_only, "sampled_frames")
        with self.assertRaises(UnsupportedCapabilityError):
            resolve_input_mode(text_only, "native_video")

    def test_unknown_mode_is_refused(self) -> None:
        with self.assertRaises(UnsupportedCapabilityError):
            resolve_input_mode(openai_profile(), "telepathy")


class RegistryTests(unittest.TestCase):
    def test_each_provider_kind_maps_to_its_own_adapter(self) -> None:
        transport = MockTransport(chat_reply("{}"))
        gemini = create_adapter(ProviderProfile.from_dict({
            "kind": "gemini", "name": "Gemini", "model": "gemini-3.8-flash"}),
            SECRET, transport=transport)
        groq = create_adapter(ProviderProfile.from_dict({
            "kind": "groq", "name": "Groq", "model": GPT_OSS_20B}),
            SECRET, transport=transport)
        custom = create_adapter(openai_profile(), SECRET, transport=transport)
        self.assertIsInstance(gemini, GeminiAdapter)
        self.assertIsInstance(groq, GroqAdapter)
        self.assertIsInstance(custom, OpenAICompatAdapter)

    def test_unknown_provider_kind_is_refused(self) -> None:
        with self.assertRaises(ProviderError) as caught:
            create_adapter(ProviderProfile.from_dict({"kind": "mystery"}), SECRET)
        self.assertEqual(caught.exception.code, "unsupported_provider")

    def test_catalog_is_explicit_about_groq_models(self) -> None:
        catalog = provider_catalog()
        groq = next(kind for kind in catalog["kinds"] if kind["kind"] == "groq")
        models = {model["id"]: model for model in groq["models"]}
        self.assertIn(GPT_OSS_120B, models)
        self.assertIn(GPT_OSS_20B, models)
        self.assertIn(QWEN_VISION, models)
        self.assertNotIn(IMAGE_INPUT, models[GPT_OSS_120B]["capabilities"])
        self.assertEqual(models[QWEN_VISION]["maxImages"], 3)


if __name__ == "__main__":
    unittest.main()
