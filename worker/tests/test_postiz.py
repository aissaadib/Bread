from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bread_worker import postiz  # noqa: E402

API_KEY = "pk_live_secret_do_not_leak"


class FakePostizHandler(BaseHTTPRequestHandler):
    """Minimal stand-in for the documented Postiz public API."""

    created: list[dict] = []
    uploads: list[bytes] = []

    def log_message(self, *args):  # keep test output clean
        return

    def _authorized(self) -> bool:
        if self.headers.get("Authorization") != API_KEY:
            self._send(401, {"msg": "invalid api key"})
            return False
        return True

    def _send(self, status: int, payload) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _path(self) -> str:
        return urlsplit(self.path).path

    def do_GET(self):
        if not self._authorized():
            return
        path = self._path()
        if path == "/api/public/v1/me":
            self._send(200, {"organization": {"id": "org_1", "name": "Bread Studio"}})
        elif path == "/api/public/v1/integrations":
            self._send(200, [
                {"id": "chan_1", "name": "Bread Channel", "identifier": "youtube", "disabled": False},
                {"id": "chan_2", "name": "Disabled", "identifier": "x", "disabled": True},
                {"name": "no id"},
            ])
        elif path == "/api/public/v1/posts":
            query = parse_qs(urlsplit(self.path).query)
            self._send(200, {"posts": [{
                "id": "post_1",
                "content": "caption text",
                "state": "PUBLISHED",
                "publishDate": "2026-11-22T10:00:00.000Z",
                "releaseURL": "https://example.com/p/1",
                "integration": {"id": "chan_1", "name": "Bread Channel"},
                "startDate": query.get("startDate", [""])[0],
            }]})
        else:
            self._send(404, {"msg": "not found"})

    def do_POST(self):
        if not self._authorized():
            return
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length)
        path = self._path()
        if path == "/api/public/v1/upload":
            type(self).uploads.append(body)
            self._send(200, {"id": "media_1", "path": "https://cdn.example.com/media_1.mp4"})
        elif path == "/api/public/v1/posts":
            payload = json.loads(body.decode("utf-8"))
            type(self).created.append(payload)
            self._send(200, [{"id": "post_1", "state": "QUEUE"}])
        else:
            self._send(404, {"msg": "not found"})

    def do_DELETE(self):
        if not self._authorized():
            return
        if self._path() == "/api/public/v1/posts/post_1":
            self._send(200, {"deleted": True})
        else:
            self._send(404, {"msg": "not found"})


class ServerTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), FakePostizHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakePostizHandler.created = []
        FakePostizHandler.uploads = []


class BaseUrlTests(unittest.TestCase):
    def test_cloud_host_is_completed_to_the_public_api(self):
        self.assertEqual(postiz.normalize_base_url("https://api.postiz.com"),
                         "https://api.postiz.com/public/v1")
        self.assertEqual(postiz.normalize_base_url("https://api.postiz.com/"),
                         "https://api.postiz.com/public/v1")
        self.assertEqual(postiz.normalize_base_url("https://api.postiz.com/public/v1/"),
                         "https://api.postiz.com/public/v1")

    def test_self_hosted_origin_gains_the_api_path(self):
        self.assertEqual(postiz.normalize_base_url("https://social.example.com"),
                         "https://social.example.com/api/public/v1")
        self.assertEqual(postiz.normalize_base_url("https://social.example.com/"),
                         "https://social.example.com/api/public/v1")
        self.assertEqual(postiz.normalize_base_url("https://social.example.com/sub"),
                         "https://social.example.com/sub/api/public/v1")

    def test_plain_http_is_only_allowed_for_local_servers(self):
        self.assertEqual(postiz.normalize_base_url("http://localhost:5000"),
                         "http://localhost:5000/api/public/v1")
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.normalize_base_url("http://social.example.com")
        self.assertEqual(raised.exception.code, "invalid_url")

    def test_credentials_and_other_schemes_are_rejected(self):
        for value in ("", "   ", "ftp://example.com", "https://user:pass@example.com", "not a url",
                      "https://" + "a" * 3000):
            with self.subTest(value=value[:40]):
                with self.assertRaises(postiz.PostizError) as raised:
                    postiz.normalize_base_url(value)
                self.assertEqual(raised.exception.code, "invalid_url")


class PayloadTests(unittest.TestCase):
    def test_schedule_time_must_carry_an_offset_and_is_converted_to_utc(self):
        payload = postiz.build_create_payload("schedule", "2026-11-22T12:30:00+02:00", "hello",
                                             "chan_1", "youtube", None)
        self.assertEqual(payload["type"], "schedule")
        self.assertEqual(payload["date"], "2026-11-22T10:30:00.000Z")
        self.assertEqual(payload["posts"][0]["integration"]["id"], "chan_1")
        self.assertEqual(payload["posts"][0]["settings"]["__type"], "youtube")
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.build_create_payload("schedule", "2026-11-22T12:30:00", "hello", "chan_1", "x", None)
        self.assertEqual(raised.exception.code, "invalid_schedule")

    def test_draft_and_now_modes_are_available(self):
        draft = postiz.build_create_payload("draft", "", "caption", "chan_1", "x", None)
        now = postiz.build_create_payload("now", "", "caption", "chan_1", "x", None)
        self.assertEqual(draft["type"], "draft")
        self.assertTrue(draft["date"].endswith("Z"))
        self.assertEqual(now["type"], "now")

    def test_empty_content_and_unknown_channels_are_rejected(self):
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.build_create_payload("draft", "", "", "chan_1", "x", None)
        self.assertEqual(raised.exception.code, "invalid_content")
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.build_create_payload("draft", "", "caption", "", "x", None)
        self.assertEqual(raised.exception.code, "invalid_channel")

    def test_media_is_attached_as_the_documented_image_reference(self):
        payload = postiz.build_create_payload("now", "", "caption", "chan_1", "tiktok",
                                             {"id": "media_1", "path": "https://cdn/x.mp4"})
        self.assertEqual(payload["posts"][0]["value"][0]["image"],
                         [{"id": "media_1", "path": "https://cdn/x.mp4"}])
        self.assertEqual(payload["posts"][0]["settings"]["__type"], "tiktok")


class ApiTests(ServerTestCase):
    def test_connection_reports_the_organization(self):
        result = postiz.verify_connection(self.base, API_KEY)
        self.assertEqual(result["organization"]["id"], "org_1")

    def test_bad_key_is_rejected_without_echoing_it(self):
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.verify_connection(self.base, "wrong_key_value")
        self.assertEqual(raised.exception.code, "authentication")
        self.assertNotIn("wrong_key_value", str(raised.exception))
        self.assertNotIn("wrong_key_value", raised.exception.message)

    def test_channels_drop_entries_without_an_id(self):
        channels = postiz.list_channels(self.base, API_KEY)
        self.assertEqual([channel["id"] for channel in channels], ["chan_1", "chan_2"])
        self.assertTrue(channels[1]["disabled"])

    def test_upload_sends_a_multipart_file_and_returns_the_reference(self):
        folder = Path(tempfile.mkdtemp(prefix="bread-postiz-"))
        clip = folder / "clip.mp4"
        clip.write_bytes(b"fake-video-bytes")
        media = postiz.upload_media(self.base, API_KEY, str(clip))
        self.assertEqual(media["id"], "media_1")
        body = FakePostizHandler.uploads[0]
        self.assertIn(b'name="file"; filename="clip.mp4"', body)
        self.assertIn(b"fake-video-bytes", body)

    def test_unsupported_media_is_rejected_before_upload(self):
        folder = Path(tempfile.mkdtemp(prefix="bread-postiz-"))
        text = folder / "notes.txt"
        text.write_text("nope")
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.upload_media(self.base, API_KEY, str(text))
        self.assertEqual(raised.exception.code, "media_unsupported")
        self.assertEqual(FakePostizHandler.uploads, [])

    def test_create_list_and_delete_round_trip(self):
        created = postiz.create_post(self.base, API_KEY, postiz.build_create_payload(
            "schedule", "2026-11-22T12:30:00Z", "caption", "chan_1", "youtube",
            {"id": "media_1", "path": "https://cdn/x.mp4"}))
        self.assertEqual(created["id"], "post_1")
        self.assertEqual(created["state"], "QUEUE")
        self.assertEqual(FakePostizHandler.created[0]["posts"][0]["value"][0]["content"], "caption")

        posts = postiz.list_posts(self.base, API_KEY, "2026-11-01T00:00:00Z", "2026-12-01T00:00:00Z")
        self.assertEqual(posts[0]["status"], "published")
        self.assertEqual(posts[0]["release_url"], "https://example.com/p/1")

        postiz.delete_post(self.base, API_KEY, "post_1")
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.delete_post(self.base, API_KEY, "missing")
        self.assertEqual(raised.exception.code, "not_found")

    def test_documented_post_states_map_to_bread_statuses(self):
        self.assertEqual(postiz.POST_STATES["QUEUE"], "scheduled")
        self.assertEqual(postiz.POST_STATES["PUBLISHED"], "published")
        self.assertEqual(postiz.POST_STATES["ERROR"], "failed")
        self.assertEqual(postiz.POST_STATES["DRAFT"], "draft")

    def test_handle_dispatch_never_returns_the_key(self):
        response = postiz.handle({"action": "me", "api_key": API_KEY, "base_url": self.base})
        self.assertNotIn(API_KEY, json.dumps(response))
        with self.assertRaises(postiz.PostizError) as raised:
            postiz.handle({"action": "unknown", "api_key": API_KEY, "base_url": self.base})
        self.assertEqual(raised.exception.code, "invalid_action")


class RedactionTests(unittest.TestCase):
    def test_authorization_headers_and_the_key_are_redacted(self):
        text = postiz.redact("Authorization: pk_abc\nboom pk_abc", "pk_abc")
        self.assertNotIn("pk_abc", text)
        self.assertNotIn("Authorization:", text)


if __name__ == "__main__":
    unittest.main()
