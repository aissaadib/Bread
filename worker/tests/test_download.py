from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bread_worker import download  # noqa: E402

INFO = {
    "title": "A Rocket League overtime final",
    "uploader": "Some Channel",
    "extractor_key": "Youtube",
    "duration": 312.5,
    "webpage_url": "https://www.youtube.com/watch?v=abc123",
    "formats": [
        {"format_id": "137", "height": 1080, "ext": "mp4", "vcodec": "avc1", "acodec": "none", "filesize": 90_000_000},
        {"format_id": "136", "height": 720, "ext": "mp4", "vcodec": "avc1", "acodec": "none", "filesize": 50_000_000},
        {"format_id": "18", "height": 360, "ext": "mp4", "vcodec": "avc1", "acodec": "mp4a", "filesize": 20_000_000},
        {"format_id": "140", "ext": "m4a", "vcodec": "none", "acodec": "mp4a"},
        {"format_id": "hls", "height": 720, "ext": "mp4", "vcodec": "avc1", "protocol": "m3u8_native"},
    ],
}


def fake_module(info=None, on_download=None, error=None):
    class FakeYDL:
        def __init__(self, options):
            self.options = options

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            if error is not None:
                raise error
            payload = dict(INFO if info is None else info)
            if not download:
                return payload
            # Real yt-dlp resolves the selected format after downloading.
            payload.setdefault("format_id", "18")
            outtmpl = self.options["outtmpl"] % {"ext": "mp4"}
            Path(outtmpl).parent.mkdir(parents=True, exist_ok=True)
            Path(outtmpl).write_bytes(b"not really a video")
            for hook in self.options.get("progress_hooks", []):
                if on_download:
                    on_download()
                hook({"status": "downloading", "downloaded_bytes": 512, "total_bytes": 1024, "speed": 100, "eta": 5})
                hook({"status": "finished"})
            payload["requested_downloads"] = [{"filepath": outtmpl}]
            return payload

    return types.SimpleNamespace(YoutubeDL=FakeYDL)


def scripted_module(failures=0):
    """A module whose first `failures` downloads raise a 403 before succeeding."""
    calls = []

    class FakeYDL:
        def __init__(self, options):
            self.options = options
            self.fail = len(calls) < failures
            calls.append(options)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            if self.fail:
                raise RuntimeError("unable to download video data: HTTP Error 403: Forbidden")
            outtmpl = self.options["outtmpl"] % {"ext": "mp4"}
            Path(outtmpl).parent.mkdir(parents=True, exist_ok=True)
            Path(outtmpl).write_bytes(b"video")
            return dict(INFO, format_id="18", requested_downloads=[{"filepath": outtmpl}])

    return types.SimpleNamespace(YoutubeDL=FakeYDL), calls


def inspected(path):
    return {
        "path": path, "name": Path(path).name, "duration_seconds": 300.0, "size_bytes": Path(path).stat().st_size,
        "width": 1920, "height": 1080, "display_width": 1920, "display_height": 1080, "rotation": 0,
        "frame_rate": "60/1", "video_codec": "h264", "audio_codec": "aac", "audio_tracks": 1,
    }


class UrlValidationTests(unittest.TestCase):
    def test_public_url_is_accepted_and_fragment_removed(self):
        self.assertEqual(
            download.normalize_url("https://www.youtube.com/watch?v=abc123#t=10"),
            "https://www.youtube.com/watch?v=abc123",
        )

    def test_default_port_is_dropped(self):
        self.assertEqual(download.normalize_url("HTTPS://Example.com:443/a"),
                         "https://example.com/a")

    def test_non_web_schemes_are_rejected(self):
        for value in ("file:///C:/secret.mp4", "javascript:alert(1)", "ftp://example.com/a.mp4",
                      "smb://server/share"):
            with self.subTest(value=value):
                with self.assertRaises(download.DownloadError) as raised:
                    download.normalize_url(value)
                self.assertEqual(raised.exception.code, "invalid_url")

    def test_local_and_private_targets_are_rejected(self):
        for value in ("http://localhost:8000/a.mp4", "http://127.0.0.1/a", "http://10.1.2.3/a",
                      "http://192.168.1.5/", "http://169.254.169.254/latest/meta-data",
                      "http://[::1]/a", "http://printer.local/a", "http://intranet/a"):
            with self.subTest(value=value):
                with self.assertRaises(download.DownloadError):
                    download.normalize_url(value)

    def test_embedded_credentials_are_rejected(self):
        with self.assertRaises(download.DownloadError):
            download.normalize_url("https://user:pass@example.com/video")

    def test_malformed_input_is_rejected(self):
        for value in ("", "   ", "not a link", "https://", "http://exa mple.com/a",
                      "https://example.com/" + "a" * 3000):
            with self.subTest(value=value):
                with self.assertRaises(download.DownloadError):
                    download.normalize_url(value)


class FilenameTests(unittest.TestCase):
    def test_path_traversal_never_survives(self):
        for title in ("../../etc/passwd", "..\\..\\Windows\\System32", "/absolute/path", "a/b\\c"):
            with self.subTest(title=title):
                cleaned = download.sanitize_filename(title)
                self.assertNotIn("/", cleaned)
                self.assertNotIn("\\", cleaned)
                self.assertNotIn("..", cleaned)

    def test_windows_reserved_names_are_escaped(self):
        for title in ("CON", "nul", "COM1", "LPT9"):
            with self.subTest(title=title):
                cleaned = download.sanitize_filename(title)
                self.assertNotEqual(cleaned.lower(), title.lower())

    def test_long_and_unicode_titles(self):
        self.assertLessEqual(len(download.sanitize_filename("x" * 400)), 80)
        self.assertEqual(download.sanitize_filename("Victoire éclatante 決勝"), "Victoire éclatante 決勝")

    def test_empty_title_falls_back(self):
        self.assertEqual(download.sanitize_filename("..."), "downloaded-video")


class FormatTests(unittest.TestCase):
    def test_selector_is_bounded_by_requested_height(self):
        selector = download.choose_format(720)
        self.assertIn("height<=720", selector)
        self.assertNotIn("height<=1080", selector)
        self.assertTrue(selector.startswith("bestvideo"))

    def test_default_selector_prefers_merged_streams(self):
        self.assertIn("bestvideo[ext=mp4]+bestaudio", download.choose_format(None))

    def test_format_summary_is_deduplicated_by_height(self):
        formats = download.summarize_formats(INFO)
        self.assertEqual([item["height"] for item in formats], [1080, 720, 360])
        self.assertTrue(all(item["format_id"] for item in formats))
        self.assertNotIn("hls", [item["format_id"] for item in formats])


class ProbeTests(unittest.TestCase):
    def test_metadata_is_extracted_without_downloading(self):
        with mock.patch.object(download, "_load_ytdlp", return_value=fake_module()):
            metadata = download.probe_metadata("https://www.youtube.com/watch?v=abc123")
        self.assertEqual(metadata["title"], INFO["title"])
        self.assertEqual(metadata["duration_seconds"], 312.5)
        self.assertEqual(metadata["extractor"], "Youtube")
        self.assertEqual(len(metadata["formats"]), 3)

    def test_live_streams_and_playlists_are_rejected(self):
        for info, code in (({**INFO, "is_live": True}, "unsupported_url"),
                           ({**INFO, "_type": "playlist"}, "unsupported_url")):
            with self.subTest(code=code):
                with mock.patch.object(download, "_load_ytdlp", return_value=fake_module(info=info)):
                    with self.assertRaises(download.DownloadError) as raised:
                        download.probe_metadata("https://example.com/v")
                self.assertEqual(raised.exception.code, code)

    def test_unsupported_extractor_is_classified(self):
        error = type("UnsupportedError", (Exception,), {})("no suitable extractor")
        with mock.patch.object(download, "_load_ytdlp", return_value=fake_module(error=error)):
            with self.assertRaises(download.DownloadError) as raised:
                download.probe_metadata("https://example.com/v")
        self.assertEqual(raised.exception.code, "unsupported_url")


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.staging = Path(tempfile.mkdtemp(prefix="bread-dl-"))

    def test_download_returns_a_validated_staged_file(self):
        events = []
        with mock.patch.object(download, "_load_ytdlp", return_value=fake_module()), \
             mock.patch.object(download.media, "inspect_media", side_effect=inspected), \
             mock.patch.object(download.shutil, "rmtree") as cleanup:
            result = download.download("https://www.youtube.com/watch?v=abc123", "job1", str(self.staging),
                                       720, threading.Event(), lambda kind, **data: events.append((kind, data)))
        self.assertTrue(Path(result["path"]).is_file())
        self.assertEqual(result["title"], INFO["title"])
        self.assertEqual(result["height"], 1080)
        self.assertEqual(result["format_id"], "18")
        self.assertFalse(cleanup.called)
        self.assertIn("progress", [kind for kind, _ in events])
        self.assertNotIn("authorization", json.dumps(events).lower())

    def test_youtube_forbidden_download_is_retried_with_a_fresh_extraction(self):
        module, calls = scripted_module(failures=1)
        with mock.patch.object(download, "_load_ytdlp", return_value=module), \
             mock.patch.object(download.media, "inspect_media", side_effect=inspected):
            result = download.download("https://www.youtube.com/watch?v=abc123", "job4", str(self.staging),
                                       720, threading.Event(), lambda *args, **kwargs: None)
        self.assertEqual(len(calls), 2)
        self.assertTrue(Path(result["path"]).is_file())

    def test_non_youtube_forbidden_download_is_not_retried(self):
        module, calls = scripted_module(failures=1)
        with mock.patch.object(download, "_load_ytdlp", return_value=module):
            with self.assertRaises(download.DownloadError) as raised:
                download.download("https://example.com/v", "job5", str(self.staging), None,
                                  threading.Event(), lambda *args, **kwargs: None)
        self.assertEqual(raised.exception.code, "unavailable")
        self.assertEqual(len(calls), 1)
        self.assertFalse((self.staging / "job5").exists())

    def test_installed_javascript_runtimes_are_enabled_for_youtube(self):
        module, calls = scripted_module()
        with mock.patch.object(download, "_load_ytdlp", return_value=module), \
             mock.patch.object(download.shutil, "which",
                               side_effect=lambda name: f"/bin/{name}" if name in ("deno", "node") else None), \
             mock.patch.object(download.media, "inspect_media", side_effect=inspected):
            download.download("https://www.youtube.com/watch?v=abc123", "job6", str(self.staging),
                              720, threading.Event(), lambda *args, **kwargs: None)
        self.assertEqual(calls[0]["js_runtimes"], {"deno": {}, "node": {}})

    def test_cancellation_removes_only_the_job_folder(self):
        keep = self.staging / "other-job"
        keep.mkdir()
        (keep / "keep.txt").write_text("keep")
        cancelled = threading.Event()

        def cancel():
            cancelled.set()

        with mock.patch.object(download, "_load_ytdlp", return_value=fake_module(on_download=cancel)), \
             mock.patch.object(download.media, "inspect_media", side_effect=inspected):
            with self.assertRaises(download.DownloadCancelled):
                download.download("https://www.youtube.com/watch?v=abc123", "job2", str(self.staging),
                                  720, cancelled, lambda *args, **kwargs: None)
        self.assertFalse((self.staging / "job2").exists())
        self.assertTrue((keep / "keep.txt").is_file())

    def test_invalid_job_identifier_is_rejected(self):
        with self.assertRaises(download.DownloadError):
            download.download("https://example.com/v", "../escape", str(self.staging), None,
                              threading.Event(), lambda *args, **kwargs: None)

    def test_non_media_result_is_rejected(self):
        with mock.patch.object(download, "_load_ytdlp", return_value=fake_module()), \
             mock.patch.object(download.media, "inspect_media", side_effect=RuntimeError("no streams")):
            with self.assertRaises(download.DownloadError) as raised:
                download.download("https://example.com/v", "job3", str(self.staging), None,
                                  threading.Event(), lambda *args, **kwargs: None)
        self.assertEqual(raised.exception.code, "media_invalid")
        self.assertFalse((self.staging / "job3").exists())

    def test_forbidden_responses_are_recognised(self):
        self.assertTrue(download.is_forbidden(RuntimeError("ERROR: unable to download video data: HTTP Error 403: Forbidden")))
        self.assertFalse(download.is_forbidden(RuntimeError("HTTP Error 404: Not Found")))

    def test_missing_ytdlp_reports_dependency_state(self):
        with mock.patch.dict(sys.modules, {"yt_dlp": None}):
            with self.assertRaises(download.DownloadError) as raised:
                download._load_ytdlp()
        self.assertEqual(raised.exception.code, "dependency_missing")


class YoutubeHostTests(unittest.TestCase):
    def test_youtube_hosts_are_recognised(self):
        for url in ("https://youtube.com/watch?v=a", "https://www.youtube.com/shorts/a",
                    "https://m.youtube.com/watch?v=a", "https://music.youtube.com/watch?v=a",
                    "https://youtu.be/a", "https://www.youtube-nocookie.com/embed/a"):
            with self.subTest(url=url):
                self.assertTrue(download.is_youtube(url))

    def test_lookalike_hosts_are_not_youtube(self):
        for url in ("https://example.com/youtube.com", "https://youtube.com.evil.test/a",
                    "https://notyoutube.com/a"):
            with self.subTest(url=url):
                self.assertFalse(download.is_youtube(url))


class ErrorClassificationTests(unittest.TestCase):
    def test_permanent_and_transient_failures_are_distinguished(self):
        extractor = type("ExtractorError", (Exception,), {})
        wrapped = type("DownloadError", (Exception,), {})
        cases = [
            (extractor("Private video. Sign in to confirm"), "authentication_required"),
            (extractor("Video unavailable"), "unavailable"),
            (extractor("HTTP Error 404: Not Found"), "unavailable"),
            (wrapped("Unable to download webpage: HTTP Error 404: Not Found"), "unavailable"),
            (OSError("Connection reset by peer"), "network_error"),
            (OSError("No space left on device"), "disk_error"),
            (RuntimeError("odd failure"), "download_failed"),
        ]
        for error, expected in cases:
            with self.subTest(expected=expected):
                self.assertEqual(download.classify_error(error).code, expected)


if __name__ == "__main__":
    unittest.main()
