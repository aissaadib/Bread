"""Prove the smart-reframe vision environment works on this machine.

These tests exercise the real optional stack rather than mocking it: OpenCV
opens a generated video, MediaPipe loads Bread's bundled BlazeFace model and
detects the face in the official portrait fixture, and the bounding box is drawn
onto a temporary diagnostic frame. They skip, with a reason, when the optional
dependency, the model, FFmpeg or the fixture is absent, so the default suite
stays green on a machine that has not installed ``requirements-vision.txt``.

Nothing is written outside the test's temporary directory and no network access
is used.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

from bread_worker import models, vision  # noqa: E402

FIXTURE = ROOT / "worker" / "tests" / "fixtures" / "portrait.jpg"

VISION_SKIP = None if vision.vision_available() else "mediapipe/opencv are not installed"


def _model() -> Path | None:
    return models.find_face_detector_model()


@unittest.skipIf(VISION_SKIP, VISION_SKIP)
class FaceDetectorAssetTests(unittest.TestCase):
    def test_model_is_bundled_and_unmodified(self):
        path = _model()
        self.assertIsNotNone(path, "blaze_face_short_range.tflite is not under .models/face-detector")
        self.assertEqual(vision.model_checksum(path), vision.FACE_DETECTOR_SHA256)
        self.assertEqual(path.name, vision.FACE_DETECTOR_MODEL)

    def test_bread_models_dir_overrides_discovery(self):
        """The packaged install and tests must not depend on the checkout path."""
        model = _model()
        self.assertIsNotNone(model)
        previous_dir = os.getcwd()
        previous_env = os.environ.get("BREAD_MODELS_DIR")
        with tempfile.TemporaryDirectory() as isolated:
            os.environ["BREAD_MODELS_DIR"] = str(model.parent.parent)
            try:
                os.chdir(isolated)
                resolved = models.find_face_detector_model()
                self.assertIsNotNone(resolved, "BREAD_MODELS_DIR was ignored")
                self.assertEqual(resolved.resolve(), model.resolve())
            finally:
                os.chdir(previous_dir)
                if previous_env is None:
                    os.environ.pop("BREAD_MODELS_DIR", None)
                else:
                    os.environ["BREAD_MODELS_DIR"] = previous_env

    def test_bread_models_dir_is_searched_first(self):
        """A packaged install can point Bread at its own model folder."""
        previous = os.environ.get("BREAD_MODELS_DIR")
        with tempfile.TemporaryDirectory() as override:
            staged = Path(override) / "face-detector"
            staged.mkdir()
            (staged / vision.FACE_DETECTOR_MODEL).write_bytes(b"not-a-real-model")
            os.environ["BREAD_MODELS_DIR"] = override
            try:
                self.assertEqual(models.find_face_detector_model(), staged / vision.FACE_DETECTOR_MODEL)
                # A wrong checksum must be refused rather than handed to MediaPipe.
                with self.assertRaises(vision.VisionUnavailable):
                    vision.require_face_detector_model()
            finally:
                if previous is None:
                    os.environ.pop("BREAD_MODELS_DIR", None)
                else:
                    os.environ["BREAD_MODELS_DIR"] = previous

    def test_missing_model_is_reported_not_guessed(self):
        self.assertIsNone(models.find_model_dir(["nothing-here"], "x.task"))


@unittest.skipIf(VISION_SKIP, VISION_SKIP)
@unittest.skipUnless(shutil.which("ffmpeg"), "FFmpeg is required to build the test clip")
@unittest.skipUnless(FIXTURE.is_file(), "the portrait fixture is missing")
class FaceDetectionSmokeTests(unittest.TestCase):
    def test_detects_a_face_in_sampled_frames(self):
        import cv2

        with tempfile.TemporaryDirectory(prefix="bread-vision-test-") as directory:
            scratch = Path(directory)
            clip = scratch / "portrait-clip.mp4"
            subprocess.run([
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-loop", "1", "-i", str(FIXTURE), "-t", "1.5",
                "-vf", "scale=640:360:force_original_aspect_ratio=decrease,"
                       "pad=640:360:(ow-iw)/2:(oh-ih)/2",
                "-r", "10", "-pix_fmt", "yuv420p", str(clip),
            ], check=True, capture_output=True)
            self.assertTrue(clip.is_file())

            capture = cv2.VideoCapture(str(clip))
            self.assertTrue(capture.isOpened(), "OpenCV could not open the generated clip")
            frames = []
            try:
                while len(frames) < 5:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(frame)
            finally:
                capture.release()
            self.assertGreaterEqual(len(frames), 3, "OpenCV read too few frames")
            self.assertEqual(frames[0].shape, (360, 640, 3))

            detections = []
            with vision.face_detector(running_mode="VIDEO") as detector:
                for index, frame in enumerate(frames):
                    found = vision.detect_faces(detector, frame, timestamp_ms=index * 100)
                    detections.extend(found)
                    for face in found:
                        cv2.rectangle(frame, (face.x, face.y),
                                      (face.x + face.width, face.y + face.height),
                                      (0, 255, 0), 2)
                    self.assertEqual(frame.shape, (360, 640, 3),
                                     "drawing a box changed the frame dimensions")

            self.assertTrue(detections, "MediaPipe found no face in the fixture clip")
            best = max(detections, key=lambda face: face.score)
            self.assertGreater(best.score, 0.5)
            self.assertGreater(best.width, 0, "bounding box has no width")
            self.assertGreater(best.height, 0, "bounding box has no height")
            self.assertLessEqual(best.x + best.width, 640)
            self.assertLessEqual(best.y + best.height, 360)

            diagnostic = scratch / "faces"
            diagnostic.mkdir()
            written = diagnostic / "frame-0.jpg"
            self.assertTrue(cv2.imwrite(str(written), frames[0]))
            self.assertGreater(written.stat().st_size, 1000)

    def test_detector_releases_its_resources(self):
        """A second detector must open after the first is closed."""
        for _ in range(2):
            with vision.face_detector() as detector:
                self.assertIsNotNone(detector)


if __name__ == "__main__":
    unittest.main()
