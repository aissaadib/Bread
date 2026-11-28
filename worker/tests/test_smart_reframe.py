"""Smart Reframe planning: subject choice, smoothing, bounds and fallbacks."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))

from bread_worker import reframe  # noqa: E402
from bread_worker.reframe import Keyframe, Observation, Sample  # noqa: E402

CROP_WIDTH = 9 / 16
HALF_CROP = CROP_WIDTH / 2


def obs(cx: float, cy: float = 0.5, width: float = 0.12,
        height: float = 0.2, score: float = 0.9) -> Observation:
    return Observation(cx=cx, cy=cy, width=width, height=height, score=score)


def timeline(faces_at, duration: float, fps: float = 3.0,
             scene_cuts: tuple[float, ...] = ()) -> list[Sample]:
    samples = []
    step = 1.0 / fps
    index = 0
    while index * step < duration:
        t = round(index * step, 3)
        cut = any(abs(t - moment) < step / 2 for moment in scene_cuts)
        samples.append(Sample(t=t, faces=tuple(faces_at(t)), scene_cut=cut))
        index += 1
    return samples


def plan_for(faces_at, duration: float = 10.0, settings: reframe.Settings | None = None,
             crop_width: float = CROP_WIDTH, crop_height: float = 1.0,
             scene_cuts: tuple[float, ...] = ()) -> reframe.ReframePlan:
    samples = timeline(faces_at, duration, scene_cuts=scene_cuts)
    return reframe.plan_trajectory(
        samples, duration, crop_width=crop_width, crop_height=crop_height,
        settings=settings,
    )


def max_step(plan: reframe.ReframePlan) -> float:
    return max(
        (abs(b.cx - a.cx) for a, b in zip(plan.keyframes, plan.keyframes[1:])),
        default=0.0,
    )


class SubjectSelectionTests(unittest.TestCase):
    def test_centred_face_keeps_a_centred_crop(self):
        plan = plan_for(lambda t: [obs(0.5)])
        self.assertEqual(plan.mode, "face")
        self.assertTrue(all(abs(frame.cx - 0.5) < 1e-6 for frame in plan.keyframes))
        self.assertTrue(all(frame.state == "tracking" for frame in plan.keyframes))

    def test_face_near_the_left_edge_is_clamped_inside_the_frame(self):
        plan = plan_for(lambda t: [obs(0.05)], duration=12.0)
        self.assertEqual(plan.mode, "face")
        self.assertTrue(all(frame.cx >= HALF_CROP - 1e-6 for frame in plan.keyframes))
        self.assertLess(plan.keyframes[-1].cx, HALF_CROP + 0.05)

    def test_face_near_the_right_edge_is_clamped_inside_the_frame(self):
        plan = plan_for(lambda t: [obs(0.97)], duration=12.0)
        self.assertTrue(all(frame.cx <= 1.0 - HALF_CROP + 1e-6 for frame in plan.keyframes))
        self.assertGreater(plan.keyframes[-1].cx, 0.7)

    def test_two_faces_do_not_make_the_camera_jump(self):
        def faces(t: float):
            people = [obs(0.30, score=0.62, width=0.10)]
            if 4.0 <= t <= 5.5:
                people.append(obs(0.72, score=0.94, width=0.14))
            return people

        plan = plan_for(faces, duration=9.0)
        self.assertEqual(plan.mode, "face")
        self.assertLess(max_step(plan), 0.05)
        # The persistent left face stays the subject rather than the camera
        # swinging to the briefly higher-confidence face.
        self.assertLess(plan.keyframes[-1].cx, 0.45)

    def test_temporary_detection_loss_holds_instead_of_jumping_to_centre(self):
        def faces(t: float):
            return [] if 3.0 <= t < 3.6 else [obs(0.34)]

        plan = plan_for(faces, duration=8.0)
        during_gap = [frame for frame in plan.keyframes if 3.0 <= frame.t <= 3.6]
        self.assertTrue(during_gap)
        for frame in during_gap:
            self.assertAlmostEqual(frame.cx, 0.34, delta=0.03)
        self.assertTrue(any(frame.state == "holding" for frame in during_gap))

    def test_no_face_falls_back_to_a_static_centre_crop(self):
        plan = plan_for(lambda t: [], duration=6.0)
        self.assertEqual(plan.mode, "center")
        self.assertEqual(plan.fallback_reason, "no_face_detected")
        self.assertTrue(all(frame.cx == 0.5 and frame.cy == 0.5 for frame in plan.keyframes))
        self.assertTrue(all(frame.state == "center" for frame in plan.keyframes))

    def test_sparse_detection_is_reported_as_centre_framing(self):
        plan = plan_for(lambda t: [obs(0.2)] if t < 0.7 else [], duration=10.0)
        self.assertEqual(plan.mode, "center")
        self.assertEqual(plan.fallback_reason, "tracking_too_sparse")

    def test_scene_cut_resets_tracking_without_a_jump(self):
        def faces(t: float):
            return [obs(0.30 if t < 5.0 else 0.62)]

        plan = plan_for(faces, duration=10.0, scene_cuts=(5.0,))
        self.assertEqual(plan.mode, "face")
        self.assertEqual(plan.scene_cuts, 1)
        self.assertLess(max_step(plan), 0.05)
        self.assertGreater(plan.keyframes[-1].cx, 0.55)

    def test_portrait_source_tracks_vertically(self):
        plan = plan_for(lambda t: [obs(0.5, cy=0.15)], crop_width=1.0, crop_height=0.5625)
        half_height = 0.5625 / 2
        self.assertTrue(all(frame.cy >= half_height - 1e-6 for frame in plan.keyframes))
        self.assertLess(plan.keyframes[-1].cy, half_height + 0.05)

    def test_landscape_source_locks_the_vertical_centre(self):
        plan = plan_for(lambda t: [obs(0.4, cy=0.2)])
        self.assertTrue(all(abs(frame.cy - 0.5) < 1e-6 for frame in plan.keyframes))

    def test_invalid_detections_are_ignored(self):
        bad = [
            Observation(cx=math.nan, cy=0.5, width=0.1, height=0.1, score=0.9),
            Observation(cx=0.5, cy=0.5, width=0, height=0.1, score=0.9),
            Observation(cx=0.5, cy=0.5, width=0.1, height=-0.2, score=0.9),
        ]
        plan = plan_for(lambda t: bad, duration=5.0)
        self.assertEqual(plan.mode, "center")
        self.assertEqual(plan.faces_detected, 0)


class TrajectoryTests(unittest.TestCase):
    def test_crop_stays_inside_safe_bounds(self):
        plan = plan_for(lambda t: [obs(0.9 - 0.6 * min(1.0, t / 8.0))], duration=8.0)
        for frame in plan.keyframes:
            self.assertGreaterEqual(frame.cx, HALF_CROP - 1e-9)
            self.assertLessEqual(frame.cx, 1.0 - HALF_CROP + 1e-9)

    def test_movement_speed_is_limited(self):
        settings = reframe.Settings()
        plan = plan_for(lambda t: [obs(0.5 if t < 5.0 else 0.95)], duration=11.0, settings=settings)
        # Keyframes are emitted at 15 fps, so the largest allowed step is the
        # configured speed divided by the keyframe rate.
        self.assertLessEqual(max_step(plan), settings.max_speed / settings.keyframe_fps + 1e-3)

    def test_keyframe_times_are_monotonic_and_cover_the_clip(self):
        plan = plan_for(lambda t: [obs(0.5)], duration=4.0)
        times = [frame.t for frame in plan.keyframes]
        self.assertEqual(times, sorted(times))
        self.assertAlmostEqual(times[0], 0.0)
        self.assertAlmostEqual(times[-1], 4.0, places=3)
        self.assertEqual(len(times), len(set(times)))

    def test_dead_zone_ignores_tiny_movement(self):
        plan = plan_for(lambda t: [obs(0.5 + 0.005 * math.sin(t * 12))], duration=6.0)
        self.assertLess(max_step(plan), 0.006)

    def test_plan_summary_reports_real_work(self):
        plan = plan_for(lambda t: [obs(0.5)], duration=6.0)
        summary = plan.summary()
        self.assertEqual(summary["mode"], "face")
        self.assertGreater(summary["framesSampled"], 10)
        self.assertGreater(summary["facesDetected"], 10)


class SendcmdTests(unittest.TestCase):
    def test_commands_are_bounded_and_well_formed(self):
        plan = plan_for(lambda t: [obs(0.3 + 0.001 * t)], duration=6.0)
        text = reframe.sendcmd_text(plan, 1920, 1080, 606, 1080)
        self.assertTrue(text)
        crop_limit = 1920 - 606
        previous_time = -1.0
        for line in text.strip().splitlines():
            self.assertTrue(line.endswith(";"), line)
            timestamp, target, axis, value = line.rstrip(";").split()
            self.assertEqual(target, "crop@breadcrop")
            self.assertIn(axis, {"x", "y"})
            instant = float(timestamp)
            self.assertGreaterEqual(instant, 0.0)
            self.assertGreaterEqual(instant, previous_time)
            previous_time = instant
            numeric = int(value)
            if axis == "x":
                self.assertGreaterEqual(numeric, 0)
                self.assertLessEqual(numeric, crop_limit)
            else:
                self.assertEqual(numeric, 0)

    def test_static_centre_plan_needs_no_command_file(self):
        plan = plan_for(lambda t: [], duration=5.0)
        self.assertEqual(reframe.sendcmd_text(plan, 1920, 1080, 606, 1080), "")

    def test_sendcmd_write_creates_a_file_only_when_moving(self):
        import tempfile

        moving = plan_for(lambda t: [obs(0.3 if t < 3 else 0.7)], duration=6.0)
        static = plan_for(lambda t: [], duration=5.0)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder) / "crop.txt"
            self.assertTrue(reframe.write_sendcmd(moving, 1920, 1080, 606, 1080, destination))
            self.assertTrue(destination.read_text(encoding="utf-8").strip())
            other = Path(folder) / "static.txt"
            self.assertFalse(reframe.write_sendcmd(static, 1920, 1080, 606, 1080, other))
            self.assertFalse(other.exists())


class SettingsTests(unittest.TestCase):
    def test_config_is_clamped_to_safe_ranges(self):
        settings = reframe.Settings.from_config({
            "reels": {
                "sampling_fps": 400,
                "smoothing_seconds": -5,
                "dead_zone": 9,
                "max_speed": 0,
            }
        })
        self.assertLessEqual(settings.analysis_fps, 8.0)
        self.assertGreaterEqual(settings.smoothing_seconds, 0.05)
        self.assertLessEqual(settings.dead_zone, 0.4)
        self.assertGreaterEqual(settings.max_speed, 0.05)

    def test_defaults_are_used_when_config_is_missing(self):
        settings = reframe.Settings.from_config(None)
        self.assertEqual(settings.analysis_fps, 3.0)
        self.assertEqual(settings.keyframe_fps, 15.0)


if __name__ == "__main__":
    unittest.main()
