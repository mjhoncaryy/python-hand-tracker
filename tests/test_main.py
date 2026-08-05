from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from hand_tracker import NormalizedLandmark
from interaction import AppMode, InteractionUpdate
from main import (
    DRAW_COLORS,
    AppConfig,
    TemporalROI,
    build_parser,
    config_from_args,
    draw_status_overlay,
    run_app,
)


class _Capture:
    def __init__(self, frames, *, opened=True):
        self._frames = iter(frames)
        self._opened = opened
        self.released = False
        self.set_calls = []

    def isOpened(self):
        return self._opened

    def set(self, property_id, value):
        self.set_calls.append((property_id, value))
        return True

    def read(self):
        try:
            return next(self._frames)
        except StopIteration:
            return False, None

    def release(self):
        self.released = True


class _CV2:
    CAP_PROP_FRAME_WIDTH = 3
    CAP_PROP_FRAME_HEIGHT = 4

    def __init__(self, capture, keys=()):
        self.capture = capture
        self.keys = iter(keys)
        self.capture_args = None
        self.flip_calls = []
        self.shown = []
        self.destroyed = False

    def VideoCapture(self, *args):
        self.capture_args = args
        return self.capture

    def flip(self, frame, code):
        self.flip_calls.append((frame, code))
        return frame

    def imshow(self, title, frame):
        self.shown.append((title, frame))

    def waitKey(self, delay):
        del delay
        try:
            return next(self.keys)
        except StopIteration:
            return ord("q")

    def destroyAllWindows(self):
        self.destroyed = True


class _Tracker:
    def __init__(self, *, error=None):
        self.error = error
        self.track_calls = []
        self.closed = False

    def track(self, frame, timestamp_ms):
        self.track_calls.append((frame, timestamp_ms))
        if self.error is not None:
            raise self.error
        return []

    def close(self):
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        del exc_type, exc_value, traceback
        self.close()


class _TrackerFactory:
    def __init__(self, tracker):
        self.tracker = tracker
        self.calls = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return self.tracker


class _Clock:
    """A deterministic monotonic clock advancing by 20 ms per call."""

    def __init__(self, start=10.0, step=0.02):
        self.value = start - step
        self.step = step

    def __call__(self):
        self.value += self.step
        return self.value


def _frame():
    return SimpleNamespace(shape=(480, 640, 3))


class _Controller:
    def __init__(self, update):
        self.result = update
        self.calls = []

    def update(self, hands, now, **kwargs):
        self.calls.append((hands, now, kwargs))
        return self.result


class _Canvas:
    def __init__(self, composite_result):
        self.composite_result = composite_result
        self.add_calls = []
        self.break_calls = 0
        self.clear_calls = 0
        self.composite_calls = []

    def add_point(self, point, color, frame_shape):
        self.add_calls.append((point, color, frame_shape))

    def break_stroke(self):
        self.break_calls += 1

    def clear(self):
        self.clear_calls += 1

    def composite(self, frame):
        self.composite_calls.append(frame)
        return self.composite_result


class _LatestSource:
    def __init__(self, capture):
        self.capture = capture
        self.started = 0
        self.closed = 0

    def start(self):
        self.started += 1
        return self

    def read(self):
        return self.capture.read()

    def close(self):
        self.closed += 1
        self.capture.release()


class ApplicationLoopTests(unittest.TestCase):
    def _run(self, *, key=ord("q"), config=None, tracker=None, frames=None):
        capture = _Capture(frames or [(True, _frame())])
        cv2 = _CV2(capture, keys=[key])
        tracker = tracker or _Tracker()
        tracker_factory = _TrackerFactory(tracker)
        config = config or AppConfig()

        with patch("main.detect_frame_roi", return_value=None), patch(
            "main.apply_grayscale_roi", side_effect=lambda frame, *args, **kwargs: frame
        ):
            result = run_app(
                config,
                cv2_module=cv2,
                tracker_factory=tracker_factory,
                clock=_Clock(),
            )

        return result, capture, cv2, tracker, tracker_factory

    def test_default_configuration_matches_documented_values(self):
        config = AppConfig()

        self.assertEqual(config.camera, 0)
        self.assertEqual(config.width, 640)
        self.assertEqual(config.height, 480)
        self.assertEqual(config.max_hands, 2)
        self.assertEqual(config.max_inference_size, 640)
        self.assertTrue(config.mirror)

    def test_q_releases_camera_tracker_and_windows(self):
        result, capture, cv2, tracker, factory = self._run(key=ord("q"))

        self.assertEqual(result, 0)
        self.assertEqual(len(factory.calls), 1)
        factory_options = factory.calls[0][1]
        self.assertEqual(factory_options["max_hands"], 2)
        self.assertEqual(factory_options["max_input_size"], 640)
        self.assertEqual(factory_options["min_detection_confidence"], 0.4)
        self.assertEqual(factory_options["min_presence_confidence"], 0.4)
        self.assertEqual(factory_options["min_tracking_confidence"], 0.35)
        self.assertEqual(len(tracker.track_calls), 1)
        self.assertTrue(capture.released)
        self.assertTrue(tracker.closed)
        self.assertTrue(cv2.destroyed)

    def test_escape_releases_camera_tracker_and_windows(self):
        _, capture, cv2, tracker, _ = self._run(key=27)

        self.assertEqual(len(tracker.track_calls), 1)
        self.assertTrue(capture.released)
        self.assertTrue(tracker.closed)
        self.assertTrue(cv2.destroyed)

    def test_frame_is_mirrored_by_default(self):
        _, _, cv2, _, _ = self._run()

        self.assertEqual(len(cv2.flip_calls), 1)
        self.assertEqual(cv2.flip_calls[0][1], 1)

    def test_no_mirror_configuration_skips_flip(self):
        config = replace(AppConfig(), mirror=False)

        with patch("main.swap_handedness", side_effect=lambda hands: hands) as swap:
            _, _, cv2, _, _ = self._run(config=config)

        self.assertEqual(cv2.flip_calls, [])
        swap.assert_called_once()

    def test_mirror_configuration_keeps_reported_handedness(self):
        with patch("main.swap_handedness", side_effect=lambda hands: hands) as swap:
            self._run(config=AppConfig(mirror=True))

        swap.assert_not_called()

    def test_requested_camera_resolution_is_applied(self):
        config = replace(AppConfig(), camera=2, width=1280, height=720)

        _, capture, cv2, _, _ = self._run(config=config)

        self.assertEqual(cv2.capture_args[0], 2)
        self.assertIn((cv2.CAP_PROP_FRAME_WIDTH, 1280), capture.set_calls)
        self.assertIn((cv2.CAP_PROP_FRAME_HEIGHT, 720), capture.set_calls)

    def test_native_runtime_reads_from_latest_frame_worker(self):
        capture = _Capture([(True, _frame())])
        cv2 = _CV2(capture, keys=[ord("q")])
        tracker = _Tracker()
        source = _LatestSource(capture)

        with patch("main._load_cv2", return_value=cv2), patch(
            "main.LatestFrameCapture", return_value=source
        ) as source_factory, patch("main.detect_frame_roi", return_value=None), patch(
            "main.apply_grayscale_roi", side_effect=lambda frame, *args, **kwargs: frame
        ):
            result = run_app(
                AppConfig(),
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(),
            )

        self.assertEqual(result, 0)
        source_factory.assert_called_once_with(capture)
        self.assertEqual(source.started, 1)
        self.assertEqual(source.closed, 1)
        self.assertTrue(capture.released)

    def test_frame_is_sent_through_roi_filter_without_landmark_drawing(self):
        frame = _frame()
        processed_frame = SimpleNamespace(shape=(480, 640, 3))
        capture = _Capture([(True, frame)])
        cv2 = _CV2(capture, keys=[ord("q")])
        tracker = _Tracker()
        roi = object()

        with patch("main.detect_frame_roi", return_value=roi) as detect, patch(
            "main.apply_grayscale_roi", return_value=processed_frame
        ) as apply_filter:
            run_app(
                AppConfig(mirror=False),
                cv2_module=cv2,
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(),
            )

        detect.assert_called_once_with([], 640, 480)
        apply_filter.assert_called_once_with(
            frame,
            roi,
            timestamp_s=10.0,
            cv2_module=cv2,
        )
        self.assertIs(cv2.shown[0][1], processed_frame)

    def test_draw_mode_sends_index_tip_to_persistent_canvas(self):
        frame = _frame()
        processed_frame = SimpleNamespace(shape=(480, 640, 3))
        capture = _Capture([(True, frame)])
        cv2 = _CV2(capture, keys=[ord("q")])
        tracker = _Tracker()
        interaction = InteractionUpdate(
            mode=AppMode.DRAW,
            countdown=None,
            color_index=2,
            index_point=NormalizedLandmark(0.25, 0.5),
            color_changed=False,
            reset_triggered=False,
        )
        controller = _Controller(interaction)
        canvas = _Canvas(processed_frame)

        with patch("main.GestureController", return_value=controller), patch(
            "main.DrawingCanvas", return_value=canvas
        ) as canvas_factory, patch("main.detect_frame_roi") as detect, patch(
            "main.apply_grayscale_roi"
        ) as apply_filter:
            run_app(
                AppConfig(mirror=True),
                cv2_module=cv2,
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(),
            )

        detect.assert_not_called()
        apply_filter.assert_not_called()
        canvas_factory.assert_called_once_with(cv2_module=cv2, thickness=5)
        self.assertEqual(
            canvas.add_calls,
            [((160, 240), DRAW_COLORS[2], frame.shape)],
        )
        self.assertEqual(canvas.composite_calls, [frame])
        self.assertIs(cv2.shown[0][1], processed_frame)

    def test_reset_event_clears_drawing_before_returning_to_frame_mode(self):
        frame = _frame()
        processed_frame = SimpleNamespace(shape=(480, 640, 3))
        capture = _Capture([(True, frame)])
        cv2 = _CV2(capture, keys=[ord("q")])
        tracker = _Tracker()
        interaction = InteractionUpdate(
            mode=AppMode.FRAME,
            countdown=None,
            color_index=0,
            index_point=None,
            color_changed=False,
            reset_triggered=True,
        )
        controller = _Controller(interaction)
        canvas = _Canvas(processed_frame)

        with patch("main.GestureController", return_value=controller), patch(
            "main.DrawingCanvas", return_value=canvas
        ), patch("main.detect_frame_roi", return_value=None), patch(
            "main.apply_grayscale_roi", return_value=processed_frame
        ):
            run_app(
                AppConfig(),
                cv2_module=cv2,
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(),
            )

        self.assertEqual(canvas.clear_calls, 1)
        self.assertEqual(canvas.break_calls, 1)
        self.assertEqual(canvas.composite_calls, [])
        self.assertIs(cv2.shown[0][1], processed_frame)

    def test_failed_frame_read_still_cleans_up_every_resource(self):
        capture = _Capture([(False, None)])
        cv2 = _CV2(capture)
        tracker = _Tracker()

        with self.assertRaisesRegex(RuntimeError, "Frame kamera gagal dibaca"):
            run_app(
                AppConfig(),
                cv2_module=cv2,
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(),
            )

        self.assertTrue(capture.released)
        self.assertTrue(tracker.closed)
        self.assertTrue(cv2.destroyed)
        self.assertEqual(tracker.track_calls, [])

    def test_video_timestamps_remain_strictly_monotonic(self):
        capture = _Capture([(True, _frame()), (True, _frame())])
        cv2 = _CV2(capture, keys=[-1, ord("q")])
        tracker = _Tracker()

        with patch("main.detect_frame_roi", return_value=None), patch(
            "main.apply_grayscale_roi", side_effect=lambda frame, *args, **kwargs: frame
        ):
            run_app(
                AppConfig(),
                cv2_module=cv2,
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(start=10.0, step=0.0),
            )

        timestamps = [timestamp for _, timestamp in tracker.track_calls]
        self.assertEqual(timestamps, [10_000, 10_001])

    def test_tracking_exception_propagates_after_cleanup(self):
        expected = ValueError("tracking failed")
        capture = _Capture([(True, _frame())])
        cv2 = _CV2(capture, keys=[ord("q")])
        tracker = _Tracker(error=expected)

        with self.assertRaisesRegex(ValueError, "tracking failed"):
            run_app(
                AppConfig(),
                cv2_module=cv2,
                tracker_factory=_TrackerFactory(tracker),
                clock=_Clock(),
            )

        self.assertTrue(capture.released)
        self.assertTrue(tracker.closed)
        self.assertTrue(cv2.destroyed)

    def test_tracker_initialization_failure_still_releases_camera(self):
        capture = _Capture([(True, _frame())])
        cv2 = _CV2(capture)

        def failing_factory(*args, **kwargs):
            del args, kwargs
            raise RuntimeError("tracker init failed")

        with self.assertRaisesRegex(RuntimeError, "tracker init failed"):
            run_app(
                AppConfig(),
                cv2_module=cv2,
                tracker_factory=failing_factory,
                clock=_Clock(),
            )

        self.assertTrue(capture.released)
        self.assertTrue(cv2.destroyed)


class TemporalROITests(unittest.TestCase):
    def test_short_detector_miss_keeps_last_roi(self):
        memory = TemporalROI(dropout_grace_s=0.14)
        roi = object()

        self.assertIs(memory.update(roi, 1.0), roi)
        self.assertIs(memory.update(None, 1.1), roi)

    def test_expired_detector_miss_clears_last_roi(self):
        memory = TemporalROI(dropout_grace_s=0.14)
        roi = object()

        memory.update(roi, 1.0)

        self.assertIsNone(memory.update(None, 1.15))
        self.assertIsNone(memory.update(None, 1.16))

    def test_clear_drops_retained_roi_immediately(self):
        memory = TemporalROI(dropout_grace_s=0.14)
        memory.update(object(), 1.0)

        memory.clear()

        self.assertIsNone(memory.update(None, 1.01))


class StatusOverlayTests(unittest.TestCase):
    def test_frame_mode_without_countdown_has_no_status_text_or_panel(self):
        frame = np.full((240, 320, 3), 128, dtype=np.uint8)
        update = InteractionUpdate(
            mode=AppMode.FRAME,
            countdown=None,
            color_index=0,
            index_point=None,
            color_changed=False,
            reset_triggered=False,
        )

        output = draw_status_overlay(frame, update, cv2=cv2)

        self.assertIsNot(output, frame)
        self.assertTrue(np.array_equal(output, frame))

    def test_countdown_is_only_a_small_centered_number_without_background(self):
        frame = np.full((240, 320, 3), 128, dtype=np.uint8)
        original = frame.copy()
        update = InteractionUpdate(
            mode=AppMode.FRAME,
            countdown=3,
            color_index=0,
            index_point=None,
            color_changed=False,
            reset_triggered=False,
        )

        output = draw_status_overlay(frame, update, cv2=cv2)

        self.assertIsNot(output, frame)
        self.assertTrue(np.array_equal(frame, original))
        changed = np.any(output != original, axis=2)
        changed_y, changed_x = np.where(changed)
        self.assertGreater(len(changed_x), 0)
        self.assertLessEqual(int(changed_x.max() - changed_x.min()), 32)
        self.assertLessEqual(int(changed_y.max() - changed_y.min()), 34)
        self.assertTrue(np.array_equal(output[120, 205], original[120, 205]))
        self.assertTrue(np.array_equal(output[20:72, 14:140], original[20:72, 14:140]))

    def test_draw_mode_without_countdown_has_no_overlay(self):
        frame = np.zeros((120, 320, 3), dtype=np.uint8)
        update = InteractionUpdate(
            mode=AppMode.DRAW,
            countdown=None,
            color_index=3,
            index_point=None,
            color_changed=True,
            reset_triggered=False,
        )

        output = draw_status_overlay(frame, update, cv2=cv2)

        self.assertTrue(np.array_equal(output, frame))


class CommandLineTests(unittest.TestCase):
    def test_all_documented_options_are_mapped_to_configuration(self):
        args = build_parser().parse_args(
            [
                "--camera",
                "2",
                "--width",
                "1280",
                "--height",
                "720",
                "--max-hands",
                "3",
                "--no-mirror",
            ]
        )

        config = config_from_args(args)

        self.assertEqual(config.camera, 2)
        self.assertEqual(config.width, 1280)
        self.assertEqual(config.height, 720)
        self.assertEqual(config.max_hands, 3)
        self.assertFalse(config.mirror)

    def test_max_hands_rejects_value_that_disables_two_hand_gestures(self):
        with self.assertRaises(SystemExit):
            build_parser().parse_args(["--max-hands", "1"])


if __name__ == "__main__":
    unittest.main()
