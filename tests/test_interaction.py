from __future__ import annotations

import unittest
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import cv2
import numpy as np

from hand_tracker import NormalizedLandmark, TrackedHand
from interaction import AppMode, DrawingCanvas, GestureController


def _tracked_hand(index_point: tuple[float, float] = (0.4, 0.3)) -> TrackedHand:
    landmarks = [NormalizedLandmark(0.5, 0.5) for _ in range(21)]
    landmarks[8] = NormalizedLandmark(*index_point)
    return TrackedHand(tuple(landmarks), label="Left", score=0.99)


class GestureControllerTests(unittest.TestCase):
    def test_aspect_ratio_is_forwarded_to_both_gesture_helpers(self):
        controller = GestureController()

        with patch("interaction.count_open_palms", return_value=0) as count, patch(
            "interaction.find_index_only_hand", return_value=None
        ) as find_index:
            controller.update([], 0.0, aspect_ratio=16 / 9)

        count.assert_called_once_with((), aspect_ratio=16 / 9)
        find_index.assert_called_once_with((), aspect_ratio=16 / 9)

    def test_index_hold_counts_down_then_enters_draw_mode(self):
        controller = GestureController(color_count=3)
        hand = _tracked_hand((0.25, 0.75))

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            first = controller.update([hand], 10.0)
            second = controller.update([hand], 11.01)
            third = controller.update([hand], 12.01)
            activated = controller.update([hand], 13.0)

        self.assertEqual(first.countdown, 3)
        self.assertEqual(second.countdown, 2)
        self.assertEqual(third.countdown, 1)
        self.assertEqual(activated.mode, AppMode.DRAW)
        self.assertIsNone(activated.countdown)
        self.assertEqual(activated.index_point, hand.landmarks[8])

    def test_brief_index_dropout_does_not_restart_countdown(self):
        controller = GestureController(activation_hold_s=1.0, dropout_grace_s=0.18)
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand",
            side_effect=[hand, hand, None, hand, hand],
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.4)
            dropout = controller.update([], 0.5)
            controller.update([hand], 0.55)
            activated = controller.update([hand], 1.0)

        self.assertEqual(dropout.countdown, 1)
        self.assertEqual(activated.mode, AppMode.DRAW)

    def test_long_index_dropout_restarts_activation_hold(self):
        controller = GestureController(activation_hold_s=1.0, dropout_grace_s=0.18)
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", side_effect=[hand, None, None, hand]
        ):
            controller.update([hand], 0.0)
            controller.update([], 0.1)
            expired = controller.update([], 0.3)
            restarted = controller.update([hand], 0.4)

        self.assertIsNone(expired.countdown)
        self.assertEqual(restarted.mode, AppMode.FRAME)
        self.assertEqual(restarted.countdown, 1)

    def test_one_open_palm_changes_color_once_until_release(self):
        controller = GestureController(
            activation_hold_s=0.1, color_hold_s=0.45, color_count=3
        )
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.1)

        with patch("interaction.find_index_only_hand", return_value=None), patch(
            "interaction.count_open_palms", return_value=1
        ):
            controller.update([hand], 0.2)
            changed = controller.update([hand], 0.66)
            still_held = controller.update([hand], 1.2)

        self.assertTrue(changed.color_changed)
        self.assertEqual(changed.color_index, 1)
        self.assertFalse(still_held.color_changed)
        self.assertEqual(still_held.color_index, 1)

        with patch("interaction.find_index_only_hand", return_value=None), patch(
            "interaction.count_open_palms", side_effect=[0, 1, 1]
        ):
            controller.update([], 1.3)
            controller.update([hand], 1.4)
            changed_again = controller.update([hand], 1.86)

        self.assertTrue(changed_again.color_changed)
        self.assertEqual(changed_again.color_index, 2)

    def test_brief_one_palm_dropout_preserves_color_hold(self):
        controller = GestureController(
            activation_hold_s=0.1,
            color_hold_s=0.45,
            dropout_grace_s=0.18,
        )
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.1)

        with patch("interaction.find_index_only_hand", return_value=None), patch(
            "interaction.count_open_palms", side_effect=[1, 1, 0, 1]
        ):
            controller.update([hand], 0.2)
            almost_ready = controller.update([hand], 0.63)
            dropout = controller.update([], 0.64)
            changed = controller.update([hand], 0.66)

        self.assertFalse(almost_ready.color_changed)
        self.assertFalse(dropout.color_changed)
        self.assertTrue(changed.color_changed)
        self.assertEqual(changed.color_index, 1)

    def test_color_latch_needs_release_longer_than_grace_to_rearm(self):
        controller = GestureController(
            activation_hold_s=0.1,
            color_hold_s=0.2,
            dropout_grace_s=0.18,
        )
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.1)

        with patch("interaction.find_index_only_hand", return_value=None), patch(
            "interaction.count_open_palms",
            side_effect=[1, 1, 0, 1, 1, 0, 0, 1, 1],
        ):
            controller.update([hand], 0.2)
            first_change = controller.update([hand], 0.41)
            controller.update([], 0.42)
            controller.update([hand], 0.43)
            still_latched = controller.update([hand], 0.8)
            controller.update([], 0.81)
            controller.update([], 1.0)
            controller.update([hand], 1.01)
            second_change = controller.update([hand], 1.22)

        self.assertTrue(first_change.color_changed)
        self.assertFalse(still_latched.color_changed)
        self.assertTrue(second_change.color_changed)
        self.assertEqual(second_change.color_index, 2)

    def test_two_open_palms_have_precedence_and_reset_only_once(self):
        controller = GestureController(
            activation_hold_s=0.1,
            color_hold_s=0.2,
            reset_hold_s=0.65,
            color_count=3,
        )
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.1)

        with patch("interaction.count_open_palms", return_value=2), patch(
            "interaction.find_index_only_hand"
        ) as find_index:
            holding = controller.update([hand, hand], 0.2)
            reset = controller.update([hand, hand], 0.86)
            still_held = controller.update([hand, hand], 1.0)

        find_index.assert_not_called()
        self.assertEqual(holding.mode, AppMode.DRAW)
        self.assertFalse(holding.color_changed)
        self.assertEqual(reset.mode, AppMode.FRAME)
        self.assertTrue(reset.reset_triggered)
        self.assertFalse(reset.color_changed)
        self.assertFalse(still_held.reset_triggered)

    def test_ten_millisecond_reset_miss_keeps_candidate_and_suppresses_color(self):
        controller = GestureController(
            activation_hold_s=0.1,
            color_hold_s=0.2,
            reset_hold_s=0.65,
            dropout_grace_s=0.18,
        )
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.1)

        with patch(
            "interaction.count_open_palms", side_effect=[2, 2, 1, 2]
        ), patch("interaction.find_index_only_hand") as find_index:
            controller.update([hand, hand], 0.2)
            almost_ready = controller.update([hand, hand], 0.84)
            ten_ms_miss = controller.update([hand], 0.85)
            reset = controller.update([hand, hand], 0.86)

        find_index.assert_not_called()
        self.assertFalse(almost_ready.reset_triggered)
        self.assertFalse(ten_ms_miss.reset_triggered)
        self.assertFalse(ten_ms_miss.color_changed)
        self.assertEqual(ten_ms_miss.mode, AppMode.DRAW)
        self.assertTrue(reset.reset_triggered)
        self.assertEqual(reset.mode, AppMode.FRAME)

    def test_reset_latch_survives_brief_release_and_rearms_after_long_release(self):
        controller = GestureController(
            activation_hold_s=0.1,
            reset_hold_s=0.2,
            dropout_grace_s=0.18,
        )
        hand = _tracked_hand()

        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=hand
        ):
            controller.update([hand], 0.0)
            controller.update([hand], 0.1)

        with patch(
            "interaction.count_open_palms",
            side_effect=[2, 2, 0, 2, 2, 0, 0, 2, 2],
        ), patch("interaction.find_index_only_hand", return_value=None):
            controller.update([hand, hand], 0.2)
            first_reset = controller.update([hand, hand], 0.41)
            controller.update([], 0.42)
            controller.update([hand, hand], 0.43)
            still_latched = controller.update([hand, hand], 0.7)
            controller.update([], 0.71)
            controller.update([], 0.9)
            controller.update([hand, hand], 0.91)
            second_reset = controller.update([hand, hand], 1.12)

        self.assertTrue(first_reset.reset_triggered)
        self.assertFalse(still_latched.reset_triggered)
        self.assertTrue(second_reset.reset_triggered)

    def test_interaction_update_is_immutable(self):
        controller = GestureController()
        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=None
        ):
            update = controller.update([], 0.0)

        with self.assertRaises(FrozenInstanceError):
            update.mode = AppMode.DRAW  # type: ignore[misc]

    def test_non_monotonic_time_is_rejected(self):
        controller = GestureController()
        with patch("interaction.count_open_palms", return_value=0), patch(
            "interaction.find_index_only_hand", return_value=None
        ):
            controller.update([], 1.0)
            with self.assertRaisesRegex(ValueError, "tidak boleh mundur"):
                controller.update([], 0.9)


class DrawingCanvasTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((12, 16, 3), dtype=np.uint8)
        self.canvas = DrawingCanvas(
            cv2_module=cv2,
            numpy_module=np,
            thickness=1,
            max_jump_ratio=1.0,
        )

    def test_line_persists_across_multiple_composites(self):
        color = (20, 140, 250)
        self.canvas.add_point((2, 4), color, self.frame.shape)
        self.canvas.add_point((12, 4), color, self.frame.shape)

        first = self.canvas.composite(self.frame)
        second = self.canvas.composite(self.frame)

        self.assertTrue(np.array_equal(first[4, 7], np.array(color, dtype=np.uint8)))
        self.assertTrue(np.array_equal(second, first))
        self.assertFalse(np.any(self.frame))

    def test_break_stroke_prevents_a_bridge_between_points(self):
        color = (255, 100, 20)
        self.canvas.add_point((2, 5), color, self.frame.shape)
        self.canvas.break_stroke()
        self.canvas.add_point((12, 5), color, self.frame.shape)

        output = self.canvas.composite(self.frame)

        self.assertTrue(np.any(output[5, 2]))
        self.assertTrue(np.any(output[5, 12]))
        self.assertFalse(np.any(output[5, 7]))

    def test_clear_removes_lines_and_breaks_active_stroke(self):
        color = (0, 255, 0)
        self.canvas.add_point((2, 4), color, self.frame.shape)
        self.canvas.add_point((8, 4), color, self.frame.shape)
        self.canvas.clear()
        self.canvas.add_point((12, 4), color, self.frame.shape)

        output = self.canvas.composite(self.frame)

        self.assertFalse(np.any(output[4, 7]))
        self.assertTrue(np.any(output[4, 12]))

    def test_resize_clears_canvas_and_starts_a_new_stroke(self):
        self.canvas.add_point((2, 4), (0, 0, 255), self.frame.shape)
        self.assertTrue(np.any(self.canvas.composite(self.frame)))

        larger = np.zeros((24, 32, 3), dtype=np.uint8)
        resized_output = self.canvas.composite(larger)

        self.assertEqual(resized_output.shape, larger.shape)
        self.assertFalse(np.any(resized_output))

        self.canvas.add_point((28, 20), (255, 0, 0), larger.shape)
        new_output = self.canvas.composite(larger)
        self.assertTrue(np.any(new_output[20, 28]))
        self.assertFalse(np.any(new_output[10, 16]))

    def test_points_are_clamped_to_current_frame(self):
        color = (50, 100, 150)
        self.canvas.add_point((-20, 99), color, self.frame.shape)

        output = self.canvas.composite(self.frame)

        self.assertTrue(np.array_equal(output[11, 0], np.array(color, dtype=np.uint8)))

    def test_composite_without_lines_returns_an_independent_copy(self):
        self.frame[:, :] = (10, 20, 30)
        output = self.canvas.composite(self.frame)

        self.assertIsNot(output, self.frame)
        self.assertTrue(np.array_equal(output, self.frame))

    def test_implausible_point_jump_starts_a_new_stroke_without_bridge(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        canvas = DrawingCanvas(
            cv2_module=cv2,
            numpy_module=np,
            thickness=1,
            outline_width=0,
        )
        color = (40, 180, 240)
        canvas.add_point((10, 50), color, frame.shape)
        canvas.add_point((25, 50), color, frame.shape)
        canvas.add_point((90, 50), color, frame.shape)

        output = canvas.composite(frame)

        self.assertTrue(np.any(output[50, 18]))
        self.assertTrue(np.any(output[50, 90]))
        self.assertFalse(np.any(output[50, 60]))

    def test_configurable_jump_ratio_can_allow_a_long_continuous_stroke(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        canvas = DrawingCanvas(
            cv2_module=cv2,
            numpy_module=np,
            thickness=1,
            outline_width=0,
            max_jump_ratio=1.0,
        )
        canvas.add_point((10, 50), (255, 255, 255), frame.shape)
        canvas.add_point((90, 50), (255, 255, 255), frame.shape)

        output = canvas.composite(frame)

        self.assertTrue(np.any(output[50, 50]))

    def test_dark_outline_keeps_matching_line_color_visible(self):
        color = (50, 120, 220)
        frame = np.full((20, 24, 3), color, dtype=np.uint8)
        canvas = DrawingCanvas(
            cv2_module=cv2,
            numpy_module=np,
            thickness=3,
            outline_color=(18, 18, 18),
            outline_width=2,
            max_jump_ratio=1.0,
        )
        canvas.add_point((4, 10), color, frame.shape)
        canvas.add_point((19, 10), color, frame.shape)

        output = canvas.composite(frame)

        self.assertTrue(np.array_equal(output[10, 12], np.array(color)))
        self.assertLess(int(output[7, 12, 0]), int(frame[7, 12, 0]))


if __name__ == "__main__":
    unittest.main()
