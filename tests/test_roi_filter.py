from __future__ import annotations

import unittest

import cv2
import numpy as np

from hand_tracker import NormalizedLandmark, TrackedHand
from roi_filter import (
    PixelROI,
    apply_grayscale_roi,
    detect_frame_roi,
    is_l_gesture,
    scanner_y,
)


def _transform_point(
    point: tuple[float, float],
    *,
    center: tuple[float, float],
    scale: float,
    rotate_180: bool,
    aspect_ratio: float = 1.0,
) -> NormalizedLandmark:
    direction = -1.0 if rotate_180 else 1.0
    return NormalizedLandmark(
        x=center[0] + point[0] * scale * direction / aspect_ratio,
        y=center[1] + point[1] * scale * direction,
    )


def _l_hand(
    label: str,
    *,
    center: tuple[float, float],
    rotate_180: bool = False,
    aspect_ratio: float = 1.0,
) -> TrackedHand:
    points = [(0.0, 0.1)] * 21
    points[0] = (0.0, 0.1)
    points[2] = (-0.1, 0.05)
    points[3] = (-0.3, 0.05)
    points[4] = (-0.5, 0.05)
    points[5] = (0.0, 0.0)
    points[6] = (0.0, -0.2)
    points[7] = (0.0, -0.35)
    points[8] = (0.0, -0.5)

    # The remaining three fingers bend back toward the palm.
    points[9], points[10], points[11], points[12] = (
        (0.06, 0.0),
        (0.06, -0.16),
        (0.06, -0.04),
        (0.06, 0.12),
    )
    points[13], points[14], points[15], points[16] = (
        (0.13, 0.02),
        (0.13, -0.13),
        (0.13, 0.0),
        (0.13, 0.14),
    )
    points[17], points[18], points[19], points[20] = (
        (0.20, 0.05),
        (0.20, -0.09),
        (0.20, 0.03),
        (0.20, 0.17),
    )
    landmarks = tuple(
        _transform_point(
            point,
            center=center,
            scale=0.3,
            rotate_180=rotate_180,
            aspect_ratio=aspect_ratio,
        )
        for point in points
    )
    return TrackedHand(landmarks=landmarks, label=label, score=0.95)


class GestureDetectionTests(unittest.TestCase):
    def test_thumb_and_index_form_l_gesture(self):
        self.assertTrue(is_l_gesture(_l_hand("Left", center=(0.4, 0.5))))

    def test_two_opposing_l_hands_create_roi_from_four_fingertips(self):
        hands = [
            _l_hand("Left", center=(0.4, 0.5), aspect_ratio=2.0),
            _l_hand(
                "Right",
                center=(0.6, 0.5),
                rotate_180=True,
                aspect_ratio=2.0,
            ),
        ]

        roi = detect_frame_roi(hands, 200, 100, minimum_size=10)

        self.assertEqual(roi, PixelROI(left=65, top=35, right=135, bottom=65))

    def test_extra_non_l_hand_does_not_disable_valid_frame_pair(self):
        hands = [
            _l_hand("Left", center=(0.4, 0.5), aspect_ratio=2.0),
            _l_hand(
                "Right",
                center=(0.6, 0.5),
                rotate_180=True,
                aspect_ratio=2.0,
            ),
            TrackedHand(
                tuple(NormalizedLandmark(0.5, 0.5) for _ in range(21)),
                label="Unknown",
                score=0.4,
            ),
        ]

        roi = detect_frame_roi(hands, 200, 100, minimum_size=10)

        self.assertEqual(roi, PixelROI(left=65, top=35, right=135, bottom=65))

    def test_roi_requires_exactly_two_hands(self):
        hand = _l_hand("Left", center=(0.4, 0.5))

        self.assertIsNone(detect_frame_roi([hand], 640, 480))

    def test_open_palm_is_not_accepted_as_l_gesture(self):
        hand = _l_hand("Left", center=(0.4, 0.5))
        landmarks = list(hand.landmarks)
        # Straighten two of the fingers that should be folded.
        for mcp, pip, tip in ((9, 10, 12), (13, 14, 16)):
            x = landmarks[mcp].x
            landmarks[pip] = NormalizedLandmark(x, landmarks[mcp].y - 0.05)
            landmarks[tip] = NormalizedLandmark(x, landmarks[mcp].y - 0.12)
        open_hand = TrackedHand(tuple(landmarks), label="Left", score=0.95)

        self.assertFalse(is_l_gesture(open_hand))


class GrayscaleMaskTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((6, 8, 3), dtype=np.uint8)
        self.frame[:, :] = (10, 60, 200)

    def test_inside_is_grayscale_and_outside_stays_colored(self):
        original = self.frame.copy()
        roi = PixelROI(left=2, top=1, right=6, bottom=5)

        output = apply_grayscale_roi(self.frame, roi, cv2_module=cv2, numpy_module=np)

        self.assertTrue(np.array_equal(output[0, 0], original[0, 0]))
        self.assertTrue(np.array_equal(output[5, 7], original[5, 7]))
        inside = output[1:5, 2:6]
        self.assertTrue(np.array_equal(inside[..., 0], inside[..., 1]))
        self.assertTrue(np.array_equal(inside[..., 1], inside[..., 2]))
        self.assertFalse(np.array_equal(inside, original[1:5, 2:6]))
        self.assertTrue(np.array_equal(self.frame, original))

    def test_white_frame_is_drawn_only_at_roi_corners(self):
        frame = np.zeros((20, 24, 3), dtype=np.uint8)
        frame[:, :] = (10, 60, 200)
        roi = PixelROI(left=4, top=3, right=20, bottom=17)

        output = apply_grayscale_roi(
            frame,
            roi,
            cv2_module=cv2,
            numpy_module=np,
            border_thickness=1,
            corner_length=4,
        )

        expected_white = np.array([255, 255, 255], dtype=np.uint8)
        for y, x in (
            (3, 4),
            (3, 7),
            (6, 4),
            (3, 16),
            (3, 19),
            (6, 19),
            (16, 4),
            (16, 7),
            (13, 4),
            (16, 16),
            (16, 19),
            (13, 19),
        ):
            self.assertTrue(np.array_equal(output[y, x], expected_white))

        # The center of every side stays open instead of forming a full box.
        for y, x in ((3, 11), (16, 11), (9, 4), (9, 19)):
            self.assertFalse(np.array_equal(output[y, x], expected_white))
            self.assertEqual(int(output[y, x, 0]), int(output[y, x, 1]))
            self.assertEqual(int(output[y, x, 1]), int(output[y, x, 2]))

        self.assertTrue(np.array_equal(output[0, 0], frame[0, 0]))

    def test_scanner_position_bounces_top_to_bottom_to_top(self):
        roi = PixelROI(left=4, top=3, right=20, bottom=17)

        top = scanner_y(roi, 0.0, period_s=2.0)
        bottom = scanner_y(roi, 1.0, period_s=2.0)

        self.assertEqual(top, 4)
        self.assertEqual(bottom, 15)
        self.assertEqual(scanner_y(roi, 2.0, period_s=2.0), top)

    def test_scanner_is_drawn_on_deterministic_row_only_when_timestamp_exists(self):
        frame = np.zeros((20, 24, 3), dtype=np.uint8)
        frame[:, :] = (10, 60, 200)
        roi = PixelROI(left=4, top=3, right=20, bottom=17)

        without_scanner = apply_grayscale_roi(
            frame,
            roi,
            cv2_module=cv2,
            numpy_module=np,
            border_thickness=0,
        )
        at_top = apply_grayscale_roi(
            frame,
            roi,
            cv2_module=cv2,
            numpy_module=np,
            border_thickness=0,
            timestamp_s=0.0,
            scanner_period_s=2.0,
        )
        at_bottom = apply_grayscale_roi(
            frame,
            roi,
            cv2_module=cv2,
            numpy_module=np,
            border_thickness=0,
            timestamp_s=1.0,
            scanner_period_s=2.0,
        )

        x = 12
        top_y = scanner_y(roi, 0.0, period_s=2.0)
        bottom_y = scanner_y(roi, 1.0, period_s=2.0)
        self.assertFalse(np.array_equal(at_top[top_y, x], without_scanner[top_y, x]))
        self.assertGreater(
            int(at_top[top_y, x].mean()), int(without_scanner[top_y, x].mean())
        )
        self.assertLess(
            int(at_top[top_y + 1, x].mean()),
            int(without_scanner[top_y + 1, x].mean()),
        )
        self.assertTrue(np.array_equal(at_top[bottom_y, x], without_scanner[bottom_y, x]))
        self.assertFalse(
            np.array_equal(at_bottom[bottom_y, x], without_scanner[bottom_y, x])
        )
        self.assertTrue(np.array_equal(at_bottom[top_y, x], without_scanner[top_y, x]))

    def test_none_roi_returns_unchanged_copy(self):
        output = apply_grayscale_roi(
            self.frame, None, cv2_module=cv2, numpy_module=np
        )

        self.assertIsNot(output, self.frame)
        self.assertTrue(np.array_equal(output, self.frame))

    def test_roi_is_clipped_to_frame_bounds(self):
        output = apply_grayscale_roi(
            self.frame,
            PixelROI(left=-10, top=-10, right=3, bottom=3),
            cv2_module=cv2,
            numpy_module=np,
        )

        self.assertEqual(output.shape, self.frame.shape)
        self.assertEqual(output.dtype, self.frame.dtype)
        self.assertEqual(int(output[0, 0, 0]), int(output[0, 0, 1]))
        self.assertTrue(np.array_equal(output[5, 7], self.frame[5, 7]))


if __name__ == "__main__":
    unittest.main()
