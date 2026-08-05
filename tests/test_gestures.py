from __future__ import annotations

import math
import unittest
from dataclasses import replace

from gestures import (
    count_extended_fingers,
    count_open_palms,
    find_index_only_hand,
    finger_states,
    is_index_only_gesture,
    is_open_palm,
)
from hand_tracker import NormalizedLandmark, TrackedHand


_FINGER_CHAINS = (
    (5, 6, 7, 8),
    (9, 10, 11, 12),
    (13, 14, 15, 16),
    (17, 18, 19, 20),
)


def _synthetic_hand(
    states: tuple[bool, bool, bool, bool, bool],
    *,
    angle_degrees: float = 0.0,
    scale: float = 0.55,
    center: tuple[float, float] = (0.5, 0.55),
    label: str = "Right",
) -> TrackedHand:
    """Build an articulated pose, then rotate/scale the entire hand."""

    thumb, *finger_states_requested = states
    points: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)] * 21
    points[0] = (0.0, 0.30, 0.0)

    if thumb:
        points[1:5] = [
            (-0.07, 0.18, 0.0),
            (-0.16, 0.11, 0.0),
            (-0.25, 0.04, 0.0),
            (-0.36, -0.01, 0.0),
        ]
    else:
        points[1:5] = [
            (-0.07, 0.18, 0.0),
            (-0.15, 0.12, 0.0),
            (-0.08, 0.09, 0.0),
            (-0.01, 0.14, 0.0),
        ]

    finger_x = (-0.12, -0.04, 0.05, 0.14)
    finger_mcp_y = (0.00, -0.02, -0.01, 0.02)
    extended_lengths = (
        (0.18, 0.31, 0.43),
        (0.20, 0.36, 0.50),
        (0.18, 0.32, 0.44),
        (0.16, 0.27, 0.37),
    )

    for finger_index, (mcp, pip, dip, tip) in enumerate(_FINGER_CHAINS):
        x = finger_x[finger_index]
        y = finger_mcp_y[finger_index]
        points[mcp] = (x, y, 0.0)
        if finger_states_requested[finger_index]:
            pip_length, dip_length, tip_length = extended_lengths[finger_index]
            points[pip] = (x, y - pip_length, 0.0)
            points[dip] = (x, y - dip_length, 0.0)
            points[tip] = (x, y - tip_length, 0.0)
        else:
            # Curl back towards the palm.  Both joint angles and the direct /
            # articulated path ratio differ strongly from an extended finger.
            points[pip] = (x, y - 0.13, 0.0)
            points[dip] = (x + 0.08, y - 0.07, 0.015)
            points[tip] = (x + 0.02, y + 0.02, 0.03)

    radians = math.radians(angle_degrees)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    landmarks = tuple(
        NormalizedLandmark(
            x=center[0] + scale * (x * cosine - y * sine),
            y=center[1] + scale * (x * sine + y * cosine),
            z=scale * z,
        )
        for x, y, z in points
    )
    return TrackedHand(landmarks=landmarks, label=label, score=0.95)


def _physical_space_hand(
    states: tuple[bool, bool, bool, bool, bool],
    *,
    angle_degrees: float,
    aspect_ratio: float,
    bend_index: bool = False,
) -> TrackedHand:
    """Rotate in physical space, then normalize through a camera aspect ratio."""

    square_hand = _synthetic_hand(states, center=(0.5, 0.5))
    physical_points = list(square_hand.landmarks)
    if bend_index:
        # A modest, still-extended bend exposes the angle distortion that an
        # uncorrected normalized x axis introduces at landscape ratios.
        physical_points[7] = replace(
            physical_points[7], x=physical_points[7].x + 0.01
        )
        physical_points[8] = replace(
            physical_points[8], x=physical_points[8].x + 0.06
        )

    radians = math.radians(angle_degrees)
    cosine = math.cos(radians)
    sine = math.sin(radians)
    normalized = []
    for point in physical_points:
        offset_x = point.x - 0.5
        offset_y = point.y - 0.5
        rotated_x = offset_x * cosine - offset_y * sine
        rotated_y = offset_x * sine + offset_y * cosine
        normalized.append(
            NormalizedLandmark(
                x=0.5 + rotated_x / aspect_ratio,
                y=0.5 + rotated_y,
                z=point.z / aspect_ratio,
            )
        )
    return replace(square_hand, landmarks=tuple(normalized))


class FingerStateTests(unittest.TestCase):
    def test_open_palm_reports_all_five_fingers(self):
        hand = _synthetic_hand((True, True, True, True, True))

        self.assertEqual(finger_states(hand), (True, True, True, True, True))
        self.assertEqual(count_extended_fingers(hand), 5)
        self.assertTrue(is_open_palm(hand))

    def test_index_only_rejects_folded_thumb_and_other_fingers(self):
        hand = _synthetic_hand((False, True, False, False, False))

        self.assertEqual(finger_states(hand), (False, True, False, False, False))
        self.assertEqual(count_extended_fingers(hand), 1)
        self.assertTrue(is_index_only_gesture(hand))
        self.assertFalse(is_open_palm(hand))

    def test_arbitrary_combination_preserves_public_finger_order(self):
        requested = (True, False, True, False, True)

        self.assertEqual(finger_states(_synthetic_hand(requested)), requested)
        self.assertEqual(count_extended_fingers(_synthetic_hand(requested)), 3)

    def test_classification_is_rotation_translation_and_scale_tolerant(self):
        states = (False, True, False, False, False)

        for angle, scale, center in (
            (90.0, 0.35, (0.4, 0.4)),
            (-137.0, 0.7, (0.55, 0.45)),
            (179.0, 0.5, (0.5, 0.5)),
        ):
            with self.subTest(angle=angle, scale=scale):
                hand = _synthetic_hand(
                    states, angle_degrees=angle, scale=scale, center=center
                )
                self.assertEqual(finger_states(hand), states)
                self.assertTrue(is_index_only_gesture(hand))

    def test_open_palm_remains_open_when_rotated(self):
        for angle in (45.0, 90.0, 180.0, 271.0):
            with self.subTest(angle=angle):
                self.assertTrue(
                    is_open_palm(
                        _synthetic_hand(
                            (True, True, True, True, True), angle_degrees=angle
                        )
                    )
                )

    def test_open_palm_uses_physical_geometry_at_landscape_aspect_ratios(self):
        expected = (True, True, True, True, True)

        for aspect_ratio in (4.0 / 3.0, 16.0 / 9.0):
            for angle in range(0, 360, 15):
                with self.subTest(aspect_ratio=aspect_ratio, angle=angle):
                    hand = _physical_space_hand(
                        expected,
                        angle_degrees=float(angle),
                        aspect_ratio=aspect_ratio,
                    )
                    self.assertEqual(
                        finger_states(hand, aspect_ratio=aspect_ratio), expected
                    )
                    self.assertTrue(is_open_palm(hand, aspect_ratio=aspect_ratio))
                    self.assertEqual(
                        count_extended_fingers(hand, aspect_ratio=aspect_ratio), 5
                    )
                    self.assertEqual(
                        count_open_palms([hand], aspect_ratio=aspect_ratio), 1
                    )

    def test_index_only_uses_physical_geometry_at_landscape_aspect_ratios(self):
        expected = (False, True, False, False, False)

        for aspect_ratio in (4.0 / 3.0, 16.0 / 9.0):
            for angle in range(0, 360, 15):
                with self.subTest(aspect_ratio=aspect_ratio, angle=angle):
                    hand = _physical_space_hand(
                        expected,
                        angle_degrees=float(angle),
                        aspect_ratio=aspect_ratio,
                        bend_index=True,
                    )
                    self.assertEqual(
                        finger_states(hand, aspect_ratio=aspect_ratio), expected
                    )
                    self.assertTrue(
                        is_index_only_gesture(hand, aspect_ratio=aspect_ratio)
                    )
                    self.assertEqual(
                        count_extended_fingers(hand, aspect_ratio=aspect_ratio), 1
                    )
                    self.assertIs(
                        find_index_only_hand([hand], aspect_ratio=aspect_ratio), hand
                    )

    def test_partial_and_non_finite_hands_fail_conservatively(self):
        valid = _synthetic_hand((True, True, True, True, True))
        partial = replace(valid, landmarks=valid.landmarks[:-1])
        nan_points = list(valid.landmarks)
        nan_points[8] = replace(nan_points[8], x=float("nan"))
        infinite_depth = list(valid.landmarks)
        infinite_depth[4] = replace(infinite_depth[4], z=float("inf"))

        for hand in (
            partial,
            replace(valid, landmarks=tuple(nan_points)),
            replace(valid, landmarks=tuple(infinite_depth)),
        ):
            with self.subTest(point_count=len(hand.landmarks)):
                self.assertEqual(finger_states(hand), (False,) * 5)
                self.assertEqual(count_extended_fingers(hand), 0)
                self.assertFalse(is_index_only_gesture(hand))
                self.assertFalse(is_open_palm(hand))

    def test_degenerate_zero_size_hand_fails_conservatively(self):
        point = NormalizedLandmark(0.5, 0.5, 0.0)
        hand = TrackedHand((point,) * 21)

        self.assertEqual(finger_states(hand), (False,) * 5)

    def test_every_public_helper_rejects_invalid_aspect_ratio(self):
        hand = _synthetic_hand((True, True, True, True, True))
        calls = (
            lambda ratio: finger_states(hand, aspect_ratio=ratio),
            lambda ratio: count_extended_fingers(hand, aspect_ratio=ratio),
            lambda ratio: is_index_only_gesture(hand, aspect_ratio=ratio),
            lambda ratio: is_open_palm(hand, aspect_ratio=ratio),
            lambda ratio: find_index_only_hand([], aspect_ratio=ratio),
            lambda ratio: count_open_palms([], aspect_ratio=ratio),
        )

        for ratio in (0.0, -1.0, float("nan"), float("inf")):
            for call in calls:
                with self.subTest(aspect_ratio=ratio, helper=call):
                    with self.assertRaisesRegex(ValueError, "aspect_ratio"):
                        call(ratio)


class CollectionHelperTests(unittest.TestCase):
    def test_find_index_only_hand_returns_unique_matching_hand(self):
        open_hand = _synthetic_hand((True,) * 5, label="Left")
        pointing = _synthetic_hand(
            (False, True, False, False, False), label="Right"
        )

        self.assertIs(find_index_only_hand([open_hand, pointing]), pointing)
        self.assertIsNone(find_index_only_hand([open_hand]))

    def test_two_index_only_hands_are_ambiguous(self):
        first = _synthetic_hand((False, True, False, False, False), label="Left")
        second = _synthetic_hand((False, True, False, False, False), label="Right")

        self.assertIsNone(find_index_only_hand([first, second]))

    def test_count_open_palms_ignores_other_gestures_and_malformed_hands(self):
        open_left = _synthetic_hand((True,) * 5, label="Left")
        open_right = _synthetic_hand(
            (True,) * 5, angle_degrees=123.0, label="Right"
        )
        pointing = _synthetic_hand((False, True, False, False, False))
        malformed = replace(open_left, landmarks=open_left.landmarks[:10])

        self.assertEqual(
            count_open_palms([open_left, pointing, malformed, open_right]), 2
        )


if __name__ == "__main__":
    unittest.main()
