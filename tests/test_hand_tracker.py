from __future__ import annotations

import unittest
from types import SimpleNamespace

from hand_tracker import (
    NormalizedLandmark,
    TrackedHand,
    fit_frame_for_inference,
    normalized_to_pixel,
    result_to_tracked_hands,
    swap_handedness,
)


def _landmarks(count: int = 21, *, x_offset: float = 0.0):
    """Build MediaPipe-shaped landmarks without importing MediaPipe."""

    return [
        SimpleNamespace(
            x=min(0.95, 0.1 + x_offset + (index % 5) * 0.1),
            y=min(0.95, 0.1 + (index // 5) * 0.15),
            z=-index / 100.0,
        )
        for index in range(count)
    ]


def _category(label: str, confidence: float):
    return SimpleNamespace(category_name=label, score=confidence)


def _result(hand_landmarks=(), handedness=()):
    return SimpleNamespace(
        hand_landmarks=list(hand_landmarks),
        handedness=list(handedness),
    )


def _confidence(hand: TrackedHand) -> float:
    """Permit either conventional public name for the handedness score."""

    if hasattr(hand, "confidence"):
        return hand.confidence
    return hand.score


class CoordinateTests(unittest.TestCase):
    def test_normalized_coordinate_is_converted_to_pixel(self):
        point = NormalizedLandmark(x=0.5, y=0.25, z=-0.1)

        self.assertEqual(normalized_to_pixel(point, 640, 480), (320, 120))

    def test_coordinate_is_clamped_to_image_bounds(self):
        point = NormalizedLandmark(x=1.4, y=-0.25, z=0.0)

        self.assertEqual(normalized_to_pixel(point, 640, 480), (639, 0))

    def test_exact_upper_edge_stays_inside_image(self):
        point = NormalizedLandmark(x=1.0, y=1.0, z=0.0)

        self.assertEqual(normalized_to_pixel(point, 10, 8), (9, 7))


class InferenceFrameTests(unittest.TestCase):
    def test_large_frame_is_downscaled_without_changing_aspect_ratio(self):
        frame = SimpleNamespace(shape=(720, 1280, 3))

        class FakeCV2:
            INTER_AREA = 3

            def __init__(self):
                self.calls = []

            def resize(self, source, size, *, interpolation):
                self.calls.append((source, size, interpolation))
                return SimpleNamespace(shape=(size[1], size[0], 3))

        cv2 = FakeCV2()
        resized = fit_frame_for_inference(frame, 640, cv2_module=cv2)

        self.assertEqual(resized.shape, (360, 640, 3))
        self.assertEqual(cv2.calls, [(frame, (640, 360), cv2.INTER_AREA)])

    def test_small_frame_is_reused_without_copy_or_resize(self):
        frame = SimpleNamespace(shape=(480, 640, 3))

        class FakeCV2:
            def resize(self, *args, **kwargs):
                raise AssertionError("resize tidak boleh dipanggil")

        self.assertIs(
            fit_frame_for_inference(frame, 640, cv2_module=FakeCV2()),
            frame,
        )


class ResultConversionTests(unittest.TestCase):
    def test_result_with_no_hands_becomes_empty_list(self):
        self.assertEqual(result_to_tracked_hands(_result()), [])

    def test_one_hand_preserves_landmarks_label_and_confidence(self):
        converted = result_to_tracked_hands(
            _result([_landmarks()], [[_category("Left", 0.91)]])
        )

        self.assertEqual(len(converted), 1)
        self.assertIsInstance(converted[0], TrackedHand)
        self.assertEqual(len(converted[0].landmarks), 21)
        self.assertIsInstance(converted[0].landmarks[0], NormalizedLandmark)
        self.assertEqual(converted[0].label, "Left")
        self.assertAlmostEqual(_confidence(converted[0]), 0.91)
        self.assertAlmostEqual(converted[0].landmarks[3].z, -0.03)

    def test_two_hands_preserve_result_order(self):
        converted = result_to_tracked_hands(
            _result(
                [_landmarks(x_offset=0.0), _landmarks(x_offset=0.2)],
                [[_category("Right", 0.88)], [_category("Left", 0.77)]],
            )
        )

        self.assertEqual([hand.label for hand in converted], ["Right", "Left"])
        self.assertAlmostEqual(_confidence(converted[0]), 0.88)
        self.assertAlmostEqual(_confidence(converted[1]), 0.77)

    def test_missing_handedness_uses_safe_fallback(self):
        converted = result_to_tracked_hands(_result([_landmarks()], []))

        self.assertEqual(len(converted), 1)
        self.assertEqual(converted[0].label, "Unknown")
        self.assertEqual(_confidence(converted[0]), 0.0)

    def test_empty_category_list_uses_safe_fallback(self):
        converted = result_to_tracked_hands(_result([_landmarks()], [[]]))

        self.assertEqual(converted[0].label, "Unknown")
        self.assertEqual(_confidence(converted[0]), 0.0)

    def test_malformed_landmarks_do_not_shift_roi_indices(self):
        malformed = _landmarks()
        malformed[7] = SimpleNamespace(y=0.2, z=0.0)

        converted = result_to_tracked_hands(
            _result([malformed], [[_category("Left", 0.9)]])
        )

        self.assertEqual(converted, [])

    def test_handedness_can_be_swapped_for_unmirrored_input(self):
        converted = result_to_tracked_hands(
            _result(
                [_landmarks(), _landmarks(x_offset=0.2), _landmarks()],
                [
                    [_category("Left", 0.9)],
                    [_category("Right", 0.8)],
                    [_category("Unknown", 0.0)],
                ],
            )
        )

        swapped = swap_handedness(converted)

        self.assertEqual([hand.label for hand in swapped], ["Right", "Left", "Unknown"])
        self.assertEqual([hand.score for hand in swapped], [0.9, 0.8, 0.0])

if __name__ == "__main__":
    unittest.main()
