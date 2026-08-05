"""Orientation-tolerant hand gesture classification from 21 landmarks.

The functions in this module deliberately operate on the project's value
objects instead of MediaPipe classes.  They can therefore be unit-tested and
reused without importing the MediaPipe runtime.
"""

from __future__ import annotations

from math import acos, isfinite, sqrt
from typing import Iterable, Sequence

from hand_tracker import NormalizedLandmark, TrackedHand


WRIST = 0

THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4

INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8

MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12

RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16

PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20


# These thresholds intentionally leave some tolerance for perspective and
# motion blur.  No test depends on an image-axis direction (for example,
# fingertip.y < pip.y), because that would fail when a hand is rotated.
FINGER_MIN_JOINT_ANGLE = 145.0
FINGER_MIN_CHAIN_STRAIGHTNESS = 0.78
FINGER_MIN_OUTWARD_MARGIN = 0.08

THUMB_MIN_MCP_ANGLE = 125.0
THUMB_MIN_IP_ANGLE = 140.0
THUMB_MIN_CHAIN_STRAIGHTNESS = 0.76
THUMB_MIN_INDEX_SEPARATION = 0.50
THUMB_MIN_OUTWARD_MARGIN = 0.02

_EPSILON = 1e-8

_FINGER_CHAINS = (
    (INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP),
)


def _validated_aspect_ratio(aspect_ratio: float) -> float:
    """Return a positive finite image width/height ratio."""

    try:
        ratio = float(aspect_ratio)
    except (TypeError, ValueError) as exc:
        raise ValueError("aspect_ratio harus berupa angka positif yang finite.") from exc
    if not isfinite(ratio) or ratio <= 0.0:
        raise ValueError("aspect_ratio harus berupa angka positif yang finite.")
    return ratio


def _coordinates(point: NormalizedLandmark) -> tuple[float, float, float] | None:
    """Return finite XYZ coordinates, accepting compatible landmark fakes."""

    try:
        coordinates = (
            float(point.x),
            float(point.y),
            float(getattr(point, "z", 0.0)),
        )
    except (AttributeError, TypeError, ValueError):
        return None
    return coordinates if all(isfinite(value) for value in coordinates) else None


def _validated_landmarks(
    hand: TrackedHand,
) -> tuple[tuple[float, float, float], ...] | None:
    """Return a finite 21-point hand, or ``None`` for malformed input."""

    try:
        landmarks: Sequence[NormalizedLandmark] = hand.landmarks
    except AttributeError:
        return None
    if len(landmarks) != 21:
        return None

    converted: list[tuple[float, float, float]] = []
    for point in landmarks:
        coordinates = _coordinates(point)
        if coordinates is None:
            return None
        converted.append(coordinates)
    return tuple(converted)


def _distance(
    first: tuple[float, float, float], second: tuple[float, float, float]
) -> float:
    return sqrt(sum((a - b) ** 2 for a, b in zip(first, second)))


def _joint_angle(
    first: tuple[float, float, float],
    center: tuple[float, float, float],
    last: tuple[float, float, float],
) -> float:
    """Return the smaller 3-D angle at ``center`` in degrees."""

    first_vector = tuple(a - b for a, b in zip(first, center))
    last_vector = tuple(a - b for a, b in zip(last, center))
    first_length = sqrt(sum(value * value for value in first_vector))
    last_length = sqrt(sum(value * value for value in last_vector))
    if first_length <= _EPSILON or last_length <= _EPSILON:
        return 0.0

    cosine = sum(a * b for a, b in zip(first_vector, last_vector)) / (
        first_length * last_length
    )
    return acos(min(max(cosine, -1.0), 1.0)) * 180.0 / 3.141592653589793


def _chain_straightness(
    points: tuple[tuple[float, float, float], ...], indices: tuple[int, ...]
) -> float:
    """Measure end-to-end distance divided by the articulated path length."""

    path_length = sum(
        _distance(points[first], points[second])
        for first, second in zip(indices, indices[1:])
    )
    if path_length <= _EPSILON:
        return 0.0
    return _distance(points[indices[0]], points[indices[-1]]) / path_length


def _palm_scale(points: tuple[tuple[float, float, float], ...]) -> float:
    """Return a rotation- and scale-invariant reference size for one palm."""

    return max(
        _distance(points[WRIST], points[INDEX_MCP]),
        _distance(points[WRIST], points[PINKY_MCP]),
        _distance(points[INDEX_MCP], points[PINKY_MCP]),
    )


def _finger_is_extended(
    points: tuple[tuple[float, float, float], ...],
    chain: tuple[int, int, int, int],
    palm_scale: float,
) -> bool:
    mcp, pip, dip, tip = chain
    return (
        _joint_angle(points[mcp], points[pip], points[dip])
        >= FINGER_MIN_JOINT_ANGLE
        and _joint_angle(points[pip], points[dip], points[tip])
        >= FINGER_MIN_JOINT_ANGLE
        and _chain_straightness(points, chain)
        >= FINGER_MIN_CHAIN_STRAIGHTNESS
        and _distance(points[WRIST], points[tip])
        >= _distance(points[WRIST], points[pip])
        + FINGER_MIN_OUTWARD_MARGIN * palm_scale
    )


def _thumb_is_extended(
    points: tuple[tuple[float, float, float], ...], palm_scale: float
) -> bool:
    chain = (THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP)
    return (
        _joint_angle(points[THUMB_CMC], points[THUMB_MCP], points[THUMB_IP])
        >= THUMB_MIN_MCP_ANGLE
        and _joint_angle(points[THUMB_MCP], points[THUMB_IP], points[THUMB_TIP])
        >= THUMB_MIN_IP_ANGLE
        and _chain_straightness(points, chain)
        >= THUMB_MIN_CHAIN_STRAIGHTNESS
        and _distance(points[THUMB_TIP], points[INDEX_MCP])
        >= THUMB_MIN_INDEX_SEPARATION * palm_scale
        and _distance(points[WRIST], points[THUMB_TIP])
        >= _distance(points[WRIST], points[THUMB_IP])
        + THUMB_MIN_OUTWARD_MARGIN * palm_scale
    )


def finger_states(
    hand: TrackedHand, *, aspect_ratio: float = 1.0
) -> tuple[bool, bool, bool, bool, bool]:
    """Return extension states ordered thumb, index, middle, ring, pinky.

    Invalid, partial, or non-finite landmark sets safely classify as no
    extended fingers.  This conservative result prevents malformed detections
    from firing an application gesture.
    """

    ratio = _validated_aspect_ratio(aspect_ratio)
    normalized_points = _validated_landmarks(hand)
    if normalized_points is None:
        return (False, False, False, False, False)

    # MediaPipe x and z use image-width units while y uses image-height units.
    # Scale x/z into height-relative units before doing Euclidean geometry so
    # angles and distance ratios do not change with the camera aspect ratio.
    points = tuple(
        (x * ratio, y, z * ratio) for x, y, z in normalized_points
    )

    palm_scale = _palm_scale(points)
    if palm_scale <= _EPSILON:
        return (False, False, False, False, False)

    thumb = _thumb_is_extended(points, palm_scale)
    fingers = tuple(
        _finger_is_extended(points, chain, palm_scale) for chain in _FINGER_CHAINS
    )
    return (thumb, *fingers)


def count_extended_fingers(
    hand: TrackedHand, *, aspect_ratio: float = 1.0
) -> int:
    """Return the number of extended fingers on one valid hand."""

    ratio = _validated_aspect_ratio(aspect_ratio)
    return sum(finger_states(hand, aspect_ratio=ratio))


def is_index_only_gesture(
    hand: TrackedHand, *, aspect_ratio: float = 1.0
) -> bool:
    """Return whether only the index finger is extended."""

    ratio = _validated_aspect_ratio(aspect_ratio)
    return finger_states(hand, aspect_ratio=ratio) == (
        False,
        True,
        False,
        False,
        False,
    )


def is_open_palm(hand: TrackedHand, *, aspect_ratio: float = 1.0) -> bool:
    """Return whether all five fingers are extended."""

    ratio = _validated_aspect_ratio(aspect_ratio)
    return finger_states(hand, aspect_ratio=ratio) == (True, True, True, True, True)


def find_index_only_hand(
    hands: Iterable[TrackedHand], *, aspect_ratio: float = 1.0
) -> TrackedHand | None:
    """Return the sole index-only hand, or ``None`` when none/ambiguous.

    Requiring a unique match prevents two simultaneous pointing hands from
    unpredictably swapping which fingertip controls a drawing stroke.
    """

    ratio = _validated_aspect_ratio(aspect_ratio)
    match: TrackedHand | None = None
    for hand in hands:
        if not is_index_only_gesture(hand, aspect_ratio=ratio):
            continue
        if match is not None:
            return None
        match = hand
    return match


def count_open_palms(
    hands: Iterable[TrackedHand], *, aspect_ratio: float = 1.0
) -> int:
    """Return how many detected hands are classified as open palms."""

    ratio = _validated_aspect_ratio(aspect_ratio)
    return sum(is_open_palm(hand, aspect_ratio=ratio) for hand in hands)
