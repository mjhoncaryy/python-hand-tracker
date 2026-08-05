"""Two-hand frame gesture detection and selective grayscale compositing."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import acos, degrees, hypot, isfinite
from typing import Any, Sequence

from hand_tracker import NormalizedLandmark, TrackedHand, normalized_to_pixel


THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_TIP = 20

INDEX_MIN_STRAIGHT_ANGLE = 150.0
THUMB_MIN_STRAIGHT_ANGLE = 140.0
FOLDED_FINGER_MAX_ANGLE = 145.0
L_MIN_ANGLE = 35.0
L_MAX_ANGLE = 145.0
MIN_THUMB_INDEX_OPENING_RATIO = 0.75

DEFAULT_CORNER_LENGTH_RATIO = 0.18
MIN_CORNER_LENGTH = 12
MAX_CORNER_LENGTH = 48
DEFAULT_SCANNER_PERIOD_S = 2.4
DEFAULT_SCANNER_INSET = 1


@dataclass(frozen=True, slots=True)
class PixelROI:
    """Axis-aligned pixel ROI with exclusive right and bottom edges."""

    left: int
    top: int
    right: int
    bottom: int

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    def clamp(self, frame_width: int, frame_height: int) -> "PixelROI | None":
        left = min(max(int(self.left), 0), frame_width)
        top = min(max(int(self.top), 0), frame_height)
        right = min(max(int(self.right), 0), frame_width)
        bottom = min(max(int(self.bottom), 0), frame_height)
        if right <= left or bottom <= top:
            return None
        return PixelROI(left=left, top=top, right=right, bottom=bottom)


def _distance(first: NormalizedLandmark, second: NormalizedLandmark) -> float:
    return hypot(first.x - second.x, first.y - second.y)


def _joint_angle(
    first: NormalizedLandmark,
    center: NormalizedLandmark,
    last: NormalizedLandmark,
) -> float:
    """Return the 2D angle at ``center`` in degrees."""

    first_vector = (first.x - center.x, first.y - center.y)
    last_vector = (last.x - center.x, last.y - center.y)
    first_length = hypot(*first_vector)
    last_length = hypot(*last_vector)
    if first_length <= 1e-8 or last_length <= 1e-8:
        return 0.0
    cosine = (
        first_vector[0] * last_vector[0] + first_vector[1] * last_vector[1]
    ) / (first_length * last_length)
    return degrees(acos(min(max(cosine, -1.0), 1.0)))


def _vector_angle(
    first_start: NormalizedLandmark,
    first_end: NormalizedLandmark,
    second_start: NormalizedLandmark,
    second_end: NormalizedLandmark,
) -> float:
    first_vector = (first_end.x - first_start.x, first_end.y - first_start.y)
    second_vector = (second_end.x - second_start.x, second_end.y - second_start.y)
    origin = NormalizedLandmark(0.0, 0.0)
    return _joint_angle(
        NormalizedLandmark(*first_vector), origin, NormalizedLandmark(*second_vector)
    )


def is_l_gesture(hand: TrackedHand, *, aspect_ratio: float = 1.0) -> bool:
    """Return whether one hand resembles an L made by thumb and index finger."""

    if not isfinite(aspect_ratio) or aspect_ratio <= 0.0:
        raise ValueError("aspect_ratio harus berupa angka positif yang finite.")

    raw_landmarks: Sequence[NormalizedLandmark] = hand.landmarks
    if len(raw_landmarks) != 21:
        return False
    if any(
        not isfinite(value)
        for point in raw_landmarks
        for value in (point.x, point.y, point.z)
    ):
        return False
    # MediaPipe x/z use image-width units while y uses image-height units.
    # Correcting x/z avoids aspect-ratio distortion in angle calculations.
    landmarks = tuple(
        NormalizedLandmark(
            x=point.x * aspect_ratio,
            y=point.y,
            z=point.z * aspect_ratio,
        )
        for point in raw_landmarks
    )

    index_angle = _joint_angle(
        landmarks[INDEX_MCP], landmarks[INDEX_PIP], landmarks[INDEX_TIP]
    )
    thumb_angle = _joint_angle(
        landmarks[THUMB_MCP], landmarks[THUMB_IP], landmarks[THUMB_TIP]
    )
    l_angle = _vector_angle(
        landmarks[INDEX_MCP],
        landmarks[INDEX_TIP],
        landmarks[THUMB_MCP],
        landmarks[THUMB_TIP],
    )

    folded_angles = (
        _joint_angle(
            landmarks[MIDDLE_MCP], landmarks[MIDDLE_PIP], landmarks[MIDDLE_TIP]
        ),
        _joint_angle(landmarks[RING_MCP], landmarks[RING_PIP], landmarks[RING_TIP]),
        _joint_angle(
            landmarks[PINKY_MCP], landmarks[PINKY_PIP], landmarks[PINKY_TIP]
        ),
    )
    folded_fingers = sum(angle <= FOLDED_FINGER_MAX_ANGLE for angle in folded_angles)

    palm_width = _distance(landmarks[INDEX_MCP], landmarks[PINKY_MCP])
    fingertip_opening = _distance(landmarks[THUMB_TIP], landmarks[INDEX_TIP])
    opening_ratio = fingertip_opening / palm_width if palm_width > 1e-8 else 0.0

    return (
        index_angle >= INDEX_MIN_STRAIGHT_ANGLE
        and thumb_angle >= THUMB_MIN_STRAIGHT_ANGLE
        and L_MIN_ANGLE <= l_angle <= L_MAX_ANGLE
        and folded_fingers >= 2
        and opening_ratio >= MIN_THUMB_INDEX_OPENING_RATIO
    )


def detect_frame_roi(
    hands: Sequence[TrackedHand],
    frame_width: int,
    frame_height: int,
    *,
    minimum_size: int = 40,
) -> PixelROI | None:
    """Build a dynamic rectangle from both hands' thumb/index fingertips."""

    if len(hands) < 2 or frame_width <= 0 or frame_height <= 0:
        return None

    aspect_ratio = frame_width / float(frame_height)
    l_hands = [
        hand for hand in hands if is_l_gesture(hand, aspect_ratio=aspect_ratio)
    ]
    best_roi: PixelROI | None = None
    best_area = -1

    for pair in combinations(l_hands, 2):
        known_labels = [
            hand.label for hand in pair if hand.label in {"Left", "Right"}
        ]
        if len(known_labels) == 2 and known_labels[0] == known_labels[1]:
            continue

        fingertip_pixels = [
            normalized_to_pixel(hand.landmarks[index], frame_width, frame_height)
            for hand in pair
            for index in (THUMB_TIP, INDEX_TIP)
        ]
        left = min(point[0] for point in fingertip_pixels)
        top = min(point[1] for point in fingertip_pixels)
        right = max(point[0] for point in fingertip_pixels) + 1
        bottom = max(point[1] for point in fingertip_pixels) + 1
        roi = PixelROI(left=left, top=top, right=right, bottom=bottom).clamp(
            frame_width, frame_height
        )
        if roi is None or roi.width < minimum_size or roi.height < minimum_size:
            continue
        area = roi.width * roi.height
        if area > best_area:
            best_roi = roi
            best_area = area

    return best_roi


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "OpenCV belum terpasang. Jalankan: python -m pip install -r requirements.txt"
        ) from exc
    return cv2


def scanner_y(
    roi: PixelROI,
    timestamp_s: float,
    *,
    period_s: float = DEFAULT_SCANNER_PERIOD_S,
    inset: int = DEFAULT_SCANNER_INSET,
) -> int:
    """Return a deterministic scanline row that moves down, then back up."""

    if roi.width <= 0 or roi.height <= 0:
        raise ValueError("ROI scanner harus memiliki ukuran positif.")
    if not isfinite(timestamp_s):
        raise ValueError("Timestamp scanner harus berupa angka yang finite.")
    if not isfinite(period_s) or period_s <= 0.0:
        raise ValueError("Periode scanner harus lebih besar dari nol.")

    safe_inset = min(max(int(inset), 0), max((roi.height - 1) // 2, 0))
    first_row = roi.top + safe_inset
    last_row = roi.bottom - 1 - safe_inset
    if last_row <= first_row:
        return first_row

    phase = (float(timestamp_s) % period_s) / period_s
    progress = 1.0 - abs((2.0 * phase) - 1.0)
    return int(round(first_row + ((last_row - first_row) * progress)))


def _resolved_corner_length(roi: PixelROI, requested_length: int | None) -> int:
    shortest_side = min(roi.width, roi.height)
    if shortest_side <= 0:
        return 0

    if requested_length is None:
        requested_length = min(
            max(int(round(shortest_side * DEFAULT_CORNER_LENGTH_RATIO)), MIN_CORNER_LENGTH),
            MAX_CORNER_LENGTH,
        )

    # Keep at least one untouched pixel between the two brackets on each side.
    maximum_length = max((shortest_side - 1) // 2, 1)
    return min(max(int(requested_length), 1), maximum_length)


def draw_corner_frame(
    frame_bgr: Any,
    roi: PixelROI,
    *,
    cv2_module: Any | None = None,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
    corner_length: int | None = None,
) -> Any:
    """Draw eight short segments around ``roi``, leaving side centers open."""

    if thickness <= 0:
        return frame_bgr

    cv2 = cv2_module or _load_cv2()
    length = _resolved_corner_length(roi, corner_length)
    if length <= 0:
        return frame_bgr

    left, top, right, bottom = roi.left, roi.top, roi.right - 1, roi.bottom - 1
    offset = length - 1
    segments = (
        ((left, top), (left + offset, top)),
        ((left, top), (left, top + offset)),
        ((right - offset, top), (right, top)),
        ((right, top), (right, top + offset)),
        ((left, bottom), (left + offset, bottom)),
        ((left, bottom - offset), (left, bottom)),
        ((right - offset, bottom), (right, bottom)),
        ((right, bottom - offset), (right, bottom)),
    )
    for start, end in segments:
        cv2.line(frame_bgr, start, end, color, thickness)
    return frame_bgr


def _draw_scanner_line(
    frame_bgr: Any,
    roi: PixelROI,
    timestamp_s: float,
    *,
    cv2_module: Any,
    color: tuple[int, int, int],
    shadow_color: tuple[int, int, int],
    period_s: float,
    thickness: int | None,
) -> None:
    y = scanner_y(roi, timestamp_s, period_s=period_s)
    horizontal_inset = min(2, max((roi.width - 1) // 2, 0))
    start_x = roi.left + horizontal_inset
    end_x = roi.right - 1 - horizontal_inset
    line_type = getattr(cv2_module, "LINE_AA", 16)
    resolved_thickness = (
        max(1, min(3, int(round(roi.height / 360.0))))
        if thickness is None
        else max(1, int(thickness))
    )
    # A narrow dark keyline keeps the light scanner visible on bright
    # grayscale highlights without turning it into a heavy HUD element.
    cv2_module.line(
        frame_bgr,
        (start_x, y),
        (end_x, y),
        shadow_color,
        resolved_thickness + 2,
        line_type,
    )
    cv2_module.line(
        frame_bgr,
        (start_x, y),
        (end_x, y),
        color,
        resolved_thickness,
        line_type,
    )


def apply_grayscale_roi(
    frame_bgr: Any,
    roi: PixelROI | None,
    *,
    cv2_module: Any | None = None,
    numpy_module: Any | None = None,
    border_color: tuple[int, int, int] = (255, 255, 255),
    border_thickness: int = 2,
    corner_length: int | None = None,
    timestamp_s: float | None = None,
    scanner_color: tuple[int, int, int] = (238, 238, 238),
    scanner_shadow_color: tuple[int, int, int] = (24, 24, 24),
    scanner_period_s: float = DEFAULT_SCANNER_PERIOD_S,
    scanner_thickness: int | None = None,
) -> Any:
    """Composite grayscale inside ``roi`` and draw restrained ROI feedback."""

    if frame_bgr is None or not hasattr(frame_bgr, "shape") or len(frame_bgr.shape) != 3:
        raise ValueError("Frame harus berupa citra BGR tiga kanal.")
    frame_height, frame_width = int(frame_bgr.shape[0]), int(frame_bgr.shape[1])
    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Frame tidak boleh kosong.")
    if roi is None:
        return frame_bgr.copy()

    clipped_roi = roi.clamp(frame_width, frame_height)
    if clipped_roi is None:
        return frame_bgr.copy()

    cv2 = cv2_module or _load_cv2()
    # Retained as a keyword-only argument for callers using the previous API.
    del numpy_module
    left, top, right, bottom = (
        clipped_roi.left,
        clipped_roi.top,
        clipped_roi.right,
        clipped_roi.bottom,
    )

    # Crop ROI only, convert it to one-channel gray, then restore three BGR
    # channels so it can be composited with the original color frame.
    color_crop = frame_bgr[top:bottom, left:right]
    gray_crop = cv2.cvtColor(color_crop, cv2.COLOR_BGR2GRAY)
    gray_crop_bgr = cv2.cvtColor(gray_crop, cv2.COLOR_GRAY2BGR)

    # Copy once, then replace only the ROI. This avoids two full-frame layers,
    # a full-frame mask, and the bitwise compositing work on every camera frame.
    output = frame_bgr.copy()
    output[top:bottom, left:right] = gray_crop_bgr

    if timestamp_s is not None:
        _draw_scanner_line(
            output,
            clipped_roi,
            timestamp_s,
            cv2_module=cv2,
            color=scanner_color,
            shadow_color=scanner_shadow_color,
            period_s=scanner_period_s,
            thickness=scanner_thickness,
        )

    draw_corner_frame(
        output,
        clipped_roi,
        cv2_module=cv2,
        color=border_color,
        thickness=border_thickness,
        corner_length=corner_length,
    )
    return output
