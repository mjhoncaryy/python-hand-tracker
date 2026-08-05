"""Time-based gesture interaction state and a persistent drawing canvas."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from math import ceil, hypot, isfinite
from typing import Any, Sequence

from gestures import count_open_palms, find_index_only_hand
from hand_tracker import NormalizedLandmark, TrackedHand


INDEX_TIP = 8


class AppMode(str, Enum):
    """Interactive modes supported by the webcam application."""

    FRAME = "frame"
    DRAW = "draw"


@dataclass(frozen=True, slots=True)
class InteractionUpdate:
    """Immutable result of one gesture-controller update."""

    mode: AppMode
    countdown: int | None
    color_index: int
    index_point: NormalizedLandmark | None
    color_changed: bool
    reset_triggered: bool


class GestureController:
    """Convert held gestures into debounced, one-shot interaction events.

    The controller deliberately uses elapsed time rather than frame counts, so
    gesture timing remains stable when webcam frame rate fluctuates.
    """

    def __init__(
        self,
        *,
        activation_hold_s: float = 3.0,
        dropout_grace_s: float = 0.18,
        color_hold_s: float = 0.45,
        reset_hold_s: float = 0.65,
        color_count: int = 5,
    ) -> None:
        for name, value in (
            ("activation_hold_s", activation_hold_s),
            ("dropout_grace_s", dropout_grace_s),
            ("color_hold_s", color_hold_s),
            ("reset_hold_s", reset_hold_s),
        ):
            if not isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} harus berupa durasi positif yang finite.")
        if color_count <= 0:
            raise ValueError("color_count harus lebih besar dari nol.")

        self.activation_hold_s = float(activation_hold_s)
        self.dropout_grace_s = float(dropout_grace_s)
        self.color_hold_s = float(color_hold_s)
        self.reset_hold_s = float(reset_hold_s)
        self.color_count = int(color_count)

        self._mode = AppMode.FRAME
        self._color_index = 0
        self._last_now_s: float | None = None

        self._activation_started_s: float | None = None
        self._activation_last_seen_s: float | None = None
        self._activation_missing_since_s: float | None = None

        self._color_started_s: float | None = None
        self._color_last_seen_s: float | None = None
        self._color_missing_since_s: float | None = None
        self._color_latched = False

        self._reset_started_s: float | None = None
        self._reset_last_seen_s: float | None = None
        self._reset_missing_since_s: float | None = None
        self._reset_latched = False

    @property
    def mode(self) -> AppMode:
        return self._mode

    @property
    def color_index(self) -> int:
        return self._color_index

    def update(
        self,
        hands: Sequence[TrackedHand],
        now_s: float,
        *,
        aspect_ratio: float = 1.0,
    ) -> InteractionUpdate:
        """Advance interaction state using the hands visible at ``now_s``."""

        now = float(now_s)
        if not isfinite(now):
            raise ValueError("now_s harus berupa angka finite.")
        if self._last_now_s is not None and now < self._last_now_s:
            raise ValueError("now_s harus monotonik dan tidak boleh mundur.")

        try:
            image_aspect_ratio = float(aspect_ratio)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "aspect_ratio harus berupa angka positif yang finite."
            ) from exc
        if not isfinite(image_aspect_ratio) or image_aspect_ratio <= 0.0:
            raise ValueError("aspect_ratio harus berupa angka positif yang finite.")
        self._last_now_s = now

        visible_hands = tuple(hands)
        open_palms = int(
            count_open_palms(visible_hands, aspect_ratio=image_aspect_ratio)
        )

        # Ten fingers is the global, highest-priority gesture. Its short grace
        # window also suppresses a false one-palm color event when one of the
        # two hands flickers out for only a frame or two.
        reset_update = self._update_reset_hold(open_palms, now)
        if reset_update is not None:
            return reset_update

        index_hand = find_index_only_hand(
            visible_hands, aspect_ratio=image_aspect_ratio
        )
        index_point = self._index_tip(index_hand)

        if self._mode is AppMode.FRAME:
            self._update_color_hold(open_palms, now, enabled=False)
            return self._update_frame_mode(index_point, now)

        self._clear_activation_hold()
        color_changed = self._update_color_hold(open_palms, now, enabled=True)
        return InteractionUpdate(
            mode=self._mode,
            countdown=None,
            color_index=self._color_index,
            index_point=index_point,
            color_changed=color_changed,
            reset_triggered=False,
        )

    @staticmethod
    def _index_tip(hand: TrackedHand | None) -> NormalizedLandmark | None:
        if hand is None or len(hand.landmarks) <= INDEX_TIP:
            return None
        return hand.landmarks[INDEX_TIP]

    def _update_frame_mode(
        self, index_point: NormalizedLandmark | None, now: float
    ) -> InteractionUpdate:
        if index_point is not None:
            missed_too_long = (
                self._activation_missing_since_s is not None
                and self._activation_last_seen_s is not None
                and now - self._activation_last_seen_s > self.dropout_grace_s
            )
            if self._activation_started_s is None or missed_too_long:
                self._activation_started_s = now
            self._activation_last_seen_s = now
            self._activation_missing_since_s = None

            elapsed = now - self._activation_started_s
            if elapsed >= self.activation_hold_s:
                self._mode = AppMode.DRAW
                self._clear_activation_hold()
                return InteractionUpdate(
                    mode=self._mode,
                    countdown=None,
                    color_index=self._color_index,
                    index_point=index_point,
                    color_changed=False,
                    reset_triggered=False,
                )
            countdown = max(1, int(ceil(self.activation_hold_s - elapsed)))
        elif self._activation_started_s is not None:
            if self._activation_missing_since_s is None:
                self._activation_missing_since_s = now
            last_seen = self._activation_last_seen_s
            if last_seen is None or now - last_seen > self.dropout_grace_s:
                self._clear_activation_hold()
                countdown = None
            else:
                elapsed = now - self._activation_started_s
                countdown = max(1, int(ceil(self.activation_hold_s - elapsed)))
        else:
            countdown = None

        return InteractionUpdate(
            mode=self._mode,
            countdown=countdown,
            color_index=self._color_index,
            index_point=index_point,
            color_changed=False,
            reset_triggered=False,
        )

    def _update_color_hold(self, open_palms: int, now: float, *, enabled: bool) -> bool:
        if not enabled:
            self._color_started_s = None
            if not self._color_latched:
                self._clear_color_hold()
            elif open_palms == 1:
                self._color_last_seen_s = now
                self._color_missing_since_s = None
            else:
                self._expire_color_release(now)
            return False

        if open_palms != 1:
            self._expire_color_release(now)
            return False

        missed_too_long = (
            self._color_missing_since_s is not None
            and self._color_last_seen_s is not None
            and now - self._color_last_seen_s > self.dropout_grace_s
        )
        if missed_too_long:
            self._clear_color_hold()

        self._color_last_seen_s = now
        self._color_missing_since_s = None
        if self._color_latched:
            return False
        if self._color_started_s is None:
            self._color_started_s = now
            return False
        if now - self._color_started_s < self.color_hold_s:
            return False

        self._color_index = (self._color_index + 1) % self.color_count
        self._color_started_s = None
        self._color_latched = True
        return True

    def _expire_color_release(self, now: float) -> None:
        if self._color_started_s is None and not self._color_latched:
            self._color_last_seen_s = None
            self._color_missing_since_s = None
            return
        if self._color_missing_since_s is None:
            self._color_missing_since_s = now
        last_seen = self._color_last_seen_s
        if last_seen is None or now - last_seen > self.dropout_grace_s:
            self._clear_color_hold()

    def _clear_color_hold(self) -> None:
        self._color_started_s = None
        self._color_last_seen_s = None
        self._color_missing_since_s = None
        self._color_latched = False

    def _update_reset_hold(
        self, open_palms: int, now: float
    ) -> InteractionUpdate | None:
        if open_palms < 2:
            if self._reset_started_s is None and not self._reset_latched:
                return None
            if self._reset_missing_since_s is None:
                self._reset_missing_since_s = now
            last_seen = self._reset_last_seen_s
            if last_seen is None or now - last_seen > self.dropout_grace_s:
                self._clear_reset_hold()
                return None

            # A brief 2 -> 1/0 classification miss remains owned by the reset
            # gesture. In particular, the apparent one palm must not start the
            # color timer during this grace window.
            if self._color_latched and open_palms == 1:
                self._color_last_seen_s = now
                self._color_missing_since_s = None
            return self._reset_result(triggered=False)

        missed_too_long = (
            self._reset_missing_since_s is not None
            and self._reset_last_seen_s is not None
            and now - self._reset_last_seen_s > self.dropout_grace_s
        )
        if missed_too_long:
            self._clear_reset_hold()

        self._clear_activation_hold()
        # Starting the higher-priority gesture cancels a pending color change,
        # while a completed color latch remains armed until a genuine release.
        self._color_started_s = None
        if not self._color_latched:
            self._color_last_seen_s = None
            self._color_missing_since_s = None

        if self._reset_started_s is None:
            self._reset_started_s = now
        self._reset_last_seen_s = now
        self._reset_missing_since_s = None
        if self._color_latched:
            self._color_last_seen_s = now
            self._color_missing_since_s = None

        triggered = False
        if (
            not self._reset_latched
            and now - self._reset_started_s >= self.reset_hold_s
        ):
            self._mode = AppMode.FRAME
            self._reset_latched = True
            self._color_latched = True
            self._color_last_seen_s = now
            self._color_missing_since_s = None
            triggered = True

        return self._reset_result(triggered=triggered)

    def _reset_result(self, *, triggered: bool) -> InteractionUpdate:
        return InteractionUpdate(
            mode=self._mode,
            countdown=None,
            color_index=self._color_index,
            index_point=None,
            color_changed=False,
            reset_triggered=triggered,
        )

    def _clear_reset_hold(self) -> None:
        self._reset_started_s = None
        self._reset_last_seen_s = None
        self._reset_missing_since_s = None
        self._reset_latched = False

    def _clear_activation_hold(self) -> None:
        self._activation_started_s = None
        self._activation_last_seen_s = None
        self._activation_missing_since_s = None


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on local runtime
        raise RuntimeError(
            "OpenCV belum terpasang. Jalankan: python -m pip install -r requirements.txt"
        ) from exc
    return cv2


def _load_numpy() -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on local runtime
        raise RuntimeError(
            "NumPy belum terpasang. Jalankan: python -m pip install -r requirements.txt"
        ) from exc
    return np


class DrawingCanvas:
    """Persistent BGR line layer that resets safely when frame size changes."""

    def __init__(
        self,
        cv2_module: Any | None = None,
        numpy_module: Any | None = None,
        thickness: int = 5,
        outline_color: tuple[int, int, int] = (18, 18, 18),
        outline_width: int = 2,
        max_jump_ratio: float = 0.28,
    ) -> None:
        if int(thickness) <= 0:
            raise ValueError("thickness harus lebih besar dari nol.")
        if int(outline_width) < 0:
            raise ValueError("outline_width tidak boleh negatif.")
        if not isfinite(float(max_jump_ratio)) or float(max_jump_ratio) <= 0.0:
            raise ValueError("max_jump_ratio harus berupa angka positif yang finite.")
        self._cv2 = cv2_module or _load_cv2()
        self._np = numpy_module or _load_numpy()
        self.thickness = int(thickness)
        self.outline_color = self._validated_color(outline_color)
        self.outline_width = int(outline_width)
        self.max_jump_ratio = float(max_jump_ratio)
        self._shape: tuple[int, int] | None = None
        self._layer: Any | None = None
        self._mask: Any | None = None
        self._last_point: tuple[int, int] | None = None

    def add_point(
        self,
        point: tuple[int, int],
        color: tuple[int, int, int],
        frame_shape: Sequence[int],
    ) -> None:
        """Add a pixel point, joining it to the previous point in this stroke."""

        frame_height, frame_width = self._validated_shape(frame_shape)
        self._ensure_shape(frame_height, frame_width)
        current = self._validated_point(point, frame_width, frame_height)
        draw_color = self._validated_color(color)
        line_type = getattr(self._cv2, "LINE_8", 8)
        outline_line_type = getattr(self._cv2, "LINE_AA", 16)
        outline_thickness = self.thickness + self.outline_width

        if self._last_point is not None:
            jump_distance = hypot(
                current[0] - self._last_point[0],
                current[1] - self._last_point[1],
            )
            frame_diagonal = hypot(frame_width - 1, frame_height - 1)
            if jump_distance > self.max_jump_ratio * frame_diagonal:
                # A reacquired or swapped hand must begin a new stroke instead
                # of drawing one long diagonal across the existing canvas.
                self.break_stroke()

        if self._last_point is None:
            radius = max(1, self.thickness // 2)
            if self.outline_width > 0:
                outline_radius = radius + self.outline_width
                self._cv2.circle(
                    self._layer,
                    current,
                    outline_radius,
                    self.outline_color,
                    -1,
                    outline_line_type,
                )
                self._cv2.circle(
                    self._mask,
                    current,
                    outline_radius,
                    255,
                    -1,
                    outline_line_type,
                )
            self._cv2.circle(
                self._layer, current, radius, draw_color, -1, line_type
            )
            self._cv2.circle(
                self._mask, current, radius, 255, -1, line_type
            )
        else:
            if self.outline_width > 0:
                self._cv2.line(
                    self._layer,
                    self._last_point,
                    current,
                    self.outline_color,
                    outline_thickness,
                    outline_line_type,
                )
                self._cv2.line(
                    self._mask,
                    self._last_point,
                    current,
                    255,
                    outline_thickness,
                    outline_line_type,
                )
            self._cv2.line(
                self._layer,
                self._last_point,
                current,
                draw_color,
                self.thickness,
                line_type,
            )
            self._cv2.line(
                self._mask,
                self._last_point,
                current,
                255,
                self.thickness,
                line_type,
            )
        self._last_point = current

    def break_stroke(self) -> None:
        """End the active stroke so the next point is not connected to it."""

        self._last_point = None

    def clear(self) -> None:
        """Remove every persisted line and end the active stroke."""

        if self._layer is not None:
            self._layer.fill(0)
        if self._mask is not None:
            self._mask.fill(0)
        self.break_stroke()

    def composite(self, frame: Any) -> Any:
        """Return a copy of ``frame`` with all persisted lines overlaid."""

        if frame is None or not hasattr(frame, "shape"):
            raise ValueError("Frame harus berupa citra BGR tiga kanal.")
        frame_height, frame_width = self._validated_shape(frame.shape)
        self._ensure_shape(frame_height, frame_width)

        output = frame.copy()
        active_pixels = self._mask > 0
        output[active_pixels] = self._layer[active_pixels]
        return output

    @staticmethod
    def _validated_shape(frame_shape: Sequence[int]) -> tuple[int, int]:
        if len(frame_shape) != 3 or int(frame_shape[2]) != 3:
            raise ValueError("Frame harus berupa citra BGR tiga kanal.")
        frame_height, frame_width = int(frame_shape[0]), int(frame_shape[1])
        if frame_height <= 0 or frame_width <= 0:
            raise ValueError("Frame tidak boleh kosong.")
        return frame_height, frame_width

    @staticmethod
    def _validated_point(
        point: tuple[int, int], frame_width: int, frame_height: int
    ) -> tuple[int, int]:
        if len(point) != 2:
            raise ValueError("Titik gambar harus memiliki koordinat x dan y.")
        try:
            raw_x, raw_y = float(point[0]), float(point[1])
            if not isfinite(raw_x) or not isfinite(raw_y):
                raise ValueError
            x, y = int(round(raw_x)), int(round(raw_y))
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Koordinat titik gambar harus berupa angka.") from exc
        return (
            min(max(x, 0), frame_width - 1),
            min(max(y, 0), frame_height - 1),
        )

    @staticmethod
    def _validated_color(color: tuple[int, int, int]) -> tuple[int, int, int]:
        if len(color) != 3:
            raise ValueError("Warna garis harus berupa tiga kanal BGR.")
        try:
            channels = tuple(int(channel) for channel in color)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError("Kanal warna harus berupa bilangan bulat.") from exc
        if any(channel < 0 or channel > 255 for channel in channels):
            raise ValueError("Setiap kanal warna harus berada di antara 0 dan 255.")
        return channels  # type: ignore[return-value]

    def _ensure_shape(self, frame_height: int, frame_width: int) -> None:
        shape = (frame_height, frame_width)
        if self._shape == shape:
            return
        self._shape = shape
        self._layer = self._np.zeros((frame_height, frame_width, 3), dtype=self._np.uint8)
        self._mask = self._np.zeros((frame_height, frame_width), dtype=self._np.uint8)
        self.break_stroke()
