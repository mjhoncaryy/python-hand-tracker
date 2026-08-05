"""Command-line webcam application for real-time hand tracking."""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

from camera_stream import LatestFrameCapture
from hand_tracker import (
    DEFAULT_MODEL_PATH,
    HandTracker,
    HandTrackerError,
    normalized_to_pixel,
    swap_handedness,
)
from interaction import AppMode, DrawingCanvas, GestureController, InteractionUpdate
from roi_filter import apply_grayscale_roi, detect_frame_roi


class CameraError(RuntimeError):
    """Raised when the selected webcam cannot provide frames."""


# OpenCV uses BGR ordering. The restrained palette keeps the interface neutral
# while ensuring every drawing color remains visible over typical webcam video.
DRAW_COLORS: tuple[tuple[int, int, int], ...] = (
    (246, 92, 139),   # violet
    (208, 224, 64),   # cyan
    (36, 191, 251),   # amber
    (53, 230, 163),   # green
    (133, 113, 251),  # coral
)
DRAW_COLOR_NAMES: tuple[str, ...] = (
    "Ungu",
    "Sian",
    "Kuning",
    "Hijau",
    "Koral",
)


@dataclass(slots=True)
class TemporalROI:
    """Keep a valid ROI briefly across isolated detector misses."""

    dropout_grace_s: float = 0.14
    _last_roi: Any | None = None
    _last_seen_s: float = float("-inf")

    def update(self, roi: Any | None, now_s: float) -> Any | None:
        if roi is not None:
            self._last_roi = roi
            self._last_seen_s = float(now_s)
            return roi
        if self._last_roi is not None and now_s - self._last_seen_s <= self.dropout_grace_s:
            return self._last_roi
        self.clear()
        return None

    def clear(self) -> None:
        self._last_roi = None
        self._last_seen_s = float("-inf")


@dataclass(frozen=True, slots=True)
class AppConfig:
    camera: int = 0
    width: int = 640
    height: int = 480
    max_hands: int = 2
    max_inference_size: int = 640
    mirror: bool = True
    model_path: Path = DEFAULT_MODEL_PATH
    window_name: str = "Hand Frame & Draw"

    def __post_init__(self) -> None:
        if self.camera < 0:
            raise ValueError("Indeks kamera tidak boleh negatif.")
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Lebar dan tinggi frame harus lebih besar dari nol.")
        if self.max_hands < 2:
            raise ValueError("Jumlah tangan minimal dua untuk mendukung semua gesture.")
        if self.max_inference_size <= 0:
            raise ValueError("Ukuran inferensi harus lebih besar dari nol.")


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise HandTrackerError(
            "OpenCV belum terpasang. Jalankan: python -m pip install -r requirements.txt"
        ) from exc
    return cv2


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("harus berupa bilangan bulat") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("harus lebih besar dari nol")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("harus berupa bilangan bulat") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError("tidak boleh negatif")
    return parsed


def _at_least_two_int(value: str) -> int:
    parsed = _positive_int(value)
    if parsed < 2:
        raise argparse.ArgumentTypeError("harus minimal dua")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Filter bingkai hitam-putih dan mode menggambar berbasis gestur tangan."
        )
    )
    parser.add_argument(
        "--camera",
        type=_non_negative_int,
        default=0,
        help="indeks perangkat kamera (default: 0)",
    )
    parser.add_argument(
        "--width",
        type=_positive_int,
        default=640,
        help="lebar frame yang diminta (default: 640)",
    )
    parser.add_argument(
        "--height",
        type=_positive_int,
        default=480,
        help="tinggi frame yang diminta (default: 480)",
    )
    parser.add_argument(
        "--max-hands",
        type=_at_least_two_int,
        default=2,
        help="jumlah maksimum tangan yang dilacak, minimal 2 (default: 2)",
    )
    parser.add_argument(
        "--no-mirror",
        action="store_true",
        help="nonaktifkan tampilan cermin/selfie",
    )
    return parser


def config_from_args(args: argparse.Namespace) -> AppConfig:
    return AppConfig(
        camera=args.camera,
        width=args.width,
        height=args.height,
        max_hands=args.max_hands,
        mirror=not args.no_mirror,
    )


def _window_is_open(cv2: Any, window_name: str) -> bool:
    get_window_property = getattr(cv2, "getWindowProperty", None)
    if get_window_property is None:
        return True
    try:
        visible_property = getattr(cv2, "WND_PROP_VISIBLE", 0)
        return float(get_window_property(window_name, visible_property)) >= 1.0
    except Exception:
        # Some OpenCV backends do not implement this property reliably.
        return True


def _draw_text(
    frame: Any,
    text: str,
    origin: tuple[int, int],
    *,
    cv2: Any,
    scale: float = 0.55,
    color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 1,
) -> None:
    """Draw readable text with a restrained dark outline."""

    font = getattr(cv2, "FONT_HERSHEY_SIMPLEX", 0)
    line_type = getattr(cv2, "LINE_AA", 16)
    cv2.putText(frame, text, origin, font, scale, (0, 0, 0), thickness + 2, line_type)
    cv2.putText(frame, text, origin, font, scale, color, thickness, line_type)


def draw_status_overlay(
    frame: Any,
    update: InteractionUpdate,
    *,
    cv2: Any,
    color_notice: bool = False,
) -> Any:
    """Render compact mode, gesture help, color, and countdown feedback."""

    required = ("rectangle", "putText", "circle", "addWeighted")
    if frame is None or not hasattr(frame, "copy") or not all(
        hasattr(cv2, name) for name in required
    ):
        return frame

    output = frame.copy()
    frame_height, frame_width = output.shape[:2]
    if frame_height < 80 or frame_width < 180:
        return output

    active_color_index = update.color_index % len(DRAW_COLORS)
    active_color_name = DRAW_COLOR_NAMES[active_color_index]
    if update.mode is AppMode.DRAW:
        title = (
            f"Mode gambar - {active_color_name}"
            if frame_width >= 360
            else f"Gambar - {active_color_name}"
        )
        if frame_width >= 520:
            hint = "1 telunjuk: gambar  |  5: warna  |  10: kembali"
        elif frame_width >= 360:
            hint = "1: gambar  |  5: warna  |  10: kembali"
        else:
            hint = "1 gambar | 5 warna | 10 reset"
    else:
        title = "Mode bingkai" if frame_width >= 360 else "Bingkai"
        if frame_width >= 420:
            hint = "Bentuk bingkai dengan dua gestur L"
        elif frame_width >= 260:
            hint = "Dua gestur L untuk bingkai"
        else:
            hint = "2x gestur L"

    panel_right = min(frame_width - 14, 430)
    overlay = output.copy()
    cv2.rectangle(overlay, (14, 14), (panel_right, 72), (8, 8, 8), -1)
    cv2.addWeighted(overlay, 0.72, output, 0.28, 0.0, dst=output)

    active_color = DRAW_COLORS[active_color_index]
    cv2.circle(output, (31, 34), 7, active_color, -1, getattr(cv2, "LINE_AA", 16))
    _draw_text(output, title, (47, 40), cv2=cv2, scale=0.58, thickness=1)
    color_notice_text = (
        f"Warna garis: {active_color_name}"
        if frame_width >= 300
        else f"Warna: {active_color_name}"
    )
    _draw_text(
        output,
        color_notice_text if color_notice else hint,
        (27, 61),
        cv2=cv2,
        scale=0.43,
        color=(226, 226, 226),
        thickness=1,
    )

    if update.countdown is not None:
        center = (frame_width // 2, frame_height // 2)
        countdown_overlay = output.copy()
        cv2.circle(countdown_overlay, center, 46, (6, 6, 6), -1)
        cv2.addWeighted(countdown_overlay, 0.68, output, 0.32, 0.0, dst=output)
        number = str(update.countdown)
        font = getattr(cv2, "FONT_HERSHEY_SIMPLEX", 0)
        text_size = cv2.getTextSize(number, font, 1.8, 3)[0] if hasattr(
            cv2, "getTextSize"
        ) else (36, 48)
        origin = (
            center[0] - text_size[0] // 2,
            center[1] + text_size[1] // 2,
        )
        _draw_text(output, number, origin, cv2=cv2, scale=1.8, thickness=3)

    return output


def run_app(
    config: AppConfig,
    *,
    cv2_module: Any | None = None,
    tracker_factory: Callable[..., Any] = HandTracker,
    clock: Callable[[], float] = time.perf_counter,
) -> int:
    """Run the webcam loop, with injectable dependencies for deterministic tests."""

    cv2 = cv2_module or _load_cv2()
    capture: Any | None = None
    latest_capture: LatestFrameCapture | None = None

    try:
        capture = cv2.VideoCapture(config.camera)
        if capture is None or not capture.isOpened():
            raise CameraError(
                f"Kamera indeks {config.camera} tidak dapat dibuka. "
                "Pastikan izin kamera aktif dan kamera tidak dipakai aplikasi lain."
            )

        if hasattr(capture, "set"):
            capture.set(getattr(cv2, "CAP_PROP_FRAME_WIDTH", 3), config.width)
            capture.set(getattr(cv2, "CAP_PROP_FRAME_HEIGHT", 4), config.height)
            buffer_property = getattr(cv2, "CAP_PROP_BUFFERSIZE", None)
            if buffer_property is not None:
                capture.set(buffer_property, 1)
            fps_property = getattr(cv2, "CAP_PROP_FPS", None)
            if fps_property is not None:
                capture.set(fps_property, 60)

        last_timestamp_ms = -1
        frame_source: Any = capture
        if cv2_module is None:
            # The worker continuously drains the camera and exposes only the
            # newest frame, preventing inference time from building a stale
            # backend queue during fast motion.
            latest_capture = LatestFrameCapture(capture)
            latest_capture.start()
            frame_source = latest_capture

        controller = GestureController(color_count=len(DRAW_COLORS))
        drawing = DrawingCanvas(cv2_module=cv2, thickness=5)
        roi_memory = TemporalROI()
        color_notice_until_s = float("-inf")

        with tracker_factory(
            model_path=config.model_path,
            max_hands=config.max_hands,
            max_input_size=config.max_inference_size,
            min_detection_confidence=0.4,
            min_presence_confidence=0.4,
            min_tracking_confidence=0.35,
            cv2_module=cv2,
        ) as tracker:
            while True:
                success, frame = frame_source.read()
                if not success or frame is None:
                    raise CameraError(
                        "Frame kamera gagal dibaca. Coba tutup aplikasi lain yang "
                        "menggunakan kamera atau pilih indeks kamera berbeda."
                    )

                if config.mirror:
                    frame = cv2.flip(frame, 1)

                now = float(clock())
                timestamp_ms = max(int(now * 1000.0), last_timestamp_ms + 1)
                last_timestamp_ms = timestamp_ms

                hands = tracker.track(frame, timestamp_ms)
                if not config.mirror:
                    hands = swap_handedness(hands)
                frame_height, frame_width = frame.shape[:2]
                interaction = controller.update(
                    hands,
                    now,
                    aspect_ratio=frame_width / float(frame_height),
                )

                if interaction.color_changed:
                    color_notice_until_s = now + 0.9
                if interaction.reset_triggered:
                    drawing.clear()
                    roi_memory.clear()

                if interaction.mode is AppMode.DRAW:
                    roi_memory.clear()
                    if interaction.index_point is not None:
                        point = normalized_to_pixel(
                            interaction.index_point, frame_width, frame_height
                        )
                        drawing.add_point(
                            point,
                            DRAW_COLORS[interaction.color_index % len(DRAW_COLORS)],
                            frame.shape,
                        )
                    else:
                        drawing.break_stroke()
                    output_frame = drawing.composite(frame)
                else:
                    drawing.break_stroke()
                    detected_roi = detect_frame_roi(hands, frame_width, frame_height)
                    roi = roi_memory.update(detected_roi, now)
                    output_frame = apply_grayscale_roi(
                        frame,
                        roi,
                        timestamp_s=now,
                        cv2_module=cv2,
                    )

                output_frame = draw_status_overlay(
                    output_frame,
                    interaction,
                    cv2=cv2,
                    color_notice=now < color_notice_until_s,
                )

                cv2.imshow(config.window_name, output_frame)
                key = int(cv2.waitKey(1)) & 0xFF
                if key in (27, ord("q"), ord("Q")):
                    break
                if not _window_is_open(cv2, config.window_name):
                    break

        return 0
    finally:
        if latest_capture is not None:
            latest_capture.close()
        elif capture is not None:
            try:
                capture.release()
            except Exception:
                pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run_app(config_from_args(args))
    except (CameraError, HandTrackerError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nAplikasi dihentikan oleh pengguna.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
