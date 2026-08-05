"""MediaPipe Hand Landmarker wrapper and dependency-free result types."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "hand_landmarker.task"
EXPECTED_MODEL_SHA256 = (
    "FBC2A30080C3C557093B5DDFC334698132EB341044CCEE322CCF8BCF3607CDE1"
)

class HandTrackerError(RuntimeError):
    """Raised when the hand-tracking backend cannot be initialized or used."""


@dataclass(frozen=True, slots=True)
class NormalizedLandmark:
    """A hand landmark in MediaPipe normalized image coordinates."""

    x: float
    y: float
    z: float = 0.0


@dataclass(frozen=True, slots=True)
class TrackedHand:
    """Dependency-free representation of one detected hand."""

    landmarks: tuple[NormalizedLandmark, ...]
    label: str = "Unknown"
    score: float = 0.0


def normalized_to_pixel(
    landmark: NormalizedLandmark | Any, frame_width: int, frame_height: int
) -> tuple[int, int]:
    """Convert one normalized landmark to a clamped pixel coordinate."""

    if frame_width <= 0 or frame_height <= 0:
        raise ValueError("Lebar dan tinggi frame harus lebih besar dari nol.")

    x = float(landmark.x)
    y = float(landmark.y)
    if not isfinite(x) or not isfinite(y):
        raise ValueError("Koordinat landmark harus berupa angka yang finite.")

    x = min(max(x, 0.0), 1.0)
    y = min(max(y, 0.0), 1.0)
    return (
        int(round(x * (frame_width - 1))),
        int(round(y * (frame_height - 1))),
    )


def fit_frame_for_inference(
    frame_bgr: Any,
    max_input_size: int,
    *,
    cv2_module: Any,
) -> Any:
    """Downscale large frames while preserving normalized landmark geometry."""

    if frame_bgr is None or not hasattr(frame_bgr, "shape"):
        raise ValueError("Frame kamera tidak valid.")
    if max_input_size <= 0:
        raise ValueError("max_input_size harus lebih besar dari nol.")

    frame_height, frame_width = frame_bgr.shape[:2]
    longest_edge = max(int(frame_width), int(frame_height))
    if longest_edge <= max_input_size:
        return frame_bgr

    scale = max_input_size / float(longest_edge)
    return cv2_module.resize(
        frame_bgr,
        (
            max(1, int(round(frame_width * scale))),
            max(1, int(round(frame_height * scale))),
        ),
        interpolation=getattr(cv2_module, "INTER_AREA", 3),
    )


def _as_sequence(value: Any) -> Sequence[Any]:
    if value is None:
        return ()
    if isinstance(value, Sequence):
        return value
    try:
        return tuple(value)
    except TypeError:
        return ()


def _landmark_groups(result: Any) -> Sequence[Any]:
    groups = getattr(result, "hand_landmarks", None)
    if groups is None:
        # This fallback also makes the converter useful with legacy-shaped
        # fakes and keeps unit tests independent from MediaPipe itself.
        groups = getattr(result, "multi_hand_landmarks", None)
    return _as_sequence(groups)


def _handedness_groups(result: Any) -> Sequence[Any]:
    groups = getattr(result, "handedness", None)
    if groups is None:
        groups = getattr(result, "multi_handedness", None)
    return _as_sequence(groups)


def _extract_landmarks(group: Any) -> Sequence[Any]:
    return _as_sequence(getattr(group, "landmark", group))


def _extract_category(group: Any) -> Any | None:
    categories = getattr(group, "classification", None)
    if categories is None:
        categories = getattr(group, "categories", None)
    if categories is None:
        categories = group

    category_items = _as_sequence(categories)
    return category_items[0] if category_items else None


def _category_label(category: Any | None) -> str:
    if category is None:
        return "Unknown"
    for attribute in ("category_name", "label", "display_name"):
        value = getattr(category, attribute, None)
        if value:
            return str(value)
    return "Unknown"


def _category_score(category: Any | None) -> float:
    if category is None:
        return 0.0
    try:
        score = float(getattr(category, "score", 0.0))
    except (TypeError, ValueError):
        return 0.0
    return score if isfinite(score) else 0.0


def result_to_tracked_hands(result: Any) -> list[TrackedHand]:
    """Convert a MediaPipe result (or compatible fake) into value objects."""

    if result is None:
        return []

    landmark_groups = _landmark_groups(result)
    handedness_groups = _handedness_groups(result)
    hands: list[TrackedHand] = []

    for index, group in enumerate(landmark_groups):
        raw_landmarks = _extract_landmarks(group)
        # A valid MediaPipe hand always has exactly 21 ordered points. Returning
        # a partial hand would shift the landmark index mapping used by the ROI.
        if len(raw_landmarks) != 21:
            continue

        landmarks: list[NormalizedLandmark] = []
        malformed = False
        for point in raw_landmarks:
            try:
                landmarks.append(
                    NormalizedLandmark(
                        x=float(point.x),
                        y=float(point.y),
                        z=float(getattr(point, "z", 0.0)),
                    )
                )
            except (AttributeError, TypeError, ValueError):
                malformed = True
                break

        if malformed:
            continue

        category_group = handedness_groups[index] if index < len(handedness_groups) else None
        category = _extract_category(category_group)
        hands.append(
            TrackedHand(
                landmarks=tuple(landmarks),
                label=_category_label(category),
                score=_category_score(category),
            )
        )

    return hands


def swap_handedness(hands: Iterable[TrackedHand]) -> list[TrackedHand]:
    """Swap Left/Right labels for input that was not mirrored before inference."""

    opposites = {"Left": "Right", "Right": "Left"}
    return [
        TrackedHand(
            landmarks=hand.landmarks,
            label=opposites.get(hand.label, hand.label),
            score=hand.score,
        )
        for hand in hands
    ]


def _load_cv2() -> Any:
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - depends on local environment
        raise HandTrackerError(
            "OpenCV belum terpasang. Jalankan: python -m pip install -r requirements.txt"
        ) from exc
    return cv2


def model_sha256(model_path: str | Path = DEFAULT_MODEL_PATH) -> str:
    """Return the uppercase SHA-256 digest of a model file."""

    digest = sha256()
    with Path(model_path).open("rb") as model_file:
        for chunk in iter(lambda: model_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def validate_model(model_path: str | Path = DEFAULT_MODEL_PATH) -> Path:
    """Validate that the bundled model exists and matches the known digest."""

    path = Path(model_path).expanduser().resolve()
    if not path.is_file():
        raise HandTrackerError(f"Model MediaPipe tidak ditemukan: {path}")
    actual_digest = model_sha256(path)
    if actual_digest != EXPECTED_MODEL_SHA256:
        raise HandTrackerError(
            "Checksum model MediaPipe tidak sesuai. "
            f"Diharapkan {EXPECTED_MODEL_SHA256}, ditemukan {actual_digest}."
        )
    return path


class HandTracker:
    """Context-managed MediaPipe Hand Landmarker running in video mode."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        *,
        max_hands: int = 2,
        max_input_size: int = 640,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        cv2_module: Any | None = None,
        mediapipe_module: Any | None = None,
        verify_model: bool = True,
    ) -> None:
        if max_hands <= 0:
            raise ValueError("max_hands harus lebih besar dari nol.")
        if max_input_size <= 0:
            raise ValueError("max_input_size harus lebih besar dari nol.")
        for name, value in (
            ("min_detection_confidence", min_detection_confidence),
            ("min_presence_confidence", min_presence_confidence),
            ("min_tracking_confidence", min_tracking_confidence),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} harus berada di antara 0.0 dan 1.0.")

        path = validate_model(model_path) if verify_model else Path(model_path).resolve()
        self._cv2 = cv2_module or _load_cv2()
        self._max_input_size = int(max_input_size)
        self._last_timestamp_ms = -1
        self._closed = False

        if mediapipe_module is None:
            try:
                import mediapipe as mediapipe_module
            except ImportError as exc:  # pragma: no cover - environment dependent
                raise HandTrackerError(
                    "MediaPipe belum terpasang. Jalankan: "
                    "python -m pip install -r requirements.txt"
                ) from exc

        self._mp = mediapipe_module
        try:
            options = self._mp.tasks.vision.HandLandmarkerOptions(
                base_options=self._mp.tasks.BaseOptions(model_asset_path=str(path)),
                running_mode=self._mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_hands,
                min_hand_detection_confidence=min_detection_confidence,
                min_hand_presence_confidence=min_presence_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            self._landmarker = self._mp.tasks.vision.HandLandmarker.create_from_options(
                options
            )
        except Exception as exc:
            raise HandTrackerError(f"Gagal memuat MediaPipe Hand Landmarker: {exc}") from exc

    def track(self, frame_bgr: Any, timestamp_ms: int) -> list[TrackedHand]:
        """Track hands in one BGR frame using a monotonically increasing timestamp."""

        if self._closed:
            raise HandTrackerError("HandTracker sudah ditutup.")
        if frame_bgr is None or not hasattr(frame_bgr, "shape"):
            raise ValueError("Frame kamera tidak valid.")

        safe_timestamp = max(int(timestamp_ms), self._last_timestamp_ms + 1)
        self._last_timestamp_ms = safe_timestamp

        try:
            tracking_frame = fit_frame_for_inference(
                frame_bgr,
                self._max_input_size,
                cv2_module=self._cv2,
            )

            rgb_frame = self._cv2.cvtColor(
                tracking_frame, self._cv2.COLOR_BGR2RGB
            )
            image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb_frame)
            result = self._landmarker.detect_for_video(image, safe_timestamp)
        except Exception as exc:
            raise HandTrackerError(f"MediaPipe gagal memproses frame: {exc}") from exc

        return result_to_tracked_hands(result)

    def close(self) -> None:
        """Release MediaPipe resources; safe to call more than once."""

        if self._closed:
            return
        self._closed = True
        landmarker = getattr(self, "_landmarker", None)
        if landmarker is not None:
            landmarker.close()

    def __enter__(self) -> "HandTracker":
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
