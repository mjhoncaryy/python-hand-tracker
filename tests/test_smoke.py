from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "hand_landmarker.task"


def _runtime_is_available() -> bool:
    return all(
        importlib.util.find_spec(module) is not None
        for module in ("cv2", "mediapipe", "numpy")
    )


@unittest.skipUnless(_runtime_is_available(), "dependensi aplikasi belum terpasang")
@unittest.skipUnless(MODEL_PATH.is_file(), "model Hand Landmarker belum tersedia")
class ModelSmokeTests(unittest.TestCase):
    def test_model_loads_and_accepts_one_blank_frame(self):
        import numpy as np

        from hand_tracker import HandTracker

        frame = np.zeros((64, 64, 3), dtype=np.uint8)
        tracker = HandTracker(model_path=MODEL_PATH, max_hands=2)
        try:
            result = tracker.track(frame, timestamp_ms=0)
        finally:
            tracker.close()

        self.assertIsInstance(result, list)


if __name__ == "__main__":
    unittest.main()
