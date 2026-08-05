from __future__ import annotations

import unittest
from collections import deque
from threading import Condition, Event, Thread
from time import monotonic

from camera_stream import LatestFrameCapture


class _CoordinatedCapture:
    """Capture fake whose reads advance only when a test supplies a result."""

    def __init__(self) -> None:
        self._condition = Condition()
        self._results = deque()
        self._read_count = 0
        self._released = False
        self.read_entered = Event()
        self.release_count = 0

    def read(self):
        self.read_entered.set()
        with self._condition:
            self._condition.wait_for(lambda: self._results or self._released)
            if self._released:
                return False, None
            result = self._results.popleft()
            self._read_count += 1
            self._condition.notify_all()

        if isinstance(result, Exception):
            raise result
        return result

    def supply(self, success: bool, frame=None) -> None:
        with self._condition:
            self._results.append((success, frame))
            self._condition.notify_all()

    def raise_on_read(self, error: Exception) -> None:
        with self._condition:
            self._results.append(error)
            self._condition.notify_all()

    def wait_until_consumed(self, count: int, timeout_s: float = 1.0) -> bool:
        with self._condition:
            return self._condition.wait_for(
                lambda: self._read_count >= count,
                timeout=timeout_s,
            )

    def release(self) -> None:
        with self._condition:
            self.release_count += 1
            self._released = True
            self._condition.notify_all()


class LatestFrameCaptureTests(unittest.TestCase):
    def test_intermediate_frames_are_dropped_in_favor_of_freshest_frame(self):
        capture = _CoordinatedCapture()
        stream = LatestFrameCapture(capture).start()
        self.addCleanup(stream.close)

        capture.supply(True, "frame-1")
        self.assertTrue(capture.wait_until_consumed(1))
        capture.supply(True, "frame-2")
        self.assertTrue(capture.wait_until_consumed(2))
        capture.supply(True, "frame-3")
        self.assertTrue(capture.wait_until_consumed(3))
        # A following terminal result proves the worker has already published
        # frame-3 before this test attempts to consume the single latest slot.
        capture.supply(False, None)
        self.assertTrue(capture.wait_until_consumed(4))

        self.assertEqual(stream.read(), (True, "frame-3"))
        self.assertEqual(stream.read(), (False, None))

    def test_read_blocks_until_the_first_frame_arrives(self):
        capture = _CoordinatedCapture()
        stream = LatestFrameCapture(capture).start()
        self.addCleanup(stream.close)
        self.assertTrue(capture.read_entered.wait(timeout=1.0))

        result = []
        completed = Event()

        def read_once() -> None:
            result.append(stream.read())
            completed.set()

        reader = Thread(target=read_once, daemon=True)
        reader.start()
        self.assertFalse(completed.wait(timeout=0.05))

        capture.supply(True, "first")
        self.assertTrue(completed.wait(timeout=1.0))
        reader.join(timeout=1.0)
        self.assertEqual(result, [(True, "first")])

    def test_capture_failure_unblocks_reader_with_false_result(self):
        capture = _CoordinatedCapture()
        stream = LatestFrameCapture(capture).start()
        self.addCleanup(stream.close)

        capture.supply(False, None)

        self.assertEqual(stream.read(), (False, None))

    def test_capture_exception_unblocks_reader_with_false_result(self):
        capture = _CoordinatedCapture()
        stream = LatestFrameCapture(capture).start()
        self.addCleanup(stream.close)

        capture.raise_on_read(RuntimeError("camera disconnected"))

        self.assertEqual(stream.read(), (False, None))

    def test_read_timeout_returns_without_hanging_and_worker_can_continue(self):
        capture = _CoordinatedCapture()
        stream = LatestFrameCapture(capture, read_timeout_s=0.05).start()
        self.addCleanup(stream.close)

        started = monotonic()
        self.assertEqual(stream.read(), (False, None))
        self.assertLess(monotonic() - started, 0.5)

        capture.supply(True, "after-timeout")
        self.assertEqual(stream.read(), (True, "after-timeout"))

    def test_close_releases_once_unblocks_worker_and_is_idempotent(self):
        capture = _CoordinatedCapture()
        stream = LatestFrameCapture(capture).start()
        self.assertTrue(capture.read_entered.wait(timeout=1.0))
        worker = stream._thread

        stream.close()
        stream.close()

        self.assertEqual(capture.release_count, 1)
        self.assertIsNotNone(worker)
        self.assertFalse(worker.is_alive())
        self.assertEqual(stream.read(), (False, None))

    def test_context_manager_starts_and_closes_capture(self):
        capture = _CoordinatedCapture()

        with LatestFrameCapture(capture) as stream:
            capture.supply(True, "frame")
            self.assertEqual(stream.read(), (True, "frame"))

        self.assertEqual(capture.release_count, 1)


if __name__ == "__main__":
    unittest.main()
