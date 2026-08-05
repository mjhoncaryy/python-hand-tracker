"""Low-latency camera capture that retains only the newest unread frame."""

from __future__ import annotations

from math import isfinite
from threading import Condition, Event, Thread, current_thread
from time import monotonic
from typing import Any


class LatestFrameCapture:
    """Continuously drain a capture backend into one latest-frame slot.

    Frames are identified by an internal generation counter. Each successful
    ``read`` returns a generation newer than the last one delivered; intermediate
    generations are deliberately overwritten to prevent backend queue latency.
    """

    def __init__(self, capture: Any, *, read_timeout_s: float = 2.0) -> None:
        timeout = float(read_timeout_s)
        if not isfinite(timeout) or timeout <= 0.0:
            raise ValueError("read_timeout_s harus berupa durasi positif yang finite.")
        if capture is None or not callable(getattr(capture, "read", None)):
            raise ValueError("Capture harus menyediakan method read().")

        self._capture = capture
        self._read_timeout_s = timeout
        self._condition = Condition()
        self._stop_event = Event()
        self._thread: Thread | None = None

        self._started = False
        self._closed = False
        self._released = False
        self._terminal = False
        self._error: Exception | None = None

        self._latest_frame: Any | None = None
        self._latest_generation = 0
        self._last_delivered_generation = 0

    def start(self) -> "LatestFrameCapture":
        """Start the background drain thread; repeated calls are harmless."""

        with self._condition:
            if self._closed:
                raise RuntimeError("LatestFrameCapture sudah ditutup.")
            if self._started:
                return self

            self._started = True
            self._thread = Thread(
                target=self._drain_capture,
                name="latest-frame-capture",
                daemon=True,
            )
            thread = self._thread
            try:
                # Start while holding the condition so a concurrent close cannot
                # attempt to join a Thread object that has not started yet.
                thread.start()
            except Exception as exc:
                self._thread = None
                self._error = exc
                self._terminal = True
                self._condition.notify_all()
                raise
        return self

    def read(self) -> tuple[bool, Any | None]:
        """Wait for and return a frame newer than the last delivered frame.

        A capture failure, capture exception, close request, or timeout is
        reported as ``(False, None)`` so callers can retain OpenCV's familiar
        capture contract without risking an unbounded wait.
        """

        with self._condition:
            if not self._started:
                raise RuntimeError("Panggil start() sebelum read().")

            deadline = monotonic() + self._read_timeout_s
            while True:
                if self._latest_generation > self._last_delivered_generation:
                    self._last_delivered_generation = self._latest_generation
                    return True, self._latest_frame

                if self._terminal or self._closed:
                    return False, None

                remaining = deadline - monotonic()
                if remaining <= 0.0:
                    return False, None
                self._condition.wait(timeout=remaining)

    def close(self) -> None:
        """Stop capture work, release the backend once, and join without hanging."""

        with self._condition:
            if self._closed:
                return

            self._closed = True
            self._terminal = True
            self._stop_event.set()
            self._condition.notify_all()
            thread = self._thread

            should_release = not self._released
            self._released = True

        # Releasing first is important: many camera backends unblock a pending
        # ``read`` only when the device handle is released from another thread.
        if should_release:
            release = getattr(self._capture, "release", None)
            if callable(release):
                try:
                    release()
                except Exception:
                    pass

        if thread is not None and thread is not current_thread():
            # The worker is daemonized as a final safety net for a backend that
            # ignores release. Keep close bounded even in that pathological case.
            thread.join(timeout=min(max(self._read_timeout_s, 0.05), 1.0))

    def __enter__(self) -> "LatestFrameCapture":
        return self.start()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        del exc_type, exc_value, traceback
        self.close()

    def _drain_capture(self) -> None:
        try:
            while not self._stop_event.is_set():
                try:
                    success, frame = self._capture.read()
                except Exception as exc:
                    self._finish(error=exc)
                    return

                if self._stop_event.is_set():
                    return
                if not success or frame is None:
                    self._finish()
                    return

                with self._condition:
                    if self._closed:
                        return
                    self._latest_frame = frame
                    self._latest_generation += 1
                    self._condition.notify_all()
        finally:
            with self._condition:
                self._terminal = True
                self._condition.notify_all()

    def _finish(self, *, error: Exception | None = None) -> None:
        with self._condition:
            self._error = error
            self._terminal = True
            self._condition.notify_all()
