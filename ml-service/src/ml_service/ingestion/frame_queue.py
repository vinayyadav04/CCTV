"""Bounded latest-frame queue that drops stale frames under backpressure."""

from __future__ import annotations

from collections import deque
import threading

from ml_service.config.models import FramePacket


class BoundedLatestFrameQueue:
    """Thread-safe bounded queue that evicts the oldest frame when full."""

    def __init__(self, max_size: int = 2) -> None:
        if max_size < 1:
            raise ValueError("max_size must be >= 1")
        self._max_size = max_size
        self._buffer: deque[FramePacket] = deque()
        self._condition = threading.Condition()
        self._received_count = 0
        self._dropped_count = 0

    def push(self, packet: FramePacket) -> bool:
        """Push a frame, evicting the oldest frame if at capacity.

        Returns True if an older frame was dropped, False otherwise.
        """
        dropped = False
        with self._condition:
            self._received_count += 1
            if len(self._buffer) >= self._max_size:
                self._buffer.popleft()
                self._dropped_count += 1
                dropped = True
            self._buffer.append(packet)
            self._condition.notify()
        return dropped

    def pop_latest(self, timeout: float | None = None) -> FramePacket | None:
        """Pop the newest available frame, discarding any older queued frames."""
        with self._condition:
            if not self._buffer:
                self._condition.wait(timeout=timeout)
            if not self._buffer:
                return None
            # Prefer the latest frame; count any skipped older frames as dropped.
            skipped = len(self._buffer) - 1
            if skipped > 0:
                self._dropped_count += skipped
            latest = self._buffer.pop()
            self._buffer.clear()
            return latest

    @property
    def stats(self) -> tuple[int, int, int]:
        """Return (current_depth, received_count, dropped_count)."""
        with self._condition:
            return len(self._buffer), self._received_count, self._dropped_count
