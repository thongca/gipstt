"""Thread-safe UDP port allocator for RTP sessions."""

import threading
from typing import Optional


class PortPool:
    """Thread-safe pool for allocating UDP ports for RTP sessions.

    RTP requires even-numbered ports (with RTCP using the next odd port).
    This pool manages allocation and release of even ports from a configured range.

    Args:
        start: Starting port number (must be even). Defaults to 40000.
        end: Ending port number (exclusive). Defaults to 41000.

    Raises:
        ValueError: If start >= end, or if start is odd.
    """

    def __init__(self, start: int = 40000, end: int = 41000):
        if start >= end:
            raise ValueError("start must be less than end")
        if start % 2 != 0:
            raise ValueError("start port must be even")

        self._start = start
        self._end = end

        # Generate all even ports in range
        self._available_ports = set(range(start, end, 2))
        self._allocated_ports = set()
        self._lock = threading.Lock()

    def allocate(self) -> Optional[int]:
        """Allocate an available port from the pool.

        Returns:
            An even port number, or None if pool is exhausted.
        """
        with self._lock:
            if not self._available_ports:
                return None

            port = self._available_ports.pop()
            self._allocated_ports.add(port)
            return port

    def release(self, port: int) -> None:
        """Release a port back to the pool.

        Args:
            port: The port number to release.

        Raises:
            ValueError: If port is not in pool range or is already free.
        """
        with self._lock:
            # Validate port is in range and even
            if port < self._start or port >= self._end or port % 2 != 0:
                raise ValueError(f"Port {port} not in pool range")

            # Check if port is currently allocated
            if port not in self._allocated_ports:
                raise ValueError(f"Port {port} is already free")

            self._allocated_ports.remove(port)
            self._available_ports.add(port)

    def available(self) -> int:
        """Return the number of available ports in the pool.

        Returns:
            Count of free ports.
        """
        with self._lock:
            return len(self._available_ports)
