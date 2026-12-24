"""A pool of GPUs whose waiters are served by priority, then in order of arrival."""
import heapq
import itertools
import threading
from contextlib import contextmanager


class GpuPool:
    """Hands out GPU indexes 0..size-1; the waiting thread with the lowest priority value goes first.

    Threads of the same priority are served in the order they asked. A thread that
    releases a GPU and asks for one again goes behind those already waiting, so
    that long jobs taking a GPU once per step let more urgent ones through. With
    one GPU, this is a lock.
    """

    def __init__(self, size: int) -> None:
        if size < 1:
            raise ValueError("A GPU pool needs at least one GPU")
        self._condition = threading.Condition()
        self._free = list(range(size))
        self._waiting: list[tuple[int, int]] = []
        self._order = itertools.count()

    @contextmanager
    def hold(self, priority: int):
        """Wait for a free GPU and yield its index."""
        with self._condition:
            ticket = (priority, next(self._order))
            heapq.heappush(self._waiting, ticket)
            self._condition.wait_for(lambda: self._free and self._waiting[0] == ticket)
            heapq.heappop(self._waiting)
            gpu = self._free.pop(0)
            # Another GPU may still be free for the next waiter.
            self._condition.notify_all()
        try:
            yield gpu
        finally:
            with self._condition:
                self._free.append(gpu)
                self._free.sort()
                self._condition.notify_all()
