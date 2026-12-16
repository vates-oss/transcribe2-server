"""A lock whose waiters are served by priority, then in order of arrival."""
import heapq
import itertools
import threading
from contextlib import contextmanager


class PriorityLock:
    """Mutual exclusion where the waiting thread with the lowest priority value goes first.

    Threads of the same priority are served in the order they asked. A thread that
    releases the lock and asks for it again goes behind those already waiting, so
    that long jobs taking the lock once per step let more urgent ones through.
    """

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._busy = False
        self._waiting: list[tuple[int, int]] = []
        self._order = itertools.count()

    @contextmanager
    def hold(self, priority: int):
        with self._condition:
            ticket = (priority, next(self._order))
            heapq.heappush(self._waiting, ticket)
            self._condition.wait_for(lambda: not self._busy and self._waiting[0] == ticket)
            heapq.heappop(self._waiting)
            self._busy = True
        try:
            yield
        finally:
            with self._condition:
                self._busy = False
                self._condition.notify_all()
