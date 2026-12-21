from __future__ import annotations

import heapq
from dataclasses import dataclass

from qt_ltc.sim.types import (
    BufferTickEvent,
    CommitSeamEvent,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    HeadroomExhaustedEvent,
    HeraldEvent,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimEvent,
    Tier1DiscardEvent,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
)

PRIORITY_VERDICT = 0
PRIORITY_DEFECT = 1
PRIORITY_EPOCH = 2
PRIORITY_BUFFER = 3
PRIORITY_TIMEOUT = 4


def event_priority(event: SimEvent) -> int:
    """Return the fixed v1.0 scheduler priority for ``event``."""
    if isinstance(
        event,
        (
            VerdictOntimeEvent,
            VerdictLateEvent,
            RerouteCompleteEvent,
            ResetCompleteEvent,
        ),
    ):
        return PRIORITY_VERDICT
    if isinstance(
        event, (DefectEvent, ProfileMismatchEvent, Tier1DiscardEvent, HeadroomExhaustedEvent)
    ):
        return PRIORITY_DEFECT
    if isinstance(event, (EpochRequestEvent, EpochCommitEvent)):
        return PRIORITY_EPOCH
    if isinstance(event, (HeraldEvent, BufferTickEvent, CommitSeamEvent)):
        return PRIORITY_BUFFER
    if isinstance(event, WaitTimeoutEvent):
        return PRIORITY_TIMEOUT
    raise TypeError(f"Unsupported simulator event type: {type(event).__name__}")


@dataclass(frozen=True, slots=True)
class ScheduledEvent:
    cycle: int
    priority: int
    seq: int
    event: SimEvent

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ScheduledEvent):
            return NotImplemented
        return (self.cycle, self.priority, self.seq) < (other.cycle, other.priority, other.seq)


class SimScheduler:
    """Deterministic binary-heap scheduler ordered by ``(cycle, priority, seq)``."""

    def __init__(self) -> None:
        self._heap: list[ScheduledEvent] = []
        self._next_seq: int = 0

    def __len__(self) -> int:
        return len(self._heap)

    def schedule(self, cycle: int, priority: int, event: SimEvent) -> ScheduledEvent:
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
            raise ValueError("Scheduled cycle must be a non-negative integer")
        if (
            isinstance(priority, bool)
            or not isinstance(priority, int)
            or priority not in (0, 1, 2, 3, 4)
        ):
            raise ValueError("Scheduler priority must be an integer in 0..4")
        item = ScheduledEvent(cycle=cycle, priority=priority, seq=self._next_seq, event=event)
        self._next_seq += 1
        heapq.heappush(self._heap, item)
        return item

    def schedule_event(self, cycle: int, event: SimEvent) -> ScheduledEvent:
        return self.schedule(cycle, event_priority(event), event)

    def pop_next(self) -> ScheduledEvent | None:
        if not self._heap:
            return None
        return heapq.heappop(self._heap)

    def peek_cycle(self) -> int | None:
        if not self._heap:
            return None
        return self._heap[0].cycle

    def pop_batch_at_cycle(self, cycle: int) -> tuple[ScheduledEvent, ...]:
        """Pop all events scheduled exactly at ``cycle`` in heap order."""
        items: list[ScheduledEvent] = []
        while self._heap and self._heap[0].cycle == cycle:
            items.append(heapq.heappop(self._heap))
        return tuple(items)


def pop_batch_at_cycle(scheduler: SimScheduler, cycle: int) -> tuple[ScheduledEvent, ...]:
    """Module-level wrapper for :meth:`SimScheduler.pop_batch_at_cycle`."""
    return scheduler.pop_batch_at_cycle(cycle)
