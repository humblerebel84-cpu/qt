from __future__ import annotations

import math
from collections.abc import Iterable

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import MAX_SAFE_INT
from qt_ltc.sim.types import CalibrationEpoch, EpochCompletion, OpenWindow


def validate_open_windows(windows: object, name: str = "open_windows") -> None:
    """Validate that ``windows`` is a tuple of well-typed, in-bounds OpenWindow records."""
    if not isinstance(windows, tuple):
        raise ValueError(f"{name} must be a tuple of OpenWindow")
    for win in windows:
        if not isinstance(win, OpenWindow):
            raise ValueError(f"{name} entries must be OpenWindow instances")
        for val, field in (
            (win.window_id, "window_id"),
            (win.issued_depth, "issued_depth"),
            (win.w, "w"),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0 or val > MAX_SAFE_INT:
                raise ValueError(
                    f"{name}.{field} must be a non-negative integer within I-JSON bounds"
                )
        if not isinstance(win.delta, tuple):
            raise ValueError(f"{name}.delta must be a tuple of integers")
        for q in win.delta:
            if isinstance(q, bool) or not isinstance(q, int) or q < 0 or q > MAX_SAFE_INT:
                raise ValueError(
                    f"{name}.delta[] must be a non-negative integer within I-JSON bounds"
                )
        if isinstance(win.d_eps_drop, bool) or not isinstance(win.d_eps_drop, (int, float)):
            raise ValueError(f"{name}.d_eps_drop must be a finite non-negative number")
        try:
            fval = float(win.d_eps_drop)
        except OverflowError as exc:
            raise ValueError(
                f"{name}.d_eps_drop overflows binary64 float bounds: {win.d_eps_drop!r}"
            ) from exc
        if not math.isfinite(fval) or fval < 0.0:
            raise ValueError(f"{name}.d_eps_drop must be a finite non-negative number")


def round_up_to_logical_boundary(cycle: int, admitted_d: int) -> int:
    """Round a physical QEC cycle up to the next multiple of ``admitted_d``."""
    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
        raise ValueError("cycle must be a non-negative integer")
    if isinstance(admitted_d, bool) or not isinstance(admitted_d, int) or admitted_d <= 0:
        raise ValueError("admitted_d must be a positive integer")
    return ((cycle + admitted_d - 1) // admitted_d) * admitted_d


def assert_awg_commit_aligned(commit_cycle: int, admitted_d: int) -> None:
    """Assert an AWG calibration update commits on a logical-round boundary."""
    if isinstance(commit_cycle, bool) or not isinstance(commit_cycle, int) or commit_cycle < 0:
        raise LtcError.create(
            ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
            "SIM_EPOCH_FENCE_UNALIGNED",
            f"Invalid AWG commit cycle {commit_cycle!r}",
            location="sim.fence",
        )
    if isinstance(admitted_d, bool) or not isinstance(admitted_d, int) or admitted_d <= 0:
        raise LtcError.create(
            ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
            "SIM_EPOCH_FENCE_UNALIGNED",
            f"Invalid admitted_d {admitted_d!r} for AWG alignment",
            location="sim.fence",
        )
    if commit_cycle % admitted_d != 0:
        raise LtcError.create(
            ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
            "SIM_EPOCH_FENCE_UNALIGNED",
            (
                f"AWG write committed at cycle {commit_cycle}, which is not a multiple "
                f"of admitted_d={admitted_d}"
            ),
            location="sim.fence.awg_commit",
            expected=f"multiple of {admitted_d}",
            actual=str(commit_cycle),
        )


class EpochFence:
    """Physical-cycle calibration epoch write fence aligned to logical rounds."""

    def __init__(
        self,
        admitted_d: int,
        D_buf_cyc: int,
        *,
        epoch_id: int = 0,
        opened_cycle: int = 0,
    ) -> None:
        if isinstance(admitted_d, bool) or not isinstance(admitted_d, int) or admitted_d <= 0:
            raise ValueError("admitted_d must be a positive integer")
        if isinstance(D_buf_cyc, bool) or not isinstance(D_buf_cyc, int) or D_buf_cyc <= 0:
            raise ValueError("D_buf_cyc must be a positive integer")
        if isinstance(epoch_id, bool) or not isinstance(epoch_id, int) or epoch_id < 0:
            raise ValueError("epoch_id must be a non-negative integer")
        if isinstance(opened_cycle, bool) or not isinstance(opened_cycle, int) or opened_cycle < 0:
            raise ValueError("opened_cycle must be a non-negative integer")
        self.admitted_d = admitted_d
        self.D_buf_cyc = D_buf_cyc
        self.epoch = CalibrationEpoch(
            epoch_id=epoch_id,
            state="OPEN",
            opened_cycle=opened_cycle,
        )
        self.epochs_committed = 0
        self.last_commit_cycle: int | None = None
        self.history: list[EpochCompletion] = []
        self.pending_commit_completion: EpochCompletion | None = None
        self.physical_commits_executed: int = 0
        self.executed_history: list[EpochCompletion] = []

    @property
    def has_pending_commit(self) -> bool:
        return self.pending_commit_completion is not None

    @property
    def state(self) -> str:
        return self.epoch.state

    @property
    def epoch_id(self) -> int:
        return self.epoch.epoch_id

    @property
    def deadline_cycle(self) -> int | None:
        return self.epoch.deadline_cycle

    @property
    def open_windows(self) -> tuple[OpenWindow, ...]:
        return self.epoch.open_windows

    def request_epoch(
        self,
        cycle: int,
        open_windows: tuple[OpenWindow, ...] = (),
    ) -> CalibrationEpoch:
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
            raise ValueError("cycle must be a non-negative integer")
        validate_open_windows(open_windows, "open_windows")
        if self.epoch.state == "DRAINING":
            raise ValueError("Epoch fence is already draining")
        if self.has_pending_commit:
            raise ValueError(
                f"Epoch fence commit for cycle {self.last_commit_cycle} is pending; "
                "call commit_scheduled_epoch() or abandon_scheduled_epoch() before starting a new epoch"
            )
        if self.last_commit_cycle is not None and cycle < self.last_commit_cycle:
            raise ValueError(
                f"Epoch fence commit pending until cycle {self.last_commit_cycle}; "
                f"cannot open new epoch at cycle {cycle}"
            )
        ordered = tuple(sorted(open_windows, key=lambda window: window.window_id))
        self.epoch = CalibrationEpoch(
            epoch_id=self.epoch.epoch_id,
            state="DRAINING",
            opened_cycle=self.epoch.opened_cycle,
            request_cycle=cycle,
            deadline_cycle=cycle + self.D_buf_cyc,
            commit_cycle=None,
            open_windows=ordered,
        )
        return self.epoch

    def retire_windows(self, window_ids: Iterable[int]) -> None:
        """Mark selected reconciliation windows as retired while draining."""
        if isinstance(window_ids, (str, bytes, bytearray)):
            raise ValueError("window_ids must be an iterable of integers, not str/bytes")
        try:
            iterator = iter(window_ids)
        except TypeError as exc:
            raise ValueError("window_ids must be an iterable of integers") from exc
        retired: set[int] = set()
        for wid in iterator:
            if isinstance(wid, bool) or not isinstance(wid, int) or wid < 0 or wid > MAX_SAFE_INT:
                raise ValueError(
                    "retire_windows entries must be non-negative integers within I-JSON bounds"
                )
            retired.add(wid)
        if self.epoch.state != "DRAINING":
            return
        remaining = tuple(
            window for window in self.epoch.open_windows if window.window_id not in retired
        )
        self.epoch = CalibrationEpoch(
            epoch_id=self.epoch.epoch_id,
            state=self.epoch.state,
            opened_cycle=self.epoch.opened_cycle,
            request_cycle=self.epoch.request_cycle,
            deadline_cycle=self.epoch.deadline_cycle,
            commit_cycle=self.epoch.commit_cycle,
            open_windows=remaining,
        )

    def try_complete_epoch(self, cycle: int) -> EpochCompletion | None:
        """Schedule an aligned EpochCompletion once draining windows retire or hit deadline.

        Note: this schedules the AWG commit for ``completion.commit_cycle >= cycle``
        (blocking new ``request_epoch`` calls before ``last_commit_cycle``); physical AWG
        commit execution at ``commit_cycle`` is recorded via ``commit_scheduled_epoch``.
        """
        if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
            raise ValueError("cycle must be a non-negative integer")
        epoch = self.epoch
        if epoch.state != "DRAINING":
            return None
        if epoch.request_cycle is None or epoch.deadline_cycle is None:
            raise ValueError("Draining epoch is missing request/deadline cycle")
        if cycle < epoch.request_cycle:
            raise ValueError("Cannot complete epoch before its request cycle")
        if cycle < epoch.deadline_cycle and epoch.open_windows:
            return None
        timed_out: tuple[OpenWindow, ...] = ()
        if cycle >= epoch.deadline_cycle and epoch.open_windows:
            timed_out = epoch.open_windows
        elif cycle < epoch.deadline_cycle:
            # All windows retired before the physical-cycle deadline.
            timed_out = ()
        tier2_debit = sum(window.d_eps_drop for window in timed_out)
        commit_cycle = round_up_to_logical_boundary(cycle, self.admitted_d)
        assert_awg_commit_aligned(commit_cycle, self.admitted_d)
        completion = EpochCompletion(
            epoch_id=epoch.epoch_id,
            commit_cycle=commit_cycle,
            timed_out_windows=timed_out,
            tier2_debit=tier2_debit,
        )
        self.last_commit_cycle = commit_cycle
        self.epochs_committed += 1
        self.history.append(completion)
        self.pending_commit_completion = completion
        self.epoch = CalibrationEpoch(
            epoch_id=epoch.epoch_id + 1,
            state="OPEN",
            opened_cycle=commit_cycle,
        )
        return completion

    def commit_scheduled_epoch(self, cycle: int) -> EpochCompletion:
        """Record physical AWG commit execution at the scheduled ``commit_cycle``."""
        if self.pending_commit_completion is None:
            raise ValueError("No scheduled epoch commit is pending")
        completion = self.pending_commit_completion
        assert_awg_commit_aligned(cycle, self.admitted_d)
        if cycle != completion.commit_cycle:
            raise ValueError(
                f"Physical epoch commit cycle {cycle} does not match scheduled commit_cycle "
                f"{completion.commit_cycle}"
            )
        self.physical_commits_executed += 1
        self.executed_history.append(completion)
        self.pending_commit_completion = None
        return completion

    def abandon_scheduled_epoch(self) -> EpochCompletion | None:
        """Cancel a scheduled pending epoch commit when aborted without physical execution."""
        completion = self.pending_commit_completion
        self.pending_commit_completion = None
        return completion


def request_epoch(
    fence: EpochFence,
    cycle: int,
    open_windows: tuple[OpenWindow, ...] = (),
) -> CalibrationEpoch:
    """Module-level wrapper: start draining an epoch fence at ``cycle``."""
    return fence.request_epoch(cycle, open_windows)


def try_complete_epoch(fence: EpochFence, cycle: int) -> EpochCompletion | None:
    """Module-level wrapper: attempt aligned epoch completion at ``cycle``."""
    return fence.try_complete_epoch(cycle)
