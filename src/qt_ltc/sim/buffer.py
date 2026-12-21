from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import replace

from qt_ltc.core.constants import compute_t_expire_cyc
from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import MAX_SAFE_INT
from qt_ltc.core.model import RendezvousPolicy
from qt_ltc.sim.types import (
    ActiveMerge,
    BufferHeraldResult,
    BufferSlot,
    BufferSlotState,
    CommitResult,
    SeamBatchMode,
)


def validate_seam_mode(mode: str) -> None:
    """Fail closed for typed but runtime-unsupported seam modes."""
    if mode == "full_batch":
        return
    if mode == "refill" or mode == "refill_seam_batch":
        raise LtcError.create(
            ErrorCode.SIM_UNSUPPORTED_SEAM_MODE,
            "SIM_SEAM_MODE",
            "Seam mode 'refill' is typed but unsupported by the v1.0 runtime supervisor simulator",
            location="sim.buffer",
            expected="full_batch",
            actual=mode,
        )
    raise LtcError.create(
        ErrorCode.SIM_UNSUPPORTED_SEAM_MODE,
        "SIM_SEAM_MODE",
        f"Unsupported seam batch mode {mode!r}",
        location="sim.buffer",
        expected="full_batch",
        actual=mode,
    )


def _tau_coh_cyc(policy: RendezvousPolicy, tau_se_ns: int) -> float:
    if isinstance(tau_se_ns, bool) or not isinstance(tau_se_ns, int) or tau_se_ns <= 0:
        raise ValueError("tau_se_ns must be a positive integer")
    tau_coh_us = policy.tau_coh_us
    if isinstance(tau_coh_us, bool) or not isinstance(tau_coh_us, (int, float)):
        raise ValueError("policy.tau_coh_us must be finite and positive")
    tau_val = float(tau_coh_us)
    if not math.isfinite(tau_val) or tau_val <= 0.0:
        raise ValueError("policy.tau_coh_us must be finite and positive")
    return (tau_val * 1000.0) / float(tau_se_ns)


def compute_t_expire_for_fidelity(
    f0: float,
    policy: RendezvousPolicy,
    tau_se_ns: int,
) -> int | None:
    """Exact SPEC T_expire_cyc formula for an arbitrary heralded fidelity F0."""
    if isinstance(f0, bool) or not isinstance(f0, (int, float)):
        return None
    try:
        fval = float(f0)
        f_discard = float(policy.f_discard)
        if (
            not math.isfinite(fval)
            or not math.isfinite(f_discard)
            or fval <= 0.25
            or fval > 1.0
            or f_discard <= 0.25
        ):
            return None
        ratio = (fval - 0.25) / (f_discard - 0.25)
        if not math.isfinite(ratio) or ratio <= 1.0:
            return 0
        tau_coh_cyc = _tau_coh_cyc(policy, tau_se_ns)
        log_ratio = math.log(ratio)
        raw = tau_coh_cyc * log_ratio
        if not math.isfinite(raw):
            return None
        return math.floor(raw)
    except (OverflowError, ValueError, ZeroDivisionError):
        return None


def compute_t_cross_cyc(f0: float, policy: RendezvousPolicy, tau_se_ns: int) -> int:
    """Return exact floor cycle offset at which F(t) crosses below F_cross."""
    if isinstance(f0, bool) or not isinstance(f0, (int, float)):
        return 0
    try:
        fval = float(f0)
        f_cross = float(policy.f_cross)
        if not math.isfinite(fval) or not math.isfinite(f_cross):
            return 0
        if fval <= 0.25 or fval > 1.0 or fval <= f_cross or f_cross <= 0.25:
            return 0
        ratio = (fval - 0.25) / (f_cross - 0.25)
        if not math.isfinite(ratio) or ratio <= 1.0:
            return 0
        tau_coh_cyc = _tau_coh_cyc(policy, tau_se_ns)
        raw = tau_coh_cyc * math.log(ratio)
        if not math.isfinite(raw):
            return 0
        return math.floor(raw)
    except (OverflowError, ValueError, ZeroDivisionError):
        return 0


class BufferManager:
    """Asynchronous direct -> distill -> discard entanglement pool manager."""

    def __init__(
        self,
        policy: RendezvousPolicy,
        tau_se_ns: int,
        *,
        distillation_ratio: int = 5,
        mode: SeamBatchMode = "full_batch",
        select: str | None = None,
        reserved_slot_ids: Iterable[int] = (),
    ) -> None:
        validate_seam_mode(mode)
        if (
            isinstance(distillation_ratio, bool)
            or not isinstance(distillation_ratio, int)
            or distillation_ratio < 1
        ):
            raise ValueError("distillation_ratio must be a positive integer")
        if isinstance(tau_se_ns, bool) or not isinstance(tau_se_ns, int) or tau_se_ns <= 0:
            raise ValueError("tau_se_ns must be a positive integer")
        if compute_t_expire_cyc(policy, tau_se_ns) is None:
            raise ValueError("Invalid policy/tau_se_ns for buffer TTL computation")
        reserved_set: set[int] = set()
        for sid in reserved_slot_ids:
            if isinstance(sid, bool) or not isinstance(sid, int) or sid < 0 or sid > MAX_SAFE_INT:
                raise ValueError(f"Invalid reserved slot_id {sid!r}")
            reserved_set.add(sid)
        self.policy = policy
        self.tau_se_ns = tau_se_ns
        self.distillation_ratio = distillation_ratio
        self.mode: SeamBatchMode = mode
        chosen_select = policy.select if select is None else select
        if chosen_select not in ("oldest_direct", "freshest_direct"):
            raise ValueError("Buffer selection must be 'oldest_direct' or 'freshest_direct'")
        self.select = chosen_select
        self.slots: dict[int, BufferSlot] = {}
        self.reserved_slot_ids: frozenset[int] = frozenset(reserved_set)
        self.active_merges: list[ActiveMerge] = []
        self.next_slot_id = 0
        self.next_merge_id = 0
        self.pairs_heralded = 0
        self.pairs_distilled = 0
        self.pairs_consumed = 0
        self.pairs_evicted = 0
        self.pairs_dropped_below_discard = 0
        self.merges_committed = 0

    @property
    def watermark_pairs(self) -> int:
        return self.policy.watermark_pairs

    def herald_pair(
        self,
        f0: float,
        cycle: int,
        *,
        slot_id: int | None = None,
    ) -> BufferHeraldResult:
        return herald_pair(self, f0, cycle, slot_id=slot_id)

    def buffer_tick(self, cycle: int) -> tuple[BufferSlot, ...]:
        return buffer_tick(self, cycle)

    def try_commit_full_batch(
        self,
        seam_d: int,
        cycle: int,
        *,
        select: str | None = None,
        mode: SeamBatchMode | None = None,
    ) -> CommitResult:
        return try_commit_full_batch(self, seam_d, cycle, select=select, mode=mode)

    def check_active_merges(self, cycle: int) -> tuple[ActiveMerge, ...]:
        return check_active_merges(self, cycle)

    def ready_count(self, cycle: int) -> int:
        advance_aging(self, cycle)
        return sum(1 for slot in self.slots.values() if slot.state == "HERALDED_DIRECT")


def _allocate_next_slot_id(manager: BufferManager) -> int:
    candidate = manager.next_slot_id
    if isinstance(candidate, bool) or not isinstance(candidate, int) or candidate < 0:
        raise ValueError("BufferManager.next_slot_id must be a non-negative integer")
    while candidate <= MAX_SAFE_INT and (
        candidate in manager.slots or candidate in manager.reserved_slot_ids
    ):
        candidate += 1
    if candidate > MAX_SAFE_INT:
        raise ValueError("Auto-allocated buffer slot_id exceeds MAX_SAFE_INT")
    manager.next_slot_id = candidate + 1
    return candidate


def herald_pair(
    manager: BufferManager,
    f0: float,
    cycle: int,
    *,
    slot_id: int | None = None,
) -> BufferHeraldResult:
    """Herald one entangled pair; drop below F_discard as informational effect."""
    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0 or cycle > MAX_SAFE_INT:
        raise ValueError("cycle must be a non-negative integer within I-JSON bounds")
    policy = manager.policy
    if isinstance(f0, bool) or not isinstance(f0, (int, float)):
        raise ValueError("Heralded pair fidelity f0 must be a numeric int or float")
    try:
        fval = float(f0)
    except OverflowError:
        fval = math.nan
    below_discard = (
        not math.isfinite(fval) or fval <= 0.25 or fval > 1.0 or fval <= float(policy.f_discard)
    )
    if below_discard:
        manager.pairs_dropped_below_discard += 1
        return BufferHeraldResult(
            accepted=False,
            slot=None,
            code=ErrorCode.SIM_PAIR_BELOW_DISCARD,
            message=(
                f"Dropped heralded pair (F0={f0!r}) outside usable range "
                f"(max(0.25, F_discard={policy.f_discard!r}), 1.0] "
                f"(informational, not a guard violation)"
            ),
        )
    t_expire = compute_t_expire_for_fidelity(fval, policy, manager.tau_se_ns)
    if t_expire is None:
        manager.pairs_dropped_below_discard += 1
        return BufferHeraldResult(
            accepted=False,
            slot=None,
            code=ErrorCode.SIM_PAIR_BELOW_DISCARD,
            message=f"Dropped heralded pair with invalid TTL inputs F0={f0!r}",
        )
    t_cross = compute_t_cross_cyc(fval, policy, manager.tau_se_ns)
    initial_state: BufferSlotState = (
        "HERALDED_DIRECT" if fval >= float(policy.f_cross) else "HERALDED_DISTILL"
    )
    if slot_id is None:
        assigned_id = _allocate_next_slot_id(manager)
    else:
        if (
            isinstance(slot_id, bool)
            or not isinstance(slot_id, int)
            or slot_id < 0
            or slot_id > MAX_SAFE_INT
            or slot_id in manager.slots
        ):
            raise ValueError(f"Invalid or duplicate buffer slot_id {slot_id!r}")
        assigned_id = slot_id
    slot = BufferSlot(
        slot_id=assigned_id,
        f0=fval,
        arrival_cycle=cycle,
        t_expire_cyc=t_expire,
        t_cross_cyc=t_cross,
        state=initial_state,
    )
    manager.slots[assigned_id] = slot
    manager.pairs_heralded += 1
    return BufferHeraldResult(
        accepted=True,
        slot=slot,
        code=None,
        message="Pair heralded into comm buffer",
    )


def advance_aging(manager: BufferManager, cycle: int) -> None:
    """Apply strictly one-directional DIRECT -> DISTILL -> EVICTED aging."""
    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
        raise ValueError("cycle must be a non-negative integer")
    for slot_id in sorted(manager.slots):
        slot = manager.slots[slot_id]
        if slot.state in ("CONSUMED", "EVICTED"):
            continue
        age_cyc = max(0, cycle - slot.arrival_cycle)
        if age_cyc > slot.t_expire_cyc:
            manager.slots[slot_id] = replace(slot, state="EVICTED")
            manager.pairs_evicted += 1
            continue
        if slot.state == "HERALDED_DIRECT" and age_cyc > slot.t_cross_cyc:
            manager.slots[slot_id] = replace(slot, state="HERALDED_DISTILL")


def ready_direct_slots(manager: BufferManager, cycle: int) -> tuple[BufferSlot, ...]:
    advance_aging(manager, cycle)
    ready = [
        slot
        for slot in manager.slots.values()
        if slot.state == "HERALDED_DIRECT" and cycle - slot.arrival_cycle <= slot.t_expire_cyc
    ]
    if manager.select == "oldest_direct":
        ready.sort(key=lambda slot: (slot.arrival_cycle, slot.slot_id))
    else:
        ready.sort(key=lambda slot: (-slot.arrival_cycle, -slot.slot_id))
    return tuple(ready)


def _ready_count_no_age(manager: BufferManager, cycle: int) -> int:
    return sum(
        1
        for slot in manager.slots.values()
        if slot.state == "HERALDED_DIRECT" and cycle - slot.arrival_cycle <= slot.t_expire_cyc
    )


def buffer_tick(manager: BufferManager, cycle: int) -> tuple[BufferSlot, ...]:
    """Asynchronous buffer aging + gated background distillation.

    Distillation runs only inside this tick (never inside a compute patch step)
    and only while ``ready_count() < watermark_pairs``. ``distillation_ratio``
    (EXPEDIENT v1.0 default 5) HERALDED_DISTILL inputs yield one new
    HERALDED_DIRECT pair at ``F' = 1 - (1 - F_avg) / 4``.
    """
    advance_aging(manager, cycle)
    added: list[BufferSlot] = []
    ratio = manager.distillation_ratio
    if ratio < 1:
        return ()
    while _ready_count_no_age(manager, cycle) < manager.watermark_pairs:
        distill_ids = [
            slot.slot_id
            for slot in sorted(
                manager.slots.values(),
                key=lambda slot: (slot.arrival_cycle, slot.slot_id),
            )
            if slot.state == "HERALDED_DISTILL" and cycle - slot.arrival_cycle <= slot.t_expire_cyc
        ]
        if len(distill_ids) < ratio:
            break
        # Deterministically take the oldest distill inputs.
        group_ids = distill_ids[:ratio]
        group = [manager.slots[sid] for sid in group_ids]
        for sid in group_ids:
            manager.slots[sid] = replace(manager.slots[sid], state="CONSUMED")
        manager.pairs_consumed += len(group_ids)
        avg_f0 = sum(slot.f0 for slot in group) / float(ratio)
        new_f0 = 1.0 - (1.0 - avg_f0) / 4.0
        if new_f0 > 1.0:
            new_f0 = 1.0
        t_expire = compute_t_expire_for_fidelity(new_f0, manager.policy, manager.tau_se_ns)
        if t_expire is None:
            raise ValueError("Distilled fidelity produced invalid TTL")
        t_cross = compute_t_cross_cyc(new_f0, manager.policy, manager.tau_se_ns)
        new_id = _allocate_next_slot_id(manager)
        new_slot = BufferSlot(
            slot_id=new_id,
            f0=new_f0,
            arrival_cycle=cycle,
            t_expire_cyc=t_expire,
            t_cross_cyc=t_cross,
            state="HERALDED_DIRECT",
        )
        manager.slots[new_id] = new_slot
        manager.pairs_distilled += 1
        added.append(new_slot)
    return tuple(added)


def try_commit_full_batch(
    manager: BufferManager,
    seam_d: int,
    cycle: int,
    *,
    select: str | None = None,
    mode: SeamBatchMode | None = None,
) -> CommitResult:
    """Attempt a starvation-free full-batch seam commit (SPEC Section 4.5)."""
    validate_seam_mode(manager.mode if mode is None else mode)
    if isinstance(seam_d, bool) or not isinstance(seam_d, int) or seam_d <= 0:
        raise ValueError("seam_d must be a positive integer")
    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
        raise ValueError("cycle must be a non-negative integer")
    chosen_select = manager.select if select is None else select
    if chosen_select not in ("oldest_direct", "freshest_direct"):
        raise ValueError("select must be 'oldest_direct' or 'freshest_direct'")
    required_batch = seam_d * (2 * seam_d - 1)
    advance_aging(manager, cycle)
    ready = [
        slot
        for slot in manager.slots.values()
        if slot.state == "HERALDED_DIRECT" and cycle - slot.arrival_cycle <= slot.t_expire_cyc
    ]
    if chosen_select == "oldest_direct":
        ready.sort(key=lambda slot: (slot.arrival_cycle, slot.slot_id))
    else:
        ready.sort(key=lambda slot: (-slot.arrival_cycle, -slot.slot_id))
    if len(ready) < required_batch:
        min_ttl = min(
            (slot.t_expire_cyc - (cycle - slot.arrival_cycle) for slot in ready),
            default=0,
        )
        return CommitResult(
            committed=False,
            slot_ids=(),
            reason="insufficient_pairs",
            min_remaining_ttl_cyc=min_ttl,
            merge=None,
        )
    selected = ready[:required_batch]
    min_ttl = min(slot.t_expire_cyc - (cycle - slot.arrival_cycle) for slot in selected)
    if min_ttl < seam_d:
        return CommitResult(
            committed=False,
            slot_ids=(),
            reason="ttl_guard",
            min_remaining_ttl_cyc=min_ttl,
            merge=None,
        )
    selected_ids = tuple(slot.slot_id for slot in selected)
    safe_expiry = min(slot.arrival_cycle + slot.t_expire_cyc for slot in selected)
    for slot in selected:
        manager.slots[slot.slot_id] = replace(slot, state="CONSUMED")
    manager.pairs_consumed += len(selected_ids)
    merge = ActiveMerge(
        merge_id=manager.next_merge_id,
        slot_ids=selected_ids,
        commit_cycle=cycle,
        seam_d=seam_d,
        end_cycle=cycle + seam_d,
        safe_expiry_cycle=safe_expiry,
    )
    manager.next_merge_id += 1
    manager.active_merges.append(merge)
    manager.merges_committed += 1
    return CommitResult(
        committed=True,
        slot_ids=selected_ids,
        reason="committed",
        min_remaining_ttl_cyc=min_ttl,
        merge=merge,
    )


def check_active_merges(manager: BufferManager, cycle: int) -> tuple[ActiveMerge, ...]:
    """Assert no committed seam batch expires mid-merge (SIM_SEAM_STARVATION)."""
    if isinstance(cycle, bool) or not isinstance(cycle, int) or cycle < 0:
        raise ValueError("cycle must be a non-negative integer")
    remaining: list[ActiveMerge] = []
    for merge in sorted(manager.active_merges, key=lambda item: item.merge_id):
        if merge.safe_expiry_cycle < merge.end_cycle:
            raise LtcError.create(
                ErrorCode.SIM_SEAM_STARVATION,
                "SIM_SEAM_STARVATION",
                (
                    f"Committed seam merge {merge.merge_id} pair expiry cycle "
                    f"{merge.safe_expiry_cycle} precedes end cycle {merge.end_cycle} "
                    f"(checked at cycle {cycle})"
                ),
                location=f"sim.buffer.merge[{merge.merge_id}]",
                expected=f"expiry_cycle >= end_cycle ({merge.end_cycle})",
                actual=f"expiry_cycle={merge.safe_expiry_cycle}",
            )
        if cycle >= merge.end_cycle:
            continue
        remaining.append(merge)
    manager.active_merges = remaining
    return tuple(remaining)


def buffer_summary_counts(manager: BufferManager) -> dict[str, int]:
    return {
        "pairs_heralded": manager.pairs_heralded,
        "pairs_distilled": manager.pairs_distilled,
        "pairs_consumed": manager.pairs_consumed,
        "pairs_evicted": manager.pairs_evicted,
        "pairs_dropped_below_discard": manager.pairs_dropped_below_discard,
        "merges_committed": manager.merges_committed,
        "active_merges_at_end": len(manager.active_merges),
    }
