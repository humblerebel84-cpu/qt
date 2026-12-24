from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Literal

from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import (
    AdmittedContract,
    DefectEnvelope,
    FaultClass,
    ProfileFingerprint,
    RendezvousPolicy,
    TemplateEntry,
)

type ComponentStateName = Literal[
    "RUNNING",
    "DEGRADED",
    "FENCED",
    "REROUTING",
    "RESETTING",
    "ABORTED",
]
type BufferSlotState = Literal["HERALDED_DIRECT", "HERALDED_DISTILL", "CONSUMED", "EVICTED"]
type SlotPhase = Literal["ISOLATED", "MERGE_COMMITTED", "ENTANGLED"]
type EpochState = Literal["OPEN", "DRAINING", "COMMITTED"]
type BranchPolicy = Literal["worst_case", "seeded"]
type SeamBatchMode = Literal["full_batch", "refill"]


@dataclass(frozen=True, slots=True)
class SimConfig:
    """v1.0 discrete-event supervisor simulator configuration.

    ``distillation_ratio = 5`` is the documented EXPEDIENT v1.0 model: five
    HERALDED_DISTILL input pairs are consumed to produce one HERALDED_DIRECT
    output pair at fidelity ``1 - (1 - F0) / 4``.
    """

    distillation_ratio: int = 5
    branch_policy: BranchPolicy = "worst_case"
    seed: int = 0
    entry_func: str | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.distillation_ratio, bool)
            or not isinstance(self.distillation_ratio, int)
            or self.distillation_ratio < 1
        ):
            raise ValueError("SimConfig.distillation_ratio must be a positive integer")
        if self.branch_policy not in ("worst_case", "seeded"):
            raise ValueError("SimConfig.branch_policy must be 'worst_case' or 'seeded'")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ValueError("SimConfig.seed must be an integer")
        if self.entry_func is not None and (
            not isinstance(self.entry_func, str) or not self.entry_func
        ):
            raise ValueError("SimConfig.entry_func must be a non-empty string or None")


@dataclass(frozen=True, slots=True)
class BufferSlot:
    slot_id: int
    f0: float
    arrival_cycle: int
    t_expire_cyc: int
    t_cross_cyc: int
    state: BufferSlotState


@dataclass(frozen=True, slots=True)
class BufferHeraldResult:
    accepted: bool
    slot: BufferSlot | None
    code: ErrorCode | None
    message: str


@dataclass(frozen=True, slots=True)
class ActiveMerge:
    merge_id: int
    slot_ids: tuple[int, ...]
    commit_cycle: int
    seam_d: int
    end_cycle: int
    safe_expiry_cycle: int


@dataclass(frozen=True, slots=True)
class CommitResult:
    committed: bool
    slot_ids: tuple[int, ...]
    reason: str
    min_remaining_ttl_cyc: int
    merge: ActiveMerge | None = None


@dataclass(frozen=True, slots=True)
class OpenWindow:
    window_id: int
    issued_depth: int
    delta: tuple[int, ...] = ()
    w: int = 0
    d_eps_drop: float = 0.0


@dataclass(frozen=True, slots=True)
class CalibrationEpoch:
    epoch_id: int
    state: EpochState
    opened_cycle: int
    request_cycle: int | None = None
    deadline_cycle: int | None = None
    commit_cycle: int | None = None
    open_windows: tuple[OpenWindow, ...] = ()


@dataclass(frozen=True, slots=True)
class EpochCompletion:
    epoch_id: int
    commit_cycle: int
    timed_out_windows: tuple[OpenWindow, ...]
    tier2_debit: float


@dataclass(frozen=True, slots=True)
class Incident:
    cycle: int
    tier: int
    kind: str
    component_id: int
    detail: str
    debit: float = 0.0


@dataclass(frozen=True, slots=True)
class GuardViolation:
    cycle: int
    code: ErrorCode
    message: str


@dataclass(frozen=True, slots=True)
class ComponentState:
    component_id: int
    state: ComponentStateName
    eps_remaining: float
    delta: tuple[int, ...]
    residual_delta: tuple[int, ...]
    active_template_id: int
    d_eff: int
    p_cyc: float
    w_cut: int
    t_dec_ns: int
    eps_suffix: float
    n_idle_cyc: int = 0
    d_buf_effective: int = 0
    pending_delta: tuple[int, ...] | None = None


@dataclass(frozen=True, slots=True)
class VerdictOntimeEvent:
    cycle: int
    component_id: int
    delta: tuple[int, ...]
    w: int


@dataclass(frozen=True, slots=True)
class VerdictLateEvent:
    cycle: int
    component_id: int
    delta: tuple[int, ...]
    w: int


@dataclass(frozen=True, slots=True)
class DefectEvent:
    cycle: int
    component_id: int
    delta_new: tuple[int, ...]
    fault_class: FaultClass
    cluster_size: int = 1
    slot_phase: SlotPhase | None = None
    slot_id: int | None = None
    confined_to_ancilla: bool = False
    separable: bool = False


@dataclass(frozen=True, slots=True)
class HeadroomExhaustedEvent:
    cycle: int
    component_id: int


@dataclass(frozen=True, slots=True)
class EpochRequestEvent:
    cycle: int
    component_id: int
    epoch_id: int = 0
    open_windows: tuple[OpenWindow, ...] = ()


@dataclass(frozen=True, slots=True)
class EpochCommitEvent:
    cycle: int
    component_id: int
    epoch_id: int = 0
    tier2_debit: float = 0.0
    timed_out_windows: tuple[OpenWindow, ...] = ()


@dataclass(frozen=True, slots=True)
class ProfileMismatchEvent:
    cycle: int
    component_id: int
    faster: bool
    new_profile_hash: str
    new_D_buf_cyc: int
    oldest_open_window_depth: int = 0
    latency_regressed: bool = False


@dataclass(frozen=True, slots=True)
class WaitTimeoutEvent:
    cycle: int
    component_id: int
    reason: str = ""
    confined: bool = False


@dataclass(frozen=True, slots=True)
class RerouteCompleteEvent:
    cycle: int
    component_id: int


@dataclass(frozen=True, slots=True)
class ResetCompleteEvent:
    cycle: int
    component_id: int


@dataclass(frozen=True, slots=True)
class Tier1DiscardEvent:
    cycle: int
    component_id: int
    slot_id: int
    phase: SlotPhase


@dataclass(frozen=True, slots=True)
class HeraldEvent:
    cycle: int
    f0: float
    slot_id: int | None = None


@dataclass(frozen=True, slots=True)
class BufferTickEvent:
    cycle: int


@dataclass(frozen=True, slots=True)
class CommitSeamEvent:
    cycle: int
    seam_d: int
    component_id: int = 0


type SimEvent = (
    VerdictOntimeEvent
    | VerdictLateEvent
    | DefectEvent
    | HeadroomExhaustedEvent
    | EpochRequestEvent
    | EpochCommitEvent
    | ProfileMismatchEvent
    | WaitTimeoutEvent
    | RerouteCompleteEvent
    | ResetCompleteEvent
    | Tier1DiscardEvent
    | HeraldEvent
    | BufferTickEvent
    | CommitSeamEvent
)


@dataclass(frozen=True, slots=True)
class ScheduledStressEvent:
    cycle: int
    event: SimEvent


@dataclass(frozen=True, slots=True)
class TransitionContext:
    envelope: DefectEnvelope
    policy: RendezvousPolicy
    profile: ProfileFingerprint
    admitted: AdmittedContract
    templates: tuple[TemplateEntry, ...]
    active_patches: int
    resid_template_id: int


@dataclass(frozen=True, slots=True)
class SimEffectRecord:
    cycle: int
    component_id: int
    effect: str


@dataclass(frozen=True, slots=True)
class TransitionResult:
    state: ComponentState
    incidents: tuple[Incident, ...] = ()
    guard_violations: tuple[GuardViolation, ...] = ()
    effects: tuple[str, ...] = ()
    queued_events: tuple[SimEvent, ...] = ()


@dataclass(frozen=True, slots=True)
class SimulationResult:
    sim_version: str
    verdict: str
    input_snapshot: dict[str, JsonValue]
    total_cycles: int
    eps_remaining_final: float
    accumulated_hazards: float
    incidents: tuple[Incident, ...]
    guard_violations: tuple[GuardViolation, ...]
    final_component_states: tuple[ComponentState, ...]
    summary_counts: dict[str, int]
    buffer_counters: dict[str, int]
    epochs_committed: int
    active_merges_at_end: int
    effects: tuple[SimEffectRecord, ...] = ()
    live_buffer_slots: tuple[BufferSlot, ...] = ()
    witness_verified: bool = False
    qir_verified: bool = False
    truncated: bool = False
    horizon_cap_exceeded: dict[str, JsonValue] | None = None

    def final_component_state(self, component_id: int) -> ComponentStateName:
        for comp in self.final_component_states:
            if comp.component_id == component_id:
                return comp.state
        raise KeyError(component_id)

    def to_audit_log(self, *, include_traces: bool = False) -> dict[str, JsonValue]:
        tier_counts = {1: 0, 2: 0, 3: 0, 4: 0}
        for incident in self.incidents:
            if incident.tier in tier_counts:
                tier_counts[incident.tier] += 1
        incidents_list: list[dict[str, JsonValue]] = [
            {
                "cycle": incident.cycle,
                "tier": incident.tier,
                "kind": incident.kind,
                "component_id": incident.component_id,
                "detail": incident.detail,
                "debit": incident.debit,
            }
            for incident in self.incidents
        ]
        guard_list: list[dict[str, JsonValue]] = [
            {
                "cycle": violation.cycle,
                "code": violation.code.value,
                "message": violation.message,
            }
            for violation in self.guard_violations
        ]
        comp_list: list[dict[str, JsonValue]] = []
        for comp in self.final_component_states:
            comp_list.append(
                {
                    "component_id": comp.component_id,
                    "state": comp.state,
                    "eps_remaining": comp.eps_remaining,
                    "delta": list(comp.delta),
                    "active_template_id": comp.active_template_id,
                    "d_eff": comp.d_eff,
                    "p_cyc": comp.p_cyc,
                    "w_cut": comp.w_cut,
                    "t_dec_ns": comp.t_dec_ns,
                    "n_idle_cyc": comp.n_idle_cyc,
                }
            )
        summary: dict[str, JsonValue] = {
            "accumulated_hazards": self.accumulated_hazards,
            "tier1_incidents": tier_counts[1],
            "tier2_incidents": tier_counts[2],
            "tier3_incidents": tier_counts[3],
            "tier4_incidents": tier_counts[4],
            "pairs_heralded": self.buffer_counters.get("pairs_heralded", 0),
            "pairs_distilled": self.buffer_counters.get("pairs_distilled", 0),
            "pairs_consumed": self.buffer_counters.get("pairs_consumed", 0),
            "pairs_evicted": self.buffer_counters.get("pairs_evicted", 0),
            "pairs_dropped_below_discard": self.buffer_counters.get(
                "pairs_dropped_below_discard", 0
            ),
            "merges_committed": self.buffer_counters.get("merges_committed", 0),
            "epochs_committed": self.epochs_committed,
            "active_merges_at_end": self.active_merges_at_end,
        }
        input_obj: dict[str, JsonValue] = dict(self.input_snapshot)
        input_obj["witness_verified"] = self.witness_verified
        input_obj["qir_verified"] = self.qir_verified
        payload: dict[str, JsonValue] = {
            "sim_version": self.sim_version,
            "verdict": self.verdict,
            "input": input_obj,
            "total_cycles": self.total_cycles,
            "eps_remaining_final": self.eps_remaining_final,
            "summary": summary,
            "incidents": incidents_list,
            "guard_violations": guard_list,
            "final_component_states": comp_list,
        }
        if include_traces or self.effects:
            payload["effects"] = [
                {
                    "cycle": rec.cycle,
                    "component_id": rec.component_id,
                    "effect": rec.effect,
                }
                for rec in self.effects
            ]
        if include_traces or self.live_buffer_slots:
            payload["live_buffer_slots"] = [
                {
                    "slot_id": slot.slot_id,
                    "f0": slot.f0,
                    "arrival_cycle": slot.arrival_cycle,
                    "t_expire_cyc": slot.t_expire_cyc,
                    "t_cross_cyc": slot.t_cross_cyc,
                    "state": slot.state,
                }
                for slot in self.live_buffer_slots
            ]
        if self.truncated:
            payload["truncated"] = True
            if self.horizon_cap_exceeded is not None:
                payload["horizon_cap_exceeded"] = copy.deepcopy(self.horizon_cap_exceeded)
        return payload
