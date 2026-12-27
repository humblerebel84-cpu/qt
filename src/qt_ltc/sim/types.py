from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, NoReturn

from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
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

MAX_PARALLEL_FACTORIES: int = 1_024
MAX_ATTEMPT_CYC: int = 1_000_000
MAX_INITIAL_READY_STATES: int = 1_000_000
MAX_CULTIVATION_WAIT_CYC: int = 1_000_000
MAX_CULTIVATION_DISCARDS_PER_OP: int = 100_000
MAX_CULTIVATION_DISCARDS_PER_RUN: int = 250_000

_CULTIVATION_KEYS: frozenset[str] = frozenset(
    {
        "p_accept",
        "attempt_cyc",
        "parallel_factories",
        "initial_ready_states",
        "max_wait_cyc",
    }
)


def _reject_cultivation_json_constant(token: str) -> NoReturn:
    raise ValueError(f"Non-standard JSON constant {token!r} is forbidden in cultivation model")


def _reject_duplicate_json_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r} in cultivation model")
        obj[key] = value
    return obj


def _require_cultivation_plain_int(
    value: object,
    *,
    name: str,
    minimum: int,
    maximum: int,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"CultivationModel.{name} must be a plain integer")
    if value < 0 or value > MAX_SAFE_INT:
        raise ValueError(f"CultivationModel.{name} must be in [0, {MAX_SAFE_INT}], got {value}")
    if value < minimum or value > maximum:
        raise ValueError(f"CultivationModel.{name} must be in [{minimum}, {maximum}], got {value}")
    return value


def _require_cultivation_p_accept(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("CultivationModel.p_accept must be a finite number in (0.0, 1.0]")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError("CultivationModel.p_accept overflows IEEE-754 binary64 float") from exc
    if not math.isfinite(fval) or fval <= 0.0 or fval > 1.0:
        raise ValueError(f"CultivationModel.p_accept must be in (0.0, 1.0], got {value!r}")
    return fval


@dataclass(frozen=True, slots=True)
class CultivationModel:
    """Opt-in magic-state cultivation post-selection and retry stress model (ADR-021)."""

    p_accept: float
    attempt_cyc: int
    parallel_factories: int = 1
    initial_ready_states: int = 0
    max_wait_cyc: int | None = None

    def __post_init__(self) -> None:
        p = _require_cultivation_p_accept(self.p_accept)
        object.__setattr__(self, "p_accept", p)
        attempt = _require_cultivation_plain_int(
            self.attempt_cyc,
            name="attempt_cyc",
            minimum=1,
            maximum=MAX_ATTEMPT_CYC,
        )
        factories = _require_cultivation_plain_int(
            self.parallel_factories,
            name="parallel_factories",
            minimum=1,
            maximum=MAX_PARALLEL_FACTORIES,
        )
        _require_cultivation_plain_int(
            self.initial_ready_states,
            name="initial_ready_states",
            minimum=0,
            maximum=MAX_INITIAL_READY_STATES,
        )
        if self.max_wait_cyc is not None:
            wait = _require_cultivation_plain_int(
                self.max_wait_cyc,
                name="max_wait_cyc",
                minimum=0,
                maximum=MAX_CULTIVATION_WAIT_CYC,
            )
            max_waves_per_op = 1 if wait == 0 else 1 + ((wait - 1) // attempt)
            worst_case_discards = max_waves_per_op * factories
            if worst_case_discards > MAX_CULTIVATION_DISCARDS_PER_OP:
                raise ValueError(
                    "CultivationModel worst-case discards per op "
                    f"({worst_case_discards}) exceeds "
                    f"MAX_CULTIVATION_DISCARDS_PER_OP ({MAX_CULTIVATION_DISCARDS_PER_OP})"
                )

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> CultivationModel:
        if not isinstance(raw, Mapping):
            raise ValueError("Cultivation model JSON must be an object")
        non_str_keys = [key for key in raw if not isinstance(key, str)]
        if non_str_keys:
            raise ValueError(f"Cultivation model keys must be strings, got {non_str_keys!r}")
        unknown = sorted(set(raw.keys()) - _CULTIVATION_KEYS)
        if unknown:
            raise ValueError(f"Unknown key(s) in cultivation model: {unknown!r}")
        for req in ("p_accept", "attempt_cyc"):
            if req not in raw:
                raise ValueError(f"Missing required field {req!r} in cultivation model")
        parallel_raw = raw.get("parallel_factories", 1)
        ready_raw = raw.get("initial_ready_states", 0)
        max_wait_raw = raw.get("max_wait_cyc")
        p_accept = _require_cultivation_p_accept(raw["p_accept"])
        attempt_cyc = _require_cultivation_plain_int(
            raw["attempt_cyc"],
            name="attempt_cyc",
            minimum=1,
            maximum=MAX_ATTEMPT_CYC,
        )
        parallel_factories = _require_cultivation_plain_int(
            parallel_raw,
            name="parallel_factories",
            minimum=1,
            maximum=MAX_PARALLEL_FACTORIES,
        )
        initial_ready_states = _require_cultivation_plain_int(
            ready_raw,
            name="initial_ready_states",
            minimum=0,
            maximum=MAX_INITIAL_READY_STATES,
        )
        max_wait_cyc = (
            None
            if max_wait_raw is None
            else _require_cultivation_plain_int(
                max_wait_raw,
                name="max_wait_cyc",
                minimum=0,
                maximum=MAX_CULTIVATION_WAIT_CYC,
            )
        )
        return cls(
            p_accept=p_accept,
            attempt_cyc=attempt_cyc,
            parallel_factories=parallel_factories,
            initial_ready_states=initial_ready_states,
            max_wait_cyc=max_wait_cyc,
        )


def load_cultivation_model(path: Path | str) -> CultivationModel:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        raw = json.loads(
            text,
            parse_constant=_reject_cultivation_json_constant,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except RecursionError as exc:
        raise ValueError(f"Cultivation model JSON nesting too deep in {p}") from exc
    if not isinstance(raw, dict):
        raise ValueError(f"Cultivation model in {p} must be a JSON object")
    return CultivationModel.from_dict(raw)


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
