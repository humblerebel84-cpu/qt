from __future__ import annotations

import hashlib
import json
import math
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace

from qt_ltc.core.constants import ALLOWED_LTC_OPS, CFG_BRANCH_OPS
from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import (
    AttrValue,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    SeamBatchType,
)
from qt_ltc.sim.buffer import (
    BufferManager,
    buffer_summary_counts,
    validate_seam_mode,
)
from qt_ltc.sim.fence import EpochFence, validate_open_windows
from qt_ltc.sim.fsm import transition
from qt_ltc.sim.scheduler import SimScheduler
from qt_ltc.sim.types import (
    MAX_CULTIVATION_DISCARDS_PER_RUN,
    BufferTickEvent,
    CommitSeamEvent,
    ComponentState,
    CultivationModel,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    GuardViolation,
    HeadroomExhaustedEvent,
    HeraldEvent,
    Incident,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    ScheduledStressEvent,
    SimConfig,
    SimEffectRecord,
    SimEvent,
    SimulationResult,
    Tier1DiscardEvent,
    TransitionContext,
    TransitionResult,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
)
from qt_ltc.verifier.engine import validate_sim_audit_log_schema, verify_artifacts


@dataclass(frozen=True, slots=True)
class _PlannedOp:
    op_name: str
    latency_cyc: int
    error_cost: float
    eps_suffix: float
    component_id: int
    op_index: int = -1


@dataclass(frozen=True, slots=True)
class _PlannedOpStartEvent:
    cycle: int
    component_id: int
    op: _PlannedOp


@dataclass(frozen=True, slots=True)
class _ActiveOpReserve:
    op_eps_suffix: float
    error_cost: float
    latency_cyc: int
    downstream_suffix: float
    elapsed_cyc: int
    completed: bool


@dataclass(frozen=True, slots=True)
class _PathPlan:
    blocks: tuple[str, ...]
    ops: tuple[MlirOp, ...]


@dataclass(slots=True)
class _CultivationOpState:
    op_index: int
    opened: bool = False
    accepted: bool = False
    active_wait_cyc: int = 0
    waves_evaluated: int = 0
    rng: random.Random | None = None


type _QueuedAction = SimEvent | _PlannedOpStartEvent


def _attr_value(op: MlirOp, key: str) -> AttrValue | None:
    for name, value in op.attrs:
        if name == key:
            return value
    return None


def _as_int(value: AttrValue | None, default: int = 0) -> int:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return default


def _as_float(value: AttrValue | None, default: float = 0.0) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        fval = float(value)
        if math.isfinite(fval):
            return fval
    return default


def _iter_ltc_types(module: MlirModule) -> Iterable[LtcType]:
    seen: list[LtcType] = []

    def add_type(ty: LtcType) -> None:
        seen.append(ty)

    for func in module.functions:
        for _, ty in func.params:
            add_type(ty)
        for ty in func.result_types:
            add_type(ty)
        for block in func.body.blocks:
            for _, ty in block.args:
                add_type(ty)
            for op in block.ops:
                for _, ty in op.results:
                    add_type(ty)
    return tuple(seen)


def _validate_seam_configuration(module: MlirModule) -> tuple[int, str]:
    seam_d: int | None = None
    seam_mode = "full_batch"
    for ty in _iter_ltc_types(module):
        if isinstance(ty, SeamBatchType):
            validate_seam_mode(ty.mode)
            if seam_d is None:
                seam_d = ty.d_s
            if ty.mode == "refill":
                seam_mode = "refill"
    for func in module.functions:
        for block in func.body.blocks:
            for op in block.ops:
                raw_seam_d = _attr_value(op, "seam_d")
                if (
                    isinstance(raw_seam_d, int)
                    and not isinstance(raw_seam_d, bool)
                    and raw_seam_d > 0
                    and seam_d is None
                ):
                    seam_d = raw_seam_d
                raw_mode = _attr_value(op, "mode")
                if isinstance(raw_mode, str) and raw_mode in ("full_batch", "refill"):
                    validate_seam_mode(raw_mode)
    if module.policy.batch_commit == "refill_seam_batch":
        validate_seam_mode("refill_seam_batch")
    if seam_d is None:
        seam_d = 1
    return seam_d, seam_mode


def _block_ops_until_branch(block: MlirBlock) -> tuple[list[MlirOp], MlirOp | None]:
    ops: list[MlirOp] = []
    for op in block.ops:
        if op.op_name in CFG_BRANCH_OPS or op.op_name == "func.return":
            return ops, op
        if op.op_name in ALLOWED_LTC_OPS:
            ops.append(op)
    return ops, None


def _select_functions(module: MlirModule, config: SimConfig) -> tuple[MlirFunc, ...]:
    if config.entry_func is not None:
        matches = tuple(f for f in module.functions if f.sym_name == config.entry_func)
        if not matches:
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "SIM_ENTRY_FUNC",
                f"Configured entry_func {config.entry_func!r} not found in MLIR module",
            )
        return matches
    return module.functions


def _block_local_data(
    func: MlirFunc,
    resid_p_cyc: float,
) -> dict[str, tuple[tuple[MlirOp, ...], MlirOp | None, float, int]]:
    data: dict[str, tuple[tuple[MlirOp, ...], MlirOp | None, float, int]] = {}
    for block in func.body.blocks:
        local_ops, terminator = _block_ops_until_branch(block)
        local_lat = 0
        local_err = 0.0
        for op in local_ops:
            latency = max(0, _as_int(_attr_value(op, "latency_cyc"), 0))
            local_lat += latency
            local_err += max(0.0, _as_float(_attr_value(op, "error_cost"), 0.0))
        local_score = local_err + float(local_lat) * resid_p_cyc
        data[block.label] = (tuple(local_ops), terminator, local_score, local_lat)
    return data


def _analyze_cfg(
    blocks: Mapping[str, MlirBlock],
    block_data: Mapping[str, tuple[tuple[MlirOp, ...], MlirOp | None, float, int]],
    entry_label: str,
) -> tuple[tuple[str, ...], bool]:
    color: dict[str, int] = {}
    postorder: list[str] = []
    has_cycle = False
    stack: list[tuple[str, int]] = [(entry_label, 0)]
    color[entry_label] = 1
    while stack:
        label, idx = stack[-1]
        _, terminator, _, _ = block_data[label]
        succs: tuple[str, ...] = ()
        if terminator is not None and terminator.op_name != "func.return" and terminator.successors:
            succs = tuple(s for s in terminator.successors if s in blocks)
        if idx < len(succs):
            stack[-1] = (label, idx + 1)
            succ = succs[idx]
            succ_color = color.get(succ, 0)
            if succ_color == 1:
                has_cycle = True
            elif succ_color == 0:
                color[succ] = 1
                stack.append((succ, 0))
        else:
            stack.pop()
            color[label] = 2
            postorder.append(label)
    return tuple(reversed(postorder)), has_cycle


def _dag_worst_case_path(
    rpo: tuple[str, ...],
    entry_label: str,
    block_data: Mapping[str, tuple[tuple[MlirOp, ...], MlirOp | None, float, int]],
) -> _PathPlan:
    dp_score: dict[str, float] = {}
    dp_lat: dict[str, int] = {}
    next_choice: dict[str, str | None] = {}
    for label in reversed(rpo):
        _, terminator, local_score, local_lat = block_data[label]
        if terminator is None or terminator.op_name == "func.return" or not terminator.successors:
            dp_score[label] = local_score
            dp_lat[label] = local_lat
            next_choice[label] = None
            continue
        best_succ: str | None = None
        best_val: tuple[float, int] | None = None
        for succ in terminator.successors:
            if succ not in dp_score:
                continue
            cand_val = (local_score + dp_score[succ], local_lat + dp_lat[succ])
            if (
                best_val is None
                or cand_val > best_val
                or (cand_val == best_val and best_succ is not None and succ < best_succ)
            ):
                best_val = cand_val
                best_succ = succ
        if best_succ is None or best_val is None:
            dp_score[label] = local_score
            dp_lat[label] = local_lat
            next_choice[label] = None
        else:
            dp_score[label] = best_val[0]
            dp_lat[label] = best_val[1]
            next_choice[label] = best_succ
    labels: list[str] = []
    ops: list[MlirOp] = []
    cur: str | None = entry_label
    while cur is not None:
        labels.append(cur)
        ops.extend(block_data[cur][0])
        cur = next_choice.get(cur)
    return _PathPlan(blocks=tuple(labels), ops=tuple(ops))


def _cyclic_worst_case_path(
    entry_label: str,
    block_data: Mapping[str, tuple[tuple[MlirOp, ...], MlirOp | None, float, int]],
    plan_horizon: int,
) -> _PathPlan:
    _, _, entry_score, entry_lat = block_data[entry_label]
    nodes: list[tuple[int, str]] = [(-1, entry_label)]
    cur_layer: dict[tuple[str, int], tuple[float, int]] = {
        (entry_label, entry_lat): (entry_score, 0)
    }
    best_choice: tuple[float, int, int] = (entry_score, entry_lat, 0)
    max_steps = max(len(block_data) * 2, min(plan_horizon * 2 + len(block_data), 4096))

    def _consider(score: float, lat: int, node_idx: int) -> None:
        nonlocal best_choice
        cand = (score, lat)
        prev = (best_choice[0], best_choice[1])
        if cand > prev:
            best_choice = (score, lat, node_idx)

    for _ in range(max_steps):
        next_layer: dict[tuple[str, int], tuple[float, int]] = {}
        for (u, cum_lat), (u_score, u_node) in cur_layer.items():
            _, terminator, _, _ = block_data[u]
            if (
                terminator is None
                or terminator.op_name == "func.return"
                or not terminator.successors
            ):
                _consider(u_score, cum_lat, u_node)
                continue
            advanced = False
            for succ in terminator.successors:
                if succ not in block_data:
                    continue
                _, _, s_score, s_lat = block_data[succ]
                new_lat = cum_lat + s_lat
                if new_lat > plan_horizon:
                    continue
                advanced = True
                new_score = u_score + s_score
                key = (succ, new_lat)
                existing = next_layer.get(key)
                if existing is None or new_score > existing[0]:
                    new_node = len(nodes)
                    nodes.append((u_node, succ))
                    next_layer[key] = (new_score, new_node)
            if not advanced:
                _consider(u_score, cum_lat, u_node)
        if not next_layer:
            break
        cur_layer = next_layer
    for (_, cum_lat), (u_score, u_node) in cur_layer.items():
        _consider(u_score, cum_lat, u_node)

    rev_labels: list[str] = []
    idx = best_choice[2]
    while idx >= 0:
        parent_idx, label = nodes[idx]
        rev_labels.append(label)
        idx = parent_idx
    labels = tuple(reversed(rev_labels))
    ops: list[MlirOp] = []
    for label in labels:
        ops.extend(block_data[label][0])
    return _PathPlan(blocks=labels, ops=tuple(ops))


def _choose_func_worst_case_path(
    func: MlirFunc,
    resid_p_cyc: float,
    *,
    plan_horizon: int,
) -> _PathPlan:
    blocks = {block.label: block for block in func.body.blocks}
    if not blocks:
        return _PathPlan(blocks=(), ops=())
    entry_label = func.body.blocks[0].label
    block_data = _block_local_data(func, resid_p_cyc)
    rpo, has_cycle = _analyze_cfg(blocks, block_data, entry_label)
    if not has_cycle:
        return _dag_worst_case_path(rpo, entry_label, block_data)
    return _cyclic_worst_case_path(entry_label, block_data, plan_horizon)


def _seeded_path(func: MlirFunc, seed: int, *, plan_horizon: int = 256) -> _PathPlan:
    blocks = {block.label: block for block in func.body.blocks}
    if not blocks:
        return _PathPlan(blocks=(), ops=())
    entry_label = func.body.blocks[0].label
    block_data = _block_local_data(func, 0.0)
    _, has_cycle = _analyze_cfg(blocks, block_data, entry_label)
    visited: set[str] = set()
    labels: list[str] = []
    ops: list[MlirOp] = []
    label: str | None = entry_label
    cum_lat = 0
    steps = 0
    step_limit = max(len(blocks) * 2, min(plan_horizon * 2 + len(blocks), 4096))
    mask = (1 << 64) - 1
    rng_state = seed & mask
    while label is not None and steps < step_limit:
        if not has_cycle and label in visited:
            break
        block = blocks.get(label)
        if block is None:
            break
        local_ops, terminator, _, local_lat = block_data[label]
        if steps > 0 and has_cycle and cum_lat + local_lat > plan_horizon:
            break
        visited.add(label)
        labels.append(label)
        ops.extend(local_ops)
        cum_lat += local_lat
        steps += 1
        if terminator is None or terminator.op_name == "func.return":
            break
        successors = terminator.successors
        if not successors:
            break
        if len(successors) == 1:
            label = successors[0]
            continue
        rng_state = (rng_state * 6364136223846793005 + 1442695040888963407) & mask
        label = successors[rng_state % len(successors)]
    return _PathPlan(blocks=tuple(labels), ops=tuple(ops))


def _planned_ops(path: _PathPlan) -> tuple[_PlannedOp, ...]:
    planned: list[_PlannedOp] = []
    for op in path.ops:
        raw_cid = _attr_value(op, "component_id")
        if isinstance(raw_cid, bool) or (raw_cid is not None and not isinstance(raw_cid, int)):
            raise LtcError.create(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "SIM_INPUT",
                f"Operation {op.op_name!r} has invalid component_id={raw_cid!r}",
            )
        cid = 0 if raw_cid is None else int(raw_cid)
        if cid < 0 or cid > MAX_SAFE_INT:
            raise LtcError.create(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "SIM_INPUT",
                f"Operation {op.op_name!r} has out-of-range component_id={cid}",
            )
        planned.append(
            _PlannedOp(
                op_name=op.op_name,
                latency_cyc=max(0, _as_int(_attr_value(op, "latency_cyc"), 0)),
                error_cost=max(0.0, _as_float(_attr_value(op, "error_cost"), 0.0)),
                eps_suffix=max(0.0, _as_float(_attr_value(op, "eps_suffix"), 0.0)),
                component_id=cid,
            )
        )
    return tuple(planned)


def _witness_mapping(
    witness_json: str | Mapping[str, object] | None,
) -> tuple[str | None, dict[str, object]]:
    if witness_json is None:
        return None, {}
    if isinstance(witness_json, str):
        witness_text = witness_json
        try:
            loaded_obj: object = json.loads(witness_text)
        except json.JSONDecodeError:
            loaded_obj = {}
    else:
        loaded_obj = dict(witness_json)
        witness_text = json.dumps(loaded_obj, separators=(",", ":"), ensure_ascii=False)
    witness_map: dict[str, object] = loaded_obj if isinstance(loaded_obj, dict) else {}
    return witness_text, witness_map


def _witness_entry_suffix(witness_map: Mapping[str, object]) -> float | None:
    selected = witness_map.get("selected")
    if not isinstance(selected, Mapping):
        return None
    arithmetic = selected.get("arithmetic")
    if not isinstance(arithmetic, Mapping):
        return None
    raw = arithmetic.get("program_eps_suffix_entry")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        val = float(raw)
        if math.isfinite(val) and val >= 0.0:
            return val
    return None


def _validate_nonneg_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MAX_SAFE_INT:
        raise ValueError(f"{name} must be a non-negative integer within I-JSON bounds")


def _validate_pos_int(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1 or value > MAX_SAFE_INT:
        raise ValueError(f"{name} must be a positive integer within I-JSON bounds")


def _validate_nonneg_finite(value: object, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows binary64 float bounds: {value!r}") from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")


def _validate_stress_event(event: object) -> None:
    if not isinstance(
        event,
        (
            VerdictOntimeEvent,
            VerdictLateEvent,
            DefectEvent,
            HeadroomExhaustedEvent,
            EpochRequestEvent,
            EpochCommitEvent,
            ProfileMismatchEvent,
            WaitTimeoutEvent,
            RerouteCompleteEvent,
            ResetCompleteEvent,
            Tier1DiscardEvent,
            HeraldEvent,
            BufferTickEvent,
            CommitSeamEvent,
        ),
    ):
        raise TypeError(f"Unsupported simulator event type: {type(event).__name__}")
    _validate_nonneg_int(event.cycle, f"{type(event).__name__}.cycle")
    if isinstance(event, (VerdictOntimeEvent, VerdictLateEvent)):
        _validate_nonneg_int(event.component_id, f"{type(event).__name__}.component_id")
        _validate_nonneg_int(event.w, f"{type(event).__name__}.w")
        if not isinstance(event.delta, tuple):
            raise ValueError(f"{type(event).__name__}.delta must be a tuple of integers")
        for q in event.delta:
            _validate_nonneg_int(q, f"{type(event).__name__}.delta[]")
    elif isinstance(event, DefectEvent):
        _validate_nonneg_int(event.component_id, "DefectEvent.component_id")
        _validate_pos_int(event.cluster_size, "DefectEvent.cluster_size")
        if not isinstance(event.delta_new, tuple):
            raise ValueError("DefectEvent.delta_new must be a tuple of integers")
        if event.fault_class not in ("ancilla", "coupler", "data"):
            raise ValueError(f"Invalid DefectEvent.fault_class: {event.fault_class!r}")
        if event.slot_phase not in (None, "ISOLATED", "MERGE_COMMITTED", "ENTANGLED"):
            raise ValueError(f"Invalid DefectEvent.slot_phase: {event.slot_phase!r}")
        if not isinstance(event.confined_to_ancilla, bool) or not isinstance(event.separable, bool):
            raise ValueError("DefectEvent boolean flags must be bool")
        for q in event.delta_new:
            _validate_nonneg_int(q, "DefectEvent.delta_new[]")
        if event.slot_id is not None:
            _validate_nonneg_int(event.slot_id, "DefectEvent.slot_id")
    elif isinstance(event, HeadroomExhaustedEvent):
        _validate_nonneg_int(event.component_id, "HeadroomExhaustedEvent.component_id")
    elif isinstance(event, EpochRequestEvent):
        _validate_nonneg_int(event.component_id, "EpochRequestEvent.component_id")
        _validate_nonneg_int(event.epoch_id, "EpochRequestEvent.epoch_id")
        validate_open_windows(event.open_windows, "EpochRequestEvent.open_windows")
    elif isinstance(event, EpochCommitEvent):
        _validate_nonneg_int(event.component_id, "EpochCommitEvent.component_id")
        _validate_nonneg_int(event.epoch_id, "EpochCommitEvent.epoch_id")
        _validate_nonneg_finite(event.tier2_debit, "EpochCommitEvent.tier2_debit")
        validate_open_windows(event.timed_out_windows, "EpochCommitEvent.timed_out_windows")
    elif isinstance(event, ProfileMismatchEvent):
        _validate_nonneg_int(event.component_id, "ProfileMismatchEvent.component_id")
        if not isinstance(event.faster, bool) or not isinstance(event.latency_regressed, bool):
            raise ValueError("ProfileMismatchEvent.faster and latency_regressed must be bool")
        if not isinstance(event.new_profile_hash, str) or not event.new_profile_hash:
            raise ValueError("ProfileMismatchEvent.new_profile_hash must be a non-empty str")
        _validate_pos_int(event.new_D_buf_cyc, "ProfileMismatchEvent.new_D_buf_cyc")
        _validate_nonneg_int(
            event.oldest_open_window_depth,
            "ProfileMismatchEvent.oldest_open_window_depth",
        )
    elif isinstance(event, WaitTimeoutEvent):
        _validate_nonneg_int(event.component_id, "WaitTimeoutEvent.component_id")
        if not isinstance(event.reason, str):
            raise ValueError("WaitTimeoutEvent.reason must be str")
        if not isinstance(event.confined, bool):
            raise ValueError("WaitTimeoutEvent.confined must be bool")
    elif isinstance(event, (RerouteCompleteEvent, ResetCompleteEvent)):
        _validate_nonneg_int(event.component_id, f"{type(event).__name__}.component_id")
    elif isinstance(event, Tier1DiscardEvent):
        _validate_nonneg_int(event.component_id, "Tier1DiscardEvent.component_id")
        _validate_nonneg_int(event.slot_id, "Tier1DiscardEvent.slot_id")
        if event.phase not in ("ISOLATED", "MERGE_COMMITTED", "ENTANGLED"):
            raise ValueError(f"Invalid Tier1DiscardEvent.phase: {event.phase!r}")
    elif isinstance(event, HeraldEvent):
        if isinstance(event.f0, bool) or not isinstance(event.f0, (int, float)):
            raise ValueError("HeraldEvent.f0 must be a numeric int or float")
        if event.slot_id is not None:
            _validate_nonneg_int(event.slot_id, "HeraldEvent.slot_id")
    elif isinstance(event, CommitSeamEvent):
        _validate_pos_int(event.seam_d, "CommitSeamEvent.seam_d")
        _validate_nonneg_int(event.component_id, "CommitSeamEvent.component_id")


def _normalize_stress_events(
    stress_events: Iterable[ScheduledStressEvent | tuple[int, SimEvent]],
) -> tuple[ScheduledStressEvent, ...]:
    normalized: list[ScheduledStressEvent] = []
    seen_herald_slots: set[int] = set()
    for item in stress_events:
        if isinstance(item, ScheduledStressEvent):
            _validate_nonneg_int(item.cycle, "ScheduledStressEvent.cycle")
            _validate_stress_event(item.event)
            stamped = (
                item.event
                if item.event.cycle == item.cycle
                else replace(item.event, cycle=item.cycle)
            )
            if isinstance(stamped, HeraldEvent) and stamped.slot_id is not None:
                if stamped.slot_id in seen_herald_slots:
                    raise ValueError(
                        f"Duplicate HeraldEvent.slot_id {stamped.slot_id} in stress_events"
                    )
                seen_herald_slots.add(stamped.slot_id)
            normalized.append(ScheduledStressEvent(cycle=item.cycle, event=stamped))
        elif isinstance(item, tuple) and len(item) == 2:
            cycle_obj, event_obj = item
            _validate_nonneg_int(cycle_obj, "stress_events cycle")
            _validate_stress_event(event_obj)
            stamped = (
                event_obj if event_obj.cycle == cycle_obj else replace(event_obj, cycle=cycle_obj)
            )
            if isinstance(stamped, HeraldEvent) and stamped.slot_id is not None:
                if stamped.slot_id in seen_herald_slots:
                    raise ValueError(
                        f"Duplicate HeraldEvent.slot_id {stamped.slot_id} in stress_events"
                    )
                seen_herald_slots.add(stamped.slot_id)
            normalized.append(ScheduledStressEvent(cycle=cycle_obj, event=stamped))
        else:
            raise TypeError(
                "stress_events entries must be ScheduledStressEvent or (cycle, event) pairs"
            )
    return tuple(normalized)


class _SimRuntime:
    def __init__(
        self,
        module: MlirModule,
        witness_map: Mapping[str, object],
        config: SimConfig,
        planned: tuple[_PlannedOp, ...],
        seam_d: int,
        seam_mode: str,
        *,
        witness_verified: bool = False,
        qir_verified: bool = False,
        reserved_slot_ids: Iterable[int] = (),
        cultivation_model: CultivationModel | None = None,
        shot_index: int = 0,
    ) -> None:
        self.module = module
        self.config = config
        self.planned: tuple[_PlannedOp, ...] = tuple(
            replace(op, op_index=idx) for idx, op in enumerate(planned)
        )
        self.seam_d = seam_d
        self.seam_mode = seam_mode
        self.witness_verified = witness_verified
        self.qir_verified = qir_verified
        self.incidents: list[Incident] = []
        self.guard_violations: list[GuardViolation] = []
        self.effects: list[SimEffectRecord] = []
        self.pending_epoch_requests: list[tuple[int, EpochRequestEvent]] = []
        self.scheduler = SimScheduler()
        self.buffer = BufferManager(
            module.policy,
            module.profile.tau_se_ns,
            distillation_ratio=config.distillation_ratio,
            mode="full_batch",
            reserved_slot_ids=reserved_slot_ids,
        )
        self.fence = EpochFence(module.admitted.admitted_d, module.admitted.D_buf_cyc)
        self.fence_owner: int | None = None
        self.fence_commit_pending_until: int | None = None
        self.fence_commit_owner: int | None = None
        self.fence_active_epoch_id: int | None = None
        self._auth_commit_event: EpochCommitEvent | None = None
        self.executed_epochs_committed: int = 0
        self.context = TransitionContext(
            envelope=module.envelope,
            policy=module.policy,
            profile=module.profile,
            admitted=module.admitted,
            templates=module.template_lut,
            active_patches=module.active_patches,
            resid_template_id=module.resid_tmpl_id,
        )
        self.templates_by_id = {entry.id: entry for entry in module.template_lut}
        self.resid_template = self.templates_by_id[module.resid_tmpl_id]
        self.resid_p_cyc = float(module.active_patches) * self.resid_template.p_cyc
        self.entry_suffix = _witness_entry_suffix(witness_map)
        self._op_status: list[str] = ["UNSTARTED"] * len(self.planned)
        self._op_hazard: tuple[float, ...] = tuple(
            float(op.latency_cyc) * self.resid_p_cyc + op.error_cost for op in self.planned
        )
        self._op_downstream: tuple[float, ...] = tuple(
            max(0.0, op.eps_suffix - haz)
            for op, haz in zip(self.planned, self._op_hazard, strict=True)
        )
        self._active_ops: dict[int, _ActiveOpReserve] = {}
        self._adhoc_active_reserves: dict[int, _ActiveOpReserve] = {}
        self.shared_eps_remaining: float = float(self.module.budget.eps_max)
        self.accumulated_hazards: float = 0.0
        self.module_aborted: bool = False
        self.abort_cycle: int | None = None
        self._explicit_ontime_events_by_cycle: dict[int, list[VerdictOntimeEvent]] = {}
        self._cycle_advance_op_indices: set[int] = set()
        self._ops_started_after_verdict_in_cycle: set[int] = set()
        self._cycle_had_verdict_debit: bool = False
        self._cycle_had_clean_ontime_debit: bool = False
        self.shared_eps_suffix: float = self._compute_shared_eps_suffix()
        self._declared_components: frozenset[int] = frozenset(
            {op.component_id for op in self.planned} or {0}
        )
        self.components: dict[int, ComponentState] = {}
        self.queues: dict[int, list[_QueuedAction]] = {}
        for comp_id in sorted(self._declared_components):
            self.components[comp_id] = self._initial_component(comp_id)
            self.queues[comp_id] = []
        self.planned_end_cycle = sum(op.latency_cyc for op in self.planned)
        self.planned_start_cycles: tuple[int, ...] = tuple(
            sum(op.latency_cyc for op in self.planned[:idx]) for idx in range(len(self.planned))
        )
        self.unstarted_ops_by_comp: dict[int, int] = {}
        for planned_op in self.planned:
            self.unstarted_ops_by_comp[planned_op.component_id] = (
                self.unstarted_ops_by_comp.get(planned_op.component_id, 0) + 1
            )
        self.active_op_reserves: dict[int, _ActiveOpReserve] = {}
        self.started_components: set[int] = set()
        self.live_components: set[int] = set()
        self.retired_components: set[int] = set()
        self.total_cycles = 0
        self.truncated = False
        self.horizon_cap_exceeded: dict[str, JsonValue] | None = None
        self.cultivation_model: CultivationModel | None = cultivation_model
        self.shot_index: int = shot_index
        self.schedule_shift_cyc: int = 0
        self.cultivation_ready_remaining: int = (
            cultivation_model.initial_ready_states if cultivation_model is not None else 0
        )
        self.cultivation_next_slot_id: int = 0
        self.cultivation_discards_emitted: int = 0
        self._cultivation_state: _CultivationOpState | None = None

    def _compute_shared_eps_suffix(self) -> float:
        n_ops = len(self.planned)
        if n_ops == 0:
            return 0.0
        active_sum = 0.0
        for reserve in self._active_ops.values():
            if not reserve.completed:
                rem_cyc = max(0, reserve.latency_cyc - reserve.elapsed_cyc)
                active_sum += float(rem_cyc) * self.resid_p_cyc
        queued_sum = 0.0
        frontier: int | None = None
        for idx in range(n_ops):
            status = self._op_status[idx]
            if status == "QUEUED":
                queued_sum += self._op_hazard[idx]
            elif status == "UNSTARTED" and frontier is None:
                frontier = idx
        if frontier is None:
            frontier = n_ops
        if frontier == 0:
            tail = self.planned[0].eps_suffix
        elif frontier < n_ops:
            prev_idx = frontier - 1
            if self._op_status[prev_idx] in ("ACTIVE", "QUEUED"):
                tail = max(self.planned[frontier].eps_suffix, self._op_downstream[prev_idx])
            else:
                tail = self.planned[frontier].eps_suffix
        else:
            last_idx = n_ops - 1
            if self._op_status[last_idx] in ("ACTIVE", "QUEUED"):
                tail = self._op_downstream[last_idx]
            else:
                tail = 0.0
        return max(0.0, active_sum + queued_sum + tail)

    def _sync_shared_budget_to_components(
        self,
        *,
        propagate_degraded: bool = False,
        force_live_degraded: bool = False,
        restore_live_running: bool = False,
    ) -> None:
        eps_rem = max(0.0, self.shared_eps_remaining)
        eps_suf = max(0.0, self.shared_eps_suffix)
        degrade_live = not self.module_aborted and (
            force_live_degraded or (propagate_degraded and eps_rem <= self.context.admitted.eps_wc)
        )
        restore_live = (
            not self.module_aborted
            and not degrade_live
            and restore_live_running
            and eps_rem > self.context.admitted.eps_wc
        )
        for cid, comp_state in list(self.components.items()):
            next_state = comp_state.state
            if degrade_live and cid in self.live_components and next_state == "RUNNING":
                next_state = "DEGRADED"
            elif restore_live and cid in self.live_components and next_state == "DEGRADED":
                next_state = "RUNNING"
            if (
                comp_state.eps_remaining != eps_rem
                or comp_state.eps_suffix != eps_suf
                or comp_state.state != next_state
            ):
                self.components[cid] = replace(
                    comp_state,
                    state=next_state,
                    eps_remaining=eps_rem,
                    eps_suffix=eps_suf,
                )

    def _debit_shared_budget(self, debit: float) -> float:
        if debit <= 0.0:
            return 0.0
        pre = max(0.0, self.shared_eps_remaining)
        actual = min(debit, pre)
        self.shared_eps_remaining = max(0.0, pre - actual)
        self.accumulated_hazards += actual
        return actual

    def _component_w_cut(self, cid: int) -> int:
        comp_state = self.components.get(cid)
        if comp_state is not None:
            return comp_state.w_cut
        return self.resid_template.w_cut

    def _eligible_live_components(self) -> tuple[int, ...]:
        return tuple(
            cid
            for cid in sorted(self.live_components)
            if self.components[cid].state in ("RUNNING", "DEGRADED", "FENCED")
        )

    def _trigger_module_fatal_abort(self, trigger_cid: int, cycle: int) -> None:
        if self.module_aborted:
            return
        self.module_aborted = True
        self.abort_cycle = cycle
        if self.fence.has_pending_commit:
            self.fence.abandon_scheduled_epoch()
        self.fence_owner = None
        self.fence_commit_pending_until = None
        self.fence_commit_owner = None
        self.fence_active_epoch_id = None
        self._auth_commit_event = None
        self.pending_epoch_requests.clear()
        self.live_components.clear()
        for queue in self.queues.values():
            queue.clear()

        eps_rem = max(0.0, self.shared_eps_remaining)
        eps_suf = max(0.0, self.shared_eps_suffix)
        for cid in sorted(self.components):
            comp_state = self.components[cid]
            if cid != trigger_cid and comp_state.state != "ABORTED":
                self.effects.append(
                    SimEffectRecord(
                        cycle=cycle,
                        component_id=cid,
                        effect=(
                            f"MODULE_FATAL_ABORT:trigger_comp={trigger_cid},"
                            f"target_comp={cid},cycle={cycle}"
                        ),
                    )
                )
            self.components[cid] = replace(
                comp_state,
                state="ABORTED",
                eps_remaining=eps_rem,
                eps_suffix=eps_suf,
                pending_delta=None,
            )
            self.retired_components.add(cid)

    def _initial_component(self, component_id: int) -> ComponentState:
        template = self.resid_template
        return ComponentState(
            component_id=component_id,
            state="ABORTED" if self.module_aborted else "RUNNING",
            eps_remaining=max(0.0, self.shared_eps_remaining),
            delta=(),
            residual_delta=(),
            active_template_id=template.id,
            d_eff=template.d_eff,
            p_cyc=template.p_cyc,
            w_cut=template.w_cut,
            t_dec_ns=template.t_dec_ns,
            eps_suffix=max(0.0, self.shared_eps_suffix),
            n_idle_cyc=0,
            d_buf_effective=self.module.admitted.D_buf_cyc,
            pending_delta=None,
        )

    def _record_transition(
        self,
        cycle: int,
        component_id: int,
        result: TransitionResult,
    ) -> None:
        self.incidents.extend(result.incidents)
        self.guard_violations.extend(result.guard_violations)
        for eff in result.effects:
            self.effects.append(SimEffectRecord(cycle=cycle, component_id=component_id, effect=eff))

    def _ensure_component(self, component_id: int) -> ComponentState:
        if component_id not in self.components:
            self.components[component_id] = self._initial_component(component_id)
            self.queues.setdefault(component_id, [])
        return self.components[component_id]

    def _is_aborted(self) -> bool:
        return self.module_aborted

    def _is_fence_busy(self) -> bool:
        return self.fence.state == "DRAINING" or self.fence_commit_pending_until is not None

    def _dispatch_next_pending_epoch(self, cycle: int) -> None:
        while not self._is_fence_busy() and self.pending_epoch_requests:
            next_cid, next_req = self.pending_epoch_requests.pop(0)
            if self.components[next_cid].state == "ABORTED":
                continue
            self.scheduler.schedule_event(cycle, replace(next_req, cycle=cycle))
            break

    def _execute_commit_seam(self, cycle: int, event: CommitSeamEvent) -> None:
        try:
            commit_res = self.buffer.try_commit_full_batch(event.seam_d, cycle)
        except LtcError as exc:
            if not self._record_guard_from_error(cycle, exc):
                raise
            return
        eff = "SEAM_BATCH_COMMITTED" if commit_res.committed else "SEAM_BATCH_DEFERRED"
        self.effects.append(
            SimEffectRecord(cycle=cycle, component_id=event.component_id, effect=eff)
        )

    def _drain_queue(self, cycle: int, component_id: int) -> None:
        queue = self.queues.setdefault(component_id, [])
        while queue and not self.module_aborted:
            state = self.components[component_id]
            if state.state not in ("RUNNING", "DEGRADED"):
                return
            item = queue.pop(0)
            if isinstance(item, _PlannedOpStartEvent):
                self._execute_op_start(cycle, item.op)
                continue
            drained_event = item if item.cycle == cycle else replace(item, cycle=cycle)
            if isinstance(drained_event, CommitSeamEvent):
                applied = self._apply_component_event(cycle, drained_event)
                if applied and not self.module_aborted:
                    self._execute_commit_seam(cycle, drained_event)
                continue
            self._apply_component_event(cycle, drained_event)

    def _apply_component_event(self, cycle: int, event: SimEvent) -> bool:
        if self.module_aborted:
            return False
        stamped_event = event if event.cycle == cycle else replace(event, cycle=cycle)
        component_id = int(getattr(stamped_event, "component_id", 0))
        if component_id not in self.components:
            self._ensure_component(component_id)
        state = replace(
            self.components[component_id],
            eps_remaining=max(0.0, self.shared_eps_remaining),
            eps_suffix=max(0.0, self.shared_eps_suffix),
        )
        self.components[component_id] = state
        if (
            isinstance(stamped_event, EpochRequestEvent)
            and self._is_fence_busy()
            and state.state in ("RUNNING", "DEGRADED")
        ):
            self.pending_epoch_requests.append((component_id, stamped_event))
            self.effects.append(
                SimEffectRecord(
                    cycle=cycle,
                    component_id=component_id,
                    effect="EPOCH_REQUEST_QUEUED",
                )
            )
            return False
        if isinstance(stamped_event, EpochCommitEvent):
            is_auth = stamped_event is self._auth_commit_event
            if not is_auth:
                if state.state != "FENCED":
                    return False
                if stamped_event.cycle % self.module.admitted.admitted_d != 0:
                    self.guard_violations.append(
                        GuardViolation(
                            cycle=cycle,
                            code=ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
                            message=(
                                f"Injected AWG commit at cycle {stamped_event.cycle} is not a "
                                f"multiple of admitted_d={self.module.admitted.admitted_d}"
                            ),
                        )
                    )
                    return False
                self.guard_violations.append(
                    GuardViolation(
                        cycle=cycle,
                        code=ErrorCode.SIM_EPOCH_UNAUTHORIZED_COMMIT,
                        message=(
                            f"Unauthorized EpochCommitEvent at cycle {stamped_event.cycle} for "
                            f"component {component_id} epoch {stamped_event.epoch_id} cannot "
                            "bypass active EpochFence"
                        ),
                    )
                )
                return False
        if (
            isinstance(stamped_event, EpochRequestEvent)
            and not self._is_fence_busy()
            and state.state in ("RUNNING", "DEGRADED")
        ):
            resolved_epoch_id = (
                stamped_event.epoch_id if stamped_event.epoch_id != 0 else self.fence.epoch_id
            )
            stamped_event = replace(stamped_event, epoch_id=resolved_epoch_id)
        previous_state = state.state
        pre_eps = max(0.0, self.shared_eps_remaining)
        eval_state = state
        restore_p_cyc = False
        if (
            isinstance(stamped_event, VerdictOntimeEvent)
            and previous_state in ("RUNNING", "DEGRADED", "FENCED")
            and stamped_event.w <= state.w_cut
        ):
            if self._cycle_had_clean_ontime_debit:
                self.effects.append(
                    SimEffectRecord(
                        cycle=cycle,
                        component_id=component_id,
                        effect="IGNORED_DUPLICATE_CYCLE_VERDICT",
                    )
                )
                return False
            eligible_now = self._eligible_live_components()
            if eligible_now and component_id not in eligible_now:
                self.effects.append(
                    SimEffectRecord(
                        cycle=cycle,
                        component_id=component_id,
                        effect="IGNORED_NONLIVE_CLEAN_VERDICT",
                    )
                )
                return False
            if eligible_now:
                max_p_cyc = max(
                    (self.components[cid].p_cyc for cid in eligible_now),
                    default=state.p_cyc,
                )
            else:
                max_p_cyc = max(
                    (
                        self.components[cid].p_cyc
                        for cid in self._declared_components
                        if cid in self.components and self.components[cid].state != "ABORTED"
                    ),
                    default=state.p_cyc,
                )
            if max_p_cyc > state.p_cyc:
                eval_state = replace(state, p_cyc=max_p_cyc)
                restore_p_cyc = True
        result = transition(eval_state, stamped_event, self.context)
        if restore_p_cyc and result.state.active_template_id == state.active_template_id:
            result = replace(result, state=replace(result.state, p_cyc=state.p_cyc))
        self._record_transition(cycle, component_id, result)
        post_eps = max(0.0, result.state.eps_remaining)
        delta = max(0.0, pre_eps - post_eps)
        self.shared_eps_remaining = post_eps
        self.accumulated_hazards += delta
        self.components[component_id] = result.state
        if (
            isinstance(stamped_event, EpochCommitEvent)
            and stamped_event is self._auth_commit_event
            and not result.guard_violations
            and not result.queued_events
            and (
                previous_state == "ABORTED"
                or any(eff.startswith("EPOCH_COMMITTED:") for eff in result.effects)
                or result.state.state == "ABORTED"
            )
        ):
            if any(eff.startswith("EPOCH_COMMITTED:") for eff in result.effects):
                self.executed_epochs_committed += 1
                if self.fence.has_pending_commit:
                    self.fence.commit_scheduled_epoch(cycle)
            else:
                self.fence.abandon_scheduled_epoch()
            self.fence_commit_pending_until = None
            self.fence_commit_owner = None
            self.fence_active_epoch_id = None
            self._auth_commit_event = None
        if result.state.state == "ABORTED":
            self._trigger_module_fatal_abort(component_id, cycle)
            return False
        late_fallback_triggered = not result.queued_events and any(
            inc.kind == "LATE_VERDICT_FALLBACK" for inc in result.incidents
        )
        clean_ontime_debited = (
            isinstance(stamped_event, VerdictOntimeEvent)
            and previous_state in ("RUNNING", "DEGRADED", "FENCED")
            and not result.queued_events
            and not late_fallback_triggered
        )
        if clean_ontime_debited:
            self._cycle_had_clean_ontime_debit = True
        verdict_debited = (
            isinstance(stamped_event, (VerdictOntimeEvent, VerdictLateEvent))
            and previous_state in ("RUNNING", "DEGRADED", "FENCED")
            and not result.queued_events
        )
        if verdict_debited:
            self._cycle_had_verdict_debit = True
            eligible_set = set(self._eligible_live_components())
            for op_idx, op_res in self._active_ops.items():
                if (
                    not op_res.completed
                    and op_idx not in self._ops_started_after_verdict_in_cycle
                    and self.planned[op_idx].component_id in eligible_set
                ):
                    self._cycle_advance_op_indices.add(op_idx)
        queue = self.queues.setdefault(component_id, [])
        if result.queued_events:
            queue.extend(result.queued_events)
        if (
            isinstance(stamped_event, EpochRequestEvent)
            and result.state.state == "FENCED"
            and previous_state != "FENCED"
            and not result.queued_events
        ):
            self.fence.request_epoch(cycle, stamped_event.open_windows)
            self.fence_owner = component_id
            self.fence_active_epoch_id = stamped_event.epoch_id
        self._sync_shared_budget_to_components(
            propagate_degraded=True,
            force_live_degraded=late_fallback_triggered,
            restore_live_running=(clean_ontime_debited and result.state.state == "RUNNING"),
        )
        self._sync_component_lifecycle(component_id)
        return previous_state != "ABORTED" and not bool(result.queued_events)

    def _handle_component_event(self, cycle: int, event: SimEvent) -> None:
        self._apply_component_event(cycle, event)
        if self._is_aborted():
            return
        component_id = int(getattr(event, "component_id", 0))
        comp_state = self.components.get(component_id)
        if (
            comp_state is not None
            and comp_state.state in ("RUNNING", "DEGRADED")
            and self.queues.get(component_id)
        ):
            self._drain_queue(cycle, component_id)
        if not self._is_aborted():
            self._dispatch_next_pending_epoch(cycle)

    def _record_guard_from_error(self, cycle: int, exc: LtcError) -> bool:
        recorded = False
        for diag in exc.diagnostics:
            if diag.code in (
                ErrorCode.SIM_SEAM_STARVATION,
                ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
                ErrorCode.SIM_TIER1_AFTER_COMMIT,
            ):
                self.guard_violations.append(
                    GuardViolation(cycle=cycle, code=diag.code, message=diag.message)
                )
                recorded = True
        return recorded

    def _process_event(self, cycle: int, event: SimEvent) -> None:
        stamped = event if event.cycle == cycle else replace(event, cycle=cycle)
        if isinstance(stamped, HeraldEvent):
            herald_res = self.buffer.herald_pair(stamped.f0, cycle, slot_id=stamped.slot_id)
            if not herald_res.accepted:
                self.effects.append(
                    SimEffectRecord(
                        cycle=cycle,
                        component_id=0,
                        effect="SIM_PAIR_BELOW_DISCARD",
                    )
                )
            return
        if isinstance(stamped, BufferTickEvent):
            self.buffer.buffer_tick(cycle)
            return
        if isinstance(stamped, CommitSeamEvent):
            comp_id = stamped.component_id
            state = self._ensure_component(comp_id)
            if state.state == "ABORTED":
                self._handle_component_event(cycle, stamped)
                return
            queue = self.queues.setdefault(comp_id, [])
            if state.state in ("FENCED", "REROUTING", "RESETTING") or queue:
                self._apply_component_event(cycle, stamped)
                return
            if self._apply_component_event(cycle, stamped):
                self._execute_commit_seam(cycle, stamped)
            return
        self._handle_component_event(cycle, stamped)

    def _poll_fence(self, cycle: int) -> bool:
        if self.fence.state != "DRAINING":
            return False
        try:
            completion = self.fence.try_complete_epoch(cycle)
        except LtcError as exc:
            if not self._record_guard_from_error(cycle, exc):
                raise
            return False
        if completion is None:
            return False
        owner = self.fence_owner if self.fence_owner is not None else 0
        emit_epoch_id = (
            completion.epoch_id
            if self.fence_active_epoch_id is None
            else self.fence_active_epoch_id
        )
        self.fence_owner = None
        self.fence_commit_owner = owner
        self.fence_commit_pending_until = completion.commit_cycle
        commit_event = EpochCommitEvent(
            cycle=completion.commit_cycle,
            component_id=owner,
            epoch_id=emit_epoch_id,
            tier2_debit=completion.tier2_debit,
            timed_out_windows=completion.timed_out_windows,
        )
        self._auth_commit_event = commit_event
        self.scheduler.schedule_event(max(cycle, completion.commit_cycle), commit_event)
        return completion.commit_cycle <= cycle

    def _poll_merges(self, cycle: int) -> None:
        try:
            self.buffer.check_active_merges(cycle)
        except LtcError as exc:
            if not self._record_guard_from_error(cycle, exc):
                raise
            self.buffer.active_merges.clear()

    def _sync_component_lifecycle(self, component_id: int) -> None:
        state = self.components[component_id]
        if state.state == "ABORTED" or self.module_aborted:
            self.live_components.discard(component_id)
            self.retired_components.add(component_id)
            return
        if component_id not in self.started_components:
            return
        unstarted = self.unstarted_ops_by_comp.get(component_id, 0)
        queued = bool(self.queues.get(component_id))
        active_incomplete = any(
            not res.completed
            for op_idx, res in self._active_ops.items()
            if self.planned[op_idx].component_id == component_id
        )
        if not active_incomplete:
            adhoc = self._adhoc_active_reserves.get(component_id)
            active_incomplete = adhoc is not None and not adhoc.completed
        if unstarted == 0 and not queued and not active_incomplete:
            self.live_components.discard(component_id)
            self.retired_components.add(component_id)
        elif component_id not in self.retired_components:
            self.live_components.add(component_id)

    def _has_outstanding_work(self) -> bool:
        if self.module_aborted:
            return False
        if self._cultivation_state is not None:
            return True
        for cid, state in self.components.items():
            if state.state == "ABORTED":
                continue
            if self.unstarted_ops_by_comp.get(cid, 0) > 0:
                return True
            if self.queues.get(cid):
                return True
            if any(
                not res.completed
                for op_idx, res in self._active_ops.items()
                if self.planned[op_idx].component_id == cid
            ):
                return True
            adhoc = self._adhoc_active_reserves.get(cid)
            if adhoc is not None and not adhoc.completed:
                return True
        return False

    def _collect_horizon_cap_metadata(
        self,
        limit: int,
        *,
        replay_floor: int = 0,
    ) -> dict[str, JsonValue]:
        incomplete_list: list[JsonValue] = []
        shared_suf = max(0.0, self.shared_eps_suffix)
        for cid in sorted(self.components):
            state = self.components[cid]
            if state.state == "ABORTED":
                continue
            unstarted = self.unstarted_ops_by_comp.get(cid, 0)
            queued = len(self.queues.get(cid, ()))
            active_incomplete = any(
                not res.completed
                for op_idx, res in self._active_ops.items()
                if self.planned[op_idx].component_id == cid
            )
            if not active_incomplete:
                adhoc = self._adhoc_active_reserves.get(cid)
                active_incomplete = adhoc is not None and not adhoc.completed
            unresolved = state.state in ("REROUTING", "RESETTING", "FENCED")
            if unstarted > 0 or queued > 0 or active_incomplete or unresolved:
                incomplete_list.append(
                    {
                        "component_id": cid,
                        "state": state.state,
                        "unstarted_ops": unstarted,
                        "queued_items": queued,
                        "active_op_incomplete": active_incomplete,
                        "eps_suffix": shared_suf,
                    }
                )
        trace_incomplete = bool(replay_floor > 0 and self.total_cycles < replay_floor)
        return {
            "reason": "HORIZON_CAP_EXCEEDED",
            "limit": int(limit),
            "total_cycles": int(self.total_cycles),
            "planned_end_cycle": int(self.planned_end_cycle),
            "replay_floor": int(replay_floor),
            "trace_incomplete": trace_incomplete,
            "incomplete_components": incomplete_list,
        }

    def _execute_op_start(self, cycle: int, op: _PlannedOp) -> None:
        if self.module_aborted:
            return
        state = self._ensure_component(op.component_id)
        if state.state == "ABORTED":
            self._sync_component_lifecycle(op.component_id)
            return
        first_start = op.component_id not in self.started_components
        if op.component_id not in self.retired_components:
            self.started_components.add(op.component_id)
        remaining_ops = self.unstarted_ops_by_comp.get(op.component_id, 0)
        if remaining_ops > 0:
            self.unstarted_ops_by_comp[op.component_id] = remaining_ops - 1

        downstream = max(
            0.0,
            op.eps_suffix - (float(op.latency_cyc) * self.resid_p_cyc + op.error_cost),
        )
        reserve = _ActiveOpReserve(
            op_eps_suffix=op.eps_suffix,
            error_cost=op.error_cost,
            latency_cyc=op.latency_cyc,
            downstream_suffix=downstream,
            elapsed_cyc=0,
            completed=op.latency_cyc <= 0,
        )
        if 0 <= op.op_index < len(self.planned):
            if self._cycle_had_verdict_debit:
                self._ops_started_after_verdict_in_cycle.add(op.op_index)
            self._op_status[op.op_index] = "COMPLETED" if op.latency_cyc <= 0 else "ACTIVE"
            if op.latency_cyc > 0:
                self._active_ops[op.op_index] = reserve
                self.active_op_reserves[op.component_id] = reserve
            self.shared_eps_suffix = self._compute_shared_eps_suffix()
        else:
            if state.eps_remaining < self.shared_eps_remaining:
                self.shared_eps_remaining = max(0.0, state.eps_remaining)
            self._adhoc_active_reserves[op.component_id] = reserve
            self.active_op_reserves[op.component_id] = reserve
            self.shared_eps_suffix = max(downstream, op.eps_suffix - op.error_cost)

        if op.error_cost > 0.0:
            self._debit_shared_budget(op.error_cost)

        updated = replace(
            self.components[op.component_id],
            eps_remaining=max(0.0, self.shared_eps_remaining),
            eps_suffix=max(0.0, self.shared_eps_suffix),
        )
        if (
            first_start
            and updated.state == "RUNNING"
            and self.shared_eps_remaining <= self.context.admitted.eps_wc
        ):
            updated = replace(updated, state="DEGRADED")
        self.components[op.component_id] = updated
        self._sync_shared_budget_to_components(propagate_degraded=True)

        if self.shared_eps_remaining <= self.shared_eps_suffix:
            self._handle_component_event(
                cycle,
                HeadroomExhaustedEvent(cycle=cycle, component_id=op.component_id),
            )
            return
        self._sync_component_lifecycle(op.component_id)

    def _advance_post_cycle_reserves(self) -> None:
        if self.module_aborted:
            return
        for op_idx in sorted(self._cycle_advance_op_indices):
            reserve = self._active_ops.get(op_idx)
            if reserve is None or reserve.completed:
                continue
            new_elapsed = reserve.elapsed_cyc + 1
            completed = new_elapsed >= reserve.latency_cyc
            updated_reserve = replace(
                reserve,
                elapsed_cyc=new_elapsed,
                completed=completed,
            )
            if completed:
                self._op_status[op_idx] = "COMPLETED"
                del self._active_ops[op_idx]
            else:
                self._active_ops[op_idx] = updated_reserve
            cid = self.planned[op_idx].component_id
            if cid in self.active_op_reserves:
                self.active_op_reserves[cid] = updated_reserve

        if self._active_ops or self.planned:
            self.shared_eps_suffix = self._compute_shared_eps_suffix()
        for cid in sorted(self.components):
            self._sync_component_lifecycle(cid)
        self._sync_shared_budget_to_components(propagate_degraded=False)

    def _apply_op_start(self, cycle: int, op: _PlannedOp) -> None:
        if self.module_aborted:
            return
        state = self._ensure_component(op.component_id)
        if state.state == "ABORTED":
            return
        queue = self.queues.setdefault(op.component_id, [])
        if state.state in ("FENCED", "REROUTING", "RESETTING") or queue:
            if 0 <= op.op_index < len(self.planned):
                self._op_status[op.op_index] = "QUEUED"
                self.shared_eps_suffix = self._compute_shared_eps_suffix()
                self._sync_shared_budget_to_components(propagate_degraded=False)
            queue.append(_PlannedOpStartEvent(cycle=cycle, component_id=op.component_id, op=op))
            self.effects.append(
                SimEffectRecord(
                    cycle=cycle,
                    component_id=op.component_id,
                    effect="OP_START_QUEUED",
                )
            )
            return
        self._execute_op_start(cycle, op)

    def _evaluate_cultivation_wave(
        self,
        cycle: int,
        op: _PlannedOp,
        gate: _CultivationOpState,
        *,
        wave_idx: int,
    ) -> bool:
        model = self.cultivation_model
        assert model is not None
        k = model.parallel_factories
        if self.cultivation_discards_emitted + k > MAX_CULTIVATION_DISCARDS_PER_RUN:
            raise ValueError("Cultivation discard count exceeds MAX_CULTIVATION_DISCARDS_PER_RUN")
        gate.waves_evaluated += 1
        selected_factory: int | None = None
        if model.p_accept == 1.0:
            selected_factory = 0
        else:
            if gate.rng is None:
                seed_payload = (
                    f"qt-ltc:cultivation:v1:{self.config.seed}:{self.shot_index}:{op.op_index}"
                ).encode("ascii")
                seed_int = int.from_bytes(hashlib.sha256(seed_payload).digest()[:8], "big")
                gate.rng = random.Random(seed_int)
            for f_idx in range(k):
                if gate.rng.random() < model.p_accept and selected_factory is None:
                    selected_factory = f_idx
        for f_idx in range(k):
            if f_idx == selected_factory:
                continue
            slot_id = self.cultivation_next_slot_id
            self.cultivation_next_slot_id += 1
            self.cultivation_discards_emitted += 1
            self._apply_component_event(
                cycle,
                Tier1DiscardEvent(
                    cycle=cycle,
                    component_id=op.component_id,
                    slot_id=slot_id,
                    phase="ISOLATED",
                ),
            )
        if selected_factory is None:
            return False
        self.effects.append(
            SimEffectRecord(
                cycle=cycle,
                component_id=op.component_id,
                effect=(
                    f"CULTIVATION_ACCEPTED:op={op.op_index}:wave={wave_idx}"
                    f":factory={selected_factory}:wait_cyc={gate.active_wait_cyc}"
                ),
            )
        )
        return True

    def _trigger_cultivation_timeout(
        self,
        cycle: int,
        op: _PlannedOp,
        gate: _CultivationOpState,
        max_wait_cyc: int,
    ) -> None:
        self.incidents.append(
            Incident(
                cycle=cycle,
                tier=4,
                kind="CULTIVATION_WAIT_TIMEOUT",
                component_id=op.component_id,
                detail=(
                    f"op={op.op_index};active_wait_cyc={gate.active_wait_cyc};"
                    f"max_wait_cyc={max_wait_cyc};waves={gate.waves_evaluated}"
                ),
                debit=0.0,
            )
        )
        self._trigger_module_fatal_abort(op.component_id, cycle)

    def _step_cultivation_gate(self, cycle: int, op: _PlannedOp) -> bool:
        model = self.cultivation_model
        assert model is not None
        gate = self._cultivation_state
        if gate is None:
            gate = _CultivationOpState(op_index=op.op_index)
            self._cultivation_state = gate
        comp_state = self._ensure_component(op.component_id)
        if not gate.accepted:
            if comp_state.state in ("REROUTING", "RESETTING"):
                return False
            if not gate.opened:
                gate.opened = True
                gate.active_wait_cyc = 0
                if self.cultivation_ready_remaining > 0:
                    self.cultivation_ready_remaining -= 1
                    self.effects.append(
                        SimEffectRecord(
                            cycle=cycle,
                            component_id=op.component_id,
                            effect=(
                                f"CULTIVATION_READY_CONSUMED:op={op.op_index}"
                                f":remaining={self.cultivation_ready_remaining}"
                            ),
                        )
                    )
                    gate.accepted = True
                else:
                    accepted = self._evaluate_cultivation_wave(
                        cycle,
                        op,
                        gate,
                        wave_idx=0,
                    )
                    if accepted:
                        gate.accepted = True
                    elif model.max_wait_cyc == 0:
                        self._trigger_cultivation_timeout(cycle, op, gate, 0)
                        return False
                    else:
                        return False
            else:
                gate.active_wait_cyc += 1
                if model.max_wait_cyc is not None and gate.active_wait_cyc >= model.max_wait_cyc:
                    self._trigger_cultivation_timeout(cycle, op, gate, model.max_wait_cyc)
                    return False
                if gate.active_wait_cyc % model.attempt_cyc == 0:
                    wave_idx = gate.active_wait_cyc // model.attempt_cyc
                    accepted = self._evaluate_cultivation_wave(
                        cycle,
                        op,
                        gate,
                        wave_idx=wave_idx,
                    )
                    if accepted:
                        gate.accepted = True
                    else:
                        return False
                else:
                    return False
        return comp_state.state in ("RUNNING", "DEGRADED") and not self.queues.get(op.component_id)

    def _schedule_cycle_cycle(self, cycle: int, op_cursor: int) -> int:
        if self.cultivation_model is None:
            while op_cursor < len(self.planned) and not self.module_aborted:
                if self.planned_start_cycles[op_cursor] != cycle:
                    break
                self._apply_op_start(cycle, self.planned[op_cursor])
                op_cursor += 1
            return op_cursor
        while op_cursor < len(self.planned) and not self.module_aborted:
            if self.planned_start_cycles[op_cursor] + self.schedule_shift_cyc != cycle:
                break
            op = self.planned[op_cursor]
            if op.op_name == "ltc.t_inject":
                dispatched = self._step_cultivation_gate(cycle, op)
                if self._is_aborted():
                    break
                if not dispatched:
                    self.schedule_shift_cyc += 1
                    break
                self._cultivation_state = None
                self._apply_op_start(cycle, op)
                op_cursor += 1
                continue
            self._apply_op_start(cycle, op)
            op_cursor += 1
        return op_cursor

    def _schedule_auto_events(self, cycle: int) -> None:
        if self.module_aborted:
            return
        eligible = self._eligible_live_components()
        if eligible:
            eligible_set = set(eligible)
            has_explicit_clean_eligible = any(
                ev.component_id in eligible_set and ev.w <= self._component_w_cut(ev.component_id)
                for ev in self._explicit_ontime_events_by_cycle.get(cycle, ())
            )
            if not has_explicit_clean_eligible:
                owner_cid = max(eligible, key=lambda cid: (self.components[cid].p_cyc, -cid))
                self.scheduler.schedule_event(
                    cycle,
                    VerdictOntimeEvent(
                        cycle=cycle,
                        component_id=owner_cid,
                        delta=self.components[owner_cid].delta,
                        w=0,
                    ),
                )
        all_aborted = all(state.state == "ABORTED" for state in self.components.values())
        if not all_aborted and any(
            slot.state in ("HERALDED_DIRECT", "HERALDED_DISTILL")
            for slot in self.buffer.slots.values()
        ):
            self.scheduler.schedule_event(cycle, BufferTickEvent(cycle=cycle))

    def _validate_stress_component_ids(
        self,
        stress_events: tuple[ScheduledStressEvent, ...],
    ) -> None:
        for stress_item in stress_events:
            ev = stress_item.event
            if isinstance(ev, (HeraldEvent, BufferTickEvent)):
                continue
            comp_id = ev.component_id
            if isinstance(comp_id, bool) or not isinstance(comp_id, int):
                raise ValueError(
                    f"stress_events component_id must be a plain integer, got {comp_id!r}"
                )
            if comp_id not in self._declared_components:
                raise ValueError(
                    f"stress_events targets undeclared component_id={comp_id}; "
                    f"admitted planned components={sorted(self._declared_components)}"
                )

    def run(
        self,
        stress_events: tuple[ScheduledStressEvent, ...],
        max_cycles: int | None,
        *,
        min_replay_cycles: int | None = None,
    ) -> None:
        self._validate_stress_component_ids(stress_events)
        self._explicit_ontime_events_by_cycle.clear()
        for stress_item in stress_events:
            if isinstance(stress_item.event, VerdictOntimeEvent):
                self._explicit_ontime_events_by_cycle.setdefault(stress_item.cycle, []).append(
                    stress_item.event
                )
            self.scheduler.schedule_event(stress_item.cycle, stress_item.event)
        max_stress_cycle = max((item.cycle for item in stress_events), default=0)
        epoch_requests = sum(
            1 for item in stress_events if isinstance(item.event, EpochRequestEvent)
        )
        epoch_margin = max(1, epoch_requests) * (
            self.module.admitted.D_buf_cyc + self.module.admitted.admitted_d
        )
        merge_margin = sum(
            max(0, item.event.seam_d)
            for item in stress_events
            if isinstance(item.event, CommitSeamEvent)
        )
        base_span = max(
            self.planned_end_cycle,
            max_stress_cycle + 1,
            min_replay_cycles if min_replay_cycles is not None else 0,
            1,
        )
        default_limit = base_span + self.planned_end_cycle + epoch_margin + merge_margin + 1024
        if max_cycles is None and self.cultivation_model is not None:
            if self.cultivation_model.max_wait_cyc is not None:
                n_t_inject_ops = sum(1 for op in self.planned if op.op_name == "ltc.t_inject")
                default_limit += n_t_inject_ops * self.cultivation_model.max_wait_cyc
            if default_limit > MAX_SAFE_INT:
                raise ValueError("Computed simulation horizon exceeds MAX_SAFE_INT")
        limit = default_limit if max_cycles is None else max_cycles
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
            raise ValueError("max_cycles must be a non-negative integer or None")
        if max_cycles is not None and self.cultivation_model is not None and limit > MAX_SAFE_INT:
            raise ValueError(
                f"max_cycles must be in [0, {MAX_SAFE_INT}] when cultivation_model is active"
            )
        replay_floor = min_replay_cycles if min_replay_cycles is not None else 0
        op_cursor = 0
        cycle = 0
        finished = False
        while cycle < limit:
            self._cycle_advance_op_indices.clear()
            self._ops_started_after_verdict_in_cycle.clear()
            self._cycle_had_verdict_debit = False
            self._cycle_had_clean_ontime_debit = False
            op_cursor = self._schedule_cycle_cycle(cycle, op_cursor)
            if self._is_aborted():
                self.total_cycles = cycle + 1
                finished = True
                break
            self._schedule_auto_events(cycle)
            self._dispatch_next_pending_epoch(cycle)
            while not self._is_aborted():
                batch = self.scheduler.pop_batch_at_cycle(cycle)
                if batch:
                    for scheduled_event in batch:
                        self._process_event(cycle, scheduled_event.event)
                        if self._is_aborted():
                            break
                    if self._is_aborted():
                        break
                    self._poll_fence(cycle)
                    self._poll_merges(cycle)
                    continue
                self._poll_fence(cycle)
                self._poll_merges(cycle)
                if self.scheduler.peek_cycle() == cycle:
                    continue
                break
            if self._is_aborted():
                self.total_cycles = cycle + 1
                finished = True
                break
            self._advance_post_cycle_reserves()
            self.total_cycles = cycle + 1
            all_aborted = all(state.state == "ABORTED" for state in self.components.values())
            has_unresolved = any(
                state.state in ("REROUTING", "RESETTING", "FENCED")
                for state in self.components.values()
            )
            outstanding_work = self._has_outstanding_work()
            quiescent_global = (
                not self._is_fence_busy()
                and not self.pending_epoch_requests
                and len(self.buffer.active_merges) == 0
            )
            replay_satisfied = self.total_cycles >= replay_floor or all_aborted
            if (
                quiescent_global
                and not outstanding_work
                and not has_unresolved
                and (all_aborted or replay_satisfied)
            ):
                finished = True
                break
            cycle += 1

        has_remaining_unresolved = (
            False
            if self.module_aborted
            else any(
                state.state in ("REROUTING", "RESETTING", "FENCED")
                for state in self.components.values()
            )
        )
        still_outstanding = self._has_outstanding_work()
        still_busy = not self.module_aborted and (
            still_outstanding
            or has_remaining_unresolved
            or self._is_fence_busy()
            or bool(self.pending_epoch_requests)
            or len(self.buffer.active_merges) > 0
            or (
                replay_floor > 0
                and self.total_cycles < replay_floor
                and not all(s.state == "ABORTED" for s in self.components.values())
            )
        )
        if not finished and still_busy:
            self.truncated = True
            cap_meta = self._collect_horizon_cap_metadata(limit, replay_floor=replay_floor)
            self.horizon_cap_exceeded = cap_meta
            incomplete = cap_meta["incomplete_components"]
            if isinstance(incomplete, list) and incomplete:
                for entry in incomplete:
                    if isinstance(entry, dict):
                        cid_val = (
                            int(entry["component_id"])
                            if isinstance(entry.get("component_id"), int)
                            else 0
                        )
                        self.effects.append(
                            SimEffectRecord(
                                cycle=self.total_cycles,
                                component_id=cid_val,
                                effect=(
                                    f"HORIZON_CAP_EXCEEDED:limit={limit},"
                                    f"state={entry.get('state')},"
                                    f"unstarted={entry.get('unstarted_ops')},"
                                    f"queued={entry.get('queued_items')},"
                                    f"active_incomplete={entry.get('active_op_incomplete')},"
                                    f"eps_suffix={entry.get('eps_suffix')}"
                                ),
                            )
                        )
            else:
                trace_flag = "true" if bool(cap_meta["trace_incomplete"]) else "false"
                self.effects.append(
                    SimEffectRecord(
                        cycle=self.total_cycles,
                        component_id=0,
                        effect=(
                            f"HORIZON_CAP_EXCEEDED:limit={limit},"
                            f"total_cycles={self.total_cycles},"
                            f"replay_floor={replay_floor},"
                            f"trace_incomplete={trace_flag}"
                        ),
                    )
                )

    def build_result(self, witness_map: Mapping[str, object]) -> SimulationResult:
        eps_final = max(0.0, self.shared_eps_remaining)
        eps_suf = max(0.0, self.shared_eps_suffix)
        final_states = tuple(
            replace(
                self.components[cid],
                eps_remaining=eps_final,
                eps_suffix=eps_suf,
            )
            for cid in sorted(self.components)
        )
        accumulated = max(0.0, self.accumulated_hazards)
        tier4_abort = any(state.state == "ABORTED" for state in final_states)
        verdict = "PASS"
        if self.guard_violations or self.truncated:
            verdict = "FAIL"
        elif self.module_aborted or tier4_abort:
            verdict = "ABORTED"
        witness_hash_obj = witness_map.get("witness_hash")
        witness_hash = (
            witness_hash_obj
            if isinstance(witness_hash_obj, str) and witness_hash_obj
            else (self.module.admitted.witness_hash or "unstamped")
        )
        input_snapshot: dict[str, JsonValue] = {
            "profile_hash": self.module.profile.profile_hash,
            "witness_hash": witness_hash,
            "admitted_d": self.module.admitted.admitted_d,
            "admitted_pool": self.module.admitted.admitted_pool,
            "D_buf_cyc": self.module.admitted.D_buf_cyc,
            "T_prog_cyc": self.module.admitted.T_prog_cyc,
            "eps_max": self.module.budget.eps_max,
            "eps_wc": self.module.admitted.eps_wc,
            "eps_slack": self.module.admitted.eps_slack,
            "seam_d": self.seam_d,
            "seam_mode": "full_batch",
            "branch_policy": self.config.branch_policy,
            "seed": self.config.seed,
            "distillation_ratio": self.config.distillation_ratio,
        }
        live_slots = tuple(
            slot
            for _, slot in sorted(self.buffer.slots.items())
            if slot.state in ("HERALDED_DIRECT", "HERALDED_DISTILL")
        )
        return SimulationResult(
            sim_version="1.0",
            verdict=verdict,
            input_snapshot=input_snapshot,
            total_cycles=self.total_cycles,
            eps_remaining_final=eps_final,
            accumulated_hazards=accumulated,
            incidents=tuple(self.incidents),
            guard_violations=tuple(self.guard_violations),
            final_component_states=final_states,
            summary_counts=buffer_summary_counts(self.buffer),
            buffer_counters=buffer_summary_counts(self.buffer),
            epochs_committed=self.executed_epochs_committed,
            active_merges_at_end=len(self.buffer.active_merges),
            effects=tuple(self.effects),
            live_buffer_slots=live_slots,
            witness_verified=self.witness_verified,
            qir_verified=self.qir_verified,
            truncated=self.truncated,
            horizon_cap_exceeded=self.horizon_cap_exceeded,
        )


_DEFAULT_SIM_CONFIG = SimConfig()


def _build_planned_ops(
    module: MlirModule,
    config: SimConfig,
    *,
    max_cycles: int | None = None,
) -> tuple[_PlannedOp, ...]:
    resid_template = next(
        entry for entry in module.template_lut if entry.id == module.resid_tmpl_id
    )
    resid_p_cyc = float(module.active_patches) * resid_template.p_cyc
    selected_funcs = _select_functions(module, config)
    plan_horizon = (
        max(0, min(max_cycles, 4096))
        if max_cycles is not None
        else max(module.admitted.D_buf_cyc * 4, 256)
    )
    planned_ops_list: list[_PlannedOp] = []
    for func in selected_funcs:
        if config.branch_policy == "worst_case":
            chosen_path = _choose_func_worst_case_path(
                func,
                resid_p_cyc,
                plan_horizon=plan_horizon,
            )
        else:
            chosen_path = _seeded_path(func, config.seed, plan_horizon=plan_horizon)
        planned_ops_list.extend(_planned_ops(chosen_path))
    return tuple(planned_ops_list)


def simulate(
    mlir_text: str,
    witness_json: str | Mapping[str, object] | None = None,
    *,
    qir_text: str | None = None,
    require_witness: bool = False,
    stress_events: Iterable[ScheduledStressEvent | tuple[int, SimEvent]] = (),
    config: SimConfig = _DEFAULT_SIM_CONFIG,
    max_cycles: int | None = None,
    cultivation_model: CultivationModel | None = None,
    shot_index: int = 0,
    _replay_min_cycles: int | None = None,
) -> SimulationResult:
    """Run the Milestone 5a discrete-event runtime supervisor core."""
    if cultivation_model is not None and not isinstance(cultivation_model, CultivationModel):
        raise TypeError("cultivation_model must be a CultivationModel or None")
    if (
        isinstance(shot_index, bool)
        or not isinstance(shot_index, int)
        or shot_index < 0
        or shot_index > MAX_SAFE_INT
    ):
        raise ValueError(f"shot_index must be a plain integer in [0, {MAX_SAFE_INT}]")
    if max_cycles is not None:
        if isinstance(max_cycles, bool) or not isinstance(max_cycles, int) or max_cycles < 0:
            raise ValueError("max_cycles must be a non-negative integer or None")
        if cultivation_model is not None and max_cycles > MAX_SAFE_INT:
            raise ValueError(
                f"max_cycles must be in [0, {MAX_SAFE_INT}] when cultivation_model is active"
            )
    witness_text, witness_map = _witness_mapping(witness_json)
    if require_witness and witness_text is None:
        raise LtcError.create(
            ErrorCode.V10A_WITNESS_HASH_MISMATCH,
            "V10a",
            "Witness JSON is required when simulate(..., require_witness=True)",
        )
    if qir_text is not None and witness_text is None:
        raise LtcError.create(
            ErrorCode.V10B_SCOPE_MISMATCH,
            "V10b",
            "QIR verification in simulate() requires witness_json so V10b QIR parity can run",
        )
    verification = verify_artifacts(
        mlir_text,
        witness_text=witness_text,
        qir_text=qir_text,
    )
    if not verification.passed:
        first = verification.diagnostics[0]
        raise LtcError(first, extra_diagnostics=verification.diagnostics[1:])
    module = parse_mlir(mlir_text)
    seam_d, seam_mode = _validate_seam_configuration(module)
    planned = _build_planned_ops(module, config, max_cycles=max_cycles)
    stress = _normalize_stress_events(stress_events)
    reserved_slot_ids = tuple(
        item.event.slot_id
        for item in stress
        if isinstance(item.event, HeraldEvent) and item.event.slot_id is not None
    )
    runtime = _SimRuntime(
        module,
        witness_map,
        config,
        planned,
        seam_d,
        seam_mode,
        witness_verified=(
            witness_text is not None
            and verification.passed
            and verification.computed_witness_hash is not None
        ),
        qir_verified=(
            qir_text is not None
            and verification.passed
            and verification.computed_qir_hash is not None
        ),
        reserved_slot_ids=reserved_slot_ids,
        cultivation_model=cultivation_model,
        shot_index=shot_index,
    )
    runtime.run(stress, max_cycles, min_replay_cycles=_replay_min_cycles)
    result = runtime.build_result(witness_map)
    schema_diag = validate_sim_audit_log_schema(result.to_audit_log())
    if schema_diag is not None:
        raise LtcError(schema_diag)
    return result
