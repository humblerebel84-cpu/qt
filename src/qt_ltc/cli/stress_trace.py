from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, cast

from qt_ltc.core.jcs_hash import MAX_SAFE_INT
from qt_ltc.sim.types import (
    BufferTickEvent,
    CommitSeamEvent,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    HeadroomExhaustedEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimEvent,
    SlotPhase,
    Tier1DiscardEvent,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
)
from qt_ltc.verifier.engine import validate_stress_trace_schema

_FaultClass = Literal["ancilla", "coupler", "data"]
_ALLOWED_FAULT_CLASSES: frozenset[str] = frozenset({"ancilla", "coupler", "data"})
_ALLOWED_SLOT_PHASES: frozenset[str] = frozenset({"ISOLATED", "MERGE_COMMITTED", "ENTANGLED"})


def _reject_nonfinite_json_constant(token: str) -> object:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden in stress trace")


def _require_int(value: object, field: str, *, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or value > MAX_SAFE_INT
    ):
        raise ValueError(
            f"{field} must be an integer in [{minimum}, {MAX_SAFE_INT}], got {value!r}"
        )
    return value


def _require_nonneg_float(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be a finite non-negative number, got {value!r}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{field} overflows binary64 float bounds: {value!r}") from exc
    if not math.isfinite(fval) or fval < 0.0:
        raise ValueError(f"{field} must be a finite non-negative number, got {value!r}")
    return fval


def _require_bool(value: object, field: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field} must be a bool, got {value!r}")
    return value


def _require_str(value: object, field: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string, got {value!r}")
    return value


def _require_nonempty_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty string, got {value!r}")
    return value


def _require_int_tuple(value: object, field: str) -> tuple[int, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of non-negative integers, got {value!r}")
    return tuple(_require_int(item, f"{field}[{idx}]") for idx, item in enumerate(value))


def _parse_open_windows(value: object, field: str) -> tuple[OpenWindow, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of OpenWindow objects")
    windows: list[OpenWindow] = []
    for idx, entry in enumerate(value):
        prefix = f"{field}[{idx}]"
        if not isinstance(entry, Mapping):
            raise ValueError(f"{prefix} must be an object")
        windows.append(
            OpenWindow(
                window_id=_require_int(entry.get("window_id"), f"{prefix}.window_id"),
                issued_depth=_require_int(entry.get("issued_depth"), f"{prefix}.issued_depth"),
                delta=_require_int_tuple(entry.get("delta", []), f"{prefix}.delta"),
                w=_require_int(entry.get("w", 0), f"{prefix}.w"),
                d_eps_drop=_require_nonneg_float(
                    entry.get("d_eps_drop", 0.0), f"{prefix}.d_eps_drop"
                ),
            )
        )
    return tuple(windows)


def _parse_stress_event(entry: Mapping[str, object], index: int) -> SimEvent:
    prefix = f"events[{index}]"
    event_type = entry.get("event_type")
    if not isinstance(event_type, str):
        raise ValueError(f"{prefix}.event_type must be a string")
    cycle = _require_int(entry.get("cycle"), f"{prefix}.cycle")

    if event_type == "VerdictOntimeEvent":
        return VerdictOntimeEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            delta=_require_int_tuple(entry.get("delta"), f"{prefix}.delta"),
            w=_require_int(entry.get("w"), f"{prefix}.w"),
        )
    if event_type == "VerdictLateEvent":
        return VerdictLateEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            delta=_require_int_tuple(entry.get("delta"), f"{prefix}.delta"),
            w=_require_int(entry.get("w"), f"{prefix}.w"),
        )
    if event_type == "DefectEvent":
        fault_class = entry.get("fault_class")
        if not isinstance(fault_class, str) or fault_class not in _ALLOWED_FAULT_CLASSES:
            raise ValueError(f"{prefix}.fault_class invalid: {fault_class!r}")
        raw_phase = entry.get("slot_phase", None)
        slot_phase: SlotPhase | None = None
        if raw_phase is not None:
            if not isinstance(raw_phase, str) or raw_phase not in _ALLOWED_SLOT_PHASES:
                raise ValueError(f"{prefix}.slot_phase invalid: {raw_phase!r}")
            slot_phase = cast(SlotPhase, raw_phase)
        raw_slot_id = entry.get("slot_id", None)
        slot_id = None if raw_slot_id is None else _require_int(raw_slot_id, f"{prefix}.slot_id")
        return DefectEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            delta_new=_require_int_tuple(entry.get("delta_new"), f"{prefix}.delta_new"),
            fault_class=cast(_FaultClass, fault_class),
            cluster_size=_require_int(
                entry.get("cluster_size", 1),
                f"{prefix}.cluster_size",
                minimum=1,
            ),
            slot_phase=slot_phase,
            slot_id=slot_id,
            confined_to_ancilla=_require_bool(
                entry.get("confined_to_ancilla", False),
                f"{prefix}.confined_to_ancilla",
            ),
            separable=_require_bool(
                entry.get("separable", False),
                f"{prefix}.separable",
            ),
        )
    if event_type == "HeadroomExhaustedEvent":
        return HeadroomExhaustedEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
        )
    if event_type == "EpochRequestEvent":
        return EpochRequestEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            epoch_id=_require_int(entry.get("epoch_id", 0), f"{prefix}.epoch_id"),
            open_windows=_parse_open_windows(
                entry.get("open_windows", []),
                f"{prefix}.open_windows",
            ),
        )
    if event_type == "EpochCommitEvent":
        return EpochCommitEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            epoch_id=_require_int(entry.get("epoch_id", 0), f"{prefix}.epoch_id"),
            tier2_debit=_require_nonneg_float(
                entry.get("tier2_debit", 0.0),
                f"{prefix}.tier2_debit",
            ),
            timed_out_windows=_parse_open_windows(
                entry.get("timed_out_windows", []),
                f"{prefix}.timed_out_windows",
            ),
        )
    if event_type == "ProfileMismatchEvent":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            faster=_require_bool(entry.get("faster"), f"{prefix}.faster"),
            new_profile_hash=_require_nonempty_str(
                entry.get("new_profile_hash"),
                f"{prefix}.new_profile_hash",
            ),
            new_D_buf_cyc=_require_int(
                entry.get("new_D_buf_cyc"),
                f"{prefix}.new_D_buf_cyc",
                minimum=1,
            ),
            oldest_open_window_depth=_require_int(
                entry.get("oldest_open_window_depth", 0),
                f"{prefix}.oldest_open_window_depth",
            ),
            latency_regressed=_require_bool(
                entry.get("latency_regressed", False),
                f"{prefix}.latency_regressed",
            ),
        )
    if event_type == "WaitTimeoutEvent":
        return WaitTimeoutEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            reason=_require_str(entry.get("reason", ""), f"{prefix}.reason"),
            confined=_require_bool(entry.get("confined", False), f"{prefix}.confined"),
        )
    if event_type == "RerouteCompleteEvent":
        return RerouteCompleteEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
        )
    if event_type == "ResetCompleteEvent":
        return ResetCompleteEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
        )
    if event_type == "Tier1DiscardEvent":
        raw_phase = entry.get("phase")
        if not isinstance(raw_phase, str) or raw_phase not in _ALLOWED_SLOT_PHASES:
            raise ValueError(f"{prefix}.phase invalid: {raw_phase!r}")
        return Tier1DiscardEvent(
            cycle=cycle,
            component_id=_require_int(entry.get("component_id"), f"{prefix}.component_id"),
            slot_id=_require_int(entry.get("slot_id"), f"{prefix}.slot_id"),
            phase=cast(Literal["ISOLATED", "MERGE_COMMITTED", "ENTANGLED"], raw_phase),
        )
    if event_type == "CommitSeamEvent":
        return CommitSeamEvent(
            cycle=cycle,
            seam_d=_require_int(entry.get("seam_d"), f"{prefix}.seam_d", minimum=1),
            component_id=_require_int(entry.get("component_id", 0), f"{prefix}.component_id"),
        )
    if event_type == "HeraldEvent":
        raw_slot_id = entry.get("slot_id", None)
        slot_id = None if raw_slot_id is None else _require_int(raw_slot_id, f"{prefix}.slot_id")
        return HeraldEvent(
            cycle=cycle,
            f0=_require_nonneg_float(entry.get("f0"), f"{prefix}.f0"),
            slot_id=slot_id,
        )
    if event_type == "BufferTickEvent":
        return BufferTickEvent(cycle=cycle)
    raise ValueError(f"Unsupported stress event_type: {event_type!r}")


def parse_stress_trace_mapping(payload: Mapping[str, object]) -> tuple[SimEvent, ...]:
    """Validate an ltc_stress_trace_v1 mapping and convert it into typed SimEvent dataclasses."""
    if not isinstance(payload, Mapping):
        raise ValueError("Stress trace payload must be a JSON object")
    diags = validate_stress_trace_schema(payload)
    if diags:
        details = "; ".join(f"{diag.location}: {diag.message}" for diag in diags)
        raise ValueError(f"Stress trace failed schema validation: {details}")
    raw_events = payload.get("events")
    if not isinstance(raw_events, list):
        raise ValueError("Stress trace 'events' field must be a list")
    parsed: list[SimEvent] = []
    for idx, item in enumerate(raw_events):
        if not isinstance(item, Mapping):
            raise ValueError(f"events[{idx}] must be an object")
        parsed.append(_parse_stress_event(item, idx))
    return tuple(parsed)


def load_stress_trace_file(path: Path) -> tuple[SimEvent, ...]:
    """Read and parse an ltc_stress_trace_v1 JSON file, rejecting non-finite constants."""
    raw_text = path.read_text(encoding="utf-8")
    try:
        loaded: object = json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)
    except RecursionError as exc:
        raise ValueError("stress trace JSON exceeds maximum supported nesting depth") from exc
    if not isinstance(loaded, dict):
        raise ValueError("Stress trace top-level JSON value must be an object")
    return parse_stress_trace_mapping(loaded)


__all__ = [
    "load_stress_trace_file",
    "parse_stress_trace_mapping",
]
