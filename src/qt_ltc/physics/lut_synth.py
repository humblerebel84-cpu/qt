from __future__ import annotations

import importlib.resources
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pymatching
import stim
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import CleanDecodeRow, ProfileFingerprint, TemplateEntry
from qt_ltc.physics.circuits import TemplateKind
from qt_ltc.physics.dropouts import build_template_circuit

_WILSON_Z_95 = 1.959963984540054
_MIN_TAIL_EVENTS = 100
_MAX_U64_SEED = (1 << 64) - 1

SKYTALE_BENCHMARK_ROWS: tuple[CleanDecodeRow, ...] = (
    CleanDecodeRow(d_clean=3, w_cut_clean=6, t_dec_ns=1672),
    CleanDecodeRow(d_clean=5, w_cut_clean=10, t_dec_ns=2602),
    CleanDecodeRow(d_clean=7, w_cut_clean=14, t_dec_ns=4652),
    CleanDecodeRow(d_clean=9, w_cut_clean=18, t_dec_ns=6566),
)

SKYTALE_T_IO_BY_D: dict[int, int] = {
    3: 1114,
    5: 1114,
    7: 1114,
    9: 1220,
}


@dataclass(frozen=True, slots=True)
class SkytaleExtrapolationReport:
    """Result of SKYTALE leave-one-distance-out linear extrapolation sanity check."""

    d_lo: int
    d_mid: int
    d_target: int
    loop_lo_ns: int
    loop_mid_ns: int
    predicted_target_ns: float
    measured_target_ns: int
    underprediction_ns: float
    underprediction_ratio: float


@dataclass(frozen=True, slots=True)
class TemplateSynthesisStats:
    """Sampling diagnostics for one synthesized template entry."""

    id: int
    kind: TemplateKind
    d_eff: int
    shots: int
    rounds: int
    interior_cycles: int
    k_fail: int
    k_raw_fail: int
    n_tail: int
    k_tail_fail: int
    used_tail_fallback: bool
    w_cut_clamped: bool
    p_cyc: float
    w_cut: int
    d_eps_drop: float
    t_dec_ns: int


@dataclass(frozen=True, slots=True)
class LutSynthesisResult:
    """Full output bundle from synthesize_template_lut."""

    template_lut_sym: str
    entries: tuple[TemplateEntry, ...]
    stats: tuple[TemplateSynthesisStats, ...]
    warnings: tuple[str, ...]
    payload: dict[str, JsonValue]


def _load_schema_validator(schema_name: str) -> Draft202012Validator:
    try:
        repo_file = Path(__file__).resolve().parents[3] / "schemas" / schema_name
        if repo_file.is_file():
            raw_text = repo_file.read_text(encoding="utf-8")
        else:
            raw_text = (
                importlib.resources.files("qt_ltc._schemas")
                .joinpath(schema_name)
                .read_text(encoding="utf-8")
            )
    except (OSError, ModuleNotFoundError, TypeError) as exc:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Failed to read schema {schema_name!r}: {exc}",
        ) from exc

    try:
        raw: Any = json.loads(raw_text)
        Draft202012Validator.check_schema(raw)
        return Draft202012Validator(raw)
    except (SchemaError, json.JSONDecodeError, ValueError) as exc:
        raise LtcError.create(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            "SCHEMA",
            f"Invalid schema {schema_name!r}: {exc}",
        ) from exc


def profile_from_mapping(raw: Mapping[str, Any]) -> ProfileFingerprint:
    """Validate a raw profile JSON mapping against schema and construct ProfileFingerprint."""
    validator = _load_schema_validator("profile_fingerprint.schema.json")
    try:
        validator.validate(dict(raw))
    except ValidationError as exc:
        raise LtcError.create(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            "SCHEMA",
            exc.message,
            location=".".join(str(p) for p in exc.path) or "$",
        ) from exc

    rows = tuple(
        CleanDecodeRow(
            d_clean=int(row[0]),
            w_cut_clean=int(row[1]),
            t_dec_ns=int(row[2]),
        )
        for row in raw["t_dec_table"]
    )
    sorted_rows = tuple(sorted(rows, key=lambda r: r.d_clean))
    return ProfileFingerprint(
        profile_hash=str(raw["profile_hash"]),
        machine=str(raw["machine"]),
        d=int(raw["d"]),
        ctrl_fw=str(raw["ctrl_fw"]),
        dec_fw=str(raw["dec_fw"]),
        p_phys=float(raw["p_phys"]),
        tau_se_ns=int(raw["tau_se_ns"]),
        t_io_ns=int(raw["t_io_ns"]),
        t_dec0_ns=int(raw["t_dec0_ns"]),
        D_hw_max_cyc=int(raw["D_hw_max_cyc"]),
        lambda_fault_per_cyc=float(raw["lambda_fault_per_cyc"]),
        n_detect_cyc=int(raw["n_detect_cyc"]),
        t_solve_wc_ns=int(raw["t_solve_wc_ns"]),
        barrier_set=tuple(str(b) for b in raw["barrier_set"]),
        t_dec_table=sorted_rows,
    )


def _require_plain_int(value: object, name: str) -> int:
    """Validate runtime integer parameter (rejecting bool, float, NaN, and non-int objects)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"{name} must be a finite integer (not {type(value).__name__}), got {value!r}",
            expected="int",
            actual=repr(value),
        )
    return value


def wilson_upper_bound(k: int, n: int, *, z: float = _WILSON_Z_95) -> float:
    """Compute Wilson score upper bound (z=1.959963984540054, 95% two-sided upper endpoint)."""
    n_int = _require_plain_int(cast(object, n), "Sample size n")
    if n_int <= 0:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"Sample size n must be a positive integer > 0, got {n!r}",
            expected="> 0",
            actual=str(n),
        )
    k_int = _require_plain_int(cast(object, k), "Failure count k")
    if k_int < 0 or k_int > n_int:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"Failure count k={k!r} must satisfy 0 <= k <= {n_int}",
            expected=f"0 <= k <= {n_int}",
            actual=str(k),
        )
    z_obj: object = z
    if isinstance(z_obj, bool) or not isinstance(z_obj, (int, float)):
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"Confidence z-score must be numeric, got {z!r}",
            expected="finite > 0.0",
            actual=repr(z),
        )
    z_val = float(z_obj)
    if not math.isfinite(z_val) or z_val <= 0.0:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"Confidence z-score must be finite and > 0.0, got {z!r}",
            expected="finite > 0.0",
            actual=str(z),
        )
    if k_int == n_int:
        return 1.0
    p_hat = float(k_int) / float(n_int)
    z2 = z_val * z_val
    nf = float(n_int)
    denom = 1.0 + z2 / nf
    center = (p_hat + z2 / (2.0 * nf)) / denom
    half = (z_val / denom) * math.sqrt((p_hat * (1.0 - p_hat)) / nf + z2 / (4.0 * nf * nf))
    return min(1.0, max(0.0, center + half))


def per_cycle_hazard(p_total: float, rounds: int) -> float:
    """Convert total N-round logical parity error rate via ADR-016 mod-2 formula.

    For ``0.0 < p_total < 0.5``, solves ``(1 - 2 * p_total) = (1 - 2 * p_cyc) ** rounds``;
    for ``p_total >= 0.5``, clamps continuously to ``0.5`` (complete parity randomization).
    """
    rounds_int = _require_plain_int(cast(object, rounds), "rounds")
    if rounds_int <= 0:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"rounds must be a positive integer > 0, got {rounds!r}",
            expected="> 0",
            actual=str(rounds),
        )
    p_obj: object = p_total
    if isinstance(p_obj, bool) or not isinstance(p_obj, (int, float)):
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"p_total must be numeric, got {p_total!r}",
            expected="0.0 <= p_total <= 1.0",
            actual=repr(p_total),
        )
    p_val = float(p_obj)
    if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "PHYSICS_STATS",
            f"p_total must be finite and satisfy 0.0 <= p_total <= 1.0, got {p_total!r}",
            expected="0.0 <= p_total <= 1.0",
            actual=str(p_total),
        )
    if p_val <= 0.0:
        return 0.0
    if p_val >= 0.5:
        return 0.5
    per_cyc = 0.5 * (1.0 - math.pow(1.0 - 2.0 * p_val, 1.0 / float(rounds_int)))
    return min(0.5, max(0.0, per_cyc))


def _is_valid_lut_sym(sym: str) -> bool:
    if not sym:
        return False
    first = sym[0]
    if not (("A" <= first <= "Z") or ("a" <= first <= "z") or first == "_"):
        return False
    for ch in sym[1:]:
        if not (
            ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in ("_", ".", "$")
        ):
            return False
    return True


def _sanitize_default_lut_sym(machine: str, distance: int) -> str:
    cleaned = "".join(
        ch
        if (("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in ("_", ".", "$"))
        else "_"
        for ch in machine
    ).strip("_")
    if not cleaned:
        cleaned = "machine"
    return f"lut_{cleaned}_d{distance}"


def _group_interior_detectors(circuit: stim.Circuit) -> tuple[list[list[int]], float]:
    coords = circuit.get_detector_coordinates()
    if not coords:
        raise LtcError.create(
            ErrorCode.V2_INVALID_WCUT,
            "PHYSICS_SYNTH",
            "Circuit contains zero detectors",
        )
    by_t: dict[float, list[int]] = {}
    for det_id, coord in coords.items():
        t_val = float(coord[2]) if len(coord) >= 3 else 0.0
        by_t.setdefault(t_val, []).append(int(det_id))

    max_t = max(by_t)
    interior_times = sorted(t for t in by_t if 0.0 < t < max_t)
    if not interior_times:
        raise LtcError.create(
            ErrorCode.V2_INVALID_WCUT,
            "PHYSICS_SYNTH",
            "Circuit has no interior QEC cycles (0 < t < max_t); increase --rounds >= 2",
        )
    groups = [sorted(by_t[t]) for t in interior_times]
    return groups, max_t


def _synthesize_single_template(
    *,
    tmpl_id: int,
    kind: TemplateKind,
    profile: ProfileFingerprint,
    exact_row: CleanDecodeRow,
    d_floor: int,
    rounds: int,
    shots: int,
    alpha_cut: float,
    seed: int,
) -> tuple[TemplateEntry, TemplateSynthesisStats, list[str]]:
    circuit = build_template_circuit(
        profile.d,
        kind,
        rounds=rounds,
        p_phys=profile.p_phys,
    )
    try:
        dem = circuit.detector_error_model(decompose_errors=True)
        d_eff = len(dem.shortest_graphlike_error())
        matching = pymatching.Matching.from_detector_error_model(dem)
    except Exception as exc:
        raise LtcError.create(
            ErrorCode.V2_DEFF_BELOW_FLOOR,
            "PHYSICS_DEM",
            f"Failed to build graphlike DEM/PyMatching graph for {kind!r} at d={profile.d}: {exc}",
        ) from exc

    if d_eff < d_floor:
        raise LtcError.create(
            ErrorCode.V2_DEFF_BELOW_FLOOR,
            "V2",
            (
                f"Synthesized template {kind!r} at d={profile.d} yields d_eff={d_eff} "
                f"< V2 floor {d_floor}"
            ),
            expected=f">= {d_floor}",
            actual=str(d_eff),
        )
    if kind == "clean" and d_eff != profile.d:
        raise LtcError.create(
            ErrorCode.V2_INVALID_RESID_TMPL,
            "ADR-015",
            f"Clean template at d={profile.d} expected d_eff == {profile.d}, got {d_eff}",
            expected=str(profile.d),
            actual=str(d_eff),
        )
    if kind != "clean" and d_eff >= profile.d:
        raise LtcError.create(
            ErrorCode.V2_INVALID_RESID_TMPL,
            "ADR-015",
            (
                f"Deformed template {kind!r} at d={profile.d} expected d_eff < {profile.d}, "
                f"got {d_eff}"
            ),
            expected=f"< {profile.d}",
            actual=str(d_eff),
        )

    interior_groups, _ = _group_interior_detectors(circuit)
    sampler = circuit.compile_detector_sampler(seed=seed)
    det_samples, obs_samples = sampler.sample(shots=shots, separate_observables=True)

    det_u8 = np.asarray(det_samples, dtype=np.uint8)
    obs_u8 = np.asarray(obs_samples, dtype=np.uint8).reshape(-1)

    per_cycle_cols = [det_u8[:, grp].sum(axis=1, dtype=np.int64) for grp in interior_groups]
    w_per_cycle = np.column_stack(per_cycle_cols)
    w_flat = w_per_cycle.reshape(-1)

    warnings: list[str] = []
    w_cut_clamped = False
    if int(np.max(w_flat)) == 0:
        w_cut = 1
        w_cut_clamped = True
        warnings.append(
            f"{kind} (id={tmpl_id}): all sampled interior cycle syndrome weights were 0; "
            "clamped w_cut=1 per ADR-015(3)."
        )
    else:
        q_val = float(np.quantile(w_flat, 1.0 - alpha_cut))
        w_cut = max(1, math.ceil(q_val))

    preds = np.asarray(matching.decode_batch(det_u8), dtype=np.uint8).reshape(-1)
    logical_failures = preds != obs_u8
    k_fail = int(np.count_nonzero(logical_failures))

    p_l_upper = wilson_upper_bound(k_fail, shots)
    p_cyc = max(1e-300, per_cycle_hazard(p_l_upper, rounds))

    tail_mask = np.any(w_per_cycle > w_cut, axis=1)
    n_tail = int(np.count_nonzero(tail_mask))
    k_tail_fail = int(np.count_nonzero(logical_failures & tail_mask))
    k_raw_fail = int(np.count_nonzero(obs_u8))

    if n_tail >= _MIN_TAIL_EVENTS:
        used_tail_fallback = False
        p_tail_upper = wilson_upper_bound(k_tail_fail, n_tail)
        d_eps_drop = min(0.5, max(0.0, p_tail_upper))
    else:
        used_tail_fallback = True
        p_unrec_upper = wilson_upper_bound(k_raw_fail, shots)
        d_eps_drop = min(0.5, max(0.0, p_unrec_upper))

    floor_rows = [r for r in profile.t_dec_table if r.d_clean <= d_eff]
    baseline_row = max(floor_rows, key=lambda r: r.d_clean)
    scale = max(1.0, float(w_cut) / float(exact_row.w_cut_clean))
    t_dec_ns = max(baseline_row.t_dec_ns, math.ceil(float(exact_row.t_dec_ns) * scale))

    entry = TemplateEntry(
        id=tmpl_id,
        kind=kind,
        d_eff=d_eff,
        w_cut=w_cut,
        p_cyc=p_cyc,
        d_eps_drop=d_eps_drop,
        t_dec_ns=t_dec_ns,
    )
    stat = TemplateSynthesisStats(
        id=tmpl_id,
        kind=kind,
        d_eff=d_eff,
        shots=shots,
        rounds=rounds,
        interior_cycles=len(interior_groups),
        k_fail=k_fail,
        k_raw_fail=k_raw_fail,
        n_tail=n_tail,
        k_tail_fail=k_tail_fail,
        used_tail_fallback=used_tail_fallback,
        w_cut_clamped=w_cut_clamped,
        p_cyc=p_cyc,
        w_cut=w_cut,
        d_eps_drop=d_eps_drop,
        t_dec_ns=t_dec_ns,
    )
    return entry, stat, warnings


def synthesize_template_lut(
    profile: ProfileFingerprint,
    *,
    templates: Sequence[TemplateKind] = ("clean", "bulk_1_data"),
    rounds: int | None = None,
    shots: int = 10_000,
    alpha_cut: float = 1e-5,
    seed: int = 0,
    template_lut_sym: str | None = None,
) -> LutSynthesisResult:
    """Synthesize a hardware-only template_lut validated against schemas/template_lut.schema.json."""
    if not templates:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            "At least one template kind must be requested",
        )
    if shots <= 0:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            f"--shots must be > 0, got {shots}",
            actual=str(shots),
        )
    if not math.isfinite(alpha_cut) or alpha_cut <= 0.0 or alpha_cut >= 1.0:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            f"--alpha-cut must be finite and satisfy 0.0 < alpha_cut < 1.0, got {alpha_cut}",
            actual=str(alpha_cut),
        )
    if isinstance(seed, bool) or seed < 0 or seed > _MAX_U64_SEED:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            f"--seed must satisfy 0 <= seed <= {_MAX_U64_SEED}, got {seed}",
            actual=str(seed),
        )

    sim_rounds = profile.d if rounds is None else rounds
    if sim_rounds < 2:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            f"--rounds must be >= 2, got {sim_rounds}",
            actual=str(sim_rounds),
        )

    raw_sym = (
        _sanitize_default_lut_sym(profile.machine, profile.d)
        if template_lut_sym is None
        else template_lut_sym
    )
    sym_name = raw_sym[1:] if raw_sym.startswith("@") else raw_sym
    if not _is_valid_lut_sym(sym_name):
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            (
                f"template_lut_sym {template_lut_sym!r} must match "
                "^[A-Za-z_][A-Za-z0-9_.$]*$ (after optional leading '@')"
            ),
            expected="^[A-Za-z_][A-Za-z0-9_.$]*$",
            actual=str(template_lut_sym),
        )

    exact_matches = [row for row in profile.t_dec_table if row.d_clean == profile.d]
    if not exact_matches:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            (
                f"profile.t_dec_table missing required exact row at d_clean == profile.d "
                f"({profile.d}); no top-end extrapolation is permitted (ADR-015)"
            ),
            expected=f"d_clean={profile.d}",
        )
    exact_row = exact_matches[0]
    min_table_d = min(row.d_clean for row in profile.t_dec_table)
    d_floor = max(3, min_table_d)

    dedup_kinds: list[TemplateKind] = []
    seen_kinds: set[TemplateKind] = set()
    for kind in templates:
        if kind not in seen_kinds:
            seen_kinds.add(kind)
            dedup_kinds.append(kind)

    # Enforce ADR-015 ID reservation: id=0 strictly clean, deformed id >= 1
    ordered_pairs: list[tuple[int, TemplateKind]] = []
    next_deformed_id = 1
    if "clean" in seen_kinds:
        ordered_pairs.append((0, "clean"))
    for kind in dedup_kinds:
        if kind != "clean":
            ordered_pairs.append((next_deformed_id, kind))
            next_deformed_id += 1

    max_tmpl_id = max(tid for tid, _ in ordered_pairs)
    if seed + max_tmpl_id > _MAX_U64_SEED:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "SYNTH_LUT",
            (
                f"Base --seed {seed} plus max template id ({max_tmpl_id}) exceeds 64-bit "
                f"unsigned limit {_MAX_U64_SEED}"
            ),
            actual=str(seed),
        )

    entries: list[TemplateEntry] = []
    stats: list[TemplateSynthesisStats] = []
    warnings: list[str] = []

    for tmpl_id, kind in ordered_pairs:
        entry, stat, tmpl_warnings = _synthesize_single_template(
            tmpl_id=tmpl_id,
            kind=kind,
            profile=profile,
            exact_row=exact_row,
            d_floor=d_floor,
            rounds=sim_rounds,
            shots=shots,
            alpha_cut=alpha_cut,
            seed=seed + tmpl_id,
        )
        entries.append(entry)
        stats.append(stat)
        warnings.extend(tmpl_warnings)

    payload: dict[str, JsonValue] = {
        "template_lut_sym": sym_name,
        "template_lut": [
            {
                "id": e.id,
                "kind": e.kind,
                "d_eff": e.d_eff,
                "w_cut": e.w_cut,
                "p_cyc": e.p_cyc,
                "d_eps_drop": e.d_eps_drop,
                "t_dec_ns": e.t_dec_ns,
            }
            for e in entries
        ],
    }

    validator = _load_schema_validator("template_lut.schema.json")
    try:
        validator.validate(payload)
    except ValidationError as exc:
        raise LtcError.create(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            "SCHEMA",
            f"Synthesized LUT failed template_lut.schema.json validation: {exc.message}",
            location=".".join(str(p) for p in exc.path) or "$",
        ) from exc

    return LutSynthesisResult(
        template_lut_sym=sym_name,
        entries=tuple(entries),
        stats=tuple(stats),
        warnings=tuple(warnings),
        payload=payload,
    )


def skytale_leave_one_out_check(
    rows: Sequence[CleanDecodeRow] = SKYTALE_BENCHMARK_ROWS,
    *,
    t_io_by_d: Mapping[int, int] | None = None,
    t_dec0_ns: int = 4100,
    d_lo: int = 3,
    d_mid: int = 5,
    d_target: int = 9,
) -> SkytaleExtrapolationReport:
    """Measure leave-one-distance-out linear underprediction on SKYTALE latency curves."""
    io_map = dict(SKYTALE_T_IO_BY_D if t_io_by_d is None else t_io_by_d)
    by_d = {r.d_clean: r for r in rows}
    for req_d in (d_lo, d_mid, d_target):
        if req_d not in by_d or req_d not in io_map:
            raise LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "SKYTALE",
                f"Missing benchmark latency row or t_io_ns for d={req_d}",
            )

    def _total_loop(d: int) -> int:
        return io_map[d] + t_dec0_ns + by_d[d].t_dec_ns

    loop_lo = _total_loop(d_lo)
    loop_mid = _total_loop(d_mid)
    loop_target = _total_loop(d_target)

    slope = float(loop_mid - loop_lo) / float(d_mid - d_lo)
    predicted_target = float(loop_lo) + float(d_target - d_lo) * slope
    underprediction_ns = float(loop_target) - predicted_target
    underprediction_ratio = underprediction_ns / float(loop_target)

    return SkytaleExtrapolationReport(
        d_lo=d_lo,
        d_mid=d_mid,
        d_target=d_target,
        loop_lo_ns=loop_lo,
        loop_mid_ns=loop_mid,
        predicted_target_ns=predicted_target,
        measured_target_ns=loop_target,
        underprediction_ns=underprediction_ns,
        underprediction_ratio=underprediction_ratio,
    )


__all__ = [
    "SKYTALE_BENCHMARK_ROWS",
    "SKYTALE_T_IO_BY_D",
    "LutSynthesisResult",
    "SkytaleExtrapolationReport",
    "TemplateSynthesisStats",
    "per_cycle_hazard",
    "profile_from_mapping",
    "skytale_leave_one_out_check",
    "synthesize_template_lut",
    "wilson_upper_bound",
]
