from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal, cast

from qt_ltc.admission import CatalogEntry, build_profile_catalog
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
from qt_ltc.core.model import (
    BranchClass,
    CleanDecodeRow,
    DefectEnvelope,
    ErrorBudget,
    FaultClass,
    ProfileFingerprint,
    RendezvousPolicy,
    RerouteMode,
    StallMode,
    StallModel,
    SweepObjective,
    TemplateEntry,
)
from qt_ltc.frontend.types import (
    EpochBarrier,
    EpochDefaults,
    FrontendError,
    HardwareMap,
    OpCost,
    PbcCircuit,
    PbcCodeConvertOp,
    PbcCondCliffordOp,
    PbcOp,
    PbcPatchRotateOp,
    PbcRemoteSeamMergeOp,
    PbcTInjectOp,
)
from qt_ltc.verifier.checks_static import validate_resid_template, validate_template_lut
from qt_ltc.verifier.engine import (
    validate_hardware_map_schema,
    validate_pbc_circuit_schema,
)


def _reject_nonfinite_json_constant(token: str) -> object:
    raise FrontendError(
        "FRONTEND_PARSE_ERROR",
        f"Non-finite JSON constant {token!r} is forbidden",
    )


def _req_int(value: object, field: str, *, minimum: int = 0) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
        or value > MAX_SAFE_INT
    ):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected integer in [{minimum}, {MAX_SAFE_INT}], got {value!r}",
            location=field,
        )
    return value


def _req_float(
    value: object,
    field: str,
    *,
    minimum: float = 0.0,
    strictly_positive: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected finite float, got {value!r}",
            location=field,
        )
    try:
        fval = float(value)
    except OverflowError as exc:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Float overflows binary64 bounds: {value!r}",
            location=field,
        ) from exc
    if not math.isfinite(fval):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Float must be finite, got {value!r}",
            location=field,
        )
    if strictly_positive and fval <= 0.0:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected strictly positive float > 0.0, got {fval!r}",
            location=field,
        )
    if not strictly_positive and fval < minimum:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected float >= {minimum}, got {fval!r}",
            location=field,
        )
    return fval


def _req_str(value: object, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected non-empty string, got {value!r}",
            location=field,
        )
    return value


def _load_json_object(path: Path, *, label: str) -> dict[str, object]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"Failed to read {label} file {path}: {exc}",
            location=str(path),
        ) from exc
    try:
        loaded: object = json.loads(raw_text, parse_constant=_reject_nonfinite_json_constant)
    except FrontendError:
        raise
    except json.JSONDecodeError as exc:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"Malformed JSON in {label} file {path}: {exc}",
            location=str(path),
        ) from exc
    except RecursionError as exc:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"{label} JSON exceeds maximum supported nesting depth",
            location=str(path),
        ) from exc
    except ValueError as exc:
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            f"{label} JSON value conversion failed: {exc}",
            location=str(path),
        ) from exc
    if not isinstance(loaded, dict):
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            f"{label} top-level JSON value must be an object",
            location=str(path),
        )
    return cast(dict[str, object], loaded)


def parse_pbc_circuit_mapping(payload: Mapping[str, object]) -> PbcCircuit:
    """Validate and convert a pbc_circuit_v1 mapping into a typed PbcCircuit."""
    if not isinstance(payload, Mapping):
        raise FrontendError("FRONTEND_SCHEMA_ERROR", "pbc_circuit payload must be an object")
    diags = validate_pbc_circuit_schema(payload)
    if diags:
        details = "; ".join(f"{d.location}: {d.message}" for d in diags)
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            f"pbc_circuit_v1 schema validation failed: {details}",
            location=diags[0].location,
        )

    circuit_name = _req_str(payload.get("circuit_name"), "circuit_name")
    num_qubits = _req_int(payload.get("num_qubits"), "num_qubits", minimum=1)
    num_cbits = _req_int(payload.get("num_cbits"), "num_cbits", minimum=0)

    raw_comps = payload.get("qubit_components")
    if not isinstance(raw_comps, list):
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            "qubit_components must be a list",
            location="qubit_components",
        )
    if len(raw_comps) != num_qubits:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"len(qubit_components)={len(raw_comps)} must equal num_qubits={num_qubits}",
            location="qubit_components",
        )
    qubit_components = tuple(
        _req_int(cid, f"qubit_components[{idx}]", minimum=0) for idx, cid in enumerate(raw_comps)
    )

    raw_ops = payload.get("ops")
    if not isinstance(raw_ops, list) or not raw_ops:
        raise FrontendError("FRONTEND_SCHEMA_ERROR", "ops must be a non-empty list", location="ops")

    ops: list[PbcOp] = []
    # i1 SSA values are non-linear/reusable, so multiple cond_clifford ops may read
    # the most recent t_inject bit produced on a qubit.
    has_t_inject_bit: dict[int, bool] = {}

    for idx, entry in enumerate(raw_ops):
        loc = f"ops[{idx}]"
        if not isinstance(entry, Mapping):
            raise FrontendError("FRONTEND_SCHEMA_ERROR", "op entry must be an object", location=loc)
        kind = _req_str(entry.get("op"), f"{loc}.op")
        branch_class = cast(BranchClass, _req_str(entry.get("branch_class"), f"{loc}.branch_class"))
        max_sink_raw = entry.get("max_sink_cyc")
        max_sink_cyc = (
            None
            if max_sink_raw is None
            else _req_int(max_sink_raw, f"{loc}.max_sink_cyc", minimum=0)
        )
        if branch_class == "clifford_sinkable" and max_sink_cyc is None:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                "max_sink_cyc is required when branch_class == 'clifford_sinkable'",
                location=loc,
            )

        if kind == "code_convert":
            q = _req_int(entry.get("qubit"), f"{loc}.qubit", minimum=0)
            if q >= num_qubits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"qubit={q} out of range [0, {num_qubits})",
                    location=f"{loc}.qubit",
                )
            src_d = _req_int(entry.get("src_d"), f"{loc}.src_d", minimum=3)
            dst_d = _req_int(entry.get("dst_d"), f"{loc}.dst_d", minimum=3)
            dst_orient = cast(
                Literal["xz", "zx", "iso"],
                _req_str(entry.get("dst_orient", "zx"), f"{loc}.dst_orient"),
            )
            ops.append(
                PbcCodeConvertOp(
                    op="code_convert",
                    qubit=q,
                    src_d=src_d,
                    dst_d=dst_d,
                    branch_class=branch_class,
                    dst_orient=dst_orient,
                    max_sink_cyc=max_sink_cyc,
                )
            )
        elif kind == "patch_rotate":
            q = _req_int(entry.get("qubit"), f"{loc}.qubit", minimum=0)
            if q >= num_qubits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"qubit={q} out of range [0, {num_qubits})",
                    location=f"{loc}.qubit",
                )
            ops.append(
                PbcPatchRotateOp(
                    op="patch_rotate",
                    qubit=q,
                    branch_class=branch_class,
                    max_sink_cyc=max_sink_cyc,
                )
            )
        elif kind == "remote_seam_merge":
            ctrl = _req_int(entry.get("control_qubit"), f"{loc}.control_qubit", minimum=0)
            tgt = _req_int(entry.get("target_qubit"), f"{loc}.target_qubit", minimum=0)
            if ctrl >= num_qubits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"control_qubit={ctrl} out of range [0, {num_qubits})",
                    location=f"{loc}.control_qubit",
                )
            if tgt >= num_qubits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"target_qubit={tgt} out of range [0, {num_qubits})",
                    location=f"{loc}.target_qubit",
                )
            if ctrl == tgt:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"control_qubit and target_qubit must be distinct (got {ctrl})",
                    location=loc,
                )
            raw_seam_d = entry.get("seam_d")
            seam_d = (
                None if raw_seam_d is None else _req_int(raw_seam_d, f"{loc}.seam_d", minimum=3)
            )
            ops.append(
                PbcRemoteSeamMergeOp(
                    op="remote_seam_merge",
                    control_qubit=ctrl,
                    target_qubit=tgt,
                    branch_class=branch_class,
                    seam_d=seam_d,
                    max_sink_cyc=max_sink_cyc,
                )
            )
        elif kind == "t_inject":
            q = _req_int(entry.get("qubit"), f"{loc}.qubit", minimum=0)
            if q >= num_qubits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"qubit={q} out of range [0, {num_qubits})",
                    location=f"{loc}.qubit",
                )
            raw_rcbit = entry.get("result_cbit")
            rcbit = (
                None if raw_rcbit is None else _req_int(raw_rcbit, f"{loc}.result_cbit", minimum=0)
            )
            if rcbit is not None and rcbit >= num_cbits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"result_cbit={rcbit} out of range [0, {num_cbits})",
                    location=f"{loc}.result_cbit",
                )
            has_t_inject_bit[q] = True
            ops.append(
                PbcTInjectOp(
                    op="t_inject",
                    qubit=q,
                    branch_class=branch_class,
                    result_cbit=rcbit,
                    max_sink_cyc=max_sink_cyc,
                )
            )
        elif kind == "cond_clifford":
            q = _req_int(entry.get("qubit"), f"{loc}.qubit", minimum=0)
            if q >= num_qubits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"qubit={q} out of range [0, {num_qubits})",
                    location=f"{loc}.qubit",
                )
            gate = _req_str(entry.get("gate"), f"{loc}.gate")
            cond_source = cast(
                Literal["last_t_inject", "cbit"],
                _req_str(entry.get("cond_source", "last_t_inject"), f"{loc}.cond_source"),
            )
            raw_cbit = entry.get("cbit")
            cbit = None if raw_cbit is None else _req_int(raw_cbit, f"{loc}.cbit", minimum=0)
            if cond_source == "cbit":
                if cbit is None or cbit >= num_cbits:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"cond_source='cbit' requires cbit in [0, {num_cbits}), got {cbit!r}",
                        location=f"{loc}.cbit",
                    )
            else:
                if raw_cbit is not None:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        "cbit must not be specified when cond_source='last_t_inject'",
                        location=f"{loc}.cbit",
                    )
                if not has_t_inject_bit.get(q, False):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"cond_source='last_t_inject' on qubit {q} requires a preceding t_inject on qubit {q}",
                        location=loc,
                    )
            ops.append(
                PbcCondCliffordOp(
                    op="cond_clifford",
                    qubit=q,
                    gate=gate,
                    branch_class=branch_class,
                    cond_source=cond_source,
                    cbit=cbit,
                    max_sink_cyc=max_sink_cyc,
                )
            )
        else:
            raise FrontendError("FRONTEND_SCHEMA_ERROR", f"Unsupported op {kind!r}", location=loc)

    declared_components = set(qubit_components)
    raw_barriers = payload.get("epoch_barriers", [])
    if not isinstance(raw_barriers, list):
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            "epoch_barriers must be a list",
            location="epoch_barriers",
        )
    barriers: list[EpochBarrier] = []
    for idx, b_raw in enumerate(raw_barriers):
        loc = f"epoch_barriers[{idx}]"
        if not isinstance(b_raw, Mapping):
            raise FrontendError(
                "FRONTEND_SCHEMA_ERROR",
                "epoch_barrier entry must be an object",
                location=loc,
            )
        op_index = _req_int(b_raw.get("op_index"), f"{loc}.op_index", minimum=0)
        comp_id = _req_int(b_raw.get("component_id"), f"{loc}.component_id", minimum=0)
        epoch_id = _req_int(b_raw.get("epoch_id"), f"{loc}.epoch_id", minimum=0)
        if op_index >= len(ops):
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"epoch_barrier op_index={op_index} out of range [0, {len(ops)})",
                location=f"{loc}.op_index",
            )
        if comp_id not in declared_components:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"epoch_barrier component_id={comp_id} is not present in qubit_components",
                location=f"{loc}.component_id",
            )
        barriers.append(EpochBarrier(op_index=op_index, component_id=comp_id, epoch_id=epoch_id))

    source_provenance = cast(
        Literal["pbc_direct", "qasm2_lowered"],
        _req_str(payload.get("source_provenance", "pbc_direct"), "source_provenance"),
    )

    return PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name=circuit_name,
        num_qubits=num_qubits,
        num_cbits=num_cbits,
        qubit_components=qubit_components,
        ops=tuple(ops),
        epoch_barriers=tuple(barriers),
        source_provenance=source_provenance,
    )


def _parse_profile_mapping(raw: Mapping[str, object], loc: str) -> ProfileFingerprint:
    table_raw = raw.get("t_dec_table")
    if not isinstance(table_raw, list):
        raise FrontendError("FRONTEND_SCHEMA_ERROR", "t_dec_table must be a list", location=loc)
    rows: list[CleanDecodeRow] = []
    for r_idx, row in enumerate(table_raw):
        if not isinstance(row, list) or len(row) != 3:
            raise FrontendError(
                "FRONTEND_SCHEMA_ERROR",
                "t_dec_table row must be a 3-element list",
                location=f"{loc}.t_dec_table[{r_idx}]",
            )
        rows.append(
            CleanDecodeRow(
                d_clean=_req_int(row[0], f"{loc}.t_dec_table[{r_idx}][0]", minimum=1),
                w_cut_clean=_req_int(row[1], f"{loc}.t_dec_table[{r_idx}][1]", minimum=0),
                t_dec_ns=_req_int(row[2], f"{loc}.t_dec_table[{r_idx}][2]", minimum=0),
            )
        )
    barrier_raw = raw.get("barrier_set")
    if not isinstance(barrier_raw, list) or not barrier_raw:
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            "barrier_set must be a non-empty list",
            location=f"{loc}.barrier_set",
        )
    barriers = tuple(
        _req_str(item, f"{loc}.barrier_set[{i}]") for i, item in enumerate(barrier_raw)
    )
    return ProfileFingerprint(
        profile_hash=_req_str(raw.get("profile_hash"), f"{loc}.profile_hash"),
        machine=_req_str(raw.get("machine"), f"{loc}.machine"),
        d=_req_int(raw.get("d"), f"{loc}.d", minimum=1),
        ctrl_fw=_req_str(raw.get("ctrl_fw"), f"{loc}.ctrl_fw"),
        dec_fw=_req_str(raw.get("dec_fw"), f"{loc}.dec_fw"),
        p_phys=_req_float(raw.get("p_phys"), f"{loc}.p_phys", strictly_positive=True),
        tau_se_ns=_req_int(raw.get("tau_se_ns"), f"{loc}.tau_se_ns", minimum=1),
        t_io_ns=_req_int(raw.get("t_io_ns"), f"{loc}.t_io_ns", minimum=0),
        t_dec0_ns=_req_int(raw.get("t_dec0_ns"), f"{loc}.t_dec0_ns", minimum=0),
        D_hw_max_cyc=_req_int(raw.get("D_hw_max_cyc"), f"{loc}.D_hw_max_cyc", minimum=1),
        lambda_fault_per_cyc=_req_float(
            raw.get("lambda_fault_per_cyc"), f"{loc}.lambda_fault_per_cyc", minimum=0.0
        ),
        n_detect_cyc=_req_int(raw.get("n_detect_cyc"), f"{loc}.n_detect_cyc", minimum=0),
        t_solve_wc_ns=_req_int(raw.get("t_solve_wc_ns"), f"{loc}.t_solve_wc_ns", minimum=0),
        barrier_set=barriers,
        t_dec_table=tuple(rows),
    )


def _parse_lut_mapping(raw: list[object], loc: str) -> tuple[TemplateEntry, ...]:
    entries: list[TemplateEntry] = []
    for idx, item in enumerate(raw):
        sub = f"{loc}[{idx}]"
        if not isinstance(item, Mapping):
            raise FrontendError(
                "FRONTEND_SCHEMA_ERROR", "template entry must be object", location=sub
            )
        entries.append(
            TemplateEntry(
                id=_req_int(item.get("id"), f"{sub}.id", minimum=0),
                kind=_req_str(item.get("kind"), f"{sub}.kind"),
                d_eff=_req_int(item.get("d_eff"), f"{sub}.d_eff", minimum=1),
                w_cut=_req_int(item.get("w_cut"), f"{sub}.w_cut", minimum=0),
                p_cyc=_req_float(item.get("p_cyc"), f"{sub}.p_cyc", strictly_positive=True),
                d_eps_drop=_req_float(item.get("d_eps_drop"), f"{sub}.d_eps_drop", minimum=0.0),
                t_dec_ns=_req_int(item.get("t_dec_ns"), f"{sub}.t_dec_ns", minimum=0),
            )
        )
    return tuple(entries)


def parse_hardware_map_mapping(payload: Mapping[str, object]) -> HardwareMap:
    """Validate and convert a hardware_map_v1 mapping into a typed HardwareMap."""
    if not isinstance(payload, Mapping):
        raise FrontendError("FRONTEND_SCHEMA_ERROR", "hardware_map payload must be an object")
    diags = validate_hardware_map_schema(payload)
    if diags:
        details = "; ".join(f"{d.location}: {d.message}" for d in diags)
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            f"hardware_map_v1 schema validation failed: {details}",
            location=diags[0].location,
        )

    provenance = cast(
        Literal["synthetic", "willow_calibrated"],
        _req_str(payload.get("provenance"), "provenance"),
    )
    target_distance = _req_int(payload.get("target_distance"), "target_distance", minimum=3)
    seam_d = _req_int(payload.get("seam_d"), "seam_d", minimum=3)
    if seam_d != target_distance:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"hardware_map.seam_d={seam_d} must equal target_distance={target_distance}",
            location="seam_d",
        )
    lqubit_family = cast(
        Literal["rotated_surface", "q412"],
        _req_str(payload.get("lqubit_family"), "lqubit_family"),
    )
    lqubit_orient = cast(
        Literal["xz", "zx", "iso"],
        _req_str(payload.get("lqubit_orient"), "lqubit_orient"),
    )
    factory_kind = cast(
        Literal["magic_t", "magic_ccz"],
        _req_str(payload.get("factory_kind"), "factory_kind"),
    )
    active_patches = _req_int(payload.get("active_patches"), "active_patches", minimum=1)
    resid_tmpl_id = _req_int(payload.get("resid_tmpl_id"), "resid_tmpl_id", minimum=0)
    num_components = _req_int(payload.get("num_components"), "num_components", minimum=1)

    env_raw = cast(Mapping[str, object], payload["envelope"])
    k_max = _req_int(env_raw.get("k_max"), "envelope.k_max", minimum=0)
    k_resid = _req_int(env_raw.get("k_resid"), "envelope.k_resid", minimum=0)
    c_max = _req_int(env_raw.get("c_max"), "envelope.c_max", minimum=0)
    if k_resid > k_max:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"envelope.k_resid={k_resid} cannot exceed envelope.k_max={k_max}",
            location="envelope.k_resid",
        )
    classes_raw = cast(list[object], env_raw["classes"])
    classes = tuple(
        cast(FaultClass, _req_str(c, f"envelope.classes[{i}]")) for i, c in enumerate(classes_raw)
    )
    reroute_mode = cast(RerouteMode, _req_str(env_raw.get("reroute_mode"), "envelope.reroute_mode"))
    envelope = DefectEnvelope(
        k_max=k_max,
        k_resid=k_resid,
        c_max=c_max,
        classes=classes,
        reroute_mode=reroute_mode,
        template_scope="bulk_edge_corner",
    )

    op_costs_raw = cast(Mapping[str, object], payload["op_costs"])
    op_costs: dict[str, OpCost] = {}
    for op_key in (
        "code_convert",
        "patch_rotate",
        "remote_seam_merge",
        "t_inject",
        "cond_clifford",
    ):
        entry_raw = cast(Mapping[str, object], op_costs_raw[op_key])
        op_costs[op_key] = OpCost(
            latency_cyc=_req_int(
                entry_raw.get("latency_cyc"), f"op_costs.{op_key}.latency_cyc", minimum=0
            ),
            error_cost=_req_float(
                entry_raw.get("error_cost"), f"op_costs.{op_key}.error_cost", minimum=0.0
            ),
        )

    ep_raw = cast(Mapping[str, object], payload["epoch_defaults"])
    ep_delta_raw = cast(list[object], ep_raw["open_window_delta"])
    epoch_defaults = EpochDefaults(
        open_window_delta=tuple(
            _req_int(v, f"epoch_defaults.open_window_delta[{i}]", minimum=0)
            for i, v in enumerate(ep_delta_raw)
        ),
        open_window_w=_req_int(
            ep_raw.get("open_window_w"), "epoch_defaults.open_window_w", minimum=0
        ),
        open_window_d_eps_drop=_req_float(
            ep_raw.get("open_window_d_eps_drop"),
            "epoch_defaults.open_window_d_eps_drop",
            minimum=0.0,
        ),
        open_window_depth_cyc=_req_int(
            ep_raw.get("open_window_depth_cyc"),
            "epoch_defaults.open_window_depth_cyc",
            minimum=0,
        ),
    )

    raw_catalog = payload["catalog"]
    parsed_entries: dict[int, tuple[ProfileFingerprint, str, tuple[TemplateEntry, ...]]] = {}
    if isinstance(raw_catalog, Mapping):
        for k_str, val in raw_catalog.items():
            try:
                k_int = int(k_str)
            except ValueError as exc:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Catalog key {k_str!r} must be canonical integer distance string",
                    location=f"catalog[{k_str}]",
                ) from exc
            if str(k_int) != k_str:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Catalog key {k_str!r} must be canonical integer string",
                    location=f"catalog[{k_str}]",
                )
            val_map = cast(Mapping[str, object], val)
            prof = _parse_profile_mapping(
                cast(Mapping[str, object], val_map["profile"]), f"catalog[{k_str}].profile"
            )
            if prof.d != k_int:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Catalog key {k_int} mismatches profile.d={prof.d}",
                    location=f"catalog[{k_str}].profile.d",
                )
            sym = _req_str(val_map.get("template_lut_sym"), f"catalog[{k_str}].template_lut_sym")
            lut = _parse_lut_mapping(
                cast(list[object], val_map["template_lut"]), f"catalog[{k_str}].template_lut"
            )
            parsed_entries[prof.d] = (prof, sym, lut)
    elif isinstance(raw_catalog, list):
        for idx, val in enumerate(raw_catalog):
            val_map = cast(Mapping[str, object], val)
            prof = _parse_profile_mapping(
                cast(Mapping[str, object], val_map["profile"]), f"catalog[{idx}].profile"
            )
            sym = _req_str(val_map.get("template_lut_sym"), f"catalog[{idx}].template_lut_sym")
            lut = _parse_lut_mapping(
                cast(list[object], val_map["template_lut"]), f"catalog[{idx}].template_lut"
            )
            if prof.d in parsed_entries:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Duplicate catalog distance d={prof.d}",
                    location=f"catalog[{idx}]",
                )
            parsed_entries[prof.d] = (prof, sym, lut)
    else:
        raise FrontendError("FRONTEND_SCHEMA_ERROR", "catalog must be object or array")

    # Validate overall catalog invariants cleanly using build_profile_catalog.
    cat_objs = [
        CatalogEntry(profile=prof, template_lut=lut, template_lut_sym=sym)
        for prof, sym, lut in parsed_entries.values()
    ]
    try:
        catalog_map = build_profile_catalog(cat_objs)
    except Exception as exc:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Invalid hardware_map catalog: {exc}",
            location="catalog",
        ) from exc

    if target_distance not in catalog_map:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"target_distance={target_distance} is absent from hardware_map.catalog",
            location="target_distance",
        )
    target_entry = catalog_map[target_distance]
    lut_diags = validate_template_lut(target_entry.template_lut, target_entry.profile)
    if lut_diags:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Invalid target template LUT: {lut_diags[0].message}",
            location="catalog",
        )
    _, resid_diags = validate_resid_template(
        target_entry.template_lut,
        envelope,
        target_entry.profile,
        resid_tmpl_id,
    )
    if resid_diags:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Invalid resid_tmpl_id={resid_tmpl_id}: {resid_diags[0].message}",
            location="resid_tmpl_id",
        )

    b_raw = cast(Mapping[str, object], payload["budget"])
    cands_raw = cast(list[object], b_raw["sweep_candidates"])
    cands: list[tuple[int, int]] = []
    for i, pair in enumerate(cands_raw):
        p_list = cast(list[object], pair)
        cands.append(
            (
                _req_int(p_list[0], f"budget.sweep_candidates[{i}][0]", minimum=1),
                _req_int(p_list[1], f"budget.sweep_candidates[{i}][1]", minimum=1),
            )
        )
    budget = ErrorBudget(
        eps_max=_req_float(b_raw.get("eps_max"), "budget.eps_max", strictly_positive=True),
        alpha_cut=_req_float(b_raw.get("alpha_cut"), "budget.alpha_cut", strictly_positive=True),
        beta_fault=_req_float(b_raw.get("beta_fault"), "budget.beta_fault", strictly_positive=True),
        sweep_objective=cast(
            SweepObjective, _req_str(b_raw.get("sweep_objective"), "budget.sweep_objective")
        ),
        sweep_candidates=tuple(cands),
    )

    p_raw = cast(Mapping[str, object], payload["policy"])
    policy = RendezvousPolicy(
        select=cast(
            Literal["oldest_direct", "freshest_direct"],
            _req_str(p_raw.get("select"), "policy.select"),
        ),
        batch_commit=cast(
            Literal["full_seam_batch", "refill_seam_batch"],
            _req_str(p_raw.get("batch_commit"), "policy.batch_commit"),
        ),
        distill_trigger=cast(
            Literal["async_below_watermark"],
            _req_str(p_raw.get("distill_trigger"), "policy.distill_trigger"),
        ),
        watermark_pairs=_req_int(p_raw.get("watermark_pairs"), "policy.watermark_pairs", minimum=0),
        f0_nominal=_req_float(p_raw.get("f0_nominal"), "policy.f0_nominal", strictly_positive=True),
        f_cross=_req_float(p_raw.get("f_cross"), "policy.f_cross", strictly_positive=True),
        f_discard=_req_float(p_raw.get("f_discard"), "policy.f_discard", strictly_positive=True),
        tau_coh_us=_req_float(p_raw.get("tau_coh_us"), "policy.tau_coh_us", strictly_positive=True),
        decay_model="depolarizing_0.25",
        link_rate_hz=_req_float(
            p_raw.get("link_rate_hz"), "policy.link_rate_hz", strictly_positive=True
        ),
    )

    s_raw = cast(Mapping[str, object], payload["stall_model"])
    raw_w = s_raw.get("W_max_cyc")
    raw_gt = s_raw.get("gamma_timeout")
    raw_gs = s_raw.get("gamma_stall")
    stall_mode = cast(StallMode, _req_str(s_raw.get("mode"), "stall_model.mode"))
    stall_model = StallModel(
        mode=stall_mode,
        W_max_cyc=None if raw_w is None else _req_int(raw_w, "stall_model.W_max_cyc", minimum=0),
        gamma_timeout=(
            None if raw_gt is None else _req_float(raw_gt, "stall_model.gamma_timeout", minimum=0.0)
        ),
        gamma_stall=(
            None if raw_gs is None else _req_float(raw_gs, "stall_model.gamma_stall", minimum=0.0)
        ),
        plugin_id=_req_str(s_raw.get("plugin_id"), "stall_model.plugin_id"),
        contention_group=_req_str(s_raw.get("contention_group"), "stall_model.contention_group"),
    )

    return HardwareMap(
        schema_version="hardware_map_v1",
        provenance=provenance,
        target_distance=target_distance,
        seam_d=seam_d,
        lqubit_family=lqubit_family,
        lqubit_orient=lqubit_orient,
        factory_kind=factory_kind,
        active_patches=active_patches,
        resid_tmpl_id=resid_tmpl_id,
        num_components=num_components,
        envelope=envelope,
        op_costs=op_costs,
        epoch_defaults=epoch_defaults,
        raw_catalog=cast(Any, payload["catalog"]),
        raw_budget=cast(dict[str, JsonValue], payload["budget"]),
        raw_policy=cast(dict[str, JsonValue], payload["policy"]),
        raw_stall_model=cast(dict[str, JsonValue], payload["stall_model"]),
        target_profile=target_entry.profile,
        target_template_lut_sym=target_entry.template_lut_sym,
        target_template_lut=target_entry.template_lut,
        budget=budget,
        policy=policy,
        stall_model=stall_model,
    )


def load_pbc_circuit_file(path: Path) -> PbcCircuit:
    """Read, schema-validate, and semantically verify a pbc_circuit_v1 JSON file."""
    return parse_pbc_circuit_mapping(_load_json_object(path, label="pbc_circuit"))


def load_hardware_map_file(path: Path) -> HardwareMap:
    """Read, schema-validate, and semantically verify a hardware_map_v1 JSON file."""
    return parse_hardware_map_mapping(_load_json_object(path, label="hardware_map"))


__all__ = [
    "load_hardware_map_file",
    "load_pbc_circuit_file",
    "parse_hardware_map_mapping",
    "parse_pbc_circuit_mapping",
]
