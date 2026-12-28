from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Literal, cast

from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.mlir_printer import canonicalize_mlir
from qt_ltc.core.model import (
    AdmittedContract,
    AttrValue,
    FactorySlotType,
    LqubitType,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    SeamBatchType,
)
from qt_ltc.frontend.loaders import parse_pbc_circuit_mapping
from qt_ltc.frontend.qasm2 import _pbc_to_json_dict, lower_qasm2_to_pbc, parse_qasm2
from qt_ltc.frontend.qasm3 import lower_qasm3_to_pbc, parse_qasm3
from qt_ltc.frontend.types import (
    CompileArtifacts,
    FrontendError,
    HardwareMap,
    PbcCircuit,
    PbcCodeConvertOp,
    PbcCondCliffordOp,
    PbcPatchRotateOp,
    PbcRemoteSeamMergeOp,
    PbcTInjectOp,
)
from qt_ltc.verifier.engine import validate_stress_trace_schema


def _canonical_json_text(obj: object) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def _common_op_attrs(
    *,
    branch_class: str,
    component_id: int,
    latency_cyc: int,
    error_cost: float,
    max_sink_cyc: int | None,
) -> list[tuple[str, AttrValue]]:
    attrs: list[tuple[str, AttrValue]] = [
        ("branch_class", branch_class),
        ("component_id", component_id),
        ("eps_suffix", 0.0),
        ("error_cost", error_cost),
        ("latency_cyc", latency_cyc),
    ]
    if max_sink_cyc is not None:
        attrs.append(("max_sink_cyc", max_sink_cyc))
    return attrs


def compile_pbc_to_ltc(
    circuit: PbcCircuit,
    hw_map: HardwareMap,
    *,
    manifest_source_provenance: Literal["qasm3_lowered"] | None = None,
) -> CompileArtifacts:
    """Lower a validated PbcCircuit + HardwareMap into canonical raw LTC MLIR & stress trace."""
    if manifest_source_provenance is not None and manifest_source_provenance != "qasm3_lowered":
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            (
                "manifest_source_provenance must be 'qasm3_lowered' or None, "
                f"got {manifest_source_provenance!r}"
            ),
            location="manifest_source_provenance",
        )
    pbc_dict = _pbc_to_json_dict(circuit)
    if manifest_source_provenance == "qasm3_lowered":
        pbc_dict.pop("source_provenance", None)
    circuit = parse_pbc_circuit_mapping(cast(Mapping[str, object], pbc_dict))
    if hw_map.seam_d != hw_map.target_distance:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"hardware_map.seam_d={hw_map.seam_d} must equal target_distance={hw_map.target_distance}",
            location="seam_d",
        )

    d = hw_map.target_distance
    base_orient = hw_map.lqubit_orient
    family = hw_map.lqubit_family

    params: list[tuple[str, LtcType]] = []
    qubit_ssa: dict[int, str] = {}
    qubit_type: dict[int, LqubitType] = {}
    for q_idx in range(circuit.num_qubits):
        ssa = f"%q_{q_idx}"
        q_ty = LqubitType(family=family, d=d, orient=base_orient)
        params.append((ssa, q_ty))
        qubit_ssa[q_idx] = ssa
        qubit_type[q_idx] = q_ty

    # Allocate external %c_<j> : i1 params only for cbits read prior to any t_inject write.
    written_cbits: set[int] = set()
    external_cbits_set: set[int] = set()
    for op in circuit.ops:
        if isinstance(op, PbcCondCliffordOp) and op.cond_source == "cbit":
            if op.cbit is None:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    "cond_clifford with cond_source='cbit' requires a cbit index",
                )
            if op.cbit not in written_cbits:
                external_cbits_set.add(op.cbit)
        elif isinstance(op, PbcTInjectOp) and op.result_cbit is not None:
            written_cbits.add(op.result_cbit)
    cbit_ssa: dict[int, str] = {}
    for c_idx in sorted(external_cbits_set):
        ssa = f"%c_{c_idx}"
        params.append((ssa, "i1"))
        cbit_ssa[c_idx] = ssa

    fac_params: list[str] = []
    batch_params: list[str] = []
    t_counter = 0
    batch_counter = 0
    for op in circuit.ops:
        if isinstance(op, PbcTInjectOp):
            f_ssa = f"%fac_{t_counter}"
            params.append((f_ssa, FactorySlotType(kind=hw_map.factory_kind, phase="isolated")))
            fac_params.append(f_ssa)
            t_counter += 1
        elif isinstance(op, PbcRemoteSeamMergeOp):
            op_seam_d = op.seam_d if op.seam_d is not None else hw_map.seam_d
            batch_sz = op_seam_d * (2 * op_seam_d - 1)
            b_ssa = f"%batch_{batch_counter}"
            params.append(
                (b_ssa, SeamBatchType(d_s=op_seam_d, mode="full_batch", batch_size=batch_sz))
            )
            batch_params.append(b_ssa)
            batch_counter += 1

    fac_idx = 0
    batch_idx = 0
    ssa_seq = 0
    last_t_bit: dict[int, str] = {}
    mlir_ops: list[MlirOp] = []
    op_start_cycles: list[int] = []
    op_counts: dict[str, int] = {
        "code_convert": 0,
        "patch_rotate": 0,
        "remote_seam_merge": 0,
        "t_inject": 0,
        "cond_clifford": 0,
    }
    cycle_cursor = 0
    required_pool = 0
    used_seam_ds: set[int] = set()

    for op in circuit.ops:
        op_start_cycles.append(cycle_cursor)
        if isinstance(op, PbcCodeConvertOp):
            op_counts["code_convert"] += 1
            cost = hw_map.op_costs["code_convert"]
            comp_id = circuit.qubit_components[op.qubit]
            cur_ty = qubit_type[op.qubit]
            if op.src_d != cur_ty.d:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    (
                        f"code_convert on qubit {op.qubit} specifies src_d={op.src_d}, "
                        f"but live qubit distance is d={cur_ty.d}"
                    ),
                )
            out_ty = LqubitType(family=family, d=op.dst_d, orient=op.dst_orient)
            out_ssa = f"%v_{ssa_seq}"
            ssa_seq += 1
            attrs = _common_op_attrs(
                branch_class=op.branch_class,
                component_id=comp_id,
                latency_cyc=cost.latency_cyc,
                error_cost=cost.error_cost,
                max_sink_cyc=op.max_sink_cyc,
            )
            attrs.extend([("dst_d", op.dst_d), ("src_d", op.src_d)])
            attrs.sort(key=lambda item: item[0])
            mlir_ops.append(
                MlirOp(
                    op_name="ltc.code_convert",
                    results=((out_ssa, out_ty),),
                    operands=(qubit_ssa[op.qubit],),
                    attrs=tuple(attrs),
                )
            )
            qubit_ssa[op.qubit] = out_ssa
            qubit_type[op.qubit] = out_ty
            cycle_cursor += cost.latency_cyc
        elif isinstance(op, PbcPatchRotateOp):
            op_counts["patch_rotate"] += 1
            cost = hw_map.op_costs["patch_rotate"]
            comp_id = circuit.qubit_components[op.qubit]
            out_ty = qubit_type[op.qubit]
            out_ssa = f"%v_{ssa_seq}"
            ssa_seq += 1
            attrs = _common_op_attrs(
                branch_class=op.branch_class,
                component_id=comp_id,
                latency_cyc=cost.latency_cyc,
                error_cost=cost.error_cost,
                max_sink_cyc=op.max_sink_cyc,
            )
            attrs.sort(key=lambda item: item[0])
            mlir_ops.append(
                MlirOp(
                    op_name="ltc.patch_rotate",
                    results=((out_ssa, out_ty),),
                    operands=(qubit_ssa[op.qubit],),
                    attrs=tuple(attrs),
                )
            )
            qubit_ssa[op.qubit] = out_ssa
            cycle_cursor += cost.latency_cyc
        elif isinstance(op, PbcRemoteSeamMergeOp):
            op_counts["remote_seam_merge"] += 1
            cost = hw_map.op_costs["remote_seam_merge"]
            op_seam_d = op.seam_d if op.seam_d is not None else hw_map.seam_d
            batch_sz = op_seam_d * (2 * op_seam_d - 1)
            required_pool += batch_sz
            ty_ctrl = qubit_type[op.control_qubit]
            ty_tgt = qubit_type[op.target_qubit]
            if ty_ctrl != ty_tgt:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    (
                        f"remote_seam_merge qubits ({op.control_qubit}, {op.target_qubit}) must "
                        f"have matching LqubitType at emission point, got {ty_ctrl} vs {ty_tgt}"
                    ),
                )
            if ty_tgt.d != op_seam_d:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"remote_seam_merge seam_d={op_seam_d} mismatches qubit distance d={ty_tgt.d}",
                )
            used_seam_ds.add(op_seam_d)
            comp_id = circuit.qubit_components[op.target_qubit]
            out_ssa = f"%v_{ssa_seq}"
            ssa_seq += 1
            attrs = _common_op_attrs(
                branch_class=op.branch_class,
                component_id=comp_id,
                latency_cyc=cost.latency_cyc,
                error_cost=cost.error_cost,
                max_sink_cyc=op.max_sink_cyc,
            )
            attrs.append(("seam_d", op_seam_d))
            attrs.sort(key=lambda item: item[0])
            mlir_ops.append(
                MlirOp(
                    op_name="ltc.remote_seam_merge",
                    results=((out_ssa, ty_tgt),),
                    operands=(
                        qubit_ssa[op.control_qubit],
                        qubit_ssa[op.target_qubit],
                        batch_params[batch_idx],
                    ),
                    attrs=tuple(attrs),
                )
            )
            batch_idx += 1
            qubit_ssa[op.target_qubit] = out_ssa
            cycle_cursor += cost.latency_cyc
        elif isinstance(op, PbcTInjectOp):
            op_counts["t_inject"] += 1
            cost = hw_map.op_costs["t_inject"]
            comp_id = circuit.qubit_components[op.qubit]
            cur_ty = qubit_type[op.qubit]
            q_out = f"%v_{ssa_seq}"
            bit_out = f"%tbit_{ssa_seq}"
            ssa_seq += 1
            attrs = _common_op_attrs(
                branch_class=op.branch_class,
                component_id=comp_id,
                latency_cyc=cost.latency_cyc,
                error_cost=cost.error_cost,
                max_sink_cyc=op.max_sink_cyc,
            )
            attrs.sort(key=lambda item: item[0])
            mlir_ops.append(
                MlirOp(
                    op_name="ltc.t_inject",
                    results=((q_out, cur_ty), (bit_out, "i1")),
                    operands=(qubit_ssa[op.qubit], fac_params[fac_idx]),
                    attrs=tuple(attrs),
                )
            )
            fac_idx += 1
            qubit_ssa[op.qubit] = q_out
            last_t_bit[op.qubit] = bit_out
            if op.result_cbit is not None:
                cbit_ssa[op.result_cbit] = bit_out
            cycle_cursor += cost.latency_cyc
        elif isinstance(op, PbcCondCliffordOp):
            op_counts["cond_clifford"] += 1
            cost = hw_map.op_costs["cond_clifford"]
            comp_id = circuit.qubit_components[op.qubit]
            cur_ty = qubit_type[op.qubit]
            if op.cond_source == "cbit":
                if op.cbit is None or op.cbit not in cbit_ssa:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"cond_clifford references unavailable cbit {op.cbit!r}",
                    )
                cond_ssa = cbit_ssa[op.cbit]
            else:
                if op.qubit not in last_t_bit:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"cond_clifford on qubit {op.qubit} lacks a preceding t_inject SSA bit",
                    )
                cond_ssa = last_t_bit[op.qubit]
            q_out = f"%v_{ssa_seq}"
            ssa_seq += 1
            attrs = _common_op_attrs(
                branch_class=op.branch_class,
                component_id=comp_id,
                latency_cyc=cost.latency_cyc,
                error_cost=cost.error_cost,
                max_sink_cyc=op.max_sink_cyc,
            )
            attrs.append(("gate", op.gate))
            attrs.sort(key=lambda item: item[0])
            mlir_ops.append(
                MlirOp(
                    op_name="ltc.cond_clifford",
                    results=((q_out, cur_ty),),
                    operands=(qubit_ssa[op.qubit], cond_ssa),
                    attrs=tuple(attrs),
                )
            )
            qubit_ssa[op.qubit] = q_out
            cycle_cursor += cost.latency_cyc

    mlir_ops.append(MlirOp(op_name="func.return", results=(), operands=(), attrs=()))

    entry_block = MlirBlock(label="^bb0", args=tuple(params), ops=tuple(mlir_ops))
    func = MlirFunc(
        sym_name=circuit.circuit_name,
        params=tuple(params),
        result_types=(),
        body=MlirRegion(blocks=(entry_block,)),
    )

    placeholder_pool = hw_map.budget.sweep_candidates[0][1]
    placeholder_admitted = AdmittedContract(
        profile_hash=hw_map.target_profile.profile_hash,
        admitted_d=d,
        admitted_pool=placeholder_pool,
        D_buf_cyc=14,
        H_max_cyc=9,
        spec_cap_cyc=9,
        T_prog_cyc=max(1, cycle_cursor),
        M_max=max(0, t_counter),
        eps_wc=0.0,
        eps_slack=0.0,
        template_lut_sym=hw_map.target_template_lut_sym,
        witness_hash="",
    )
    module = MlirModule(
        ltc_version="1.0",
        schedule_verified=False,
        active_patches=hw_map.active_patches,
        resid_tmpl_id=hw_map.resid_tmpl_id,
        profile=hw_map.target_profile,
        envelope=hw_map.envelope,
        budget=hw_map.budget,
        policy=hw_map.policy,
        stall_model=hw_map.stall_model,
        admitted=placeholder_admitted,
        template_lut_sym=hw_map.target_template_lut_sym,
        template_lut=hw_map.target_template_lut,
        functions=(func,),
    )
    raw_mlir_text = canonicalize_mlir(module, blank_witness_hash=True)
    # Round-trip self-check guaranteeing syntactic validity before writing any output.
    _ = parse_mlir(raw_mlir_text)

    # Emit paired ltc_stress_trace_v1 JSON for any declared epoch barriers.
    ep = hw_map.epoch_defaults
    sorted_barriers = sorted(
        enumerate(circuit.epoch_barriers),
        key=lambda pair: (
            op_start_cycles[pair[1].op_index],
            pair[1].component_id,
            pair[1].epoch_id,
        ),
    )
    trace_events: list[JsonValue] = []
    for win_idx, (_, barrier) in enumerate(sorted_barriers):
        start_cyc = op_start_cycles[barrier.op_index]
        trace_events.append(
            {
                "event_type": "EpochRequestEvent",
                "cycle": start_cyc,
                "component_id": barrier.component_id,
                "epoch_id": barrier.epoch_id,
                "open_windows": [
                    {
                        "window_id": win_idx + 1,
                        "issued_depth": ep.open_window_depth_cyc,
                        "delta": list(ep.open_window_delta),
                        "w": ep.open_window_w,
                        "d_eps_drop": ep.open_window_d_eps_drop,
                    }
                ],
            }
        )
    stress_trace_dict: dict[str, JsonValue] = {
        "schema_version": "ltc_stress_trace_v1",
        "events": trace_events,
    }
    trace_diags = validate_stress_trace_schema(cast(dict[str, object], stress_trace_dict))
    if trace_diags:
        raise FrontendError(
            "FRONTEND_SCHEMA_ERROR",
            f"Generated stress trace failed schema validation: {trace_diags[0].message}",
            location=trace_diags[0].location,
        )

    pbc_dict = _pbc_to_json_dict(circuit)
    if manifest_source_provenance == "qasm3_lowered":
        pbc_dict.pop("source_provenance", None)
    pbc_json_text = _canonical_json_text(pbc_dict)
    stress_trace_json_text = _canonical_json_text(stress_trace_dict)
    catalog_json_text = _canonical_json_text(hw_map.raw_catalog)
    budget_json_text = _canonical_json_text(hw_map.raw_budget)
    policy_json_text = _canonical_json_text(hw_map.raw_policy)
    stall_json_text = _canonical_json_text(hw_map.raw_stall_model)

    effective_source_provenance = (
        manifest_source_provenance
        if manifest_source_provenance is not None
        else circuit.source_provenance
    )
    manifest_dict: dict[str, JsonValue] = {
        "schema_version": "compile_manifest_v1",
        "circuit_name": circuit.circuit_name,
        "provenance": hw_map.provenance,
        "source_provenance": effective_source_provenance,
        "target_distance": hw_map.target_distance,
        "default_seam_d": hw_map.seam_d,
        "effective_seam_ds": sorted(used_seam_ds),
        "declared_components": sorted(set(circuit.qubit_components)),
        "op_counts": cast(JsonValue, op_counts),
        "required_pool": required_pool,
        "planned_total_latency_cyc": cycle_cursor,
        "raw_mlir_sha256": sha256_bytes(raw_mlir_text.encode("utf-8")),
        "pbc_json_sha256": sha256_bytes(pbc_json_text.encode("utf-8")),
        "stress_trace_sha256": sha256_bytes(stress_trace_json_text.encode("utf-8")),
    }
    manifest_json_text = _canonical_json_text(manifest_dict)

    return CompileArtifacts(
        raw_mlir_text=raw_mlir_text,
        pbc_dict=pbc_dict,
        pbc_json_text=pbc_json_text,
        stress_trace_dict=stress_trace_dict,
        stress_trace_json_text=stress_trace_json_text,
        catalog_json_text=catalog_json_text,
        budget_json_text=budget_json_text,
        policy_json_text=policy_json_text,
        stall_json_text=stall_json_text,
        manifest_dict=manifest_dict,
        manifest_json_text=manifest_json_text,
    )


def compile_qasm2_to_ltc(
    qasm_text: str,
    hw_map: HardwareMap,
    *,
    circuit_name: str,
    default_max_sink_cyc: int = 9,
) -> CompileArtifacts:
    """Parse OpenQASM 2 text, lower to pbc_circuit_v1, and compile to canonical LTC MLIR."""
    prog = parse_qasm2(qasm_text)
    circuit, _ = lower_qasm2_to_pbc(
        prog,
        circuit_name=circuit_name,
        num_components=hw_map.num_components,
        default_max_sink_cyc=default_max_sink_cyc,
    )
    return compile_pbc_to_ltc(circuit, hw_map)


def compile_qasm3_to_ltc(
    qasm_text: str,
    hw_map: HardwareMap,
    *,
    circuit_name: str,
    default_max_sink_cyc: int = 9,
) -> CompileArtifacts:
    """Parse OpenQASM 3 text, lower to pbc_circuit_v1, and compile to canonical LTC MLIR."""
    prog = parse_qasm3(qasm_text)
    circuit, _ = lower_qasm3_to_pbc(
        prog,
        circuit_name=circuit_name,
        num_components=hw_map.num_components,
        default_max_sink_cyc=default_max_sink_cyc,
    )
    return compile_pbc_to_ltc(
        circuit,
        hw_map,
        manifest_source_provenance="qasm3_lowered",
    )


__all__ = [
    "compile_pbc_to_ltc",
    "compile_qasm2_to_ltc",
    "compile_qasm3_to_ltc",
]
