from __future__ import annotations

import math

from qt_ltc.core.constants import ALLOWED_CLIFFORD_GATES, switch_case_bounds
from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.model import (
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
from qt_ltc.core.ssa_checks import validate_function_ssa_and_dominance
from qt_ltc.qir.model import QirModuleBundle

_VALID_FAULT_CLASSES = frozenset({"ancilla", "coupler", "data"})
_FUNC_TERMINATORS = frozenset({"func.return", "cf.br", "cf.cond_br", "cf.switch"})
_SCF_TERMINATORS = frozenset({"scf.yield"})
_ALL_TERMINATORS = _FUNC_TERMINATORS | _SCF_TERMINATORS
_BRANCH_OPS = frozenset({"cf.br", "cf.cond_br", "cf.switch"})
_STRUCTURAL_SUPPRESSION_CODES = frozenset(
    {
        ErrorCode.LTC_CFG_MALFORMED,
        ErrorCode.LTC_UNDEFINED_BLOCK,
        ErrorCode.LTC_DUPLICATE_SSA,
        ErrorCode.LTC_UNDEFINED_SSA,
    }
)
_INT_BIT_WIDTHS: dict[str, int] = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64}
_V5_TOL = 1e-12
_V6_TOL = 1e-15


def _iter_region_ops(region: MlirRegion) -> list[MlirOp]:
    out: list[MlirOp] = []
    for blk in region.blocks:
        for op in blk.ops:
            out.append(op)
            for sub in op.regions:
                out.extend(_iter_region_ops(sub))
    return out


def _collect_func_types(func: MlirFunc) -> dict[str, LtcType]:
    env: dict[str, LtcType] = dict(func.params)

    def walk_region(region: MlirRegion) -> None:
        for blk in region.blocks:
            for arg_name, arg_ty in blk.args:
                env[arg_name] = arg_ty
            for op in blk.ops:
                for res_name, res_ty in op.results:
                    env[res_name] = res_ty
                for sub in op.regions:
                    walk_region(sub)

    walk_region(func.body)
    return env


def _attr_map(op: MlirOp) -> dict[str, AttrValue]:
    return dict(op.attrs)


def _get_int_attr(attrs: dict[str, AttrValue], key: str) -> int | None:
    val = attrs.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _get_float_attr(attrs: dict[str, AttrValue], key: str) -> float | None:
    val = attrs.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def resolve_r_cyc_resid(module: MlirModule) -> tuple[float | None, tuple[Diagnostic, ...]]:
    """Validate ltc.active_patches / ltc.resid_tmpl_id and compute non-circular r_cyc_resid.

    Uses max(p_cyc) across any matching template_lut entries as a conservative fail-safe
    when duplicate IDs are present, while reporting V2_DUPLICATE_TEMPLATE_ID separately.
    """
    diags: list[Diagnostic] = []
    if module.active_patches <= 0:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_INVALID_ACTIVE_PATCHES,
                invariant="V1",
                message="ltc.active_patches must be a positive integer",
                location="module.ltc.active_patches",
                expected=">= 1",
                actual=str(module.active_patches),
            )
        )

    matching = [entry for entry in module.template_lut if entry.id == module.resid_tmpl_id]
    if not matching:
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_UNKNOWN_RESID_TMPL,
                invariant="V2",
                message=f"ltc.resid_tmpl_id={module.resid_tmpl_id} does not exist in template_lut",
                location="module.ltc.resid_tmpl_id",
                expected="valid id in template_lut",
                actual=str(module.resid_tmpl_id),
            )
        )
        return None, tuple(diags)

    if module.envelope.k_resid == 0:
        if module.resid_tmpl_id != 0 or any(
            e.d_eff != module.profile.d or e.kind != "clean" for e in matching
        ):
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_RESID_TMPL,
                    invariant="V2",
                    message=(
                        "When k_resid == 0, ltc.resid_tmpl_id must be 0 pointing to clean "
                        f"template with d_eff == {module.profile.d}"
                    ),
                    location="module.ltc.resid_tmpl_id",
                    expected=f"id=0, kind='clean', d_eff={module.profile.d}",
                    actual=str(module.resid_tmpl_id),
                )
            )
    elif module.resid_tmpl_id == 0 or any(
        e.d_eff >= module.profile.d or e.kind == "clean" for e in matching
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_INVALID_RESID_TMPL,
                invariant="V2",
                message=(
                    "When k_resid > 0, ltc.resid_tmpl_id must be non-zero pointing to degraded "
                    f"template with d_eff < {module.profile.d} and kind != 'clean'"
                ),
                location="module.ltc.resid_tmpl_id",
                expected=f"id!=0, kind!='clean', d_eff<{module.profile.d}",
                actual=str(module.resid_tmpl_id),
            )
        )

    if module.active_patches <= 0 or any(
        not math.isfinite(e.p_cyc) or e.p_cyc <= 0.0 or e.p_cyc > 1.0 for e in matching
    ):
        return None, tuple(diags)

    return float(module.active_patches) * max(e.p_cyc for e in matching), tuple(diags)


def compute_r_cyc_resid_rate(module: MlirModule) -> float | None:
    """Return valid non-circular residual cycle hazard rate, or None if invalid."""
    rate, diags = resolve_r_cyc_resid(module)
    if diags:
        return None
    return rate


def _check_v1(
    module: MlirModule,
    qir_bundle: QirModuleBundle | None,
    diags: list[Diagnostic],
) -> None:
    if module.admitted.profile_hash != module.profile.profile_hash:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_PROFILE_HASH_MISMATCH,
                invariant="V1",
                message="admitted.profile_hash does not match profile.profile_hash",
                expected=module.profile.profile_hash,
                actual=module.admitted.profile_hash,
            )
        )
    if module.admitted.admitted_d != module.profile.d:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_DISTANCE_MISMATCH,
                invariant="V1",
                message="admitted.admitted_d does not match profile.d",
                expected=str(module.profile.d),
                actual=str(module.admitted.admitted_d),
            )
        )
    if module.envelope.k_resid < 0 or module.envelope.k_resid > module.envelope.k_max:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_INVALID_K_RESID,
                invariant="V1",
                message="envelope.k_resid must satisfy 0 <= k_resid <= k_max",
                expected=f"0 <= k_resid <= {module.envelope.k_max}",
                actual=str(module.envelope.k_resid),
            )
        )
    if len(module.envelope.classes) == 0 or any(
        c not in _VALID_FAULT_CLASSES for c in module.envelope.classes
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_EMPTY_FAULT_CLASSES,
                invariant="V1",
                message="envelope.classes must be a non-empty subset of {ancilla, coupler, data}",
                actual=str(module.envelope.classes),
            )
        )

    if qir_bundle is not None:
        if qir_bundle.admitted_tuple[0] != qir_bundle.profile_tuple[0]:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V1_PROFILE_HASH_MISMATCH,
                    invariant="V1",
                    message="QIR !qir.ltc.admitted[0] does not match !qir.ltc.profile[0]",
                    expected=str(qir_bundle.profile_tuple[0]),
                    actual=str(qir_bundle.admitted_tuple[0]),
                )
            )
        if qir_bundle.admitted_tuple[1] != qir_bundle.profile_tuple[1]:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V1_DISTANCE_MISMATCH,
                    invariant="V1",
                    message="QIR !qir.ltc.admitted[1] does not match !qir.ltc.profile[1]",
                    expected=str(qir_bundle.profile_tuple[1]),
                    actual=str(qir_bundle.admitted_tuple[1]),
                )
            )


def _check_v2(module: MlirModule, diags: list[Diagnostic]) -> None:
    if not module.profile.t_dec_table:
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_DEFF_BELOW_FLOOR,
                invariant="V2",
                message="profile.t_dec_table must not be empty",
            )
        )
        return

    min_table_d = min(row.d_clean for row in module.profile.t_dec_table)
    d_floor = max(3, min_table_d)

    seen_ids: set[int] = set()
    reported_dup_ids: set[int] = set()
    for tmpl in module.template_lut:
        if tmpl.id in seen_ids and tmpl.id not in reported_dup_ids:
            reported_dup_ids.add(tmpl.id)
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_DUPLICATE_TEMPLATE_ID,
                    invariant="V2",
                    message=f"Duplicate template_lut id={tmpl.id}",
                    location=f"template_lut[{tmpl.id}]",
                    actual=str(tmpl.id),
                )
            )
        seen_ids.add(tmpl.id)
        if tmpl.w_cut <= 0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_WCUT,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has non-positive w_cut",
                    location=f"template_lut[{tmpl.id}]",
                    expected="> 0",
                    actual=str(tmpl.w_cut),
                )
            )
        if not math.isfinite(tmpl.p_cyc) or tmpl.p_cyc <= 0.0 or tmpl.p_cyc > 1.0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_P_CYC,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has invalid p_cyc (must satisfy 0.0 < p_cyc <= 1.0)",
                    location=f"template_lut[{tmpl.id}].p_cyc",
                    expected="0.0 < p_cyc <= 1.0",
                    actual=str(tmpl.p_cyc),
                )
            )
        if not math.isfinite(tmpl.d_eps_drop) or tmpl.d_eps_drop < 0.0 or tmpl.d_eps_drop > 1.0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_D_EPS_DROP,
                    invariant="V2",
                    message=(
                        f"Template id={tmpl.id} ({tmpl.kind}) has invalid d_eps_drop "
                        "(must satisfy 0.0 <= d_eps_drop <= 1.0)"
                    ),
                    location=f"template_lut[{tmpl.id}].d_eps_drop",
                    expected="0.0 <= d_eps_drop <= 1.0",
                    actual=str(tmpl.d_eps_drop),
                )
            )
        if tmpl.t_dec_ns < 0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_TDEC_BELOW_BASELINE,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has negative t_dec_ns",
                    location=f"template_lut[{tmpl.id}]",
                    expected=">= 0",
                    actual=str(tmpl.t_dec_ns),
                )
            )
        if tmpl.d_eff < d_floor:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_DEFF_BELOW_FLOOR,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has d_eff below floor {d_floor}",
                    location=f"template_lut[{tmpl.id}]",
                    expected=f">= {d_floor}",
                    actual=str(tmpl.d_eff),
                )
            )
            continue

        floor_rows = [r for r in module.profile.t_dec_table if r.d_clean <= tmpl.d_eff]
        baseline_row = max(floor_rows, key=lambda r: r.d_clean)
        if tmpl.t_dec_ns >= 0 and tmpl.t_dec_ns < baseline_row.t_dec_ns:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_TDEC_BELOW_BASELINE,
                    invariant="V2",
                    message=(
                        f"Template id={tmpl.id} ({tmpl.kind}) t_dec_ns is below clean baseline "
                        f"at d={baseline_row.d_clean}"
                    ),
                    location=f"template_lut[{tmpl.id}]",
                    expected=f">= {baseline_row.t_dec_ns}",
                    actual=str(tmpl.t_dec_ns),
                )
            )


def _check_v3(module: MlirModule, diags: list[Diagnostic]) -> None:
    p = module.profile
    if p.tau_se_ns <= 0 or not module.template_lut:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
                invariant="V3",
                message="Invalid tau_se_ns or empty template_lut for D_buf_cyc calculation",
            )
        )
        return

    # Exact integer ceiling avoids floating-point division drift: ceil(num / den)
    required_d_buf = max(
        (p.t_io_ns + p.t_dec0_ns + tmpl.t_dec_ns + p.tau_se_ns - 1) // p.tau_se_ns
        for tmpl in module.template_lut
    )
    if module.admitted.D_buf_cyc < required_d_buf:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
                invariant="V3",
                message="admitted.D_buf_cyc underprovisions worst-case template decode latency",
                expected=f">= {required_d_buf}",
                actual=str(module.admitted.D_buf_cyc),
            )
        )
    if module.admitted.D_buf_cyc > p.D_hw_max_cyc:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_EXCEEDS_HW_MAX,
                invariant="V3",
                message="admitted.D_buf_cyc exceeds profile.D_hw_max_cyc",
                expected=f"<= {p.D_hw_max_cyc}",
                actual=str(module.admitted.D_buf_cyc),
            )
        )


def _check_v4(module: MlirModule, diags: list[Diagnostic]) -> None:
    expected_cap = min(module.admitted.D_buf_cyc, module.admitted.H_max_cyc)
    if module.admitted.spec_cap_cyc != expected_cap:
        diags.append(
            Diagnostic(
                code=ErrorCode.V4_SPECCAP_MISMATCH,
                invariant="V4",
                message="admitted.spec_cap_cyc must equal min(D_buf_cyc, H_max_cyc)",
                expected=str(expected_cap),
                actual=str(module.admitted.spec_cap_cyc),
            )
        )

    for func in module.functions:
        for op in _iter_region_ops(func.body):
            if op.op_name == "ltc.cond_clifford":
                max_sink = _get_int_attr(_attr_map(op), "max_sink_cyc")
                if max_sink is not None and max_sink > module.admitted.spec_cap_cyc:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.V4_SINK_EXCEEDS_SPECCAP,
                            invariant="V4",
                            message="ltc.cond_clifford max_sink_cyc exceeds admitted.spec_cap_cyc",
                            location=f"@{func.sym_name}",
                            expected=f"<= {module.admitted.spec_cap_cyc}",
                            actual=str(max_sink),
                        )
                    )


def _check_v5(module: MlirModule, diags: list[Diagnostic]) -> None:
    total = module.admitted.eps_wc + module.admitted.eps_slack
    if abs(total - module.budget.eps_max) > _V5_TOL:
        diags.append(
            Diagnostic(
                code=ErrorCode.V5_BUDGET_NOT_CONSERVED,
                invariant="V5",
                message="abs((eps_wc + eps_slack) - eps_max) exceeds 1e-12",
                expected=f"{module.budget.eps_max:.16g}",
                actual=f"{total:.16g}",
            )
        )
    if module.admitted.eps_slack < 0.0:
        diags.append(
            Diagnostic(
                code=ErrorCode.V5_NEGATIVE_SLACK,
                invariant="V5",
                message="admitted.eps_slack must be non-negative",
                expected=">= 0.0",
                actual=f"{module.admitted.eps_slack:.16g}",
            )
        )


def _matches_type_kind(ty: LtcType | None, expected: str) -> bool:
    if ty is None:
        return False
    if expected == "lqubit":
        return isinstance(ty, LqubitType)
    if expected == "factory_slot":
        return isinstance(ty, FactorySlotType)
    if expected == "seam_batch":
        return isinstance(ty, SeamBatchType)
    return ty == expected


def _check_op_sig(
    func_sym: str,
    op: MlirOp,
    env: dict[str, LtcType],
    expected_operands: tuple[str, ...],
    expected_results: tuple[str, ...],
    diags: list[Diagnostic],
) -> None:
    if len(op.operands) != len(expected_operands) or len(op.results) != len(expected_results):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                invariant="TYPING",
                message=(
                    f"{op.op_name} expected {len(expected_operands)} operand(s) and "
                    f"{len(expected_results)} result(s), got {len(op.operands)} and {len(op.results)}"
                ),
                location=f"@{func_sym}",
                expected=f"({len(expected_operands)}) -> ({len(expected_results)})",
                actual=f"({len(op.operands)}) -> ({len(op.results)})",
            )
        )
        return

    for idx, (operand_name, exp_kind) in enumerate(
        zip(op.operands, expected_operands, strict=True)
    ):
        if operand_name not in env:
            continue
        actual_ty = env[operand_name]
        if not _matches_type_kind(actual_ty, exp_kind):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"{op.op_name} operand {idx} ({operand_name}) expected {exp_kind}, "
                        f"got {actual_ty}"
                    ),
                    location=f"@{func_sym}",
                    expected=exp_kind,
                    actual=str(actual_ty),
                )
            )

    for idx, ((res_name, res_ty), exp_kind) in enumerate(
        zip(op.results, expected_results, strict=True)
    ):
        if not _matches_type_kind(res_ty, exp_kind):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"{op.op_name} result {idx} ({res_name}) expected {exp_kind}, got {res_ty}"
                    ),
                    location=f"@{func_sym}",
                    expected=exp_kind,
                    actual=str(res_ty),
                )
            )


def _check_cf_switch_op(
    func_sym: str,
    op: MlirOp,
    env: dict[str, LtcType],
    diags: list[Diagnostic],
) -> None:
    if op.results or len(op.operands) != 1 or not op.successors:
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=f"cf.switch in @{func_sym} requires 1 operand, >= 1 successor, and 0 results",
                location=f"@{func_sym}",
            )
        )
        return

    if op.operands[0] not in env:
        return
    sel_ty = env[op.operands[0]]
    if not isinstance(sel_ty, str) or sel_ty not in _INT_BIT_WIDTHS:
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=f"cf.switch selector {op.operands[0]} must have integer type, got {sel_ty!r}",
                location=f"@{func_sym}",
                actual=str(sel_ty),
            )
        )
        return

    attrs = _attr_map(op)
    case_vals_raw = attrs.get("case_values")
    case_vals: list[int] = []
    if case_vals_raw is not None:
        if not isinstance(case_vals_raw, tuple):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"cf.switch case_values must be tuple of integers, got {case_vals_raw!r}",
                    location=f"@{func_sym}",
                )
            )
            return
        for cv in case_vals_raw:
            if not isinstance(cv, int) or isinstance(cv, bool):
                diags.append(
                    Diagnostic(
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                        message=f"cf.switch case value {cv!r} must be an integer",
                        location=f"@{func_sym}",
                    )
                )
                return
            case_vals.append(cv)

    if len(op.successors) != 1 + len(case_vals):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=(
                    f"cf.switch successor count ({len(op.successors)}) mismatches "
                    f"1 + len(case_values) ({1 + len(case_vals)})"
                ),
                location=f"@{func_sym}",
            )
        )
        return

    if len(set(case_vals)) != len(case_vals):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=f"Duplicate case values in cf.switch: {case_vals!r}",
                location=f"@{func_sym}",
            )
        )

    lo, hi = switch_case_bounds(_INT_BIT_WIDTHS[sel_ty])
    for cv in case_vals:
        if cv < lo or cv > hi:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"cf.switch case value {cv} outside {sel_ty} range [{lo}, {hi}]",
                    location=f"@{func_sym}",
                    expected=f"[{lo}, {hi}]",
                    actual=str(cv),
                )
            )


def _check_region_ops_typing(
    func_sym: str,
    func_result_types: tuple[LtcType, ...],
    region: MlirRegion,
    env: dict[str, LtcType],
    specs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
    diags: list[Diagnostic],
    *,
    expected_yield_types: tuple[LtcType, ...] | None = None,
) -> None:
    for blk in region.blocks:
        for op in blk.ops:
            spec = specs.get(op.op_name)
            if spec is not None:
                _check_op_sig(func_sym, op, env, spec[0], spec[1], diags)
                if op.op_name == "ltc.cond_clifford":
                    gate = _attr_map(op).get("gate")
                    if not isinstance(gate, str) or gate not in ALLOWED_CLIFFORD_GATES:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_INVALID_GATE,
                                invariant="TYPING",
                                message=f"ltc.cond_clifford gate {gate!r} is not in allowed Clifford set",
                                location=f"@{func_sym}",
                                expected=str(sorted(ALLOWED_CLIFFORD_GATES)),
                                actual=str(gate),
                            )
                        )
            elif op.op_name == "cf.switch":
                _check_cf_switch_op(func_sym, op, env, diags)
            elif op.op_name == "func.return":
                if len(op.results) != 0 or len(op.operands) != len(func_result_types):
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                            invariant="TYPING",
                            message=(
                                f"func.return in @{func_sym} expected "
                                f"{len(func_result_types)} operand(s), got {len(op.operands)}"
                            ),
                            location=f"@{func_sym}",
                            expected=str(len(func_result_types)),
                            actual=str(len(op.operands)),
                        )
                    )
                    continue
                for idx, (operand_name, exp_ty) in enumerate(
                    zip(op.operands, func_result_types, strict=True)
                ):
                    if operand_name not in env:
                        continue
                    actual_ty = env[operand_name]
                    if actual_ty != exp_ty:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                                invariant="TYPING",
                                message=(
                                    f"func.return operand {idx} ({operand_name}) type {actual_ty} "
                                    f"does not match function result type {exp_ty}"
                                ),
                                location=f"@{func_sym}",
                                expected=str(exp_ty),
                                actual=str(actual_ty),
                            )
                        )
            elif op.op_name == "scf.yield" and expected_yield_types is not None:
                if len(op.results) != 0 or len(op.operands) != len(expected_yield_types):
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                            invariant="TYPING",
                            message=(
                                f"scf.yield in @{func_sym} expected "
                                f"{len(expected_yield_types)} operand(s), got {len(op.operands)}"
                            ),
                            location=f"@{func_sym}:{blk.label}",
                            expected=str(len(expected_yield_types)),
                            actual=str(len(op.operands)),
                        )
                    )
                else:
                    for idx, (operand_name, exp_ty) in enumerate(
                        zip(op.operands, expected_yield_types, strict=True)
                    ):
                        if operand_name not in env:
                            continue
                        actual_ty = env[operand_name]
                        if actual_ty != exp_ty:
                            diags.append(
                                Diagnostic(
                                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                                    invariant="TYPING",
                                    message=(
                                        f"scf.yield operand {idx} ({operand_name}) type {actual_ty} "
                                        f"does not match enclosing scf.if result type {exp_ty}"
                                    ),
                                    location=f"@{func_sym}:{blk.label}",
                                    expected=str(exp_ty),
                                    actual=str(actual_ty),
                                )
                            )

            sub_yield = tuple(ty for _, ty in op.results) if op.op_name == "scf.if" else None
            for sub in op.regions:
                _check_region_ops_typing(
                    func_sym,
                    func_result_types,
                    sub,
                    env,
                    specs,
                    diags,
                    expected_yield_types=sub_yield,
                )


def _check_op_typing(module: MlirModule, diags: list[Diagnostic]) -> None:
    specs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        "ltc.code_convert": (("lqubit",), ("lqubit",)),
        "ltc.patch_rotate": (("lqubit",), ("lqubit",)),
        "ltc.remote_seam_merge": (("lqubit", "lqubit", "seam_batch"), ("lqubit",)),
        "ltc.t_inject": (("lqubit", "factory_slot"), ("lqubit", "i1")),
        "ltc.cond_clifford": (("lqubit", "i1"), ("lqubit",)),
    }
    for func in module.functions:
        diags.extend(validate_function_ssa_and_dominance(func))
        env = _collect_func_types(func)
        _check_region_ops_typing(func.sym_name, func.result_types, func.body, env, specs, diags)


def _check_region_cfg(
    region: MlirRegion,
    func_sym: str,
    valid_terminators: frozenset[str],
    context: str,
    diags: list[Diagnostic],
) -> None:
    if not region.blocks:
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=f"Region {context} in @{func_sym} must contain at least one block",
                location=f"@{func_sym}:{context}",
                expected=">= 1 block",
                actual="0",
            )
        )
        return

    seen_labels: set[str] = set()
    for blk in region.blocks:
        if blk.label in seen_labels:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"Duplicate block label {blk.label!r} in @{func_sym}:{context}",
                    location=f"@{func_sym}:{blk.label}",
                )
            )
        seen_labels.add(blk.label)

    block_labels = seen_labels
    for blk in region.blocks:
        if not blk.ops:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"Block {blk.label!r} in @{func_sym}:{context} is empty",
                    location=f"@{func_sym}:{blk.label}",
                    expected=">= 1 op",
                    actual="0",
                )
            )
            continue

        for idx, op in enumerate(blk.ops[:-1]):
            if op.op_name in _ALL_TERMINATORS:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                        message=(
                            f"Terminator op {op.op_name!r} at index {idx} in {blk.label!r} "
                            "must appear only at end of block"
                        ),
                        location=f"@{func_sym}:{blk.label}[{idx}]",
                    )
                )

        tail_op = blk.ops[-1]
        if tail_op.op_name not in valid_terminators:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=(
                        f"Block {blk.label!r} in @{func_sym}:{context} must end with one of "
                        f"{sorted(valid_terminators)}, got {tail_op.op_name!r}"
                    ),
                    location=f"@{func_sym}:{blk.label}",
                    expected=str(sorted(valid_terminators)),
                    actual=tail_op.op_name,
                )
            )

        for idx, op in enumerate(blk.ops):
            if op.op_name in _BRANCH_OPS or op.successors:
                for succ in op.successors:
                    if succ not in block_labels:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_UNDEFINED_BLOCK,
                                invariant="CFG",
                                message=(
                                    f"Successor label {succ!r} on {op.op_name!r} does not exist "
                                    f"in @{func_sym}:{context}"
                                ),
                                location=f"@{func_sym}:{blk.label}[{idx}]",
                                actual=succ,
                            )
                        )
            for sub_idx, sub in enumerate(op.regions):
                sub_terms = _SCF_TERMINATORS if op.op_name.startswith("scf.") else _FUNC_TERMINATORS
                _check_region_cfg(
                    sub,
                    func_sym,
                    sub_terms,
                    f"{blk.label}.{op.op_name}[{sub_idx}]",
                    diags,
                )


def _check_cfg_well_formedness(module: MlirModule, diags: list[Diagnostic]) -> None:
    for func in module.functions:
        _check_region_cfg(func.body, func.sym_name, _FUNC_TERMINATORS, "entry", diags)


def _tail_entry_suffixes(
    ops: tuple[MlirOp, ...],
    blk: MlirBlock,
    by_label: dict[str, MlirBlock],
    exit_suffixes: list[float],
    visiting: set[str],
    memo: dict[tuple[str, tuple[float, ...]], list[float]] | None = None,
) -> list[float]:
    for idx, op in enumerate(ops):
        if op.op_name.startswith("ltc."):
            s_val = _get_float_attr(_attr_map(op), "eps_suffix")
            return [s_val] if s_val is not None else []
        if op.op_name == "scf.if":
            after = _tail_entry_suffixes(
                ops[idx + 1 :], blk, by_label, exit_suffixes, visiting, memo
            )
            out: list[float] = []
            for sub in op.regions:
                if sub.blocks:
                    sub_by_lbl = {b.label: b for b in sub.blocks}
                    out.extend(_block_entry_suffixes(sub.blocks[0], sub_by_lbl, after, set()))
                else:
                    out.extend(after)
            return out

    if blk.ops and blk.ops[-1].successors:
        if blk.label in visiting:
            return []
        next_visiting = {*visiting, blk.label}
        succ_out: list[float] = []
        for succ_lbl in blk.ops[-1].successors:
            succ_blk = by_label.get(succ_lbl)
            if succ_blk is not None:
                succ_out.extend(
                    _block_entry_suffixes(succ_blk, by_label, exit_suffixes, next_visiting, memo)
                )
        return succ_out
    return list(exit_suffixes)


def _block_entry_suffixes(
    blk: MlirBlock,
    by_label: dict[str, MlirBlock],
    exit_suffixes: list[float],
    visiting: set[str],
    memo: dict[tuple[str, tuple[float, ...]], list[float]] | None = None,
) -> list[float]:
    if not visiting and memo is not None:
        key = (blk.label, tuple(exit_suffixes))
        cached = memo.get(key)
        if cached is not None:
            return cached
        res = _tail_entry_suffixes(blk.ops, blk, by_label, exit_suffixes, visiting, memo)
        memo[key] = res
        return res
    return _tail_entry_suffixes(blk.ops, blk, by_label, exit_suffixes, visiting, memo)


def _check_region_v6(
    region: MlirRegion,
    func_sym: str,
    r_cyc_resid: float | None,
    exit_suffixes: list[float],
    diags: list[Diagnostic],
) -> None:
    by_label: dict[str, MlirBlock] = {blk.label: blk for blk in region.blocks}
    memo: dict[tuple[str, tuple[float, ...]], list[float]] = {}
    for blk in region.blocks:
        if blk.ops and blk.ops[-1].successors:
            downstream: list[float] = []
            for succ_lbl in blk.ops[-1].successors:
                succ_blk = by_label.get(succ_lbl)
                if succ_blk is not None:
                    downstream.extend(
                        _block_entry_suffixes(succ_blk, by_label, exit_suffixes, set(), memo)
                    )
        else:
            downstream = list(exit_suffixes)

        for idx in range(len(blk.ops) - 1, -1, -1):
            op = blk.ops[idx]
            if op.op_name.startswith("ltc."):
                attrs = _attr_map(op)
                lat = _get_int_attr(attrs, "latency_cyc")
                err_cost = _get_float_attr(attrs, "error_cost")
                suffix_u = _get_float_attr(attrs, "eps_suffix")

                if suffix_u is None:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.V6_SCHEDULE_UNVERIFIED,
                            invariant="V6",
                            message=f"Operation {op.op_name} is missing eps_suffix",
                            location=f"@{func_sym}:{blk.label}[{idx}]",
                        )
                    )
                    continue

                if r_cyc_resid is not None and lat is not None and err_cost is not None:
                    op_hazard = float(lat) * r_cyc_resid + err_cost
                    for suffix_v in downstream:
                        required = op_hazard + suffix_v
                        if suffix_u < required - _V6_TOL:
                            diags.append(
                                Diagnostic(
                                    code=ErrorCode.V6_SUFFIX_NON_MONOTONE,
                                    invariant="V6",
                                    message=(
                                        f"eps_suffix on {op.op_name} violates backward monotonicity "
                                        f"(eps_suffix[u] < op_hazard(u) + eps_suffix[v])"
                                    ),
                                    location=f"@{func_sym}:{blk.label}[{idx}]",
                                    expected=f">= {required:.16g}",
                                    actual=f"{suffix_u:.16g}",
                                )
                            )
                downstream = [suffix_u]
            elif op.op_name == "scf.if":
                for sub in op.regions:
                    _check_region_v6(sub, func_sym, r_cyc_resid, downstream, diags)
                branch_entries: list[float] = []
                for sub in op.regions:
                    if sub.blocks:
                        sub_by_lbl = {b.label: b for b in sub.blocks}
                        branch_entries.extend(
                            _block_entry_suffixes(sub.blocks[0], sub_by_lbl, downstream, set())
                        )
                    else:
                        branch_entries.extend(downstream)
                downstream = branch_entries


def _check_v6(
    module: MlirModule,
    r_cyc_resid: float | None,
    diags: list[Diagnostic],
    *,
    skip_cfg_walk: bool = False,
) -> None:
    if not module.schedule_verified:
        diags.append(
            Diagnostic(
                code=ErrorCode.V6_SCHEDULE_UNVERIFIED,
                invariant="V6",
                message="Module attribute ltc.schedule_verified must be true",
                expected="true",
                actual="false",
            )
        )

    if skip_cfg_walk:
        return

    for func in module.functions:
        _check_region_v6(func.body, func.sym_name, r_cyc_resid, [0.0], diags)


def _check_v7(module: MlirModule, diags: list[Diagnostic]) -> None:
    for func in module.functions:
        env = _collect_func_types(func)
        for op in _iter_region_ops(func.body):
            if op.op_name != "ltc.remote_seam_merge":
                continue
            if len(op.operands) < 3:
                continue

            ty_a = env.get(op.operands[0])
            ty_b = env.get(op.operands[1])
            ty_batch = env.get(op.operands[2])

            if (
                not isinstance(ty_a, LqubitType)
                or not isinstance(ty_b, LqubitType)
                or ty_a.family != ty_b.family
                or ty_a.d != ty_b.d
                or ty_a.orient != ty_b.orient
            ):
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V7_PATCH_TYPE_MISMATCH,
                        invariant="V7",
                        message="ltc.remote_seam_merge patch operands must share (family, d, orient)",
                        location=f"@{func.sym_name}",
                        expected=str(ty_a),
                        actual=str(ty_b),
                    )
                )

            seam_d = _get_int_attr(_attr_map(op), "seam_d")
            if not isinstance(ty_batch, SeamBatchType) or seam_d is None:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V7_SEAM_BATCH_TOO_SMALL,
                        invariant="V7",
                        message="ltc.remote_seam_merge requires a !ltc.seam_batch operand and seam_d",
                        location=f"@{func.sym_name}",
                    )
                )
                continue

            min_pairs = (
                seam_d * (2 * seam_d - 1) if ty_batch.mode == "full_batch" else (2 * seam_d - 1)
            )
            if ty_batch.batch_size < min_pairs or ty_batch.d_s != seam_d:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V7_SEAM_BATCH_TOO_SMALL,
                        invariant="V7",
                        message=(
                            f"Seam batch size {ty_batch.batch_size} is below minimum {min_pairs} "
                            f"for mode={ty_batch.mode!r}, seam_d={seam_d}"
                        ),
                        location=f"@{func.sym_name}",
                        expected=f">= {min_pairs}",
                        actual=str(ty_batch.batch_size),
                    )
                )


def _check_v8(module: MlirModule, diags: list[Diagnostic]) -> None:
    for func in module.functions:
        env = _collect_func_types(func)
        linear_slots = {
            name for name, ty in env.items() if isinstance(ty, (FactorySlotType, SeamBatchType))
        }
        use_counts: dict[str, int] = {name: 0 for name in linear_slots}
        for op in _iter_region_ops(func.body):
            for operand in op.operands:
                if operand in use_counts:
                    use_counts[operand] += 1

        for slot_name, count in sorted(use_counts.items()):
            if count > 1:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V8_SLOT_LINEARITY_VIOLATION,
                        invariant="V8",
                        message=f"Linear slot {slot_name} has use-count {count} (must be <= 1)",
                        location=f"@{func.sym_name}",
                        expected="<= 1",
                        actual=str(count),
                    )
                )


def _compute_t_expire_cyc(module: MlirModule) -> int:
    policy = module.policy
    tau_se_ns = module.profile.tau_se_ns
    tau_coh_cyc = (policy.tau_coh_us * 1000.0) / float(tau_se_ns)
    ratio = (policy.f0_nominal - 0.25) / (policy.f_discard - 0.25)
    if ratio <= 1.0:
        return 0
    return math.floor(tau_coh_cyc * math.log(ratio))


def _check_v9(
    module: MlirModule,
    r_cyc_resid: float | None,
    diags: list[Diagnostic],
    *,
    witness_k_merges: int | None = None,
    skip_cfg_hazard: bool = False,
) -> None:
    stall = module.stall_model

    k_merges_from_ir = 0
    required_pool = 0
    max_merge_end_cyc = 0

    for func in module.functions:
        env = _collect_func_types(func)
        elapsed_cyc = 0
        for op in _iter_region_ops(func.body):
            attrs = _attr_map(op)
            lat = _get_int_attr(attrs, "latency_cyc") or 0
            if op.op_name == "ltc.remote_seam_merge":
                k_merges_from_ir += 1
                seam_d = _get_int_attr(attrs, "seam_d") or module.admitted.admitted_d
                batch_ty = env.get(op.operands[2]) if len(op.operands) >= 3 else None
                if isinstance(batch_ty, SeamBatchType) and batch_ty.mode == "refill":
                    required_pool += 2 * seam_d - 1
                else:
                    required_pool += seam_d * (2 * seam_d - 1)
                explicit_start = _get_int_attr(attrs, "start_cyc") or _get_int_attr(
                    attrs, "last_merge_cyc"
                )
                merge_start = (
                    max(elapsed_cyc, explicit_start) if explicit_start is not None else elapsed_cyc
                )
                max_merge_end_cyc = max(max_merge_end_cyc, merge_start + seam_d)
            elapsed_cyc += lat

    if witness_k_merges is not None and k_merges_from_ir > witness_k_merges:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message=(
                    f"IR contains {k_merges_from_ir} ltc.remote_seam_merge op(s), exceeding "
                    f"witness.selected.stall_verdict.K_merges ({witness_k_merges})"
                ),
                location="witness.selected.stall_verdict.K_merges",
                expected=f">= {k_merges_from_ir}",
                actual=str(witness_k_merges),
            )
        )

    k_effective = max(k_merges_from_ir, witness_k_merges or 0)

    if stall.mode == "prefill":
        if module.admitted.admitted_pool < required_pool:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_PREFILL_POOL_INSUFFICIENT,
                    invariant="V9",
                    message="admitted_pool is smaller than total prefill seam-batch demand",
                    expected=f">= {required_pool}",
                    actual=str(module.admitted.admitted_pool),
                )
            )
        t_expire_cyc = _compute_t_expire_cyc(module)
        if not skip_cfg_hazard and k_merges_from_ir > 0 and max_merge_end_cyc > t_expire_cyc:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_PREFILL_TTL_EXCEEDED,
                    invariant="V9",
                    message=(
                        f"Prefill last merge end cycle ({max_merge_end_cyc}) exceeds "
                        f"comm-buffer T_expire_cyc ({t_expire_cyc})"
                    ),
                    expected=f"<= {t_expire_cyc}",
                    actual=str(max_merge_end_cyc),
                )
            )
    elif stall.mode == "timeout":
        if stall.gamma_timeout is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_TIMEOUT_GAMMA_MISSING,
                    invariant="V9",
                    message="stall_model.gamma_timeout must not be null/none in timeout mode",
                )
            )
        if not skip_cfg_hazard and stall.W_max_cyc is not None and r_cyc_resid is not None:
            wait_hazard = float(k_effective * stall.W_max_cyc) * r_cyc_resid
            if wait_hazard > module.admitted.eps_slack + _V6_TOL:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                        invariant="V9",
                        message="Deterministic timeout wait hazard K * W_max_cyc * r_cyc exceeds eps_slack",
                        expected=f"<= {module.admitted.eps_slack:.16g}",
                        actual=f"{wait_hazard:.16g}",
                    )
                )
    elif stall.mode == "correlated_queue_plugin" and stall.gamma_stall is None:
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_PLUGIN_GAMMA_MISSING,
                invariant="V9",
                message="stall_model.gamma_stall must not be null/none in correlated_queue_plugin mode",
            )
        )


def check_static_invariants(
    module: MlirModule,
    *,
    qir_bundle: QirModuleBundle | None = None,
    witness_k_merges: int | None = None,
) -> tuple[Diagnostic, ...]:
    """Run deterministic invariants V1 through V9 over parsed MLIR (and optional QIR)."""
    diags: list[Diagnostic] = []

    if module.ltc_version != "1.0":
        diags.append(
            Diagnostic(
                code=ErrorCode.VERSION_UNSUPPORTED,
                invariant="VERSION",
                message=f"Unsupported ltc.version {module.ltc_version!r}",
                expected="1.0",
                actual=module.ltc_version,
            )
        )

    r_cyc_resid, resid_diags = resolve_r_cyc_resid(module)
    diags.extend(resid_diags)

    _check_cfg_well_formedness(module, diags)
    _check_op_typing(module, diags)
    has_structural_defect = any(d.code in _STRUCTURAL_SUPPRESSION_CODES for d in diags)
    _check_v1(module, qir_bundle, diags)
    _check_v2(module, diags)
    _check_v3(module, diags)
    _check_v4(module, diags)
    _check_v5(module, diags)
    _check_v6(module, r_cyc_resid, diags, skip_cfg_walk=has_structural_defect)
    _check_v7(module, diags)
    _check_v8(module, diags)
    _check_v9(
        module,
        r_cyc_resid,
        diags,
        witness_k_merges=witness_k_merges,
        skip_cfg_hazard=has_structural_defect,
    )

    return tuple(diags)
