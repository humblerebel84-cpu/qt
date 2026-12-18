from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import replace
from typing import cast

from qt_ltc.admission.pipeline import EnvelopeSynthResult, HazardVerifyResult
from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError
from qt_ltc.core.model import (
    AttrValue,
    ErrorBudget,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    ProfileFingerprint,
)
from qt_ltc.verifier.checks_static import (
    compute_eps_wc,
    compute_function_entry_suffix,
    compute_function_suffixes,
    compute_h_max_cyc,
    compute_op_hazard,
    compute_required_d_buf_cyc,
    compute_spec_cap_cyc,
    compute_t_prog_cyc,
    extract_merge_scalars,
    validate_hazard_preconditions,
)


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _finite_int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if _finite_float(value) is None:
        return None
    return int(value)


def _iter_region_ops(region: MlirRegion) -> list[MlirOp]:
    out: list[MlirOp] = []
    for blk in region.blocks:
        for op in blk.ops:
            out.append(op)
            for sub in op.regions:
                out.extend(_iter_region_ops(sub))
    return out


def _failure_result(diagnostics: list[Diagnostic] | tuple[Diagnostic, ...]) -> HazardVerifyResult:
    return HazardVerifyResult(
        H_max_cyc=None,
        spec_cap_cyc=None,
        T_prog_cyc=None,
        eps_wc=None,
        eps_slack=None,
        program_eps_suffix_entry=None,
        diagnostics=tuple(diagnostics),
    )


_MAX_POISSON_MU = 1.0e7


def _poisson_log_sf(k: int, mu: float) -> float:
    """Compute exact log P(X >= k + 1; mu) for k >= floor(mu) without underflow."""
    log_pk1 = -mu + (k + 1) * math.log(mu) - math.lgamma(k + 2)
    up_sum = 1.0
    term = 1.0
    j = k + 2
    while True:
        term *= mu / j
        up_sum += term
        if term <= 1e-17 * up_sum:
            break
        j += 1
    return log_pk1 + math.log(up_sum)


def _poisson_cdf(k: int, mu: float) -> float:
    """Compute exact Poisson CDF with a bounded O(sqrt(mu)) mode/tail-safe recurrence."""
    if not math.isfinite(mu) or mu > _MAX_POISSON_MU:
        raise ValueError(f"Expected fault count mu={mu} exceeds safe bound {_MAX_POISSON_MU}")
    if k < 0:
        return 0.0
    if mu <= 0.0:
        return 1.0
    mode = math.floor(mu)
    if k < mode:
        if mu <= 700.0:
            term = math.exp(-mu)
            cdf = term
            for i in range(1, k + 1):
                term *= mu / i
                cdf += term
                if term <= 1e-17 * cdf:
                    break
            return min(1.0, cdf)
        log_pk = -mu + k * math.log(mu) - math.lgamma(k + 1)
        if log_pk - math.log1p(-k / mu) < -745.0:
            return 0.0
        pk = math.exp(log_pk)
        down_sum = 1.0
        term = 1.0
        for i in range(k, 0, -1):
            term *= i / mu
            down_sum += term
            if term <= 1e-17 * down_sum:
                break
        return min(1.0, pk * down_sum)
    log_sf = _poisson_log_sf(k, mu)
    if log_sf < -745.0:
        return 1.0
    return max(0.0, 1.0 - min(1.0, math.exp(log_sf)))


def _poisson_upper_quantile(mu: float, beta_fault: float) -> int:
    """Smallest k >= 0 with exact Poisson CDF(k; mu) >= 1 - beta_fault."""
    if not math.isfinite(mu) or mu > _MAX_POISSON_MU:
        raise ValueError(f"Expected fault count mu={mu} exceeds safe bound {_MAX_POISSON_MU}")
    if not math.isfinite(beta_fault) or beta_fault <= 0.0:
        raise ValueError("beta_fault must be finite and > 0")
    if beta_fault >= 1.0:
        return 0
    if mu <= 0.0:
        return 0

    mode = math.floor(mu)
    log_beta = math.log(beta_fault)

    def satisfies(k: int) -> bool:
        if k >= mode:
            return _poisson_log_sf(k, mu) <= log_beta
        if beta_fault <= 0.5:
            return False
        return _poisson_cdf(k, mu) >= 1.0 - beta_fault

    if mode > 0 and satisfies(mode - 1):
        low = 0
        high = mode - 1
    else:
        low = mode
        high = max(1, math.ceil(mu))
        for _ in range(128):
            if satisfies(high):
                break
            low = high + 1
            high *= 2
        else:
            raise ValueError(
                f"Failed to bracket Poisson upper quantile for mu={mu}, beta_fault={beta_fault}"
            )
    while low < high:
        mid = (low + high) // 2
        if satisfies(mid):
            high = mid
        else:
            low = mid + 1
    return low


def _compute_eps_event(
    profile: ProfileFingerprint,
    r_cyc_resid: float,
    distance: int,
) -> float:
    tau = _finite_int_or_none(profile.tau_se_ns)
    n_detect = _finite_int_or_none(profile.n_detect_cyc)
    t_solve = _finite_int_or_none(profile.t_solve_wc_ns)
    if tau is None or tau <= 0 or n_detect is None or n_detect < 0:
        raise ValueError("invalid profile timing fields for eps_event")
    if t_solve is None or t_solve < 0:
        raise ValueError("invalid profile.t_solve_wc_ns for eps_event")
    solve_cycles = (t_solve + tau - 1) // tau
    reroute_cycles = n_detect + solve_cycles + distance
    eps_event = float(reroute_cycles) * r_cyc_resid
    if not math.isfinite(eps_event):
        raise ValueError("non-finite eps_event")
    return eps_event


def _compute_eps_tail(d_buf_cyc: int, n_detect_cyc: int, alpha_cut: float) -> float:
    overflow_cycles = max(0, d_buf_cyc - n_detect_cyc)
    eps_tail = 2.0 * float(overflow_cycles) * alpha_cut
    if not math.isfinite(eps_tail):
        raise ValueError("non-finite eps_tail")
    return eps_tail


def _set_eps_suffix(op: MlirOp, suffix: float) -> MlirOp:
    attrs: dict[str, AttrValue] = dict(op.attrs)
    attrs["eps_suffix"] = suffix
    sorted_attrs = tuple(sorted(attrs.items(), key=lambda kv: kv[0].encode("utf-8")))
    return replace(op, attrs=sorted_attrs)


def _stamp_region(
    region: MlirRegion,
    func_sym: str,
    op_suffixes: Mapping[tuple[str, str, int], float],
) -> MlirRegion:
    new_blocks: list[MlirBlock] = []
    for blk in region.blocks:
        new_ops: list[MlirOp] = []
        for idx, op in enumerate(blk.ops):
            new_op = op
            if op.regions:
                new_regions = tuple(_stamp_region(sub, func_sym, op_suffixes) for sub in op.regions)
                new_op = replace(new_op, regions=new_regions)
            if op.op_name.startswith("ltc."):
                key = (func_sym, blk.label, idx)
                if key not in op_suffixes:
                    raise LtcError.create(
                        ErrorCode.V6_SCHEDULE_UNVERIFIED,
                        "V6",
                        (
                            f"Missing synthesized eps_suffix for {op.op_name!r} at "
                            f"@{func_sym}:{blk.label}[{idx}]"
                        ),
                        location=f"@{func_sym}:{blk.label}[{idx}]",
                    )
                suffix_val = _finite_float(op_suffixes[key])
                if suffix_val is None or suffix_val < 0.0:
                    raise LtcError.create(
                        ErrorCode.PARSE_MLIR_SYNTAX,
                        "QIR_LOWER",
                        (
                            f"Synthesized eps_suffix for {op.op_name!r} at "
                            f"@{func_sym}:{blk.label}[{idx}] must be finite and >= 0"
                        ),
                        location=f"@{func_sym}:{blk.label}[{idx}]",
                        expected="finite >= 0",
                        actual=repr(op_suffixes[key]),
                    )
                new_op = _set_eps_suffix(new_op, suffix_val)
            new_ops.append(new_op)
        new_blocks.append(replace(blk, ops=tuple(new_ops)))
    return replace(region, blocks=tuple(new_blocks))


def stamp_eps_suffix(
    module: MlirModule,
    op_suffixes: Mapping[tuple[str, str, int], float],
) -> MlirModule:
    """Return a new frozen module with exact eps_suffix attrs stamped on every ltc.* op."""
    new_funcs: list[MlirFunc] = []
    for func in module.functions:
        new_body = _stamp_region(func.body, func.sym_name, op_suffixes)
        new_funcs.append(replace(func, body=new_body))
    return replace(module, functions=tuple(new_funcs))


def _find_cycle_in_func(func: MlirFunc) -> Diagnostic | None:
    blocks = func.body.blocks
    if not blocks:
        return None
    by_label = {blk.label: blk for blk in blocks}
    color: dict[str, int] = {blocks[0].label: 1}
    stack: list[tuple[str, int]] = [(blocks[0].label, 0)]

    while stack:
        label, idx = stack[-1]
        blk = by_label.get(label)
        succs = blk.ops[-1].successors if (blk is not None and blk.ops) else ()
        if idx < len(succs):
            stack[-1] = (label, idx + 1)
            succ = succs[idx]
            if succ not in by_label:
                continue
            state = color.get(succ, 0)
            if state == 1:
                assert blk is not None
                return Diagnostic(
                    code=ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE,
                    invariant="CFG",
                    message=(
                        f"Reachable CFG cycle detected in @{func.sym_name}: {label} -> {succ}"
                    ),
                    location=f"@{func.sym_name}:{blk.label}",
                    actual=f"{label} -> {succ}",
                )
            if state == 0:
                color[succ] = 1
                stack.append((succ, 0))
        else:
            color[label] = 2
            stack.pop()
    return None


def _find_reachable_cycle(module: MlirModule) -> Diagnostic | None:
    for func in module.functions:
        cycle = _find_cycle_in_func(func)
        if cycle is not None:
            return cycle
    return None


def _validate_hazard_attrs(module: MlirModule) -> list[Diagnostic]:
    diags: list[Diagnostic] = []
    for func in module.functions:
        for blk in func.body.blocks:
            for idx, op in enumerate(blk.ops):
                if not op.op_name.startswith("ltc."):
                    continue
                try:
                    compute_op_hazard(op, 0.0)
                except LtcError as exc:
                    diag = exc.diagnostic
                    diags.append(
                        Diagnostic(
                            code=diag.code,
                            invariant=diag.invariant,
                            message=diag.message,
                            location=f"@{func.sym_name}:{blk.label}[{idx}]",
                            expected=diag.expected,
                            actual=diag.actual,
                        )
                    )
    return diags


def run_pass_hazard(
    module: MlirModule,
    envelope_result: EnvelopeSynthResult,
    *,
    profile: ProfileFingerprint | None = None,
    budget: ErrorBudget | None = None,
    d_buf_cyc: int | None = None,
) -> HazardVerifyResult:
    """Execute Pass 3 (`ltc-hazard-verify`) with exact backward-DAG suffix synthesis."""
    env_diags = tuple(envelope_result.diagnostics)
    if (
        not envelope_result.passed
        or envelope_result.p_cyc_resid is None
        or envelope_result.required_d_buf_cyc is None
    ):
        diags = list(env_diags)
        if not diags:
            if envelope_result.p_cyc_resid is None:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V2_INVALID_P_CYC,
                        invariant="V2",
                        message="Pass 1 envelope result requires a finite positive p_cyc_resid",
                        location="envelope_result.p_cyc_resid",
                    )
                )
            if envelope_result.required_d_buf_cyc is None:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V3_DBUF_TOO_SMALL,
                        invariant="V3",
                        message="Pass 1 envelope result requires required_d_buf_cyc",
                        location="envelope_result.required_d_buf_cyc",
                    )
                )
        return _failure_result(diags)

    p_cyc_val = _finite_float(envelope_result.p_cyc_resid)
    if p_cyc_val is None or p_cyc_val <= 0.0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V2_INVALID_P_CYC,
                    invariant="V2",
                    message="envelope_result.p_cyc_resid must be finite and > 0",
                    location="envelope_result.p_cyc_resid",
                    expected="finite > 0",
                    actual=repr(envelope_result.p_cyc_resid),
                )
            ]
        )
    required_d_buf = _finite_int_or_none(envelope_result.required_d_buf_cyc)
    if required_d_buf is None or required_d_buf < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V3_DBUF_TOO_SMALL,
                    invariant="V3",
                    message="envelope_result.required_d_buf_cyc must be a non-negative integer",
                    location="envelope_result.required_d_buf_cyc",
                    expected="non-negative int",
                    actual=repr(envelope_result.required_d_buf_cyc),
                )
            ]
        )

    envelope_resid_id = _finite_int_or_none(envelope_result.resid_tmpl_id)
    if envelope_resid_id is None or envelope_resid_id != module.resid_tmpl_id:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V2_INVALID_RESID_TMPL,
                    invariant="V2",
                    message=(
                        "envelope_result.resid_tmpl_id does not match module.ltc.resid_tmpl_id"
                    ),
                    location="envelope_result.resid_tmpl_id",
                    expected=str(module.resid_tmpl_id),
                    actual=repr(envelope_result.resid_tmpl_id),
                )
            ]
        )
    matching_templates = [
        entry for entry in module.template_lut if entry.id == module.resid_tmpl_id
    ]
    if not matching_templates:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V2_UNKNOWN_RESID_TMPL,
                    invariant="V2",
                    message=(
                        f"module.ltc.resid_tmpl_id={module.resid_tmpl_id} is absent from "
                        "template_lut"
                    ),
                    location="module.ltc.resid_tmpl_id",
                    expected="valid id in template_lut",
                    actual=str(module.resid_tmpl_id),
                )
            ]
        )
    template_p_vals: list[float] = []
    for entry in matching_templates:
        p_val = _finite_float(entry.p_cyc)
        if p_val is None or p_val <= 0.0 or p_val > 1.0:
            return _failure_result(
                [
                    Diagnostic(
                        code=ErrorCode.V2_INVALID_P_CYC,
                        invariant="V2",
                        message="Residual template p_cyc must be finite and satisfy 0 < p_cyc <= 1",
                        location=f"template_lut[{entry.id}].p_cyc",
                        expected="0 < p_cyc <= 1",
                        actual=repr(entry.p_cyc),
                    )
                ]
            )
        template_p_vals.append(p_val)
    expected_p_cyc = max(template_p_vals)
    if abs(p_cyc_val - expected_p_cyc) > 1e-15:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V2_INVALID_P_CYC,
                    invariant="V2",
                    message=(
                        "envelope_result.p_cyc_resid does not match module residual template p_cyc"
                    ),
                    location="envelope_result.p_cyc_resid",
                    expected=repr(expected_p_cyc),
                    actual=repr(envelope_result.p_cyc_resid),
                )
            ]
        )

    active_patches = _finite_int_or_none(module.active_patches)
    if active_patches is None or active_patches <= 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V1_INVALID_ACTIVE_PATCHES,
                    invariant="V1",
                    message="ltc.active_patches must be a positive integer",
                    location="module.ltc.active_patches",
                    expected=">= 1",
                    actual=repr(module.active_patches),
                )
            ]
        )

    prof_obj: object = module.profile if profile is None else profile
    bud_obj: object = module.budget if budget is None else budget
    if not isinstance(prof_obj, ProfileFingerprint):
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="pass_hazard profile override must be a ProfileFingerprint",
                    expected="ProfileFingerprint",
                    actual=type(prof_obj).__name__,
                )
            ]
        )
    if not isinstance(bud_obj, ErrorBudget):
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="pass_hazard budget override must be an ErrorBudget",
                    expected="ErrorBudget",
                    actual=type(bud_obj).__name__,
                )
            ]
        )
    prof = prof_obj
    bud = bud_obj

    eps_max_val = _finite_float(bud.eps_max)
    alpha_cut_val = _finite_float(bud.alpha_cut)
    beta_fault_val = _finite_float(bud.beta_fault)
    if eps_max_val is None or alpha_cut_val is None or beta_fault_val is None:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V5_BUDGET_NOT_CONSERVED,
                    invariant="V5",
                    message=("budget bounds eps_max, alpha_cut, and beta_fault must be finite"),
                    location="budget",
                    expected="finite floats",
                    actual=(
                        f"eps_max={bud.eps_max!r}, alpha_cut={bud.alpha_cut!r}, "
                        f"beta_fault={bud.beta_fault!r}"
                    ),
                )
            ]
        )
    if alpha_cut_val <= 0.0 or alpha_cut_val > 1.0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V5_BUDGET_NOT_CONSERVED,
                    invariant="V5",
                    message="budget.alpha_cut must satisfy 0 < alpha_cut <= 1",
                    location="budget.alpha_cut",
                    expected="(0, 1]",
                    actual=repr(bud.alpha_cut),
                )
            ]
        )
    if beta_fault_val <= 0.0 or beta_fault_val > 1.0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V5_BUDGET_NOT_CONSERVED,
                    invariant="V5",
                    message="budget.beta_fault must satisfy 0 < beta_fault <= 1",
                    location="budget.beta_fault",
                    expected="(0, 1]",
                    actual=repr(bud.beta_fault),
                )
            ]
        )

    hw_max_cyc = _finite_int_or_none(prof.D_hw_max_cyc)
    if hw_max_cyc is None or hw_max_cyc < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.D_hw_max_cyc must be a non-negative integer",
                    location="profile.D_hw_max_cyc",
                    expected="non-negative int",
                    actual=repr(prof.D_hw_max_cyc),
                )
            ]
        )

    selected_d_buf_raw = required_d_buf if d_buf_cyc is None else d_buf_cyc
    selected_d_buf = _finite_int_or_none(selected_d_buf_raw)
    if selected_d_buf is None or selected_d_buf < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V3_DBUF_TOO_SMALL,
                    invariant="V3",
                    message="d_buf_cyc must be a non-negative integer",
                    location="pass_hazard.d_buf_cyc",
                    expected="non-negative int",
                    actual=repr(selected_d_buf_raw),
                )
            ]
        )

    profile_d = _finite_int_or_none(prof.d)
    if profile_d is None or profile_d <= 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.d must be a positive integer",
                    location="profile.d",
                    expected="> 0",
                    actual=repr(prof.d),
                )
            ]
        )

    barrier_obj: object = prof.barrier_set
    if not isinstance(barrier_obj, tuple) or not all(isinstance(item, str) for item in barrier_obj):
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.barrier_set must be a tuple of strings",
                    location="profile.barrier_set",
                    expected="tuple[str, ...]",
                    actual=repr(barrier_obj),
                )
            ]
        )
    barrier_set = cast(tuple[str, ...], barrier_obj)

    lambda_fault_val = _finite_float(prof.lambda_fault_per_cyc)
    n_detect_cyc = _finite_int_or_none(prof.n_detect_cyc)
    t_solve_wc_ns = _finite_int_or_none(prof.t_solve_wc_ns)
    t_io_ns = _finite_int_or_none(prof.t_io_ns)
    t_dec0_ns = _finite_int_or_none(prof.t_dec0_ns)
    tau_se_ns = _finite_int_or_none(prof.tau_se_ns)
    if t_io_ns is None or t_io_ns < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.t_io_ns must be a non-negative integer",
                    location="profile.t_io_ns",
                    expected="non-negative int",
                    actual=repr(prof.t_io_ns),
                )
            ]
        )
    if t_dec0_ns is None or t_dec0_ns < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.t_dec0_ns must be a non-negative integer",
                    location="profile.t_dec0_ns",
                    expected="non-negative int",
                    actual=repr(prof.t_dec0_ns),
                )
            ]
        )
    if lambda_fault_val is None or lambda_fault_val < 0.0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.lambda_fault_per_cyc must be finite and >= 0",
                    location="profile.lambda_fault_per_cyc",
                    expected="finite >= 0",
                    actual=repr(prof.lambda_fault_per_cyc),
                )
            ]
        )
    if n_detect_cyc is None or n_detect_cyc < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.n_detect_cyc must be a non-negative integer",
                    location="profile.n_detect_cyc",
                    expected="non-negative int",
                    actual=repr(prof.n_detect_cyc),
                )
            ]
        )
    if t_solve_wc_ns is None or t_solve_wc_ns < 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.t_solve_wc_ns must be a non-negative integer",
                    location="profile.t_solve_wc_ns",
                    expected="non-negative int",
                    actual=repr(prof.t_solve_wc_ns),
                )
            ]
        )
    if tau_se_ns is None or tau_se_ns <= 0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="profile.tau_se_ns must be a positive integer",
                    location="profile.tau_se_ns",
                    expected="positive int",
                    actual=repr(prof.tau_se_ns),
                )
            ]
        )

    precondition_diags = list(validate_hazard_preconditions(module))
    if precondition_diags:
        return _failure_result(precondition_diags)
    try:
        v3_required_d_buf = compute_required_d_buf_cyc(prof, module.template_lut)
    except LtcError as exc:
        return _failure_result(exc.diagnostics)
    if required_d_buf != v3_required_d_buf:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
                    invariant="V3",
                    message=(
                        "envelope_result.required_d_buf_cyc does not match module V3 required "
                        "buffer depth"
                    ),
                    location="envelope_result.required_d_buf_cyc",
                    expected=str(v3_required_d_buf),
                    actual=str(required_d_buf),
                )
            ]
        )
    hazard_attr_diags = _validate_hazard_attrs(module)
    if hazard_attr_diags:
        return _failure_result(hazard_attr_diags)

    cycle_diag = _find_reachable_cycle(module)
    if cycle_diag is not None:
        return _failure_result([cycle_diag])

    r_cyc_resid = float(active_patches) * p_cyc_val
    if not math.isfinite(r_cyc_resid) or r_cyc_resid < 0.0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.V2_INVALID_P_CYC,
                    invariant="V2",
                    message="Derived r_cyc_resid must be finite and non-negative",
                    location="module.ltc.active_patches",
                    expected="finite >= 0",
                    actual=repr(r_cyc_resid),
                )
            ]
        )

    all_suffixes: dict[tuple[str, str, int], float] = {}
    entry_suffixes: list[float] = []
    try:
        for func in module.functions:
            func_suffixes = compute_function_suffixes(func, r_cyc_resid)
            all_suffixes.update(func_suffixes)
            if func.body.blocks:
                entry_suffixes.append(compute_function_entry_suffix(func, func_suffixes))
        stamped_base = stamp_eps_suffix(module, all_suffixes)
    except LtcError as exc:
        return _failure_result(list(exc.diagnostics))

    program_eps_suffix_entry = max(entry_suffixes) if entry_suffixes else 0.0
    if not math.isfinite(program_eps_suffix_entry) or program_eps_suffix_entry < 0.0:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="program_eps_suffix_entry must be finite and >= 0",
                    expected="finite >= 0",
                    actual=repr(program_eps_suffix_entry),
                )
            ]
        )

    t_prog_cyc = compute_t_prog_cyc(module.functions)
    h_max_cyc = compute_h_max_cyc(module.functions, barrier_set)
    spec_cap_cyc = compute_spec_cap_cyc(selected_d_buf, h_max_cyc)
    k_merges, required_pool, max_merge_end_cyc = extract_merge_scalars(
        module.functions,
        profile_d,
    )
    try:
        mu_fault = lambda_fault_val * float(t_prog_cyc)
        m_max = _poisson_upper_quantile(mu_fault, beta_fault_val)
        eps_event = _compute_eps_event(prof, r_cyc_resid, profile_d)
        eps_fault_events = float(m_max) * eps_event
        eps_tail_overflow = _compute_eps_tail(
            selected_d_buf,
            n_detect_cyc,
            alpha_cut_val,
        )
    except (ValueError, OverflowError) as exc:
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message=f"Failed to compute fault/tail hazard arithmetic: {exc}",
                    location="profile",
                )
            ]
        )
    if not (
        math.isfinite(eps_fault_events)
        and math.isfinite(eps_tail_overflow)
        and eps_fault_events >= 0.0
        and eps_tail_overflow >= 0.0
    ):
        return _failure_result(
            [
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message="Fault-event/tail-overflow hazards must be finite and >= 0",
                    location="profile",
                )
            ]
        )
    eps_wc, eps_slack = compute_eps_wc(
        program_eps_suffix_entry,
        eps_max=eps_max_val,
        eps_fault_events=eps_fault_events,
        eps_tail_overflow=eps_tail_overflow,
    )

    diagnostics: list[Diagnostic] = []
    if selected_d_buf < required_d_buf:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_TOO_SMALL,
                invariant="V3",
                message="d_buf_cyc is smaller than envelope required_d_buf_cyc",
                location="pass_hazard.d_buf_cyc",
                expected=f">= {required_d_buf}",
                actual=str(selected_d_buf),
            )
        )
    if selected_d_buf > hw_max_cyc:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_EXCEEDS_HW_MAX,
                invariant="V3",
                message="d_buf_cyc exceeds profile.D_hw_max_cyc",
                location="pass_hazard.d_buf_cyc",
                expected=f"<= {hw_max_cyc}",
                actual=str(selected_d_buf),
            )
        )

    for func in module.functions:
        for op in _iter_region_ops(func.body):
            if op.op_name != "ltc.cond_clifford":
                continue
            max_sink = _finite_int_or_none(dict(op.attrs).get("max_sink_cyc"))
            if max_sink is not None and max_sink > spec_cap_cyc:
                diagnostics.append(
                    Diagnostic(
                        code=ErrorCode.V4_SINK_EXCEEDS_SPECCAP,
                        invariant="V4",
                        message="ltc.cond_clifford max_sink_cyc exceeds spec_cap_cyc",
                        location=f"@{func.sym_name}",
                        expected=f"<= {spec_cap_cyc}",
                        actual=str(max_sink),
                    )
                )

    if eps_slack < 0.0:
        diagnostics.append(
            Diagnostic(
                code=ErrorCode.V5_BUDGET_EXCEEDED,
                invariant="V5",
                message="Synthesized eps_wc exceeds budget.eps_max",
                location="budget.eps_max",
                expected=f"<= {eps_max_val:.16g}",
                actual=f"{eps_wc:.16g}",
            )
        )

    final_admitted = replace(
        module.admitted,
        profile_hash=prof.profile_hash,
        admitted_d=profile_d,
        D_buf_cyc=selected_d_buf,
        H_max_cyc=h_max_cyc,
        spec_cap_cyc=spec_cap_cyc,
        T_prog_cyc=t_prog_cyc,
        M_max=m_max,
        eps_wc=eps_wc,
        eps_slack=eps_slack,
    )
    stamped_module = replace(
        stamped_base,
        profile=prof,
        budget=bud,
        admitted=final_admitted,
        schedule_verified=len(diagnostics) == 0,
    )

    return HazardVerifyResult(
        H_max_cyc=h_max_cyc,
        spec_cap_cyc=spec_cap_cyc,
        T_prog_cyc=t_prog_cyc,
        eps_wc=eps_wc,
        eps_slack=eps_slack,
        program_eps_suffix_entry=program_eps_suffix_entry,
        diagnostics=tuple(diagnostics),
        k_merges=k_merges,
        required_pool=required_pool,
        max_merge_end_cyc=max_merge_end_cyc,
        D_buf_cyc=selected_d_buf,
        M_max=m_max,
        eps_event=eps_event,
        eps_fault_events=eps_fault_events,
        eps_tail_overflow=eps_tail_overflow,
        stamped_module=stamped_module,
    )
