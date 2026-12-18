from __future__ import annotations

import ast
import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.admission import (
    EnvelopeSynthResult,
    HazardVerifyResult,
    assemble_and_stamp_artifacts,
    run_pass_envelope,
    run_pass_hazard,
    stamp_eps_suffix,
)
from qt_ltc.admission.pass_hazard import (
    _poisson_cdf,
    _poisson_log_sf,
    _poisson_upper_quantile,
)
from qt_ltc.core import (
    ErrorCode,
    LtcError,
    canonicalize_mlir,
    parse_mlir,
)
from qt_ltc.core.errors import Diagnostic
from qt_ltc.core.model import (
    LqubitType,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
)
from qt_ltc.verifier import (
    compute_function_suffixes,
    compute_h_max_cyc,
    compute_required_d_buf_cyc,
    compute_t_prog_cyc,
    validate_cfg_well_formedness,
    verify_parsed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_MLIR = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"
VALID_WITNESS = (
    REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.witness.json"
)
PASS_HAZARD_PATH = REPO_ROOT / "src" / "qt_ltc" / "admission" / "pass_hazard.py"
FORBIDDEN_IMPORTS = frozenset({"stim", "pymatching", "numpy", "scipy", "llvmlite"})


def _load_module() -> MlirModule:
    return parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))


def _golden_env(module: MlirModule) -> EnvelopeSynthResult:
    return run_pass_envelope(
        module.profile,
        module.envelope,
        module.template_lut,
        resid_tmpl_id=module.resid_tmpl_id,
    )


def _assert_failure_metrics_none(result: HazardVerifyResult) -> None:
    assert not result.passed
    assert result.H_max_cyc is None
    assert result.spec_cap_cyc is None
    assert result.T_prog_cyc is None
    assert result.eps_wc is None
    assert result.eps_slack is None
    assert result.program_eps_suffix_entry is None
    assert result.k_merges is None
    assert result.required_pool is None
    assert result.max_merge_end_cyc is None
    assert result.stamped_module is None


def _strip_eps_suffix(module: MlirModule) -> MlirModule:
    def strip_region(region: MlirRegion) -> MlirRegion:
        new_blocks: list[MlirBlock] = []
        for blk in region.blocks:
            new_ops: list[MlirOp] = []
            for op in blk.ops:
                attrs = tuple((key, value) for key, value in op.attrs if key != "eps_suffix")
                regions = tuple(strip_region(sub) for sub in op.regions)
                new_ops.append(replace(op, attrs=attrs, regions=regions))
            new_blocks.append(replace(blk, ops=tuple(new_ops)))
        return replace(region, blocks=tuple(new_blocks))

    return replace(
        module,
        functions=tuple(replace(func, body=strip_region(func.body)) for func in module.functions),
    )


def _mutate_op_attr(
    module: MlirModule,
    *,
    remove: tuple[str, ...] = (),
    set_values: dict[str, Any] | None = None,
    op_index: int = 1,
) -> MlirModule:
    fn = module.functions[0]
    blk = fn.body.blocks[0]
    target = blk.ops[op_index]
    updates = {} if set_values is None else set_values
    new_attrs: list[tuple[str, Any]] = []
    for key, value in target.attrs:
        if key in remove:
            continue
        new_attrs.append((key, cast(Any, updates[key]) if key in updates else value))
    ops = list(blk.ops)
    ops[op_index] = replace(target, attrs=tuple(new_attrs))
    new_blk = replace(blk, ops=tuple(ops))
    new_fn = replace(fn, body=MlirRegion(blocks=(new_blk, *fn.body.blocks[1:])))
    return replace(module, functions=(new_fn, *module.functions[1:]))


def _assert_stamped_matches_result(result: HazardVerifyResult) -> None:
    stamped = result.stamped_module
    assert stamped is not None
    admitted = stamped.admitted
    assert admitted.H_max_cyc == result.H_max_cyc
    assert admitted.spec_cap_cyc == result.spec_cap_cyc
    assert admitted.D_buf_cyc == result.D_buf_cyc
    assert admitted.T_prog_cyc == result.T_prog_cyc
    assert admitted.M_max == result.M_max
    assert admitted.eps_wc == result.eps_wc
    assert admitted.eps_slack == result.eps_slack
    assert stamped.schedule_verified is result.passed


def _patch_attrs(
    latency: int,
    error_cost: float,
    *,
    branch_class: str = "pauli_deferred",
) -> tuple[tuple[str, Any], ...]:
    return (
        ("branch_class", branch_class),
        ("component_id", 0),
        ("error_cost", error_cost),
        ("latency_cyc", latency),
    )


def _patch_op(
    result: str, operand: str, q_ty: LqubitType, latency: int, error_cost: float
) -> MlirOp:
    return MlirOp(
        op_name="ltc.patch_rotate",
        results=((result, q_ty),),
        operands=(operand,),
        attrs=_patch_attrs(latency, error_cost),
    )


def _small_p_cyc_module() -> tuple[MlirModule, EnvelopeSynthResult, LqubitType]:
    base = _load_module()
    mod = replace(
        base,
        resid_tmpl_id=0,
        envelope=replace(base.envelope, k_resid=0),
    )
    env = run_pass_envelope(
        mod.profile,
        mod.envelope,
        mod.template_lut,
        resid_tmpl_id=mod.resid_tmpl_id,
    )
    assert env.passed
    assert env.p_cyc_resid == 1.2e-9
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)
    return mod, env, q_ty


def _diamond_module() -> tuple[MlirModule, EnvelopeSynthResult]:
    base, env, q_ty = _small_p_cyc_module()
    q_arg = ("%q", q_ty)
    entry = MlirBlock(
        label="^entry",
        args=(q_arg, ("%c", "i1")),
        ops=(
            _patch_op("%q0", "%q", q_ty, 27, 2.1e-7),
            MlirOp(
                op_name="cf.cond_br",
                results=(),
                operands=("%c",),
                attrs=(),
                successors=("^then", "^else"),
            ),
        ),
    )
    then_blk = MlirBlock(
        label="^then",
        args=(),
        ops=(
            _patch_op("%q_t", "%q0", q_ty, 9, 1.0e-5),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_t",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    else_blk = MlirBlock(
        label="^else",
        args=(),
        ops=(
            _patch_op("%q_e", "%q0", q_ty, 18, 2.0e-5),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_e",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    merge = MlirBlock(
        label="^merge",
        args=(("%q_m", q_ty),),
        ops=(MlirOp(op_name="func.return", results=(), operands=("%q_m",), attrs=()),),
    )
    fn = MlirFunc(
        sym_name="diamond_join",
        params=(q_arg, ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(entry, then_blk, else_blk, merge)),
    )
    return replace(base, functions=(fn,)), env


def _switch_module() -> tuple[MlirModule, EnvelopeSynthResult]:
    base, env, q_ty = _small_p_cyc_module()
    q_arg = ("%q", q_ty)
    entry = MlirBlock(
        label="^entry",
        args=(q_arg, ("%sel", "i32")),
        ops=(
            _patch_op("%q0", "%q", q_ty, 9, 1.0e-6),
            MlirOp(
                op_name="cf.switch",
                results=(),
                operands=("%sel",),
                attrs=(("case_values", (0, 1)),),
                successors=("^default", "^case0", "^case1"),
            ),
        ),
    )
    default_blk = MlirBlock(
        label="^default",
        args=(),
        ops=(
            _patch_op("%q_d", "%q0", q_ty, 15, 3.0e-5),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_d",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    case0 = MlirBlock(
        label="^case0",
        args=(),
        ops=(
            _patch_op("%q_c0", "%q0", q_ty, 9, 2.0e-5),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_c0",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    case1 = MlirBlock(
        label="^case1",
        args=(),
        ops=(
            _patch_op("%q_c1", "%q0", q_ty, 12, 1.0e-5),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_c1",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    merge = MlirBlock(
        label="^merge",
        args=(("%q_m", q_ty),),
        ops=(MlirOp(op_name="func.return", results=(), operands=("%q_m",), attrs=()),),
    )
    fn = MlirFunc(
        sym_name="switch_join",
        params=(q_arg, ("%sel", "i32")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(entry, default_blk, case0, case1, merge)),
    )
    return replace(base, functions=(fn,)), env


def test_m4b_golden_fixture_anchor_metrics_and_roundtrip() -> None:
    module = _load_module()
    env = _golden_env(module)
    result = run_pass_hazard(module, env)
    assert result.passed, result.diagnostics

    assert result.T_prog_cyc == 72
    assert result.H_max_cyc == 45
    assert result.spec_cap_cyc == 14
    assert result.k_merges == 1
    assert result.required_pool == 153
    assert result.max_merge_end_cyc == 45
    assert result.program_eps_suffix_entry is not None
    assert abs(result.program_eps_suffix_entry - 7.529e-5) <= 1e-15
    assert result.M_max == 0
    assert result.eps_event is not None
    assert abs(result.eps_event - 3.23e-6) <= 1e-15
    assert result.eps_fault_events == 0.0
    assert result.eps_tail_overflow is not None
    assert abs(result.eps_tail_overflow - 0.0002) <= 1e-15
    assert result.eps_wc is not None
    assert abs(result.eps_wc - 0.00027529) <= 1e-15
    assert (
        abs(
            result.eps_wc
            - (result.program_eps_suffix_entry + result.eps_fault_events + result.eps_tail_overflow)
        )
        <= 1e-15
    )
    assert result.eps_slack is not None
    assert abs(result.eps_slack - 0.00972471) <= 1e-15
    assert abs(result.eps_slack - (module.budget.eps_max - result.eps_wc)) <= 1e-15
    _assert_stamped_matches_result(result)
    stamped = result.stamped_module
    assert stamped is not None
    roundtrip = verify_parsed(parse_mlir(canonicalize_mlir(stamped)))
    assert roundtrip.passed, roundtrip.diagnostics
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE not in {d.code for d in roundtrip.diagnostics}

    stripped = _strip_eps_suffix(module)
    assert stripped != module
    stripped_result = run_pass_hazard(stripped, env)
    assert stripped_result.passed, stripped_result.diagnostics
    assert stripped_result.T_prog_cyc == 72
    assert stripped_result.H_max_cyc == 45
    assert stripped_result.spec_cap_cyc == 14
    assert stripped_result.k_merges == 1
    assert stripped_result.required_pool == 153
    assert stripped_result.max_merge_end_cyc == 45
    assert stripped_result.program_eps_suffix_entry is not None
    assert abs(stripped_result.program_eps_suffix_entry - 7.529e-5) <= 1e-15
    _assert_stamped_matches_result(stripped_result)
    stripped_stamped = stripped_result.stamped_module
    assert stripped_stamped is not None

    stripped_roundtrip = verify_parsed(parse_mlir(canonicalize_mlir(stripped_stamped)))
    assert stripped_roundtrip.passed, stripped_roundtrip.diagnostics
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE not in {d.code for d in stripped_roundtrip.diagnostics}


def test_m4b_diamond_cf_cond_br_backward_max_join_and_roundtrip() -> None:
    module, env = _diamond_module()
    result = run_pass_hazard(module, env)
    assert result.passed, result.diagnostics
    assert result.T_prog_cyc == 45
    assert result.H_max_cyc == 45
    assert result.program_eps_suffix_entry is not None
    assert abs(result.program_eps_suffix_entry - 2.291e-5) <= 1e-15
    _assert_stamped_matches_result(result)
    assert result.stamped_module is not None

    fn = result.stamped_module.functions[0]
    blocks = {blk.label: blk for blk in fn.body.blocks}
    entry_suffix = dict(blocks["^entry"].ops[0].attrs)["eps_suffix"]
    then_suffix = dict(blocks["^then"].ops[0].attrs)["eps_suffix"]
    else_suffix = dict(blocks["^else"].ops[0].attrs)["eps_suffix"]
    assert abs(cast(float, entry_suffix) - 2.291e-5) <= 1e-15
    assert abs(cast(float, then_suffix) - 1.054e-5) <= 1e-15
    assert abs(cast(float, else_suffix) - 2.108e-5) <= 1e-15

    roundtrip = verify_parsed(parse_mlir(canonicalize_mlir(result.stamped_module)))
    assert roundtrip.passed, roundtrip.diagnostics
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE not in {d.code for d in roundtrip.diagnostics}


def test_m4b_switch_cfg_backward_max_join_and_roundtrip() -> None:
    module, env = _switch_module()
    result = run_pass_hazard(module, env)
    assert result.passed, result.diagnostics
    assert result.T_prog_cyc == 24
    assert result.H_max_cyc == 24
    assert result.program_eps_suffix_entry is not None
    assert abs(result.program_eps_suffix_entry - 3.244e-5) <= 1e-15
    _assert_stamped_matches_result(result)
    assert result.stamped_module is not None

    fn = result.stamped_module.functions[0]
    blocks = {blk.label: blk for blk in fn.body.blocks}
    for label, expected in (
        ("^entry", 3.244e-5),
        ("^case0", 2.054e-5),
        ("^case1", 1.072e-5),
        ("^default", 3.09e-5),
    ):
        suffix = cast(float, dict(blocks[label].ops[0].attrs)["eps_suffix"])
        assert abs(suffix - expected) <= 1e-15, label

    roundtrip = verify_parsed(parse_mlir(canonicalize_mlir(result.stamped_module)))
    assert roundtrip.passed, roundtrip.diagnostics
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE not in {d.code for d in roundtrip.diagnostics}


def test_m4b_reachable_cfg_cycles_fail_closed() -> None:
    base = _load_module()
    env = _golden_env(base)
    q_ty = base.functions[0].params[0][1]
    q_arg = base.functions[0].params[0]
    c_arg: tuple[str, LtcType] = ("%c", "i1")
    q_arg_with_cond = (q_arg, c_arg)
    q_lq = cast(LqubitType, q_ty)

    back_edge_fn = MlirFunc(
        sym_name="back_edge_cycle",
        params=q_arg_with_cond,
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=q_arg_with_cond,
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^header",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^header",
                    args=(),
                    ops=(
                        _patch_op("%qh", "%q_comp", q_lq, 27, 2.1e-7),
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c",),
                            attrs=(),
                            successors=("^loop", "^exit"),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^loop",
                    args=(),
                    ops=(
                        _patch_op("%ql", "%q_comp", q_lq, 27, 2.1e-7),
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^header",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^exit",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q_comp",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_br = run_pass_hazard(replace(base, functions=(back_edge_fn,)), env)
    _assert_failure_metrics_none(res_br)
    assert {d.code for d in res_br.diagnostics} == {ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE}

    cond_loop_fn = MlirFunc(
        sym_name="cond_loop_cycle",
        params=q_arg_with_cond,
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=q_arg_with_cond,
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^loop",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^loop",
                    args=(),
                    ops=(
                        _patch_op("%ql", "%q_comp", q_lq, 27, 2.1e-7),
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c",),
                            attrs=(),
                            successors=("^loop", "^exit"),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^exit",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q_comp",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_cond = run_pass_hazard(replace(base, functions=(cond_loop_fn,)), env)
    _assert_failure_metrics_none(res_cond)
    assert {d.code for d in res_cond.diagnostics} == {ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE}


def test_m4b_failed_envelope_precondition_fails_closed() -> None:
    base = _load_module()
    envelope_diag = Diagnostic(
        code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
        invariant="V3",
        message="envelope synthesis failed",
    )
    bad_env = EnvelopeSynthResult(
        required_d_buf_cyc=None,
        resid_tmpl_id=None,
        p_cyc_resid=None,
        diagnostics=(envelope_diag,),
    )
    res = run_pass_hazard(base, bad_env)
    _assert_failure_metrics_none(res)
    assert res.diagnostics == (envelope_diag,)

    missing_metric_env = EnvelopeSynthResult(
        required_d_buf_cyc=14,
        resid_tmpl_id=1,
        p_cyc_resid=None,
        diagnostics=(),
    )
    res_missing = run_pass_hazard(base, missing_metric_env)
    _assert_failure_metrics_none(res_missing)
    assert {d.code for d in res_missing.diagnostics} == {ErrorCode.V2_INVALID_P_CYC}


def test_m4b_missing_or_nonfinite_hazard_attrs_fail_closed_as_parse_errors() -> None:
    base = _load_module()
    env = _golden_env(base)
    variants = (
        _mutate_op_attr(base, remove=("latency_cyc",)),
        _mutate_op_attr(base, remove=("error_cost",)),
        _mutate_op_attr(base, set_values={"latency_cyc": True}),
        _mutate_op_attr(base, set_values={"latency_cyc": float("nan")}),
        _mutate_op_attr(base, set_values={"latency_cyc": 10**400}),
        _mutate_op_attr(base, set_values={"latency_cyc": -1}),
        _mutate_op_attr(base, set_values={"error_cost": float("nan")}),
        _mutate_op_attr(base, set_values={"error_cost": float("inf")}),
        _mutate_op_attr(base, set_values={"error_cost": 10**400}),
        _mutate_op_attr(base, set_values={"error_cost": -1.0e-6}),
    )
    for mutated in variants:
        res = run_pass_hazard(mutated, env)
        _assert_failure_metrics_none(res)
        assert {d.code for d in res.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}


def test_m4b_scf_if_rejected_and_unreachable_block_parity() -> None:
    base = _load_module()
    env = _golden_env(base)
    fn = base.functions[0]
    blk = fn.body.blocks[0]

    scf_if = MlirOp(op_name="scf.if", results=(), operands=(), attrs=())
    scf_blk = replace(blk, ops=(*blk.ops[:-1], scf_if, blk.ops[-1]))
    scf_mod = replace(
        base,
        functions=(replace(fn, body=MlirRegion(blocks=(scf_blk, *fn.body.blocks[1:]))),),
    )
    res_scf = run_pass_hazard(scf_mod, env)
    _assert_failure_metrics_none(res_scf)
    assert ErrorCode.QIR_UNLOWERABLE_OP in {d.code for d in res_scf.diagnostics}

    q_ty = fn.params[0][1]
    dead_malformed_fn = MlirFunc(
        sym_name="dead_malformed",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q_comp",),
                            attrs=(),
                        ),
                    ),
                ),
                MlirBlock(label="^dead", args=(), ops=()),
            )
        ),
    )
    malformed_mod = replace(base, functions=(dead_malformed_fn,))
    res_dead = run_pass_hazard(malformed_mod, env)
    _assert_failure_metrics_none(res_dead)
    verifier_cfg_diags = validate_cfg_well_formedness(malformed_mod)
    assert [d.code for d in res_dead.diagnostics] == [d.code for d in verifier_cfg_diags]
    assert {d.code for d in res_dead.diagnostics} == {ErrorCode.LTC_CFG_MALFORMED}

    dead_cycle_fn = MlirFunc(
        sym_name="dead_cycle",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q_comp",),
                            attrs=(),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^loop",
                    args=(),
                    ops=(
                        _patch_op(
                            "%ql",
                            "%q_comp",
                            cast(LqubitType, q_ty),
                            27,
                            2.1e-7,
                        ),
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^loop",),
                        ),
                    ),
                ),
            )
        ),
    )
    dead_cycle_mod = replace(base, functions=(dead_cycle_fn,))
    res_dead_cycle = run_pass_hazard(dead_cycle_mod, env)
    assert res_dead_cycle.passed, res_dead_cycle.diagnostics
    assert res_dead_cycle.T_prog_cyc == 0
    assert res_dead_cycle.H_max_cyc == 0
    assert res_dead_cycle.spec_cap_cyc == 0
    assert res_dead_cycle.program_eps_suffix_entry == 0.0
    _assert_stamped_matches_result(res_dead_cycle)
    assert res_dead_cycle.stamped_module is not None
    verified_dead_cycle = verify_parsed(res_dead_cycle.stamped_module)
    assert verified_dead_cycle.passed, verified_dead_cycle.diagnostics
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE not in {d.code for d in verified_dead_cycle.diagnostics}


def test_m4b_budget_and_horizon_failures_keep_stamped_module_and_metrics() -> None:
    base = _load_module()
    env = _golden_env(base)

    tight_budget = replace(base.budget, eps_max=1.0e-5)
    res_tight = run_pass_hazard(base, env, budget=tight_budget)
    assert not res_tight.passed
    assert {d.code for d in res_tight.diagnostics} == {ErrorCode.V5_BUDGET_EXCEEDED}
    assert res_tight.eps_wc is not None
    assert res_tight.eps_slack is not None
    assert abs(res_tight.eps_wc - 0.00027529) <= 1e-15
    assert res_tight.eps_slack < 0.0
    assert abs(res_tight.eps_slack - (-0.00026529)) <= 1e-15
    assert res_tight.stamped_module is not None
    assert res_tight.T_prog_cyc == 72
    assert res_tight.H_max_cyc == 45
    assert res_tight.stamped_module.schedule_verified is False
    _assert_stamped_matches_result(res_tight)
    tight_verified = verify_parsed(parse_mlir(canonicalize_mlir(res_tight.stamped_module)))
    assert not tight_verified.passed
    assert ErrorCode.V6_SCHEDULE_UNVERIFIED in {d.code for d in tight_verified.diagnostics}

    res_below = run_pass_hazard(base, env, d_buf_cyc=13)
    assert not res_below.passed
    assert {d.code for d in res_below.diagnostics} == {ErrorCode.V3_DBUF_TOO_SMALL}
    assert res_below.spec_cap_cyc == 13
    assert res_below.stamped_module is not None
    assert res_below.T_prog_cyc == 72
    assert res_below.stamped_module.schedule_verified is False
    assert res_below.eps_tail_overflow is not None
    assert abs(res_below.eps_tail_overflow - 0.00018) <= 1e-15
    _assert_stamped_matches_result(res_below)
    below_verified = verify_parsed(parse_mlir(canonicalize_mlir(res_below.stamped_module)))
    assert not below_verified.passed
    assert ErrorCode.V6_SCHEDULE_UNVERIFIED in {d.code for d in below_verified.diagnostics}

    res_above = run_pass_hazard(base, env, d_buf_cyc=33)
    assert not res_above.passed
    assert {d.code for d in res_above.diagnostics} == {ErrorCode.V3_DBUF_EXCEEDS_HW_MAX}
    assert res_above.spec_cap_cyc == 33
    assert res_above.stamped_module is not None
    assert res_above.T_prog_cyc == 72
    assert res_above.stamped_module.schedule_verified is False
    _assert_stamped_matches_result(res_above)
    above_verified = verify_parsed(parse_mlir(canonicalize_mlir(res_above.stamped_module)))
    assert not above_verified.passed
    assert ErrorCode.V6_SCHEDULE_UNVERIFIED in {d.code for d in above_verified.diagnostics}


def test_m4b_no_barrier_circuit_h_max_equals_t_prog() -> None:
    base = _load_module()
    env = _golden_env(base)
    fn = base.functions[0]
    q_ty = fn.params[0][1]
    q_param = fn.params[0]
    no_barrier_fn = MlirFunc(
        sym_name="no_barrier",
        params=(q_param,),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(q_param,),
                    ops=(
                        _patch_op("%q1", "%q_comp", cast(LqubitType, q_ty), 27, 2.1e-7),
                        _patch_op("%q2", "%q1", cast(LqubitType, q_ty), 18, 1.0e-5),
                        _patch_op("%q3", "%q2", cast(LqubitType, q_ty), 9, 0.0),
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q3",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    result = run_pass_hazard(replace(base, functions=(no_barrier_fn,)), env)
    assert result.passed, result.diagnostics
    assert result.T_prog_cyc == 54
    assert result.H_max_cyc == 54
    assert result.H_max_cyc == result.T_prog_cyc


def test_m4b_stamp_eps_suffix_standalone_and_validation() -> None:
    module = _load_module()
    fn = module.functions[0]
    blk = fn.body.blocks[0]
    ltc_indices = [idx for idx, op in enumerate(blk.ops) if op.op_name.startswith("ltc.")]
    custom_suffixes = {(fn.sym_name, blk.label, idx): float(idx + 1) for idx in ltc_indices}

    original_snapshot = module
    stamped = stamp_eps_suffix(module, custom_suffixes)
    assert module == original_snapshot
    assert stamped is not module
    for idx in ltc_indices:
        stamped_op = stamped.functions[0].body.blocks[0].ops[idx]
        original_op = module.functions[0].body.blocks[0].ops[idx]
        assert dict(stamped_op.attrs)["eps_suffix"] == float(idx + 1)
        assert dict(original_op.attrs)["eps_suffix"] != float(idx + 1)

    partial_mapping = dict(custom_suffixes)
    del partial_mapping[(fn.sym_name, blk.label, ltc_indices[0])]
    with pytest.raises(LtcError) as exc_missing:
        stamp_eps_suffix(module, partial_mapping)
    assert exc_missing.value.diagnostic.code == ErrorCode.V6_SCHEDULE_UNVERIFIED

    invalid_mapping = dict(custom_suffixes)
    invalid_mapping[(fn.sym_name, blk.label, ltc_indices[0])] = float("nan")
    with pytest.raises(LtcError) as exc_invalid:
        stamp_eps_suffix(module, invalid_mapping)
    assert exc_invalid.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    exact_map = compute_function_suffixes(fn, 1.9e-7)
    exact_stamped = stamp_eps_suffix(_strip_eps_suffix(module), exact_map)
    roundtrip = verify_parsed(parse_mlir(canonicalize_mlir(exact_stamped)))
    assert roundtrip.passed, roundtrip.diagnostics


def test_m4b_candidate_overrides_profile_budget_and_d_buf_cyc() -> None:
    base = _load_module()
    env = _golden_env(base)

    alt_profile = replace(base.profile, D_hw_max_cyc=13)
    alt_budget = replace(base.budget, eps_max=1.0e-5)
    result = run_pass_hazard(
        base,
        env,
        profile=alt_profile,
        budget=alt_budget,
    )
    assert not result.passed
    assert {d.code for d in result.diagnostics} == {
        ErrorCode.V3_DBUF_EXCEEDS_HW_MAX,
        ErrorCode.V5_BUDGET_EXCEEDED,
    }
    assert result.H_max_cyc == 45
    assert result.spec_cap_cyc == 14
    assert result.T_prog_cyc == 72
    assert result.eps_wc is not None
    assert result.eps_slack is not None
    assert abs(result.eps_slack - (-0.00026529)) <= 1e-15
    assert result.stamped_module is not None
    assert result.stamped_module.profile == alt_profile
    assert result.stamped_module.budget == alt_budget
    assert result.stamped_module.schedule_verified is False
    _assert_stamped_matches_result(result)
    override_verified = verify_parsed(parse_mlir(canonicalize_mlir(result.stamped_module)))
    assert not override_verified.passed
    assert ErrorCode.V6_SCHEDULE_UNVERIFIED in {d.code for d in override_verified.diagnostics}

    result_override_buf = run_pass_hazard(
        base,
        env,
        profile=alt_profile,
        budget=alt_budget,
        d_buf_cyc=13,
    )
    assert not result_override_buf.passed
    assert {d.code for d in result_override_buf.diagnostics} == {
        ErrorCode.V3_DBUF_TOO_SMALL,
        ErrorCode.V5_BUDGET_EXCEEDED,
    }
    assert result_override_buf.spec_cap_cyc == 13
    assert result_override_buf.stamped_module is not None
    assert result_override_buf.stamped_module.admitted.D_buf_cyc == 13
    assert result_override_buf.stamped_module.schedule_verified is False
    assert result_override_buf.eps_slack is not None
    assert abs(result_override_buf.eps_slack - (-0.00024529)) <= 1e-15
    _assert_stamped_matches_result(result_override_buf)


def test_m4b_f1_poisson_fault_events_and_hazard_arithmetic() -> None:
    base = _load_module()
    env = _golden_env(base)
    # lambda * T_prog = 0.033 -> Poisson upper quantile for beta_fault=1e-4 is 2.
    scaled_profile = replace(
        base.profile,
        lambda_fault_per_cyc=0.033 / 72.0,
    )
    result = run_pass_hazard(base, env, profile=scaled_profile)
    assert result.passed, result.diagnostics
    assert result.M_max == 2
    assert result.eps_event is not None
    assert abs(result.eps_event - 3.23e-6) <= 1e-15
    assert result.eps_fault_events is not None
    assert abs(result.eps_fault_events - 6.46e-6) <= 1e-15
    assert result.eps_tail_overflow is not None
    assert abs(result.eps_tail_overflow - 0.0002) <= 1e-15
    assert result.eps_wc is not None
    assert abs(result.eps_wc - 0.00028175) <= 1e-15
    assert result.stamped_module is not None
    assert result.stamped_module.admitted.M_max == 2
    _assert_stamped_matches_result(result)


def test_m4b_f4_full_preconditions_reject_invalid_attrs_and_gate() -> None:
    base = _load_module()
    env = _golden_env(base)
    variants: tuple[tuple[MlirModule, ErrorCode], ...] = (
        (_mutate_op_attr(base, remove=("branch_class",)), ErrorCode.PARSE_MLIR_SYNTAX),
        (_mutate_op_attr(base, remove=("component_id",)), ErrorCode.PARSE_MLIR_SYNTAX),
        (
            _mutate_op_attr(base, remove=("max_sink_cyc",), op_index=4),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
        (
            _mutate_op_attr(base, remove=("gate",), op_index=4),
            ErrorCode.LTC_INVALID_GATE,
        ),
        (
            _mutate_op_attr(base, set_values={"gate": "T"}, op_index=4),
            ErrorCode.LTC_INVALID_GATE,
        ),
    )
    for mutated, expected_code in variants:
        result = run_pass_hazard(mutated, env)
        _assert_failure_metrics_none(result)
        assert {d.code for d in result.diagnostics} == {expected_code}


def test_m4b_f5_envelope_resid_mismatch_fails_closed() -> None:
    base = _load_module()
    base0 = replace(
        base,
        resid_tmpl_id=0,
        envelope=replace(base.envelope, k_resid=0),
    )
    env0 = run_pass_envelope(
        base0.profile,
        base0.envelope,
        base0.template_lut,
        resid_tmpl_id=0,
    )
    assert env0.passed
    res_mismatch = run_pass_hazard(base, env0)
    _assert_failure_metrics_none(res_mismatch)
    assert {d.code for d in res_mismatch.diagnostics} == {ErrorCode.V2_INVALID_RESID_TMPL}

    tampered_env = EnvelopeSynthResult(
        required_d_buf_cyc=14,
        resid_tmpl_id=base.resid_tmpl_id,
        p_cyc_resid=9.9e-9,
        diagnostics=(),
    )
    res_tampered = run_pass_hazard(base, tampered_env)
    _assert_failure_metrics_none(res_tampered)
    assert {d.code for d in res_tampered.diagnostics} == {ErrorCode.V2_INVALID_P_CYC}


def test_m4b_f6_override_sources_and_fallback_consistency() -> None:
    base = _load_module()
    env = _golden_env(base)

    # Default d_buf source is required_d_buf_cyc and is stamped into admitted contract.
    module_stale_dbuf = replace(
        base,
        admitted=replace(base.admitted, D_buf_cyc=13),
    )
    res_default_dbuf = run_pass_hazard(module_stale_dbuf, env)
    assert res_default_dbuf.passed, res_default_dbuf.diagnostics
    assert res_default_dbuf.stamped_module is not None
    assert res_default_dbuf.stamped_module.admitted.D_buf_cyc == 14
    _assert_stamped_matches_result(res_default_dbuf)

    # Profile distance override is stamped into admitted_d so V9 merge fallback agrees.
    alt_profile = replace(base.profile, d=11)
    res_profile_d = run_pass_hazard(base, env, profile=alt_profile)
    assert res_profile_d.stamped_module is not None
    assert res_profile_d.stamped_module.profile == alt_profile
    assert res_profile_d.stamped_module.admitted.admitted_d == 11
    assert res_profile_d.k_merges == 1
    assert res_profile_d.required_pool == 153
    assert res_profile_d.max_merge_end_cyc == 45
    _assert_stamped_matches_result(res_profile_d)

    # Helper-level fallback uses explicit admitted_d, matching verifier V9 semantics.
    fn = base.functions[0]
    blk = fn.body.blocks[0]
    merge_idx = 2
    merge_op = replace(
        blk.ops[merge_idx],
        attrs=tuple((key, value) for key, value in blk.ops[merge_idx].attrs if key != "seam_d"),
    )
    ops = list(blk.ops)
    ops[merge_idx] = merge_op
    fallback_fn = replace(
        fn,
        body=MlirRegion(
            blocks=(
                replace(blk, ops=tuple(ops)),
                *fn.body.blocks[1:],
            )
        ),
    )
    from qt_ltc.verifier import extract_merge_scalars

    assert extract_merge_scalars((fallback_fn,), 11) == (1, 11 * (2 * 11 - 1), 36 + 11)


def test_m4b_f7_malformed_profile_and_negative_attrs_fail_closed() -> None:
    base = _load_module()
    env = _golden_env(base)

    bad_barrier_profile = replace(
        base.profile,
        barrier_set=cast(Any, 123),
    )
    res_barrier = run_pass_hazard(base, env, profile=bad_barrier_profile)
    _assert_failure_metrics_none(res_barrier)
    assert {d.code for d in res_barrier.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    for bad_profile in (
        replace(base.profile, lambda_fault_per_cyc=float("nan")),
        replace(base.profile, n_detect_cyc=cast(Any, -1)),
        replace(base.profile, t_solve_wc_ns=cast(Any, True)),
        replace(base.profile, tau_se_ns=0),
    ):
        res = run_pass_hazard(base, env, profile=bad_profile)
        _assert_failure_metrics_none(res)
        assert {d.code for d in res.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    for bad_budget in (
        replace(base.budget, alpha_cut=0.0),
        replace(base.budget, beta_fault=0.0),
    ):
        res_budget = run_pass_hazard(base, env, budget=bad_budget)
        _assert_failure_metrics_none(res_budget)
        assert {d.code for d in res_budget.diagnostics} == {ErrorCode.V5_BUDGET_NOT_CONSERVED}

    for mutated in (
        _mutate_op_attr(base, set_values={"latency_cyc": -1}),
        _mutate_op_attr(base, set_values={"error_cost": -1.0e-6}),
    ):
        res_negative = run_pass_hazard(mutated, env)
        _assert_failure_metrics_none(res_negative)
        assert {d.code for d in res_negative.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}


def test_m4b_f3_pass3_result_witness_stamping_and_trace_consistency() -> None:
    base = _load_module()
    env = _golden_env(base)
    result = run_pass_hazard(base, env)
    assert result.passed, result.diagnostics
    assert result.stamped_module is not None

    template: dict[str, Any] = json.loads(VALID_WITNESS.read_text(encoding="utf-8"))
    admitted = result.stamped_module.admitted
    selected = template["selected"]
    selected["D_buf_cyc"] = admitted.D_buf_cyc
    selected["H_max_cyc"] = admitted.H_max_cyc
    selected["spec_cap_cyc"] = admitted.spec_cap_cyc
    selected["T_prog_cyc"] = admitted.T_prog_cyc
    selected["M_max"] = admitted.M_max
    arithmetic = selected["arithmetic"]
    arithmetic["program_eps_suffix_entry"] = result.program_eps_suffix_entry
    arithmetic["eps_fault_events"] = result.eps_fault_events
    arithmetic["eps_tail_overflow"] = result.eps_tail_overflow
    arithmetic["eps_wc"] = admitted.eps_wc
    arithmetic["eps_slack"] = admitted.eps_slack
    selected["stall_verdict"]["eps_slack"] = admitted.eps_slack

    for pass_record in template["passes"]:
        if pass_record["name"] == "ltc-hazard-verify":
            pass_record["program_eps_suffix_entry"] = result.program_eps_suffix_entry
            pass_record["tail_excerpt_eps_suffix"] = result.program_eps_suffix_entry

    template["candidates_trace"] = [
        {
            "d": admitted.admitted_d,
            "pool": admitted.admitted_pool,
            "stage": "stall",
            "status": "ADMIT_CANDIDATE",
            "eps_wc": admitted.eps_wc,
            "D_buf_cyc": admitted.D_buf_cyc,
            "pr_any_timeout": selected["stall_verdict"]["pr_any_timeout"],
        }
    ]
    template["selected_objective_value"] = admitted.eps_wc

    bundle = assemble_and_stamp_artifacts(
        result.stamped_module,
        template,
        artifact_scope="mlir_only",
    )
    verified = verify_parsed(
        parse_mlir(bundle.stamped_mlir_text),
        witness=bundle.stamped_witness,
    )
    assert verified.passed, verified.diagnostics
    selected_stamped = cast(dict[str, Any], bundle.stamped_witness["selected"])
    assert selected_stamped["H_max_cyc"] == result.H_max_cyc
    assert selected_stamped["spec_cap_cyc"] == result.spec_cap_cyc
    assert selected_stamped["T_prog_cyc"] == result.T_prog_cyc
    assert selected_stamped["M_max"] == result.M_max
    stamped_arithmetic = cast(dict[str, Any], selected_stamped["arithmetic"])
    assert stamped_arithmetic["eps_wc"] == result.eps_wc
    assert stamped_arithmetic["eps_slack"] == result.eps_slack
    assert stamped_arithmetic["eps_fault_events"] == result.eps_fault_events
    assert stamped_arithmetic["eps_tail_overflow"] == result.eps_tail_overflow
    stamped_trace = cast(list[Any], bundle.stamped_witness["candidates_trace"])
    assert stamped_trace[0]["eps_wc"] == result.eps_wc


def test_m4b_f1_large_program_iterative_dp_no_recursion_error() -> None:
    base = _load_module()
    env = _golden_env(base)
    q_param = base.functions[0].params[0]
    q_ty = cast(LqubitType, q_param[1])
    ops: list[MlirOp] = []
    previous = q_param[0]
    for idx in range(2000):
        result_name = f"%q{idx}"
        ops.append(_patch_op(result_name, previous, q_ty, 1, 0.0))
        previous = result_name
    ops.append(MlirOp(op_name="func.return", results=(), operands=(previous,), attrs=()))
    fn = MlirFunc(
        sym_name="large_linear",
        params=(q_param,),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(MlirBlock(label="^entry", args=(q_param,), ops=tuple(ops)),)),
    )
    assert compute_t_prog_cyc((fn,)) == 2000
    assert compute_h_max_cyc((fn,), ()) == 2000

    result = run_pass_hazard(replace(base, functions=(fn,)), env)
    assert result.passed, result.diagnostics
    assert result.T_prog_cyc == 2000
    assert result.H_max_cyc == 2000
    assert result.stamped_module is not None
    roundtrip = verify_parsed(parse_mlir(canonicalize_mlir(result.stamped_module)))
    assert roundtrip.passed, roundtrip.diagnostics


def test_m4b_f2_exact_poisson_quantile_across_mu_threshold_and_tails() -> None:
    cases: tuple[tuple[float, float, int], ...] = (
        (700.1, 0.01, 762),
        (1000.0, 0.01, 1074),
        (1000.0, 1.0e-4, 1120),
        (2000.0, 1.0e-4, 2168),
        (10000.0, 1.0e-4, 10374),
        (100000.0, 0.05, 100520),
        (0.033, 1.0e-4, 2),
        (0.0, 1.0e-4, 0),
    )
    for mu, beta_fault, expected in cases:
        assert _poisson_upper_quantile(mu, beta_fault) == expected, (mu, beta_fault)

    assert _poisson_cdf(1119, 1000.0) < 0.9999
    assert _poisson_cdf(1120, 1000.0) >= 0.9999


def test_m4b_f4_v1_v2_envelope_template_preconditions() -> None:
    base = _load_module()
    env = _golden_env(base)

    tampered_k_resid = replace(
        base,
        envelope=replace(base.envelope, k_resid=0),
    )
    variants: tuple[tuple[MlirModule, ErrorCode], ...] = (
        (tampered_k_resid, ErrorCode.V2_INVALID_RESID_TMPL),
        (
            replace(
                base,
                template_lut=(replace(base.template_lut[0], p_cyc=0.0), *base.template_lut[1:]),
            ),
            ErrorCode.V2_INVALID_P_CYC,
        ),
        (
            replace(
                base,
                template_lut=(*base.template_lut, replace(base.template_lut[0], p_cyc=1.1e-9)),
            ),
            ErrorCode.V2_DUPLICATE_TEMPLATE_ID,
        ),
        (
            replace(base, profile=replace(base.profile, t_dec_table=())),
            ErrorCode.V2_DEFF_BELOW_FLOOR,
        ),
        (
            replace(base, admitted=replace(base.admitted, admitted_d=10)),
            ErrorCode.V1_DISTANCE_MISMATCH,
        ),
    )
    for mutated, expected_code in variants:
        result = run_pass_hazard(mutated, env)
        _assert_failure_metrics_none(result)
        assert {d.code for d in result.diagnostics} == {expected_code}


def test_m4b_f5_negative_attrs_verifier_reachable_and_unreachable() -> None:
    base = _load_module()
    env = _golden_env(base)
    q_param = base.functions[0].params[0]
    q_ty = cast(LqubitType, q_param[1])

    for key, value in (("latency_cyc", -1), ("error_cost", -1.0e-6)):
        mutated = _mutate_op_attr(base, set_values={key: value})
        reachable = verify_parsed(mutated)
        assert not reachable.passed
        assert ErrorCode.PARSE_MLIR_SYNTAX in {d.code for d in reachable.diagnostics}

        dead_op = MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_dead", q_ty),),
            operands=(q_param[0],),
            attrs=tuple(
                (attr_key, value if attr_key == key else attr_value)
                for attr_key, attr_value in base.functions[0].body.blocks[0].ops[1].attrs
            ),
        )
        dead_fn = MlirFunc(
            sym_name="negative_dead",
            params=(q_param,),
            result_types=(q_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(q_param,),
                        ops=(
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=(q_param[0],),
                                attrs=(),
                            ),
                        ),
                    ),
                    MlirBlock(
                        label="^dead",
                        args=(),
                        ops=(
                            dead_op,
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=("%q_dead",),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        )
        dead_module = replace(base, functions=(dead_fn,))
        unreachable = verify_parsed(dead_module)
        assert not unreachable.passed
        assert ErrorCode.PARSE_MLIR_SYNTAX in {d.code for d in unreachable.diagnostics}

        pass_result = run_pass_hazard(mutated, env)
        _assert_failure_metrics_none(pass_result)
        assert {d.code for d in pass_result.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}


def test_m4b_pass_hazard_has_no_forbidden_imports() -> None:
    tree = ast.parse(PASS_HAZARD_PATH.read_text(encoding="utf-8"), filename=str(PASS_HAZARD_PATH))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                assert top not in FORBIDDEN_IMPORTS, f"pass_hazard.py imports {top}"
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            top = node.module.split(".", 1)[0]
            assert top not in FORBIDDEN_IMPORTS, f"pass_hazard.py imports {top}"


def _build_forked_cfg_module(
    base: MlirModule,
    *,
    first_target: str,
    second_target: str,
    branch_latencies: dict[str, int],
    diamond_join: bool = False,
) -> MlirModule:
    q_ty = LqubitType(family="rotated_surface", d=base.profile.d, orient="xz")
    blocks: tuple[MlirBlock, ...]

    if diamond_join:
        blocks = (
            MlirBlock(
                label="^entry",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.cond_br",
                        results=(),
                        operands=("%cond",),
                        attrs=(("operand_segment_sizes", (1, 0, 0)),),
                        successors=(first_target, second_target),
                    ),
                ),
            ),
            MlirBlock(
                label="^a",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(),
                        attrs=(),
                        successors=("^join",),
                    ),
                ),
            ),
            MlirBlock(
                label="^b",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(),
                        attrs=(),
                        successors=("^join",),
                    ),
                ),
            ),
            MlirBlock(
                label="^join",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.cond_br",
                        results=(),
                        operands=("%cond",),
                        attrs=(("operand_segment_sizes", (1, 0, 0)),),
                        successors=("^la", "^lb"),
                    ),
                ),
            ),
            MlirBlock(
                label="^la",
                args=(),
                ops=(
                    _patch_op("%qa", "%q", q_ty, branch_latencies["a"], 1.0e-7),
                    MlirOp(
                        op_name="func.return",
                        results=(),
                        operands=("%qa",),
                        attrs=(),
                    ),
                ),
            ),
            MlirBlock(
                label="^lb",
                args=(),
                ops=(
                    _patch_op("%qb", "%q", q_ty, branch_latencies["b"], 1.0e-7),
                    MlirOp(
                        op_name="func.return",
                        results=(),
                        operands=("%qb",),
                        attrs=(),
                    ),
                ),
            ),
        )
    else:
        blocks = (
            MlirBlock(
                label="^entry",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.cond_br",
                        results=(),
                        operands=("%cond",),
                        attrs=(("operand_segment_sizes", (1, 0, 0)),),
                        successors=(first_target, second_target),
                    ),
                ),
            ),
            MlirBlock(
                label="^a",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(),
                        attrs=(),
                        successors=("^la",),
                    ),
                ),
            ),
            MlirBlock(
                label="^b",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(),
                        attrs=(),
                        successors=("^lb",),
                    ),
                ),
            ),
            MlirBlock(
                label="^la",
                args=(),
                ops=(
                    _patch_op("%qa", "%q", q_ty, branch_latencies["a"], 1.0e-7),
                    MlirOp(
                        op_name="func.return",
                        results=(),
                        operands=("%qa",),
                        attrs=(),
                    ),
                ),
            ),
            MlirBlock(
                label="^lb",
                args=(),
                ops=(
                    _patch_op("%qb", "%q", q_ty, branch_latencies["b"], 1.0e-7),
                    MlirOp(
                        op_name="func.return",
                        results=(),
                        operands=("%qb",),
                        attrs=(),
                    ),
                ),
            ),
        )

    fn = MlirFunc(
        sym_name="fork_entry",
        params=(("%q", q_ty), ("%cond", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=blocks),
    )
    return replace(base, functions=(fn,))


def test_m4b3_f1_poisson_lower_tail_cdf_and_quantile_exact() -> None:
    cases: list[tuple[float, float, int]] = [
        (1000.0, 0.9, 960),
        (1000.0, 0.99, 927),
        (1000.0, 0.999, 904),
        (2000.0, 0.99, 1897),
        (2000.0, 0.999, 1863),
        (10000.0, 0.9, 9872),
        (10000.0, 0.99, 9768),
        (10000.0, 0.999, 9692),
    ]
    for mu, beta, expected_q in cases:
        assert _poisson_upper_quantile(mu, beta) == expected_q
        assert _poisson_cdf(expected_q - 1, mu) < 1.0 - beta <= _poisson_cdf(expected_q, mu)

    assert _poisson_cdf(0, 1000.0) == 0.0
    cdfs = [_poisson_cdf(k, 1000.0) for k in (880, 904, 927, 960, 1000, 1050)]
    assert all(0.0 <= cdfs[i] <= cdfs[i + 1] <= 1.0 for i in range(len(cdfs) - 1))

    base = _load_module()
    q_ty = LqubitType(family="rotated_surface", d=base.profile.d, orient="xz")
    big_fn = MlirFunc(
        sym_name="high_mu_fn",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(
                        _patch_op("%q1", "%q", q_ty, 1_000_000, 1.0e-7),
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q1",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    high_mu_prof = replace(base.profile, lambda_fault_per_cyc=1.0e-3)

    # With mu = 1000.0 and beta_fault = 0.99, M_max = 927 (not 0).
    passing_mod = replace(
        base,
        profile=high_mu_prof,
        budget=replace(base.budget, eps_max=0.5, beta_fault=0.99),
        functions=(big_fn,),
    )
    pass_res = run_pass_hazard(passing_mod, _golden_env(passing_mod))
    assert pass_res.passed, [d.message for d in pass_res.diagnostics]
    assert pass_res.M_max == 927
    assert pass_res.eps_fault_events is not None
    assert pass_res.eps_fault_events > 0.0

    # Tightening eps_max below eps_wc (which includes M_max * d_eps_drop) fails V5.
    failing_mod = replace(
        base,
        profile=high_mu_prof,
        budget=replace(base.budget, eps_max=1.0e-4, beta_fault=0.99),
        functions=(big_fn,),
    )
    fail_res = run_pass_hazard(failing_mod, _golden_env(failing_mod))
    assert not fail_res.passed
    assert fail_res.M_max == 927
    assert fail_res.eps_slack is not None and fail_res.eps_slack < 0.0
    assert ErrorCode.V5_BUDGET_EXCEEDED in {d.code for d in fail_res.diagnostics}


def test_m4b3_f2_cfg_fork_before_first_ltc_op_all_paths() -> None:
    base = _load_module()
    latencies = {"a": 100, "b": 10}

    mod_ab = _build_forked_cfg_module(
        base, first_target="^a", second_target="^b", branch_latencies=latencies
    )
    mod_ba = _build_forked_cfg_module(
        base, first_target="^b", second_target="^a", branch_latencies=latencies
    )
    mod_diamond = _build_forked_cfg_module(
        base,
        first_target="^a",
        second_target="^b",
        branch_latencies=latencies,
        diamond_join=True,
    )

    for mod in (mod_ab, mod_ba, mod_diamond):
        assert compute_t_prog_cyc(mod.functions) == 100
        assert compute_h_max_cyc(mod.functions, mod.profile.barrier_set) == 100
        res = run_pass_hazard(mod, _golden_env(mod))
        assert res.passed, [d.message for d in res.diagnostics]
        assert res.T_prog_cyc == 100
        assert res.H_max_cyc == 100
        assert res.M_max is not None


def test_m4b3_f3_extreme_mu_rejected_without_hang() -> None:
    for bad_mu in (1.0e9, float("inf")):
        try:
            _poisson_cdf(10, bad_mu)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError from _poisson_cdf for mu={bad_mu}")

        try:
            _poisson_upper_quantile(bad_mu, 0.01)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Expected ValueError from _poisson_upper_quantile for mu={bad_mu}"
            )

    base = _load_module()
    q_ty = LqubitType(family="rotated_surface", d=base.profile.d, orient="xz")
    huge_fn = MlirFunc(
        sym_name="extreme_mu_fn",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(
                        _patch_op("%q1", "%q", q_ty, 30_000_000, 1.0e-7),
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q1",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    mutated = replace(
        base,
        profile=replace(base.profile, lambda_fault_per_cyc=0.5),
        functions=(huge_fn,),
    )
    res = run_pass_hazard(mutated, _golden_env(mutated))
    _assert_failure_metrics_none(res)
    assert {d.code for d in res.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}


def test_m4b3_f4_reconciles_envelope_required_d_buf_with_v3() -> None:
    base = _load_module()
    env = _golden_env(base)
    tampered_env = replace(env, required_d_buf_cyc=0)

    # Zero cond_clifford.max_sink_cyc so V4 does not obscure V3 reconciliation failure.
    new_funcs: list[MlirFunc] = []
    for fn in base.functions:
        new_blocks: list[MlirBlock] = []
        for blk in fn.body.blocks:
            new_ops: list[MlirOp] = []
            for op in blk.ops:
                if op.op_name == "ltc.cond_clifford":
                    new_attrs = tuple((k, 0 if k == "max_sink_cyc" else v) for k, v in op.attrs)
                    new_ops.append(replace(op, attrs=new_attrs))
                else:
                    new_ops.append(op)
            new_blocks.append(replace(blk, ops=tuple(new_ops)))
        new_funcs.append(replace(fn, body=MlirRegion(blocks=tuple(new_blocks))))

    mutated = replace(
        base,
        admitted=replace(base.admitted, D_buf_cyc=0),
        functions=tuple(new_funcs),
    )
    res = run_pass_hazard(mutated, tampered_env)
    _assert_failure_metrics_none(res)
    assert {d.code for d in res.diagnostics} == {ErrorCode.V3_DBUF_UNDERPROVISIONED}

    # Even with intact D_buf_cyc=14, tampering required_d_buf_cyc alone fails reconciliation.
    res_only_tampered_env = run_pass_hazard(base, tampered_env)
    _assert_failure_metrics_none(res_only_tampered_env)
    assert {d.code for d in res_only_tampered_env.diagnostics} == {
        ErrorCode.V3_DBUF_UNDERPROVISIONED
    }


def test_m4b3_f5_negative_error_cost_message_and_witness_note() -> None:
    base = _load_module()
    fn = base.functions[0]
    new_ops: list[MlirOp] = []
    replaced = False
    for op in fn.body.blocks[0].ops:
        if not replaced and op.op_name.startswith("ltc."):
            new_attrs = tuple((k, -1.0e-6 if k == "error_cost" else v) for k, v in op.attrs)
            new_ops.append(replace(op, attrs=new_attrs))
            replaced = True
        else:
            new_ops.append(op)
    assert replaced

    mutated = replace(
        base,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        replace(fn.body.blocks[0], ops=tuple(new_ops)),
                        *fn.body.blocks[1:],
                    )
                ),
            ),
            *base.functions[1:],
        ),
    )
    res = verify_parsed(mutated)
    assert not res.passed
    assert any(
        d.code == ErrorCode.PARSE_MLIR_SYNTAX and d.expected == "non-negative finite float"
        for d in res.diagnostics
    )

    # Docstring/contract check: run_pass_hazard leaves admitted.witness_hash stale
    # until assemble_and_stamp_artifacts signs the final witness.
    stale_hash = "sha256:" + ("0" * 64)
    stale_mod = replace(base, admitted=replace(base.admitted, witness_hash=stale_hash))
    hazard_res = run_pass_hazard(stale_mod, _golden_env(stale_mod))
    assert hazard_res.passed, [d.message for d in hazard_res.diagnostics]
    assert hazard_res.stamped_module is not None
    assert hazard_res.stamped_module.admitted.witness_hash == stale_hash

    witness_path = (
        Path(__file__).resolve().parents[1]
        / "fixtures"
        / "valid"
        / "distributed_t_gadget_tail.witness.json"
    )
    witness_template = json.loads(witness_path.read_text(encoding="utf-8"))
    selected = witness_template["selected"]
    selected["H_max_cyc"] = hazard_res.H_max_cyc
    selected["spec_cap_cyc"] = hazard_res.spec_cap_cyc
    selected["T_prog_cyc"] = hazard_res.T_prog_cyc
    selected["M_max"] = hazard_res.M_max
    arithmetic = selected["arithmetic"]
    arithmetic["program_eps_suffix_entry"] = hazard_res.program_eps_suffix_entry
    arithmetic["eps_fault_events"] = hazard_res.eps_fault_events
    arithmetic["eps_tail_overflow"] = hazard_res.eps_tail_overflow
    arithmetic["eps_wc"] = hazard_res.eps_wc
    arithmetic["eps_slack"] = hazard_res.eps_slack
    stall = selected["stall_verdict"]
    stall["eps_slack"] = hazard_res.eps_slack
    bundle = assemble_and_stamp_artifacts(hazard_res.stamped_module, witness_template)
    assert bundle.witness_hash != stale_hash
    assert bundle.witness_hash.startswith("sha256:")
    assert parse_mlir(bundle.stamped_mlir_text).admitted.witness_hash == bundle.witness_hash


def test_m4b4_f1_tiny_beta_fault_no_hang_and_exact_quantile() -> None:
    cases: list[tuple[float, float, int]] = [
        (10.0, 1.0e-16, 46),
        (10.0, 1.0e-17, 47),
        (10.0, 1.0e-18, 48),
        (10.0, 1.0e-100, 135),
        (10.0, 1.0e-300, 287),
        (700.0, 1.0e-18, 944),
        (700.1, 1.0e-18, 944),
        (1000.0, 1.0e-50, 1508),
        (1.0e-9, 1.0e-18, 1),
    ]
    for mu, beta, expected_q in cases:
        q = _poisson_upper_quantile(mu, beta)
        assert q == expected_q
        assert _poisson_log_sf(q, mu) <= math.log(beta)
        if q > math.floor(mu):
            assert _poisson_log_sf(q - 1, mu) > math.log(beta)

    assert _poisson_cdf(60, 10.0) == 1.0

    for bad_beta in (0.0, -1.0e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            _poisson_upper_quantile(10.0, bad_beta)

    base = _load_module()
    q_ty = LqubitType(family="rotated_surface", d=base.profile.d, orient="xz")
    fn = MlirFunc(
        sym_name="tiny_beta_fn",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^b0",
                    args=(),
                    ops=(
                        _patch_op("%q1", "%q", q_ty, 100, 1.0e-7),
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q1",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    prof = replace(base.profile, lambda_fault_per_cyc=0.1)
    for beta, expected_m_max in ((1.0e-16, 46), (1.0e-17, 47), (1.0e-18, 48)):
        mod = replace(
            base,
            profile=prof,
            budget=replace(base.budget, eps_max=0.5, beta_fault=beta),
            functions=(fn,),
        )
        res = run_pass_hazard(mod, _golden_env(mod))
        assert res.passed, res.diagnostics
        assert res.T_prog_cyc == 100
        assert res.M_max == expected_m_max


def test_m4b4_f2_deep_block_chain_iterative_no_recursion_error() -> None:
    base = _load_module()
    # Keep per-op hazard small across 1,500 blocks so budget conservation passes.
    clean_base = replace(
        base,
        resid_tmpl_id=0,
        envelope=replace(base.envelope, k_resid=0),
    )
    q_ty = LqubitType(family="rotated_surface", d=clean_base.profile.d, orient="xz")
    chain_len = 1500

    # 1. Pure branch-only chain (1,499 empty cf.br hops -> terminal ltc op)
    branch_blocks: list[MlirBlock] = []
    for i in range(chain_len - 1):
        branch_blocks.append(
            MlirBlock(
                label=f"^b{i}",
                args=(),
                ops=(
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(),
                        attrs=(),
                        successors=(f"^b{i + 1}",),
                    ),
                ),
            )
        )
    branch_blocks.append(
        MlirBlock(
            label=f"^b{chain_len - 1}",
            args=(),
            ops=(
                _patch_op("%qlast", "%q0", q_ty, 100, 1.0e-7),
                MlirOp(
                    op_name="func.return",
                    results=(),
                    operands=("%qlast",),
                    attrs=(),
                ),
            ),
        )
    )
    branch_mod = replace(
        clean_base,
        functions=(
            MlirFunc(
                sym_name="deep_branch_chain",
                params=(("%q0", q_ty),),
                result_types=(q_ty,),
                body=MlirRegion(blocks=tuple(branch_blocks)),
            ),
        ),
    )
    branch_res = run_pass_hazard(branch_mod, _golden_env(branch_mod))
    assert branch_res.passed, branch_res.diagnostics
    assert branch_res.T_prog_cyc == 100
    assert branch_res.H_max_cyc == 100
    assert branch_res.stamped_module is not None
    assert verify_parsed(branch_res.stamped_module).passed

    # 2. 1,500 blocks each containing an ltc.patch_rotate op in a single chain.
    ltc_blocks: list[MlirBlock] = []
    for i in range(chain_len):
        in_name = "%q0" if i == 0 else f"%q{i}"
        out_name = f"%q{i + 1}"
        ops_list: list[MlirOp] = [_patch_op(out_name, in_name, q_ty, 1, 1.0e-9)]
        if i < chain_len - 1:
            ops_list.append(
                MlirOp(
                    op_name="cf.br",
                    results=(),
                    operands=(),
                    attrs=(),
                    successors=(f"^b{i + 1}",),
                )
            )
        else:
            ops_list.append(
                MlirOp(
                    op_name="func.return",
                    results=(),
                    operands=(out_name,),
                    attrs=(),
                )
            )
        ltc_blocks.append(MlirBlock(label=f"^b{i}", args=(), ops=tuple(ops_list)))
    ltc_chain_mod = replace(
        clean_base,
        functions=(
            MlirFunc(
                sym_name="deep_ltc_chain",
                params=(("%q0", q_ty),),
                result_types=(q_ty,),
                body=MlirRegion(blocks=tuple(ltc_blocks)),
            ),
        ),
    )
    ltc_res = run_pass_hazard(ltc_chain_mod, _golden_env(ltc_chain_mod))
    assert ltc_res.passed, ltc_res.diagnostics
    assert ltc_res.T_prog_cyc == chain_len
    assert ltc_res.H_max_cyc == chain_len
    assert ltc_res.stamped_module is not None
    assert verify_parsed(ltc_res.stamped_module).passed

    # 3. 1,500-block reachable cycle (^b0 -> ^b1 -> ... -> ^b1499 -> ^b1) fails closed without RecursionError.
    cycle_blocks: list[MlirBlock] = [
        MlirBlock(
            label="^b0",
            args=(),
            ops=(
                _patch_op("%q1", "%q0", q_ty, 1, 1.0e-9),
                MlirOp(
                    op_name="cf.cond_br",
                    results=(),
                    operands=("%cond",),
                    attrs=(("operand_segment_sizes", (1, 0, 0)),),
                    successors=("^b1", "^exit"),
                ),
            ),
        ),
        *ltc_blocks[1:-1],
        MlirBlock(
            label=f"^b{chain_len - 1}",
            args=(),
            ops=(
                _patch_op(f"%q{chain_len}", f"%q{chain_len - 1}", q_ty, 1, 1.0e-9),
                MlirOp(
                    op_name="cf.br",
                    results=(),
                    operands=(),
                    attrs=(),
                    successors=("^b1",),
                ),
            ),
        ),
        MlirBlock(
            label="^exit",
            args=(),
            ops=(
                MlirOp(
                    op_name="func.return",
                    results=(),
                    operands=("%q1",),
                    attrs=(),
                ),
            ),
        ),
    ]
    cycle_mod = replace(
        clean_base,
        functions=(
            MlirFunc(
                sym_name="deep_cycle_chain",
                params=(("%q0", q_ty), ("%cond", "i1")),
                result_types=(q_ty,),
                body=MlirRegion(blocks=tuple(cycle_blocks)),
            ),
        ),
    )
    cycle_res = run_pass_hazard(cycle_mod, _golden_env(cycle_mod))
    _assert_failure_metrics_none(cycle_res)
    assert ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE in {d.code for d in cycle_res.diagnostics}


def test_m4b4_f3_compute_required_d_buf_cyc_input_guards() -> None:
    base = _load_module()
    prof = base.profile
    lut = base.template_lut

    with pytest.raises(LtcError) as empty_exc:
        compute_required_d_buf_cyc(prof, ())
    assert empty_exc.value.diagnostic.code == ErrorCode.V3_DBUF_UNDERPROVISIONED

    for bad_tau in (0, -100, cast(Any, True)):
        with pytest.raises(LtcError) as exc_info:
            compute_required_d_buf_cyc(replace(prof, tau_se_ns=bad_tau), lut)
        assert exc_info.value.diagnostic.code == ErrorCode.V3_DBUF_UNDERPROVISIONED

    for bad_io in (-1, cast(Any, False)):
        with pytest.raises(LtcError) as exc_info:
            compute_required_d_buf_cyc(replace(prof, t_io_ns=bad_io), lut)
        assert exc_info.value.diagnostic.code == ErrorCode.V3_DBUF_UNDERPROVISIONED

    with pytest.raises(LtcError) as dec0_exc:
        compute_required_d_buf_cyc(replace(prof, t_dec0_ns=-1), lut)
    assert dec0_exc.value.diagnostic.code == ErrorCode.V3_DBUF_UNDERPROVISIONED

    for bad_tdec in (-5, cast(Any, True)):
        bad_lut = (replace(lut[0], t_dec_ns=bad_tdec), *lut[1:])
        with pytest.raises(LtcError) as tmpl_exc:
            compute_required_d_buf_cyc(prof, bad_lut)
        assert tmpl_exc.value.diagnostic.code == ErrorCode.V3_DBUF_UNDERPROVISIONED

    # End-to-end verify_parsed surfaces structured diagnostic instead of raw TypeError/ValueError.
    bad_mod = replace(base, profile=replace(prof, t_io_ns=-1))
    res = verify_parsed(bad_mod)
    assert not res.passed
    assert ErrorCode.V3_DBUF_UNDERPROVISIONED in {d.code for d in res.diagnostics}


def test_m4b4_f4_spec_documents_mu_ceiling_and_log_sf_tail() -> None:
    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    assert "10^7" in spec_text
    assert "log-space survival arithmetic" in spec_text


def test_m4b5_f1_float_t_dec_ns_returns_structured_failure() -> None:
    base = _load_module()
    env = _golden_env(base)
    bad_lut = (
        replace(base.template_lut[0], t_dec_ns=cast(Any, 6566.0)),
        *base.template_lut[1:],
    )
    mutated = replace(base, template_lut=bad_lut)
    res = run_pass_hazard(mutated, env)
    assert res.passed is False
    assert res.stamped_module is None
    _assert_failure_metrics_none(res)
    assert ErrorCode.V3_DBUF_UNDERPROVISIONED in {d.code for d in res.diagnostics}
