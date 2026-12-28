from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.core import (
    ErrorCode,
    LtcError,
    canonicalize_mlir,
    compute_verified_ir_hash,
    compute_witness_hash,
    parse_mlir,
)
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
from qt_ltc.core.model import (
    LqubitType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
)
from qt_ltc.sim import (
    BufferManager,
    CommitSeamEvent,
    ComponentState,
    DefectEvent,
    EpochCommitEvent,
    EpochFence,
    EpochRequestEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ScheduledStressEvent,
    SimConfig,
    SimEffectRecord,
    SimEvent,
    SimScheduler,
    TransitionContext,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
    compute_n_idle_max_cyc,
    compute_t_cross_cyc,
    compute_t_expire_for_fidelity,
    herald_pair,
    simulate,
    transition,
)
from qt_ltc.sim.simulator import (
    _choose_func_worst_case_path,
    _PlannedOp,
    _seeded_path,
    _SimRuntime,
)
from qt_ltc.verifier import validate_sim_audit_log_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_QIR = VALID_DIR / "distributed_t_gadget_tail.ll"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"

CYCLE_HAZARD = 1.9e-7


def _golden_texts() -> tuple[str, str]:
    return (
        GOLDEN_MLIR.read_text(encoding="utf-8"),
        GOLDEN_WITNESS.read_text(encoding="utf-8"),
    )


def _golden_module() -> MlirModule:
    return parse_mlir(GOLDEN_MLIR.read_text(encoding="utf-8"))


def _golden_context() -> TransitionContext:
    module = _golden_module()
    return TransitionContext(
        envelope=module.envelope,
        policy=module.policy,
        profile=module.profile,
        admitted=module.admitted,
        templates=module.template_lut,
        active_patches=module.active_patches,
        resid_template_id=module.resid_tmpl_id,
    )


def _patch_op(
    result: str,
    operand: str,
    q_ty: LqubitType,
    *,
    latency: int = 9,
    error_cost: float = 0.0,
    eps_suffix: float = 0.0,
    component_id: int | None = 0,
) -> MlirOp:
    attrs: list[tuple[str, Any]] = [("branch_class", "pauli_deferred")]
    if component_id is not None:
        attrs.append(("component_id", component_id))
    attrs.extend(
        [
            ("error_cost", error_cost),
            ("eps_suffix", eps_suffix),
            ("latency_cyc", latency),
        ]
    )
    attrs.sort(key=lambda pair: pair[0])
    return MlirOp(
        op_name="ltc.patch_rotate",
        results=((result, q_ty),),
        operands=(operand,),
        attrs=tuple(attrs),
    )


def _stamp_bundle(module: MlirModule) -> tuple[str, str]:
    witness_map = cast(
        dict[str, Any],
        json.loads(GOLDEN_WITNESS.read_text(encoding="utf-8")),
    )
    signed = copy.deepcopy(witness_map)
    signed["verified_ir_hash"] = compute_verified_ir_hash(module)
    signed["witness_hash"] = compute_witness_hash(cast(dict[str, JsonValue], signed))
    stamped = replace(
        module,
        admitted=replace(module.admitted, witness_hash=str(signed["witness_hash"])),
    )
    return canonicalize_mlir(stamped, blank_witness_hash=False), json.dumps(signed)


def test_m5a_f1_stale_stress_event_cycle_restamped() -> None:
    mlir_text, witness_text = _golden_texts()
    # Deliberately set inner event.cycle != scheduled outer cycle across stress types.
    result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                8,
                DefectEvent(
                    cycle=99,
                    component_id=0,
                    delta_new=(1, 2, 3, 4),
                    fault_class="data",
                    cluster_size=4,
                ),
            ),
            (
                9,
                HeraldEvent(cycle=123, f0=0.985),
            ),
        ],
    )
    assert result.verdict == "ABORTED"
    assert len(result.incidents) == 1
    assert result.incidents[0].cycle == 8
    assert result.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"

    epoch_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            ScheduledStressEvent(
                cycle=8,
                event=EpochRequestEvent(
                    cycle=1,
                    component_id=0,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0005),),
                ),
            ),
        ],
    )
    assert epoch_result.verdict == "PASS"
    assert epoch_result.epochs_committed == 1
    assert len(epoch_result.incidents) == 1
    # Deadline is cycle 8 + D_buf_cyc(14) = 22, rounded up to admitted_d(9) -> 27;
    # had stale inner cycle=1 been used, timeout would have fired at 15/18 instead.
    assert epoch_result.incidents[0].cycle == 27

    herald_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (9, HeraldEvent(cycle=123, f0=0.985, slot_id=7)),
        ],
    )
    assert len(herald_result.live_buffer_slots) == 1
    assert herald_result.live_buffer_slots[0].arrival_cycle == 9


def test_m5a_f2_op_start_and_commit_seam_obey_fifo_when_rerouting_and_fenced() -> None:
    mlir_text, witness_text = _golden_texts()

    # Golden MLIR op 1 starts at cycle 9 and CommitSeamEvent arrives at cycle 6 while REROUTING (5..10).
    heralds: list[tuple[int, SimEvent]] = [(0, HeraldEvent(cycle=0, f0=0.985)) for _ in range(153)]
    reroute_seam = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            *heralds,
            (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
            (6, CommitSeamEvent(cycle=6, seam_d=9, component_id=0)),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
    )
    assert reroute_seam.verdict == "PASS"
    assert reroute_seam.buffer_counters["merges_committed"] == 1
    effect_pairs = [(rec.cycle, rec.effect) for rec in reroute_seam.effects]
    # Seam commit at cycle 6 MUST queue and execute only on drain at cycle 10; op 1 queues at cycle 9.
    assert (6, "SEAM_BATCH_COMMITTED") not in effect_pairs
    assert (9, "OP_START_QUEUED") in effect_pairs
    assert (10, "SEAM_BATCH_COMMITTED") in effect_pairs

    # Fence started at cycle 5; deadline = 5 + D_buf_cyc(14) = 19, rounded up to admitted_d(9) = 27.
    # CommitSeamEvent arriving at cycle 6 while FENCED defers until fence commits at cycle 27.
    fenced_seam = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            *heralds,
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
            (6, CommitSeamEvent(cycle=6, seam_d=9, component_id=0)),
        ],
    )
    assert fenced_seam.verdict == "PASS"
    assert fenced_seam.epochs_committed == 1
    assert fenced_seam.buffer_counters["merges_committed"] == 1
    fenced_pairs = [(rec.cycle, rec.effect) for rec in fenced_seam.effects]
    assert (6, "SEAM_BATCH_COMMITTED") not in fenced_pairs
    assert (27, "SEAM_BATCH_COMMITTED") in fenced_pairs

    # If component aborts while draining before queued CommitSeamEvent, seam batch is never committed.
    aborted_seam = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            *heralds,
            (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
            (
                6,
                ProfileMismatchEvent(
                    cycle=6,
                    component_id=0,
                    faster=False,
                    new_profile_hash="sha256:slow",
                    new_D_buf_cyc=16,
                ),
            ),
            (7, CommitSeamEvent(cycle=7, seam_d=9, component_id=0)),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
    )
    assert aborted_seam.verdict == "ABORTED"
    assert aborted_seam.buffer_counters["merges_committed"] == 0


def test_m5a_f3_diamond_dag_deep_chain_cyclic_unrolling_and_multifunc() -> None:
    base = _golden_module()
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)

    # 1. Exponential diamond DAG: 20 stages = 2^20 (1,048,576) paths; solved in O(V+E).
    stages = 20
    blocks: list[MlirBlock] = []
    # Compute backward suffix monotonically so V6 holds.
    stage_suffixes: list[float] = [0.0] * (stages + 1)
    stage_suffixes[stages] = 1.0e-5
    for idx in range(stages - 1, -1, -1):
        # Slow arm has latency=2 and error_cost=1.0e-6; fast arm has latency=1 and cost=0.
        stage_suffixes[idx] = stage_suffixes[idx + 1] + 1.0e-6 + 2 * CYCLE_HAZARD
    blocks.append(
        MlirBlock(
            label="^entry",
            args=(("%q", q_ty), ("%c", "i1")),
            ops=(
                _patch_op(
                    "%q0",
                    "%q",
                    q_ty,
                    latency=1,
                    error_cost=0.0,
                    eps_suffix=stage_suffixes[0],
                ),
                MlirOp(
                    op_name="cf.cond_br",
                    results=(),
                    operands=("%c",),
                    attrs=(),
                    successors=("^fast_0", "^slow_0"),
                ),
            ),
        )
    )
    for idx in range(stages):
        join_lbl = f"^join_{idx}" if idx + 1 < stages else "^exit"
        prev_val = "%q0" if idx == 0 else f"%jq_{idx - 1}"
        next_suffix = stage_suffixes[idx + 1]
        blocks.append(
            MlirBlock(
                label=f"^fast_{idx}",
                args=(),
                ops=(
                    _patch_op(
                        f"%fq_{idx}",
                        prev_val,
                        q_ty,
                        latency=1,
                        error_cost=0.0,
                        eps_suffix=next_suffix,
                    ),
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(f"%fq_{idx}",),
                        attrs=(),
                        successors=(join_lbl,),
                    ),
                ),
            )
        )
        blocks.append(
            MlirBlock(
                label=f"^slow_{idx}",
                args=(),
                ops=(
                    _patch_op(
                        f"%sq_{idx}",
                        prev_val,
                        q_ty,
                        latency=2,
                        error_cost=1.0e-6,
                        eps_suffix=next_suffix,
                    ),
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(f"%sq_{idx}",),
                        attrs=(),
                        successors=(join_lbl,),
                    ),
                ),
            )
        )
        if idx + 1 < stages:
            blocks.append(
                MlirBlock(
                    label=join_lbl,
                    args=((f"%jq_{idx}", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c",),
                            attrs=(),
                            successors=(f"^fast_{idx + 1}", f"^slow_{idx + 1}"),
                        ),
                    ),
                )
            )
    blocks.append(
        MlirBlock(
            label="^exit",
            args=(("%q_end", q_ty),),
            ops=(MlirOp(op_name="func.return", results=(), operands=("%q_end",), attrs=()),),
        )
    )
    diamond_fn = MlirFunc(
        sym_name="diamond_20",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=tuple(blocks)),
    )
    diamond_mlir, diamond_wit = _stamp_bundle(replace(base, functions=(diamond_fn,)))
    diamond_res = simulate(diamond_mlir, diamond_wit)
    assert diamond_res.verdict == "PASS"
    # Entry (1 cyc) + 20 slow branches (40 cyc) = 41 cycles total; slow errors = 20e-6.
    assert diamond_res.total_cycles == 41
    expected_diamond_haz = 20 * 1.0e-6 + 41 * CYCLE_HAZARD
    assert abs(diamond_res.accumulated_hazards - expected_diamond_haz) <= 1e-15

    # 2a. Deep 2,000-block CFG chain (> default recursion limit 1000) in simulator planners.
    deep_2000_blocks: list[MlirBlock] = []
    for idx in range(2000):
        in_name = "%q" if idx == 0 else f"%d{idx}"
        out_name = f"%d{idx + 1}"
        if idx + 1 < 2000:
            term = MlirOp(
                op_name="cf.br",
                results=(),
                operands=(out_name,),
                attrs=(),
                successors=(f"^d{idx + 1}",),
            )
            args = (("%q", q_ty),) if idx == 0 else ((in_name, q_ty),)
        else:
            term = MlirOp(op_name="func.return", results=(), operands=(out_name,), attrs=())
            args = ((in_name, q_ty),)
        deep_2000_blocks.append(
            MlirBlock(
                label=f"^d{idx}",
                args=args,
                ops=(
                    _patch_op(out_name, in_name, q_ty, latency=0, error_cost=0.0, eps_suffix=1e-5),
                    term,
                ),
            )
        )
    deep_2000_fn = MlirFunc(
        sym_name="deep_2000",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(blocks=tuple(deep_2000_blocks)),
    )
    deep_wc = _choose_func_worst_case_path(deep_2000_fn, CYCLE_HAZARD, plan_horizon=256)
    assert len(deep_wc.blocks) == 2000
    deep_seed = _seeded_path(deep_2000_fn, seed=3, plan_horizon=256)
    assert len(deep_seed.blocks) == 2000

    # 2b. End-to-end deep chain through canonicalize_mlir -> simulate.
    chain_len = 400
    chain_blocks: list[MlirBlock] = []
    chain_blocks.append(
        MlirBlock(
            label="^bb0",
            args=(("%q", q_ty),),
            ops=(
                _patch_op("%v0", "%q", q_ty, latency=0, error_cost=0.0, eps_suffix=1.0e-5),
                MlirOp(
                    op_name="cf.br", results=(), operands=("%v0",), attrs=(), successors=("^bb1",)
                ),
            ),
        )
    )
    for idx in range(1, chain_len):
        in_name = f"%a{idx}"
        out_name = f"%v{idx}"
        nxt = f"^bb{idx + 1}"
        chain_blocks.append(
            MlirBlock(
                label=f"^bb{idx}",
                args=((in_name, q_ty),),
                ops=(
                    _patch_op(
                        out_name, in_name, q_ty, latency=0, error_cost=0.0, eps_suffix=1.0e-5
                    ),
                    MlirOp(
                        op_name="cf.br",
                        results=(),
                        operands=(out_name,),
                        attrs=(),
                        successors=(nxt,),
                    ),
                ),
            )
        )
    chain_blocks.append(
        MlirBlock(
            label=f"^bb{chain_len}",
            args=((f"%a{chain_len}", q_ty),),
            ops=(
                _patch_op(
                    f"%v{chain_len}",
                    f"%a{chain_len}",
                    q_ty,
                    latency=1,
                    error_cost=0.0,
                    eps_suffix=1.0e-6,
                ),
                MlirOp(
                    op_name="func.return",
                    results=(),
                    operands=(f"%v{chain_len}",),
                    attrs=(),
                ),
            ),
        )
    )
    chain_fn = MlirFunc(
        sym_name="deep_chain",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(blocks=tuple(chain_blocks)),
    )
    deep_res = simulate(canonicalize_mlir(replace(base, functions=(chain_fn,))))
    assert deep_res.verdict == "PASS"
    assert deep_res.total_cycles == 1

    # 3. Cyclic CFG bounded unrolling in both worst_case and seeded policies.
    loop_fn = MlirFunc(
        sym_name="cyclic_loop",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty), ("%c", "i1")),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=("%q",),
                            attrs=(),
                            successors=("^loop",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^loop",
                    args=(("%ql", q_ty),),
                    ops=(
                        _patch_op(
                            "%ql2", "%ql", q_ty, latency=10, error_cost=1.0e-5, eps_suffix=0.0
                        ),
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
                        _patch_op(
                            "%qe", "%ql2", q_ty, latency=5, error_cost=2.0e-6, eps_suffix=0.0
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%qe",), attrs=()),
                    ),
                ),
            )
        ),
    )
    cyclic_wc = _choose_func_worst_case_path(loop_fn, CYCLE_HAZARD, plan_horizon=35)
    # Within horizon 35: loop(10) + loop(20) + loop(30) + exit(35) => 3 loops + exit.
    assert cyclic_wc.blocks.count("^loop") == 3
    assert cyclic_wc.blocks[-1] == "^exit"
    cyclic_seeded = _seeded_path(loop_fn, seed=7, plan_horizon=35)
    assert len(cyclic_seeded.blocks) >= 2
    assert sum(_as_lat for _as_lat in (len(cyclic_seeded.ops),)) >= 1

    # 4. Multi-function module & SimConfig.entry_func selection.
    fn_a = MlirFunc(
        sym_name="alpha_fn",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty),),
                    ops=(
                        _patch_op(
                            "%qa", "%q", q_ty, latency=5, error_cost=1.0e-6, eps_suffix=1.0e-5
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%qa",), attrs=()),
                    ),
                ),
            )
        ),
    )
    fn_b = MlirFunc(
        sym_name="beta_fn",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty),),
                    ops=(
                        _patch_op(
                            "%qb", "%q", q_ty, latency=7, error_cost=2.0e-6, eps_suffix=1.0e-5
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%qb",), attrs=()),
                    ),
                ),
            )
        ),
    )
    multi_mlir, multi_wit = _stamp_bundle(replace(base, functions=(fn_a, fn_b)))
    multi_all = simulate(multi_mlir, multi_wit)
    assert multi_all.total_cycles == 12
    assert abs(multi_all.accumulated_hazards - (3.0e-6 + 12 * CYCLE_HAZARD)) <= 1e-15

    only_beta = simulate(multi_mlir, multi_wit, config=SimConfig(entry_func="beta_fn"))
    assert only_beta.total_cycles == 7
    assert abs(only_beta.accumulated_hazards - (2.0e-6 + 7 * CYCLE_HAZARD)) <= 1e-15

    with pytest.raises(LtcError) as missing_fn_exc:
        simulate(multi_mlir, multi_wit, config=SimConfig(entry_func="missing_fn"))
    assert missing_fn_exc.value.diagnostics[0].code is ErrorCode.PARSE_MLIR_SYNTAX


def test_m5a_f4_concurrent_multi_component_epoch_requests_serialize() -> None:
    base = _golden_module()
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)

    multi_comp_fn = MlirFunc(
        sym_name="two_comp",
        params=(("%q0", q_ty), ("%q1", q_ty)),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty), ("%q1", q_ty)),
                    ops=(
                        _patch_op(
                            "%a",
                            "%q0",
                            q_ty,
                            latency=25,
                            error_cost=1.0e-6,
                            eps_suffix=2.5e-5,
                            component_id=0,
                        ),
                        _patch_op(
                            "%b",
                            "%q1",
                            q_ty,
                            latency=25,
                            error_cost=1.0e-6,
                            eps_suffix=1.0e-5,
                            component_id=1,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%b",), attrs=()),
                    ),
                ),
            )
        ),
    )
    mlir_text, witness_text = _stamp_bundle(replace(base, functions=(multi_comp_fn,)))
    res = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=1,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=1,
                    epoch_id=2,
                    open_windows=(OpenWindow(window_id=2, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
        ],
    )
    assert res.verdict == "PASS"
    assert res.epochs_committed == 2
    assert res.final_component_state(0) == "RUNNING"
    assert res.final_component_state(1) == "RUNNING"
    assert any(
        rec.cycle == 5 and rec.component_id == 1 and rec.effect == "EPOCH_REQUEST_QUEUED"
        for rec in res.effects
    )


def test_m5a_f5_admitted_pool_zero_stress_validation_and_verifier_schema_check() -> None:
    mlir_text, witness_text = _golden_texts()
    res = simulate(mlir_text, witness_text)
    audit = res.to_audit_log()
    assert validate_sim_audit_log_schema(audit) is None

    pool_zero = copy.deepcopy(audit)
    cast(dict[str, Any], pool_zero["input"])["admitted_pool"] = 0
    assert validate_sim_audit_log_schema(pool_zero) is None

    bad_pool = copy.deepcopy(audit)
    cast(dict[str, Any], bad_pool["input"])["admitted_pool"] = -1
    bad_diag = validate_sim_audit_log_schema(bad_pool)
    assert bad_diag is not None
    assert bad_diag.code is ErrorCode.SCHEMA_VALIDATION_FAILED

    with pytest.raises(ValueError):
        simulate(
            mlir_text,
            witness_text,
            stress_events=[
                (1, DefectEvent(cycle=1, component_id=-1, delta_new=(1,), fault_class="data"))
            ],
        )
    with pytest.raises(ValueError):
        simulate(
            mlir_text,
            witness_text,
            stress_events=[
                (1, DefectEvent(cycle=1, component_id=0, delta_new=(-1,), fault_class="data"))
            ],
        )
    with pytest.raises(ValueError):
        simulate(
            mlir_text,
            witness_text,
            stress_events=[(1, CommitSeamEvent(cycle=1, seam_d=0, component_id=0))],
        )

    base = _golden_module()
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)
    bad_comp_fn = MlirFunc(
        sym_name="neg_comp",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty),),
                    ops=(
                        _patch_op(
                            "%q1",
                            "%q",
                            q_ty,
                            latency=9,
                            error_cost=0.0,
                            eps_suffix=1.0e-5,
                            component_id=-1,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%q1",), attrs=()),
                    ),
                ),
            )
        ),
    )
    bad_comp_mlir = canonicalize_mlir(replace(base, functions=(bad_comp_fn,)))
    with pytest.raises(LtcError) as neg_cid_exc:
        simulate(bad_comp_mlir)
    assert neg_cid_exc.value.diagnostics[0].code is ErrorCode.SCHEMA_VALIDATION_FAILED


def test_m5a_f6_effects_and_live_buffer_slots_recorded_and_schema_valid() -> None:
    mlir_text, witness_text = _golden_texts()
    golden = simulate(mlir_text, witness_text)
    assert golden.effects == ()
    assert golden.live_buffer_slots == ()
    golden_audit = golden.to_audit_log()
    assert "effects" not in golden_audit
    assert "live_buffer_slots" not in golden_audit
    trace_audit = golden.to_audit_log(include_traces=True)
    assert trace_audit["effects"] == []
    assert trace_audit["live_buffer_slots"] == []
    assert validate_sim_audit_log_schema(trace_audit) is None

    active = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (0, HeraldEvent(cycle=0, f0=0.985, slot_id=10)),
            (1, HeraldEvent(cycle=1, f0=0.50)),
            (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
    )
    assert active.verdict == "PASS"
    assert len(active.live_buffer_slots) == 1
    assert active.live_buffer_slots[0].slot_id == 10
    assert (
        SimEffectRecord(cycle=1, component_id=0, effect="SIM_PAIR_BELOW_DISCARD") in active.effects
    )
    assert any(rec.effect == "REROUTE_STARTED" for rec in active.effects)
    active_audit = active.to_audit_log()
    assert "effects" in active_audit
    assert "live_buffer_slots" in active_audit
    assert validate_sim_audit_log_schema(active_audit) is None


def test_m5a_f7_n_idle_max_cyc_computed_and_enforced() -> None:
    ctx = _golden_context()
    module = _golden_module()
    tmpl = module.template_lut[1]
    rate = float(module.active_patches) * tmpl.p_cyc

    # Sufficient headroom above eps_wc and N_idle_max_cyc = 2 -> single wait succeeds cleanly.
    state_ok = ComponentState(
        component_id=0,
        state="RUNNING",
        eps_remaining=0.007 + 2.5 * rate,
        delta=(),
        residual_delta=(),
        active_template_id=tmpl.id,
        d_eff=tmpl.d_eff,
        p_cyc=tmpl.p_cyc,
        w_cut=tmpl.w_cut,
        t_dec_ns=tmpl.t_dec_ns,
        eps_suffix=0.007,
        n_idle_cyc=0,
        d_buf_effective=module.admitted.D_buf_cyc,
        pending_delta=None,
    )
    assert compute_n_idle_max_cyc(state_ok, ctx) == 2
    res_ok = transition(state_ok, WaitTimeoutEvent(cycle=1, component_id=0), ctx)
    assert res_ok.state.state == "RUNNING"
    assert res_ok.effects == ("WAIT_TIMEOUT_NO_DOUBLE_DEBIT",)

    # Insufficient for 1 full idle cycle (0 < headroom < rate => N_idle_max_cyc == 0): Tier-4 abort.
    state_zero = replace(state_ok, eps_remaining=0.007 + 0.5 * rate)
    assert compute_n_idle_max_cyc(state_zero, ctx) == 0
    res_abort = transition(state_zero, WaitTimeoutEvent(cycle=2, component_id=0), ctx)
    assert res_abort.state.state == "ABORTED"
    assert res_abort.incidents[0].kind == "HEADROOM_EXHAUSTED"

    fenced_zero = replace(state_zero, state="FENCED")
    res_fenced_abort = transition(
        fenced_zero,
        WaitTimeoutEvent(cycle=3, component_id=0, reason="fence_deadline"),
        ctx,
    )
    assert res_fenced_abort.state.state == "ABORTED"
    assert res_fenced_abort.incidents[0].kind == "HEADROOM_EXHAUSTED"

    # Finding 6: Confined WaitTimeoutEvent MUST also respect zero-headroom Tier-4 guard.
    confined_zero = replace(state_zero, state="RUNNING")
    res_confined_abort = transition(
        confined_zero,
        WaitTimeoutEvent(cycle=4, component_id=0, reason="link_wait", confined=True),
        ctx,
    )
    assert res_confined_abort.state.state == "ABORTED"
    assert res_confined_abort.incidents[0].tier == 4
    assert res_confined_abort.incidents[0].kind == "HEADROOM_EXHAUSTED"


def test_m5a_f8_qir_verification_and_require_witness_flag() -> None:
    mlir_text, witness_text = _golden_texts()
    qir_text = GOLDEN_QIR.read_text(encoding="utf-8")

    with pytest.raises(LtcError) as req_exc:
        simulate(mlir_text, require_witness=True)
    assert req_exc.value.diagnostics[0].code is ErrorCode.V10A_WITNESS_HASH_MISMATCH

    verified_res = simulate(mlir_text, witness_text, qir_text=qir_text, require_witness=True)
    assert verified_res.verdict == "PASS"
    assert verified_res.witness_verified is True
    assert verified_res.qir_verified is True
    verified_audit = verified_res.to_audit_log()
    assert validate_sim_audit_log_schema(verified_audit) is None
    input_map = cast(dict[str, Any], verified_audit["input"])
    assert input_map["witness_verified"] is True
    assert input_map["qir_verified"] is True

    no_wit = simulate(mlir_text)
    assert no_wit.witness_verified is False
    assert no_wit.qir_verified is False

    bad_qir = qir_text.replace("i32 18", "i32 19")
    with pytest.raises(LtcError) as qir_exc:
        simulate(mlir_text, witness_text, qir_text=bad_qir)
    assert qir_exc.value.diagnostics[0].code is ErrorCode.V10B_QIR_HASH_MISMATCH

    # Finding 1: Supplying qir_text without witness_json MUST fail closed (never qir_verified=True).
    for candidate_qir in (qir_text, bad_qir):
        with pytest.raises(LtcError) as no_wit_qir_exc:
            simulate(mlir_text, qir_text=candidate_qir)
        assert no_wit_qir_exc.value.diagnostics[0].code is ErrorCode.V10B_SCOPE_MISMATCH


def test_m5a_f9_herald_above_one_rejected_and_spec_reconciled() -> None:
    module = _golden_module()
    manager = BufferManager(module.policy, module.profile.tau_se_ns)

    boundary_one = manager.herald_pair(1.0, 0)
    assert boundary_one.accepted is True
    assert boundary_one.slot is not None

    for bad_f0 in (1.0001, 1.5, 2.0):
        rejected = manager.herald_pair(bad_f0, 0)
        assert rejected.accepted is False
        assert rejected.slot is None
        assert rejected.code is ErrorCode.SIM_PAIR_BELOW_DISCARD

    assert manager.pairs_dropped_below_discard == 3

    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    assert "$F_{\\text{discard}} \\le F < F_{\\text{cross}}$" not in spec_text
    assert "$F_{\\text{discard}} < F < F_{\\text{cross}}$" in spec_text
    assert "`F_0 > 1.0`" in spec_text


def test_m5a_f10_docs_and_roadmap_reconciled() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    arch = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    roadmap = (REPO_ROOT / "docs" / "ROADMAP.md").read_text(encoding="utf-8")

    assert (
        "**`v0.3.0` baseline (Milestones M0\u2013M5 + `ADR-016`\u2013`ADR-022` + "
        "Track 1 Willow latency study + Track 2A cultivation stress model + "
        "Track 2B OpenQASM 3.0 frontend).**" in readme
    )
    assert "zenodo_replay.py" in readme
    assert "### `qt-ltc sim`" in readme
    assert "### `qir-canonical`" in readme
    assert "Runtime supervisor simulator (`src/qt_ltc/sim/`, Milestone 5)" not in readme
    assert "[M5a]" in arch
    assert "[M5c]" in arch
    assert "[M5d]" in arch
    assert "`F_0 > 1.0`" in arch
    assert "# Roadmap (`qt-ltc` v0.3.0 / v1.0)" in roadmap
    assert "**Current baseline:** `v0.3.0`" in roadmap
    assert "[x] (**M5a**)" in roadmap
    assert "[x] (**M5b**)" in roadmap
    assert "[x] (**M5c**)" in roadmap
    assert "[x] (**M5d**)" in roadmap


def test_m5a_audit_f2_epoch_non_overlap_no_window_and_epoch_id_parity() -> None:
    base = _golden_module()
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)

    two_comp_fn = MlirFunc(
        sym_name="two_comp_fence",
        params=(("%q0", q_ty), ("%q1", q_ty)),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty), ("%q1", q_ty)),
                    ops=(
                        _patch_op(
                            "%a",
                            "%q0",
                            q_ty,
                            latency=25,
                            error_cost=1.0e-6,
                            eps_suffix=2.5e-5,
                            component_id=0,
                        ),
                        _patch_op(
                            "%b",
                            "%q1",
                            q_ty,
                            latency=25,
                            error_cost=1.0e-6,
                            eps_suffix=1.0e-5,
                            component_id=1,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%b",), attrs=()),
                    ),
                ),
            )
        ),
    )
    mlir_text, witness_text = _stamp_bundle(replace(base, functions=(two_comp_fn,)))

    # 1. Comp 0 drains at cycle 19 with pending commit at 27; Comp 1 request at cycle 20 MUST wait.
    res = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=7,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
            (
                20,
                EpochRequestEvent(
                    cycle=20,
                    component_id=1,
                    epoch_id=9,
                    open_windows=(OpenWindow(window_id=2, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
        ],
    )
    assert res.verdict == "PASS"
    assert res.epochs_committed == 2
    eff_seq = [(rec.cycle, rec.component_id, rec.effect) for rec in res.effects]
    assert (20, 1, "EPOCH_REQUEST_QUEUED") in eff_seq
    c0_commit_idx = eff_seq.index((27, 0, "EPOCH_COMMITTED:7"))
    c1_start_idx = eff_seq.index((27, 1, "EPOCH_FENCE_STARTED:9"))
    c1_commit_idx = eff_seq.index((45, 1, "EPOCH_COMMITTED:9"))
    assert eff_seq.index((5, 0, "EPOCH_FENCE_STARTED:7")) < c0_commit_idx < c1_start_idx
    assert c1_start_idx < c1_commit_idx

    # 2. No-window request at cycle 5 commits at 9; request at cycle 6 queues until cycle 9.
    no_win_res = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (5, EpochRequestEvent(cycle=5, component_id=0, epoch_id=11)),
            (6, EpochRequestEvent(cycle=6, component_id=1, epoch_id=12)),
        ],
    )
    assert no_win_res.verdict == "PASS"
    assert no_win_res.epochs_committed == 2
    no_win_seq = [(rec.cycle, rec.component_id, rec.effect) for rec in no_win_res.effects]
    assert (6, 1, "EPOCH_REQUEST_QUEUED") in no_win_seq
    assert (
        no_win_seq.index((9, 0, "EPOCH_COMMITTED:11"))
        < no_win_seq.index((9, 1, "EPOCH_FENCE_STARTED:12"))
        < no_win_seq.index((9, 1, "EPOCH_COMMITTED:12"))
    )

    # 3. Stopping before pending commit cycle truncates cleanly (verdict == "FAIL").
    trunc_res = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
                ),
            )
        ],
        max_cycles=26,
    )
    assert trunc_res.verdict == "FAIL"
    assert trunc_res.total_cycles == 26
    assert trunc_res.epochs_committed == 0
    assert trunc_res.final_component_state(0) == "FENCED"
    assert not any(rec.effect.startswith("EPOCH_COMMITTED:") for rec in trunc_res.effects)


def test_m5a_audit_f3_active_merge_truncation_and_f4_max_cycles_validation() -> None:
    mlir_text, witness_text = _golden_texts()
    heralds: list[tuple[int, SimEvent]] = [
        (60, HeraldEvent(cycle=60, f0=0.985)) for _ in range(153)
    ]
    # Seam merge starts at cycle 66 with seam_d=9 (ends cycle 75); stopping at 74 MUST truncate.
    trunc_merge = simulate(
        mlir_text,
        witness_text,
        stress_events=[*heralds, (66, CommitSeamEvent(cycle=66, seam_d=9, component_id=0))],
        max_cycles=74,
    )
    assert trunc_merge.verdict == "FAIL"
    assert trunc_merge.total_cycles == 74
    assert trunc_merge.active_merges_at_end == 1

    # Complete merge at cycle 75 passes cleanly.
    full_merge = simulate(
        mlir_text,
        witness_text,
        stress_events=[*heralds, (66, CommitSeamEvent(cycle=66, seam_d=9, component_id=0))],
        max_cycles=76,
    )
    assert full_merge.verdict == "PASS"
    assert full_merge.active_merges_at_end == 0

    for bad_max in (cast(Any, 10.5), cast(Any, "10"), cast(Any, True), -1):
        with pytest.raises(ValueError):
            simulate(mlir_text, witness_text, max_cycles=bad_max)

    zero_max = simulate(mlir_text, witness_text, max_cycles=0)
    assert zero_max.verdict == "FAIL"
    assert zero_max.total_cycles == 0


def test_m5a_audit_f5_f8_input_and_buffer_validation_parity() -> None:
    mlir_text, witness_text = _golden_texts()
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns
    manager = BufferManager(policy, tau)

    for bad_f0 in (None, "not-a-number", True):
        with pytest.raises(ValueError):
            herald_pair(manager, cast(Any, bad_f0), 0)
        with pytest.raises(ValueError):
            simulate(
                mlir_text,
                witness_text,
                stress_events=[(0, HeraldEvent(cycle=0, f0=cast(Any, bad_f0)))],
            )

    for bad_slot in (True, "5", 1.5, -1):
        with pytest.raises(ValueError):
            herald_pair(manager, 0.985, 0, slot_id=cast(Any, bad_slot))
        with pytest.raises(ValueError):
            simulate(
                mlir_text,
                witness_text,
                stress_events=[(0, HeraldEvent(cycle=0, f0=0.985, slot_id=cast(Any, bad_slot)))],
            )

    for bad_event in (
        WaitTimeoutEvent(cycle=1, component_id=0, confined=cast(Any, "yes")),
        WaitTimeoutEvent(cycle=1, component_id=0, reason=cast(Any, 123)),
        ProfileMismatchEvent(
            cycle=1,
            component_id=0,
            faster=cast(Any, "yes"),
            new_profile_hash="sha256:x",
            new_D_buf_cyc=10,
        ),
        ProfileMismatchEvent(
            cycle=1,
            component_id=0,
            faster=True,
            new_profile_hash=cast(Any, 123),
            new_D_buf_cyc=10,
        ),
        ProfileMismatchEvent(
            cycle=1,
            component_id=0,
            faster=True,
            new_profile_hash="",
            new_D_buf_cyc=10,
        ),
    ):
        with pytest.raises(ValueError):
            simulate(mlir_text, witness_text, stress_events=[(1, bad_event)])

    with pytest.raises(TypeError):
        simulate(mlir_text, witness_text, stress_events=[(1, cast(Any, "not_an_event"))])

    for weird_f0 in (None, True, "0.9", float("nan"), float("inf"), 1.0001):
        assert compute_t_cross_cyc(cast(Any, weird_f0), policy, tau) == 0
        assert compute_t_expire_for_fidelity(cast(Any, weird_f0), policy, tau) is None


def test_m5a_audit_f7_debit_and_section4_hardening() -> None:
    ctx = _golden_context()
    module = _golden_module()
    tmpl = module.template_lut[1]

    # Finding 7: Actual debit on VerdictOntimeEvent abort is bounded by remaining budget.
    low_state = ComponentState(
        component_id=0,
        state="RUNNING",
        eps_remaining=1.0e-7,
        delta=(),
        residual_delta=(),
        active_template_id=tmpl.id,
        d_eff=tmpl.d_eff,
        p_cyc=tmpl.p_cyc,
        w_cut=tmpl.w_cut,
        t_dec_ns=tmpl.t_dec_ns,
        eps_suffix=0.0,
        n_idle_cyc=0,
        d_buf_effective=module.admitted.D_buf_cyc,
        pending_delta=None,
    )
    abort_res = transition(
        low_state, VerdictOntimeEvent(cycle=1, component_id=0, delta=(), w=0), ctx
    )
    assert abort_res.state.state == "ABORTED"
    assert abort_res.state.eps_remaining == 0.0
    assert abort_res.incidents[0].debit == pytest.approx(1.0e-7, abs=1e-15)

    # Section 4d: Tiny rate overflowing binary64 ratio returns finite MAX_SAFE_INT cleanly.
    tiny_rate_state = replace(low_state, eps_remaining=1.0, eps_suffix=0.0, p_cyc=1e-320)
    assert compute_n_idle_max_cyc(tiny_rate_state, ctx) == MAX_SAFE_INT

    # Section 4b: SimScheduler rejects bool/float priority values.
    sched = SimScheduler()
    ev = VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=0)
    for bad_prio in (cast(Any, True), cast(Any, 1.0), -1, 5):
        with pytest.raises(ValueError):
            sched.schedule(0, bad_prio, ev)

    # Section 4a: Zero-error-cost op whose eps_suffix >= eps_remaining triggers Tier-4 abort.
    runtime = _SimRuntime(
        module,
        {},
        SimConfig(),
        (),
        module.admitted.admitted_d,
        "full_batch",
    )
    runtime.components[0] = replace(runtime.components[0], eps_remaining=0.005, eps_suffix=0.001)
    runtime._execute_op_start(
        10,
        _PlannedOp(
            op_name="ltc.patch_rotate",
            latency_cyc=1,
            error_cost=0.0,
            eps_suffix=0.005,
            component_id=0,
        ),
    )
    assert runtime.components[0].state == "ABORTED"
    assert runtime.incidents[-1].kind == "HEADROOM_EXHAUSTED"

    # Section 4c: Default horizon scales to accommodate 120 serialized epochs without truncation.
    q_ty = module.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)
    many_epochs_fn = MlirFunc(
        sym_name="many_serialized_epochs",
        params=(("%q0", q_ty), ("%q1", q_ty)),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty), ("%q1", q_ty)),
                    ops=(
                        _patch_op(
                            "%a",
                            "%q0",
                            q_ty,
                            latency=10,
                            error_cost=0.0,
                            eps_suffix=2.0e-5,
                            component_id=0,
                        ),
                        _patch_op(
                            "%b",
                            "%q1",
                            q_ty,
                            latency=10,
                            error_cost=0.0,
                            eps_suffix=1.0e-5,
                            component_id=1,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%b",), attrs=()),
                    ),
                ),
            )
        ),
    )
    many_mlir, many_wit = _stamp_bundle(replace(module, functions=(many_epochs_fn,)))
    stress_epochs = [
        (5, EpochRequestEvent(cycle=5, component_id=cid % 2, epoch_id=cid + 1))
        for cid in range(120)
    ]
    many_res = simulate(many_mlir, many_wit, stress_events=stress_epochs)
    assert many_res.verdict == "PASS"
    assert many_res.epochs_committed == 120


def test_m5a_finding_a_injected_epoch_commit_cannot_bypass_or_clear_fence() -> None:
    base = _golden_module()
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)
    two_comp_fn = MlirFunc(
        sym_name="two_comp_commit_auth",
        params=(("%q0", q_ty), ("%q1", q_ty)),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty), ("%q1", q_ty)),
                    ops=(
                        _patch_op(
                            "%a",
                            "%q0",
                            q_ty,
                            latency=25,
                            error_cost=1.0e-6,
                            eps_suffix=2.5e-5,
                            component_id=0,
                        ),
                        _patch_op(
                            "%b",
                            "%q1",
                            q_ty,
                            latency=25,
                            error_cost=1.0e-6,
                            eps_suffix=1.0e-5,
                            component_id=1,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%b",), attrs=()),
                    ),
                ),
            )
        ),
    )
    mlir_text, witness_text = _stamp_bundle(replace(base, functions=(two_comp_fn,)))

    # 1. Premature aligned commit during DRAINING (cycle 18 while window deadline is 19).
    premature = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=7,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001),),
                ),
            ),
            (18, EpochCommitEvent(cycle=18, component_id=0, epoch_id=99)),
        ],
    )
    assert premature.verdict == "FAIL"
    assert any(
        gv.cycle == 18 and gv.code is ErrorCode.SIM_EPOCH_UNAUTHORIZED_COMMIT
        for gv in premature.guard_violations
    )
    assert not any(rec.effect == "EPOCH_COMMITTED:99" for rec in premature.effects)
    assert any(rec.cycle == 27 and rec.effect == "EPOCH_COMMITTED:7" for rec in premature.effects)
    assert len(premature.incidents) == 1
    assert premature.incidents[0].kind == "EPOCH_DRAIN_TIMEOUT"
    assert premature.incidents[0].debit == pytest.approx(0.001, abs=1e-15)

    # 2. Spoofed aligned commit at exact commit cycle 27 cannot suppress Tier-2 timeout debit.
    spoof = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=7,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001),),
                ),
            ),
            (27, EpochCommitEvent(cycle=27, component_id=0, epoch_id=99)),
        ],
    )
    assert spoof.verdict == "FAIL"
    assert any(
        gv.cycle == 27 and gv.code is ErrorCode.SIM_EPOCH_UNAUTHORIZED_COMMIT
        for gv in spoof.guard_violations
    )
    assert not any(rec.effect == "EPOCH_COMMITTED:99" for rec in spoof.effects)
    assert any(rec.cycle == 27 and rec.effect == "EPOCH_COMMITTED:7" for rec in spoof.effects)
    assert len(spoof.incidents) == 1
    assert spoof.incidents[0].kind == "EPOCH_DRAIN_TIMEOUT"
    assert spoof.incidents[0].debit == pytest.approx(0.001, abs=1e-15)

    # 3. Unaligned injected commit at cycle 20 does NOT clear pending commit marker at cycle 27.
    overlap_probe = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=7,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
            (20, EpochCommitEvent(cycle=20, component_id=0, epoch_id=7)),
            (
                21,
                EpochRequestEvent(
                    cycle=21,
                    component_id=1,
                    epoch_id=9,
                    open_windows=(OpenWindow(window_id=2, issued_depth=1, d_eps_drop=0.0),),
                ),
            ),
        ],
    )
    assert overlap_probe.verdict == "FAIL"
    assert any(
        gv.cycle == 20 and gv.code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED
        for gv in overlap_probe.guard_violations
    )
    effs = [(rec.cycle, rec.component_id, rec.effect) for rec in overlap_probe.effects]
    assert (21, 1, "EPOCH_REQUEST_QUEUED") in effs
    assert effs.index((27, 0, "EPOCH_COMMITTED:7")) < effs.index((27, 1, "EPOCH_FENCE_STARTED:9"))


def test_m5a_finding_b_epoch_fence_direct_pending_block_and_aborted_commit_count() -> None:
    fence = EpochFence(admitted_d=9, D_buf_cyc=14)
    win = OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001)
    fence.request_epoch(5, (win,))
    completion = fence.try_complete_epoch(19)
    assert completion is not None and completion.commit_cycle == 27
    # Direct API refuses overlapping epoch request before commit_cycle 27 and while pending.
    with pytest.raises(ValueError, match="pending"):
        fence.request_epoch(20, ())
    with pytest.raises(ValueError, match="commit_scheduled_epoch"):
        fence.request_epoch(27, ())
    # Executing scheduled commit at 27 clears pending state and permits next epoch.
    committed = fence.commit_scheduled_epoch(27)
    assert committed == completion
    nxt = fence.request_epoch(27, ())
    assert nxt.state == "DRAINING"

    mlir_text, witness_text = _golden_texts()
    # Owner aborts at cycle 20 while draining before cycle 27 commit -> 0 executed commits.
    aborted = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=7,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001),),
                ),
            ),
            (
                20,
                DefectEvent(
                    cycle=20,
                    component_id=0,
                    delta_new=(1, 2, 3, 4),
                    fault_class="data",
                    cluster_size=4,
                ),
            ),
        ],
    )
    assert aborted.verdict == "ABORTED"
    assert aborted.epochs_committed == 0
    assert not any(rec.effect.startswith("EPOCH_COMMITTED:") for rec in aborted.effects)


def test_m5a_finding_c_overflow_nested_windows_bounds_and_duplicate_slots() -> None:
    mlir_text, witness_text = _golden_texts()
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns
    manager = BufferManager(policy, tau)

    # 1. 10**400 numeric overflow cases handled cleanly without raw OverflowError.
    with pytest.raises(ValueError):
        simulate(
            mlir_text,
            witness_text,
            stress_events=[(1, EpochCommitEvent(cycle=1, component_id=0, tier2_debit=10**400))],
        )
    with pytest.raises(ValueError):
        simulate(
            mlir_text,
            witness_text,
            stress_events=[
                (
                    1,
                    EpochRequestEvent(
                        cycle=1,
                        component_id=0,
                        open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=10**400),),
                    ),
                )
            ],
        )

    huge_herald_sim = simulate(
        mlir_text,
        witness_text,
        stress_events=[(1, HeraldEvent(cycle=1, f0=10**400))],
    )
    assert huge_herald_sim.buffer_counters["pairs_dropped_below_discard"] == 1
    direct_huge = herald_pair(manager, 10**400, 0)
    assert direct_huge.accepted is False
    assert direct_huge.code is ErrorCode.SIM_PAIR_BELOW_DISCARD
    assert compute_t_expire_for_fidelity(10**400, policy, tau) is None
    assert compute_t_cross_cyc(10**400, policy, tau) == 0

    # 2. Malformed nested OpenWindow tuple / item types raise ValueError cleanly (not AttributeError).
    for bad_windows in ("bad", ("bad",)):
        with pytest.raises(ValueError):
            simulate(
                mlir_text,
                witness_text,
                stress_events=[
                    (
                        1,
                        EpochRequestEvent(
                            cycle=1,
                            component_id=0,
                            open_windows=cast(Any, bad_windows),
                        ),
                    )
                ],
            )

    # 3. Direct buffer API enforces MAX_SAFE_INT bounds consistently with stress validation.
    with pytest.raises(ValueError):
        herald_pair(manager, 0.985, 2**60)
    with pytest.raises(ValueError):
        herald_pair(manager, 0.985, 0, slot_id=2**60)
    assert herald_pair(manager, 0.985, 0, slot_id=MAX_SAFE_INT).accepted is True

    # 4. Duplicate explicit HeraldEvent.slot_id in simulate() rejected cleanly in pre-validation.
    with pytest.raises(ValueError, match=r"Duplicate HeraldEvent\.slot_id"):
        simulate(
            mlir_text,
            witness_text,
            stress_events=[
                (0, HeraldEvent(cycle=0, f0=0.985, slot_id=5)),
                (1, HeraldEvent(cycle=1, f0=0.985, slot_id=5)),
            ],
        )


def test_m5a_audit2_slot_overflow_collision_fence_validation_and_counters() -> None:
    mlir_text, witness_text = _golden_texts()
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns

    # Finding 1: Auto allocation after explicit MAX_SAFE_INT stays within I-JSON bounds.
    mgr = BufferManager(policy, tau)
    max_res = herald_pair(mgr, 0.985, 0, slot_id=MAX_SAFE_INT)
    assert max_res.accepted and max_res.slot is not None and max_res.slot.slot_id == MAX_SAFE_INT
    next_auto = herald_pair(mgr, 0.985, 0)
    assert next_auto.accepted and next_auto.slot is not None
    assert 0 <= next_auto.slot.slot_id <= MAX_SAFE_INT
    assert next_auto.slot.slot_id == 0

    exhausted_mgr = BufferManager(policy, tau)
    exhausted_mgr.next_slot_id = MAX_SAFE_INT + 1
    with pytest.raises(ValueError, match="MAX_SAFE_INT"):
        herald_pair(exhausted_mgr, 0.985, 0)

    sim_max_then_auto = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (0, HeraldEvent(cycle=0, f0=0.985, slot_id=MAX_SAFE_INT)),
            (1, HeraldEvent(cycle=1, f0=0.985)),
        ],
    )
    assert sim_max_then_auto.verdict == "PASS"
    assert sorted(s.slot_id for s in sim_max_then_auto.live_buffer_slots) == [0, MAX_SAFE_INT]
    assert validate_sim_audit_log_schema(sim_max_then_auto.to_audit_log()) is None

    # Finding 2: Auto-allocated herald before explicit slot_id=0 avoids collision via reserved IDs.
    collision_free = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (0, HeraldEvent(cycle=0, f0=0.985)),
            (1, HeraldEvent(cycle=1, f0=0.985, slot_id=0)),
            (2, HeraldEvent(cycle=2, f0=0.94)),
        ],
    )
    assert collision_free.verdict == "PASS"
    assert [s.slot_id for s in collision_free.live_buffer_slots] == [0, 1, 2]
    assert collision_free.live_buffer_slots[0].arrival_cycle == 1
    assert collision_free.live_buffer_slots[1].arrival_cycle == 0

    with pytest.raises(ValueError, match="reserved slot_id"):
        BufferManager(policy, tau, reserved_slot_ids=(-1,))

    # Finding 3: Direct EpochFence.request_epoch validates nested OpenWindow tuple/bounds.
    fence = EpochFence(admitted_d=9, D_buf_cyc=14)
    for bad_windows in (
        "bad",
        (object(),),
        (OpenWindow(window_id=-1, issued_depth=0),),
        (OpenWindow(window_id=0, issued_depth=0, d_eps_drop=10**400),),
        (OpenWindow(window_id=0, issued_depth=0, delta=cast(Any, "bad")),),
    ):
        with pytest.raises(ValueError):
            fence.request_epoch(5, cast(Any, bad_windows))

    # Finding 4: Direct EpochFence tracks scheduled vs physical commit execution explicitly.
    win = OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001)
    fence.request_epoch(5, (win,))
    completion = fence.try_complete_epoch(19)
    assert completion is not None and completion.commit_cycle == 27
    assert fence.epochs_committed == 1
    assert bool(fence.has_pending_commit)
    assert fence.physical_commits_executed == 0
    assert fence.executed_history == []
    with pytest.raises(ValueError, match="does not match scheduled commit_cycle"):
        fence.commit_scheduled_epoch(18)
    executed = fence.commit_scheduled_epoch(27)
    assert executed == completion
    assert not bool(fence.has_pending_commit)
    assert fence.physical_commits_executed == 1
    assert fence.executed_history == [completion]
    with pytest.raises(ValueError, match="No scheduled epoch commit"):
        fence.commit_scheduled_epoch(27)


def test_m5a_audit3_findings_a_b_c_d_lifecycle_and_validation() -> None:
    mlir_text, _ = _golden_texts()
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns

    # Finding A: Pending commit blocks request_epoch even at cycle >= commit_cycle until executed/abandoned.
    fence = EpochFence(admitted_d=9, D_buf_cyc=14)
    win = OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001)
    fence.request_epoch(5, (win,))
    completion = fence.try_complete_epoch(19)
    assert completion is not None and completion.commit_cycle == 27
    for bad_cycle in (27, 36):
        with pytest.raises(ValueError, match="commit_scheduled_epoch"):
            fence.request_epoch(bad_cycle, ())
        assert bool(fence.has_pending_commit)
        assert fence.physical_commits_executed == 0
    abandoned = fence.abandon_scheduled_epoch()
    assert abandoned == completion
    assert not bool(fence.has_pending_commit)
    assert fence.physical_commits_executed == 0
    assert fence.executed_history == []
    with pytest.raises(ValueError, match="No scheduled epoch commit"):
        fence.commit_scheduled_epoch(27)
    assert fence.request_epoch(27, ()).state == "DRAINING"

    # Finding B: _SimRuntime drops pending commit cleanly via abandon_scheduled_epoch on aborted owner.
    parsed_mod = parse_mlir(mlir_text)
    runtime = _SimRuntime(
        parsed_mod,
        {},
        SimConfig(),
        (_PlannedOp("ltc.patch_rotate", 40, 0.0, 0.0, 0),),
        parsed_mod.admitted.admitted_d,
        "full_batch",
    )
    runtime.run(
        (
            ScheduledStressEvent(
                cycle=5,
                event=EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    epoch_id=7,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001),),
                ),
            ),
            ScheduledStressEvent(
                cycle=20,
                event=DefectEvent(
                    cycle=20,
                    component_id=0,
                    delta_new=(1, 2, 3, 4),
                    fault_class="data",
                    cluster_size=4,
                ),
            ),
        ),
        max_cycles=40,
    )
    assert runtime.components[0].state == "ABORTED"
    assert runtime.executed_epochs_committed == 0
    assert not bool(runtime.fence.has_pending_commit)
    with pytest.raises(ValueError, match="No scheduled epoch commit"):
        runtime.fence.commit_scheduled_epoch(27)

    # Finding C: retire_windows validates iterable and window ID bounds.
    fence_c = EpochFence(admitted_d=9, D_buf_cyc=14)
    fence_c.request_epoch(36, (win,))
    for bad_wids in (123, None, "1", [True], [-1], [MAX_SAFE_INT + 1]):
        with pytest.raises(ValueError):
            fence_c.retire_windows(cast(Any, bad_wids))

    # Finding D: Negative BufferManager.next_slot_id rejected rather than emitting negative IDs.
    bad_buf = BufferManager(policy, tau)
    bad_buf.next_slot_id = -1
    with pytest.raises(ValueError, match="non-negative integer"):
        herald_pair(bad_buf, 0.985, 0)
    bad_buf.next_slot_id = cast(Any, True)
    with pytest.raises(ValueError, match="non-negative integer"):
        herald_pair(bad_buf, 0.985, 0)
