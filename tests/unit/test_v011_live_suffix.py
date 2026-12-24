from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from qt_ltc.admission.witness import assemble_and_stamp_artifacts
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import (
    LqubitType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    TemplateEntry,
)
from qt_ltc.sim import (
    DefectEvent,
    EpochRequestEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimEvent,
    VerdictLateEvent,
    compute_t_expire_for_fidelity,
    simulate,
)
from qt_ltc.verifier.checks_static import compute_op_hazard

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"


def _golden_module() -> MlirModule:
    return parse_mlir(GOLDEN_MLIR.read_text(encoding="utf-8"))


def _golden_witness_template() -> dict[str, JsonValue]:
    loaded: Any = json.loads(GOLDEN_WITNESS.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return cast(dict[str, JsonValue], loaded)


def _patch_op(
    result: str,
    operand: str,
    q_ty: LqubitType,
    *,
    latency: int,
    error_cost: float,
    eps_suffix: float,
    component_id: int = 0,
) -> MlirOp:
    return MlirOp(
        op_name="ltc.patch_rotate",
        results=((result, q_ty),),
        operands=(operand,),
        attrs=(
            ("branch_class", "pauli_deferred"),
            ("component_id", component_id),
            ("error_cost", error_cost),
            ("eps_suffix", eps_suffix),
            ("latency_cyc", latency),
        ),
    )


def _stamp_custom_program(
    specs: list[tuple[int, int, float]],
    *,
    d: int = 5,
    active_patches: int = 1,
    resid_tmpl_id: int = 0,
    k_resid: int = 0,
    reroute_mode: Literal["relocate_clean", "deform_in_place"] = "relocate_clean",
    p_cyc: float = 0.004987,
    d_eps_drop: float = 0.1044,
    w_cut: int = 10,
    eps_max: float = 0.25,
    d_buf_cyc: int = 8,
    extra_templates: tuple[TemplateEntry, ...] = (),
    suffix_overrides: dict[int, float] | None = None,
) -> tuple[str, str]:
    """Build and cryptographically stamp a single-chain linear MLIR + witness bundle."""
    base = _golden_module()
    q_ty = LqubitType(family="rotated_surface", d=d, orient="xz")

    if resid_tmpl_id == 0:
        clean_tmpl = TemplateEntry(
            id=0,
            kind="clean",
            d_eff=d,
            w_cut=w_cut,
            p_cyc=p_cyc,
            d_eps_drop=d_eps_drop,
            t_dec_ns=2602,
        )
        lut = (clean_tmpl, *extra_templates)
    else:
        lut = (
            TemplateEntry(
                id=0,
                kind="clean",
                d_eff=d,
                w_cut=w_cut,
                p_cyc=p_cyc,
                d_eps_drop=d_eps_drop,
                t_dec_ns=2602,
            ),
            *extra_templates,
        )
    resid_entry = next(entry for entry in lut if entry.id == resid_tmpl_id)
    r_cyc_resid = float(active_patches) * resid_entry.p_cyc

    # Compute exact static backward eps_suffix chain unless overridden.
    computed_suffixes: list[float] = [0.0] * len(specs)
    downstream = 0.0
    for idx in range(len(specs) - 1, -1, -1):
        _cid, lat, err = specs[idx]
        val = (
            suffix_overrides[idx]
            if suffix_overrides is not None and idx in suffix_overrides
            else float(lat) * r_cyc_resid + err + downstream
        )
        computed_suffixes[idx] = val
        downstream = val

    entry_suffix = computed_suffixes[0] if computed_suffixes else 0.0
    total_latency = sum(lat for _cid, lat, _err in specs)
    eps_wc = entry_suffix
    eps_slack = eps_max - eps_wc
    assert eps_slack > 0.0

    ops: list[MlirOp] = []
    cur_ssa = "%q0"
    for idx, (cid, lat, err) in enumerate(specs):
        out_ssa = f"%q{idx + 1}"
        ops.append(
            _patch_op(
                out_ssa,
                cur_ssa,
                q_ty,
                latency=lat,
                error_cost=err,
                eps_suffix=computed_suffixes[idx],
                component_id=cid,
            )
        )
        cur_ssa = out_ssa
    ops.append(MlirOp(op_name="func.return", results=(), operands=(cur_ssa,), attrs=()))

    func = MlirFunc(
        sym_name="program",
        params=(("%q0", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty),),
                    ops=tuple(ops),
                ),
            )
        ),
    )

    profile = replace(
        base.profile,
        d=d,
        D_hw_max_cyc=max(d_buf_cyc, base.profile.D_hw_max_cyc),
    )
    envelope = replace(base.envelope, k_resid=k_resid, reroute_mode=reroute_mode)
    budget = replace(base.budget, eps_max=eps_max)
    stall_model = replace(
        base.stall_model,
        mode="prefill",
        W_max_cyc=None,
        gamma_timeout=None,
        gamma_stall=None,
        plugin_id="builtin.prefill_v1",
    )
    admitted = replace(
        base.admitted,
        admitted_d=d,
        admitted_pool=400,
        D_buf_cyc=d_buf_cyc,
        H_max_cyc=d,
        spec_cap_cyc=d,
        T_prog_cyc=max(1, total_latency),
        M_max=0,
        eps_wc=eps_wc,
        eps_slack=eps_slack,
    )
    module = replace(
        base,
        active_patches=active_patches,
        resid_tmpl_id=resid_tmpl_id,
        profile=profile,
        envelope=envelope,
        budget=budget,
        stall_model=stall_model,
        admitted=admitted,
        template_lut=lut,
        functions=(func,),
    )

    tmpl = copy.deepcopy(_golden_witness_template())
    inputs_obj = cast(dict[str, Any], tmpl["inputs"])
    inputs_obj["envelope"] = {
        "k_max": envelope.k_max,
        "k_resid": envelope.k_resid,
        "c_max": envelope.c_max,
        "classes": list(envelope.classes),
        "reroute_mode": envelope.reroute_mode,
        "template_scope": envelope.template_scope,
    }
    cast(dict[str, Any], inputs_obj["budget"])["eps_max"] = eps_max
    inputs_obj["stall_model"] = {
        "mode": "prefill",
        "W_max_cyc": None,
        "gamma_timeout": None,
        "gamma_stall": None,
        "plugin_id": "builtin.prefill_v1",
        "contention_group": base.stall_model.contention_group,
    }
    passes_obj = cast(list[dict[str, Any]], tmpl["passes"])
    passes_obj[0]["lut_entry_count"] = len(lut)
    passes_obj[2]["program_eps_suffix_entry"] = entry_suffix
    passes_obj[2]["tail_excerpt_eps_suffix"] = entry_suffix

    selected_obj = cast(dict[str, Any], tmpl["selected"])
    selected_obj["admitted_d"] = d
    selected_obj["admitted_pool"] = 400
    selected_obj["D_buf_cyc"] = d_buf_cyc
    selected_obj["H_max_cyc"] = d
    selected_obj["spec_cap_cyc"] = d
    selected_obj["T_prog_cyc"] = max(1, total_latency)
    selected_obj["M_max"] = 0
    selected_obj["resid_tmpl_id"] = resid_tmpl_id
    selected_obj["arithmetic"] = {
        "eps_max": eps_max,
        "program_eps_suffix_entry": entry_suffix,
        "eps_fault_events": 0.0,
        "eps_tail_overflow": 0.0,
        "eps_wc": eps_wc,
        "eps_slack": eps_slack,
    }
    selected_obj["stall_verdict"] = {
        "mode": "prefill",
        "K_merges": 0,
        "required_pool": 0,
        "t_expire_cyc": compute_t_expire_for_fidelity(
            base.policy.f0_nominal, base.policy, base.profile.tau_se_ns
        ),
        "last_merge_end_cyc": 0,
        "passed": True,
    }

    bundle = assemble_and_stamp_artifacts(module, tmpl, artifact_scope="mlir_and_qir")
    return bundle.stamped_mlir_text, bundle.stamped_witness_json


def test_v011_d1_1op_vs_31op_clean_and_burst_equivalence() -> None:
    """1-op (latency=31) and 31-op (31 x latency=1) behave identically."""
    p_cyc = 0.004987
    eps_max = 0.25
    d_eps_drop = 0.1044

    mlir_1, wit_1 = _stamp_custom_program(
        [(0, 31, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=d_eps_drop,
        eps_max=eps_max,
    )
    mlir_31, wit_31 = _stamp_custom_program(
        [(0, 1, 0.0)] * 31,
        p_cyc=p_cyc,
        d_eps_drop=d_eps_drop,
        eps_max=eps_max,
    )

    clean_1 = simulate(mlir_1, wit_1)
    clean_31 = simulate(mlir_31, wit_31)
    assert clean_1.verdict == "PASS"
    assert clean_31.verdict == "PASS"
    assert clean_1.total_cycles == 31
    assert clean_31.total_cycles == 31
    assert clean_1.final_component_state(0) == "DEGRADED"
    assert clean_31.final_component_state(0) == "DEGRADED"
    assert clean_1.eps_remaining_final == pytest.approx(0.095403, abs=1e-15)
    assert clean_31.eps_remaining_final == pytest.approx(clean_1.eps_remaining_final, abs=1e-15)
    assert clean_1.final_component_states[0].eps_suffix == 0.0
    assert clean_31.final_component_states[0].eps_suffix == 0.0

    # Checkpoint exact pre-cycle reserve at cycles 12, 13, and 20 (via max_cycles stops).
    for cyc in (12, 13, 20):
        stop_1 = simulate(mlir_1, wit_1, max_cycles=cyc)
        stop_31 = simulate(mlir_31, wit_31, max_cycles=cyc)
        expected_rem = eps_max - float(cyc) * p_cyc
        expected_suf = float(31 - cyc) * p_cyc
        assert stop_1.eps_remaining_final == pytest.approx(expected_rem, abs=1e-15)
        assert stop_31.eps_remaining_final == pytest.approx(expected_rem, abs=1e-15)
        assert stop_1.final_component_states[0].eps_suffix == pytest.approx(expected_suf, abs=1e-15)
        assert stop_31.final_component_states[0].eps_suffix == pytest.approx(
            expected_suf, abs=1e-15
        )

    # Burst at cycle 12 sees identical pre-cycle eps_suffix == 19 * p_cyc and aborts identically.
    burst = [(12, VerdictLateEvent(cycle=12, component_id=0, delta=(), w=11))]
    abort_1 = simulate(mlir_1, wit_1, stress_events=burst)
    abort_31 = simulate(mlir_31, wit_31, stress_events=burst)
    assert abort_1.verdict == "ABORTED"
    assert abort_31.verdict == "ABORTED"
    assert abort_1.incidents[0].cycle == 12
    assert abort_31.incidents[0].cycle == 12
    assert abort_1.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert abort_31.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert abort_1.eps_remaining_final == pytest.approx(eps_max - 12.0 * p_cyc, abs=1e-15)
    assert abort_31.eps_remaining_final == pytest.approx(abort_1.eps_remaining_final, abs=1e-15)
    assert abort_1.final_component_states[0].eps_suffix == pytest.approx(19.0 * p_cyc, abs=1e-15)
    assert abort_31.final_component_states[0].eps_suffix == pytest.approx(19.0 * p_cyc, abs=1e-15)

    # Double burst on si1000_d5 (0.1 - 2*0.0340555807 - 31*0.0009512491 > 0) passes as DEGRADED.
    si_p = 0.0009512491
    si_drop = 0.0340555807
    si_1, si_w1 = _stamp_custom_program([(0, 31, 0.0)], p_cyc=si_p, d_eps_drop=si_drop, eps_max=0.1)
    si_31, si_w31 = _stamp_custom_program(
        [(0, 1, 0.0)] * 31, p_cyc=si_p, d_eps_drop=si_drop, eps_max=0.1
    )
    two_bursts: list[tuple[int, SimEvent]] = [
        (5, VerdictLateEvent(cycle=5, component_id=0, delta=(), w=11)),
        (25, VerdictLateEvent(cycle=25, component_id=0, delta=(), w=11)),
    ]
    deg_1 = simulate(si_1, si_w1, stress_events=two_bursts)
    deg_31 = simulate(si_31, si_w31, stress_events=two_bursts)
    assert deg_1.verdict == "PASS"
    assert deg_31.verdict == "PASS"
    assert deg_1.final_component_state(0) == "DEGRADED"
    assert deg_31.final_component_state(0) == "DEGRADED"
    assert sum(1 for i in deg_1.incidents if i.tier == 2) == 2
    assert sum(1 for i in deg_31.incidents if i.tier == 2) == 2
    assert deg_1.eps_remaining_final == pytest.approx(deg_31.eps_remaining_final, abs=1e-15)


def test_v011_d1_nonzero_error_cost_not_double_reserved() -> None:
    """Op entry debits error_cost cleanly without leaving error_cost reserved in eps_suffix."""
    p_cyc = 0.0001
    # op: latency=10, error_cost=0.004 -> entry eps_suffix=0.005, live after debit=0.001.
    # At cycle 2 start: eps_remaining=0.0058, pre-cycle live eps_suffix=0.0008.
    # Late debit 0.00489 leaves 0.00091 (> 0.0008) and cycle-2 ontime debit 0.0001 leaves 0.00081 (> 0.0008).
    mlir_pass, wit_pass = _stamp_custom_program(
        [(0, 10, 0.004)],
        p_cyc=p_cyc,
        d_eps_drop=0.00489,
        eps_max=0.01,
    )
    stop_1 = simulate(mlir_pass, wit_pass, max_cycles=1)
    assert stop_1.eps_remaining_final == pytest.approx(0.0059, abs=1e-15)
    assert stop_1.final_component_states[0].eps_suffix == pytest.approx(0.0009, abs=1e-15)

    res_pass = simulate(
        mlir_pass,
        wit_pass,
        stress_events=[(2, VerdictLateEvent(cycle=2, component_id=0, delta=(), w=11))],
    )
    assert res_pass.verdict == "PASS"
    assert res_pass.final_component_state(0) == "DEGRADED"
    assert res_pass.eps_remaining_final == pytest.approx(
        0.01 - 0.004 - 0.00489 - 10 * p_cyc, abs=1e-15
    )

    # At cycle 2: 0.0058 - 0.00500 == 0.0008 <= 0.0008 -> immediate late-verdict Tier-4 abort.
    mlir_abort, wit_abort = _stamp_custom_program(
        [(0, 10, 0.004)],
        p_cyc=p_cyc,
        d_eps_drop=0.00500,
        eps_max=0.01,
    )
    res_abort = simulate(
        mlir_abort,
        wit_abort,
        stress_events=[(2, VerdictLateEvent(cycle=2, component_id=0, delta=(), w=11))],
    )
    assert res_abort.verdict == "ABORTED"
    assert res_abort.incidents[0].cycle == 2
    assert res_abort.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert res_abort.final_component_states[0].eps_suffix == pytest.approx(0.0008, abs=1e-15)


def test_v011_d1_k_resid_deform_in_place_conservative_guard() -> None:
    """Deforming to a higher-p_cyc template shrinks headroom faster than baseline suffix decay."""
    extra = (
        TemplateEntry(
            id=1,
            kind="bulk_1_data",
            d_eff=4,
            w_cut=11,
            p_cyc=1.0e-4,
            d_eps_drop=1.0e-3,
            t_dec_ns=3000,
        ),
        TemplateEntry(
            id=2,
            kind="edge_1_coupl",
            d_eff=3,
            w_cut=12,
            p_cyc=5.0e-4,
            d_eps_drop=2.0e-3,
            t_dec_ns=3500,
        ),
    )
    # baseline r_cyc_resid = 1.0e-4 * 10 = 1.0e-3; reroute debit = (4+1+5)*1.0e-3 = 1.0e-2.
    # For 20 cycles: entry eps_suffix = 2.0e-2.
    # With eps_max = 0.045: reroute at cycle 2->5 consumes 3 baseline cycles + 1.0e-2 reroute,
    # leaving ~0.032 vs suffix 0.017; remaining 15 cycles at deformed 5.0e-3/cyc consume 0.075,
    # forcing fail-closed HEADROOM_EXHAUSTED even though baseline decay would have passed.
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 20, 0.0)],
        d=5,
        active_patches=10,
        resid_tmpl_id=1,
        k_resid=1,
        reroute_mode="deform_in_place",
        p_cyc=5.0e-5,
        d_eps_drop=5.0e-4,
        w_cut=10,
        eps_max=0.045,
        d_buf_cyc=9,
        extra_templates=extra,
    )
    deform_events: list[tuple[int, SimEvent]] = [
        (
            2,
            DefectEvent(
                cycle=2, component_id=0, delta_new=(1, 2), fault_class="data", cluster_size=2
            ),
        ),
        (5, RerouteCompleteEvent(cycle=5, component_id=0)),
    ]
    mid = simulate(mlir_text, wit_text, stress_events=deform_events, max_cycles=7)
    # Cycles 0,1,2 executed baseline verdict (elapsed=3); cycles 3,4,5 paused; cycle 6 deformed (elapsed=4).
    assert mid.final_component_states[0].active_template_id == 2
    assert mid.final_component_states[0].p_cyc == pytest.approx(5.0e-4, abs=1e-15)
    assert mid.final_component_states[0].eps_suffix == pytest.approx(0.02 - 4.0 * 1.0e-3, abs=1e-15)

    aborted = simulate(mlir_text, wit_text, stress_events=deform_events)
    assert aborted.verdict == "ABORTED"
    assert aborted.incidents[-1].tier == 4
    assert aborted.incidents[-1].kind == "HEADROOM_EXHAUSTED"


def test_v011_d1_pause_state_invariance_rerouting_and_resetting() -> None:
    """Suffix reserve does not decay during REROUTING or RESETTING cycles."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 20, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=1.0e-3,
        eps_max=0.05,
    )

    # Cycle 0..5 = 6 ontime debits before DefectEvent at cycle 5; cycles 6..10 paused (REROUTING).
    reroute_stop = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
        max_cycles=10,
    )
    assert reroute_stop.final_component_states[0].eps_suffix == pytest.approx(
        20.0 * p_cyc - 6.0 * p_cyc, abs=1e-15
    )

    # Cycle 0..5 = 6 ontime debits before confined DefectEvent at cycle 5; cycles 6..10 paused (RESETTING).
    reset_stop = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (
                5,
                DefectEvent(
                    cycle=5,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="ancilla",
                    confined_to_ancilla=True,
                ),
            ),
            (10, ResetCompleteEvent(cycle=10, component_id=0)),
        ],
        max_cycles=10,
    )
    assert reset_stop.final_component_states[0].eps_suffix == pytest.approx(
        20.0 * p_cyc - 6.0 * p_cyc, abs=1e-15
    )


def test_v011_d1_multicomponent_gap_and_fenced_queued_op_isolation() -> None:
    """No-active-op preservation, between-ops downstream holding, and queued drain start."""
    p_cyc = 1.0e-4
    # Schedule: op0 on cid=0 (lat=4), op1 on cid=1 (lat=4, planned 4..7), op2 on cid=0 (lat=4, planned 8..11).
    # Note static suffix chain backward: op2=4e-4, op1=8e-4, op0=1.2e-3.
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0), (1, 4, 0.0), (0, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=1.0e-3,
        eps_max=0.05,
    )
    entry_suffix = 12.0 * p_cyc

    # At cycle 3 (max_cycles=3 -> cycles 0,1,2): shared pool debited 3*p_cyc once; both synced.
    early = simulate(mlir_text, wit_text, max_cycles=3)
    by_cid_early = {s.component_id: s for s in early.final_component_states}
    assert by_cid_early[0].eps_suffix == pytest.approx(entry_suffix - 3.0 * p_cyc, abs=1e-15)
    assert by_cid_early[0].eps_remaining == pytest.approx(0.05 - 3.0 * p_cyc, abs=1e-15)
    assert by_cid_early[1].eps_suffix == pytest.approx(entry_suffix - 3.0 * p_cyc, abs=1e-15)
    assert by_cid_early[1].eps_remaining == pytest.approx(0.05 - 3.0 * p_cyc, abs=1e-15)

    # At cycle 6 (max_cycles=6 -> cycles 0..5): cid=0 finished op0 (0..3) and holds across gap,
    # while cid=1 runs op1 (4..5). Under ADR-018 single physical-cycle debit, cycles 0..5 debit
    # 6*p_cyc total once, with synchronized shared_eps_suffix = 2*p_cyc (active op1) + 4*p_cyc (op2) = 6*p_cyc.
    mid = simulate(mlir_text, wit_text, max_cycles=6)
    by_cid_mid = {s.component_id: s for s in mid.final_component_states}
    assert by_cid_mid[0].eps_suffix == pytest.approx(6.0 * p_cyc, abs=1e-15)
    assert by_cid_mid[0].eps_remaining == pytest.approx(0.05 - 6.0 * p_cyc, abs=1e-15)
    assert by_cid_mid[1].eps_suffix == pytest.approx(6.0 * p_cyc, abs=1e-15)
    assert by_cid_mid[1].eps_remaining == pytest.approx(0.05 - 6.0 * p_cyc, abs=1e-15)

    # At cycle 10 end (max_cycles=11 -> cycles 0..10), EpochCommitEvent drained op2 AFTER cycle 10's
    # VerdictOntimeEvent already ran, so op2 initializes elapsed=0 with shared_eps_suffix == 4*p_cyc
    # and synchronized shared_eps_remaining == 0.05 - 11*p_cyc across both components.
    at_drain = simulate(
        mlir_text,
        wit_text,
        stress_events=[(7, EpochRequestEvent(cycle=7, component_id=0, epoch_id=1))],
        max_cycles=11,
    )
    by_cid_drain = {s.component_id: s for s in at_drain.final_component_states}
    assert by_cid_drain[0].eps_suffix == pytest.approx(4.0 * p_cyc, abs=1e-15)
    assert by_cid_drain[0].eps_remaining == pytest.approx(0.05 - 11.0 * p_cyc, abs=1e-15)
    assert by_cid_drain[1].eps_suffix == pytest.approx(4.0 * p_cyc, abs=1e-15)
    assert by_cid_drain[1].eps_remaining == pytest.approx(0.05 - 11.0 * p_cyc, abs=1e-15)

    # ADR-017/ADR-018 dynamic drain: queued op2 drains all 4 cycles past planned_end_cycle=12 (cycles 11..14)
    # paying single physical-cycle debit once per cycle (15*p_cyc total) and exits with eps_suffix == 0.0.
    fenced_run = simulate(
        mlir_text,
        wit_text,
        stress_events=[(7, EpochRequestEvent(cycle=7, component_id=0, epoch_id=1))],
    )
    assert fenced_run.verdict == "PASS"
    assert fenced_run.truncated is False
    assert fenced_run.total_cycles == 15
    assert fenced_run.epochs_committed == 1
    assert fenced_run.accumulated_hazards == pytest.approx(15.0 * p_cyc, abs=1e-15)
    assert any(
        eff.component_id == 0 and eff.effect == "OP_START_QUEUED" and eff.cycle == 8
        for eff in fenced_run.effects
    )
    by_cid_end = {s.component_id: s for s in fenced_run.final_component_states}
    assert by_cid_end[0].eps_suffix == 0.0
    assert by_cid_end[0].eps_remaining == pytest.approx(0.05 - 15.0 * p_cyc, abs=1e-15)
    assert by_cid_end[1].eps_suffix == 0.0
    assert by_cid_end[1].eps_remaining == pytest.approx(0.05 - 15.0 * p_cyc, abs=1e-15)
    # Verify exact op-hazard helper aligns with static suffix entry.
    mod = parse_mlir(mlir_text)
    assert sum(
        compute_op_hazard(op, p_cyc) for op in mod.functions[0].body.blocks[0].ops[:-1]
    ) == pytest.approx(entry_suffix, abs=1e-15)


def test_v011_d1_zero_latency_op_with_nonzero_error_cost() -> None:
    """Zero-latency op with nonzero error_cost debits error_cost cleanly without double reservation."""
    p_cyc = 1.0e-4
    # Standalone latency=0 op: error_cost=0.002 debited on entry; completed immediately -> eps_suffix=0.0.
    mlir_solo, wit_solo = _stamp_custom_program([(0, 0, 0.002)], p_cyc=p_cyc, eps_max=0.01)
    solo_res = simulate(mlir_solo, wit_solo)
    assert solo_res.verdict == "PASS"
    assert solo_res.total_cycles == 1
    assert solo_res.eps_remaining_final == pytest.approx(0.01 - 0.002, abs=1e-15)
    assert solo_res.final_component_states[0].eps_suffix == 0.0

    # Zero-latency op chained into a 5-cycle op: op0 debits 0.002 and hands off 5*p_cyc in cycle 0.
    mlir_chain, wit_chain = _stamp_custom_program(
        [(0, 0, 0.002), (0, 5, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.01,
    )
    mid = simulate(mlir_chain, wit_chain, max_cycles=1)
    assert mid.eps_remaining_final == pytest.approx(0.01 - 0.002 - p_cyc, abs=1e-15)
    assert mid.final_component_states[0].eps_suffix == pytest.approx(4.0 * p_cyc, abs=1e-15)
    full = simulate(mlir_chain, wit_chain)
    assert full.verdict == "PASS"
    assert full.eps_remaining_final == pytest.approx(0.01 - 0.002 - 5.0 * p_cyc, abs=1e-15)
    assert full.final_component_states[0].eps_suffix == 0.0


def test_v011_d1_active_op_spanning_fenced_into_commit_queue_drain() -> None:
    """Active op completes while FENCED, holds downstream, queues next op, then drains at commit."""
    p_cyc = 1.0e-4
    # d=5 (admitted_d=5): op0 spans cycles 0..2, op1 planned at cycles 3..6.
    # EpochRequestEvent at cycle 1 fences cid=0 across op0's end (cycle 2) and op1's planned start (3),
    # then EpochCommitEvent commits at cycle 5 and drains queued op1.
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 3, 0.0), (0, 4, 0.0)],
        d=5,
        p_cyc=p_cyc,
        d_eps_drop=1.0e-3,
        eps_max=0.05,
        d_buf_cyc=10,
    )
    fence_ev: list[tuple[int, SimEvent]] = [
        (1, EpochRequestEvent(cycle=1, component_id=0, epoch_id=1))
    ]
    during_fence = simulate(mlir_text, wit_text, stress_events=fence_ev, max_cycles=5)
    assert during_fence.final_component_states[0].state == "FENCED"
    assert during_fence.final_component_states[0].eps_suffix == pytest.approx(
        4.0 * p_cyc, abs=1e-15
    )

    at_commit = simulate(mlir_text, wit_text, stress_events=fence_ev, max_cycles=6)
    assert at_commit.final_component_states[0].state == "RUNNING"
    assert at_commit.final_component_states[0].eps_suffix == pytest.approx(4.0 * p_cyc, abs=1e-15)
    assert any(
        eff.component_id == 0 and eff.effect == "OP_START_QUEUED" and eff.cycle == 3
        for eff in at_commit.effects
    )

    full = simulate(mlir_text, wit_text, stress_events=fence_ev)
    assert full.verdict == "PASS"
    assert full.truncated is False
    assert full.total_cycles == 10
    assert full.epochs_committed == 1
    assert full.final_component_states[0].eps_suffix == 0.0
