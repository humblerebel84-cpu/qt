"""Unit tests for ADR-018: module-global shared budget, suffix frontier, single debit, and abort."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.admission.witness import assemble_and_stamp_artifacts
from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import JsonValue, canonicalize_jcs, sha256_jcs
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
    BufferTickEvent,
    DefectEvent,
    EpochRequestEvent,
    HeavyTailLatencyModel,
    HeraldEvent,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimConfig,
    SimEvent,
    SyndromeShot,
    Tier1DiscardEvent,
    VerdictLateEvent,
    VerdictOntimeEvent,
    compute_t_expire_for_fidelity,
    replay_zenodo_slice,
    simulate,
)
from qt_ltc.verifier import validate_sim_audit_log_schema, verify_artifacts
from qt_ltc.verifier.checks_static import compute_required_d_buf_cyc

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
AUDIT_SCHEMA_PATH = REPO_ROOT / "schemas" / "sim_audit_log.schema.json"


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
            ("eps_suffix", eps_suffix),
            ("error_cost", error_cost),
            ("latency_cyc", latency),
        ),
    )


def _stamp_custom_program(
    specs: list[tuple[int, int, float]],
    *,
    d: int = 5,
    p_cyc: float = 1.0e-4,
    d_eps_drop: float = 5.0e-4,
    w_cut: int = 10,
    eps_max: float = 0.05,
    d_buf_cyc: int = 10,
    active_patches: int = 1,
    reroute_mode: Literal["relocate_clean", "deform_in_place"] = "relocate_clean",
    extra_templates: tuple[TemplateEntry, ...] = (),
) -> tuple[str, str]:
    base = _golden_module()
    q_ty = LqubitType(family="rotated_surface", d=d, orient="xz")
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
    resid_entry = lut[0]
    r_cyc_resid = float(active_patches) * resid_entry.p_cyc

    computed_suffixes: list[float] = [0.0] * len(specs)
    downstream = 0.0
    for idx in range(len(specs) - 1, -1, -1):
        _cid, lat, err = specs[idx]
        val = float(lat) * r_cyc_resid + err + downstream
        computed_suffixes[idx] = val
        downstream = val

    entry_suffix = computed_suffixes[0] if computed_suffixes else 0.0
    total_latency = sum(lat for _cid, lat, _err in specs)
    eps_wc = entry_suffix
    eps_slack = eps_max - eps_wc
    assert eps_slack >= 0.0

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
        sym_name="adr018_program",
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
        D_hw_max_cyc=max(d_buf_cyc, 16, base.profile.D_hw_max_cyc),
    )
    actual_d_buf = max(d_buf_cyc, compute_required_d_buf_cyc(profile, lut))
    envelope = replace(base.envelope, k_resid=0, reroute_mode=reroute_mode)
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
        D_buf_cyc=actual_d_buf,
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
        resid_tmpl_id=0,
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
    selected_obj["D_buf_cyc"] = actual_d_buf
    selected_obj["H_max_cyc"] = d
    selected_obj["spec_cap_cyc"] = d
    selected_obj["T_prog_cyc"] = max(1, total_latency)
    selected_obj["M_max"] = 0
    selected_obj["resid_tmpl_id"] = 0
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

    artifact_scope: Literal["mlir_only"] = "mlir_only"
    bundle = assemble_and_stamp_artifacts(module, tmpl, artifact_scope=artifact_scope)
    assert verify_artifacts(
        bundle.stamped_mlir_text, witness_text=bundle.stamped_witness_json
    ).passed
    return bundle.stamped_mlir_text, bundle.stamped_witness_json


def test_adr018_lock1_scenario_2a_cumulative_budget_exhaustion() -> None:
    """Two components each spending 0.6 * eps_max abort deterministically instead of passing."""
    p_cyc = 1.0e-4
    eps_max = 0.01
    # Comp 0 spends ~0.005 (0.5*eps_max) across ops + cycle debits, then Comp 1 late drop
    # (0.006 = 0.6*eps_max) pushes combined spend past eps_max -> module-fatal Tier-4 abort.
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0056), (1, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=0.006,
        eps_max=eps_max,
    )
    res = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, VerdictLateEvent(cycle=5, component_id=1, delta=(), w=11))],
    )
    assert res.verdict == "ABORTED"
    assert res.truncated is False
    assert res.incidents[-1].kind == "HEADROOM_EXHAUSTED"
    assert res.incidents[-1].component_id == 1
    assert res.accumulated_hazards == pytest.approx(eps_max - res.eps_remaining_final, abs=1e-12)
    assert [s.state for s in res.final_component_states] == ["ABORTED", "ABORTED"]
    assert res.final_component_states[0].eps_remaining == pytest.approx(
        res.final_component_states[1].eps_remaining, abs=1e-15
    )

    # Two bursts of 0.006 each (0.6*eps_max on cid=0 and 0.6*eps_max on cid=1) against
    # eps_max=0.01: first burst passes into DEGRADED, second burst MUST abort.
    mlir_bursts, wit_bursts = _stamp_custom_program(
        [(0, 4, 0.0), (1, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=0.006,
        eps_max=0.01,
    )
    res_one = simulate(
        mlir_bursts,
        wit_bursts,
        stress_events=[(1, VerdictLateEvent(cycle=1, component_id=0, delta=(), w=11))],
    )
    assert res_one.verdict == "PASS"
    assert res_one.eps_remaining_final == pytest.approx(0.01 - 0.006 - 8.0 * p_cyc, abs=1e-12)

    res_two = simulate(
        mlir_bursts,
        wit_bursts,
        stress_events=[
            (1, VerdictLateEvent(cycle=1, component_id=0, delta=(), w=11)),
            (5, VerdictLateEvent(cycle=5, component_id=1, delta=(), w=11)),
        ],
    )
    assert res_two.verdict == "ABORTED"
    assert res_two.total_cycles == 6
    assert res_two.incidents[-1].kind == "HEADROOM_EXHAUSTED"
    assert res_two.incidents[-1].component_id == 1
    assert res_two.accumulated_hazards == pytest.approx(
        0.01 - res_two.eps_remaining_final, abs=1e-12
    )


def test_adr018_lock1_watermark_propagation_live_starting_and_paused() -> None:
    """Crossing eps_wc propagates DEGRADED to live RUNNING, newly starting, and un-pausing components."""
    p_cyc = 1.0e-4
    # Schedule: cid=0(lat=2, err=0.0055), cid=1(lat=6), cid=0(lat=6), cid=2(lat=2).
    # eps_max=0.01, static eps_wc = 0.0055 + 16*1e-4 = 0.0071.
    # After cid=0's 0.0055 debit on cycle 0, shared_eps_remaining = 0.0045 <= 0.0071 (eps_wc).
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 2, 0.0055), (1, 6, 0.0), (0, 6, 0.0), (2, 2, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.01,
        d_buf_cyc=10,
    )

    # Check paused states preserve active pause while running/starting peers observe DEGRADED:
    # Fence cid=1 at cycle 3 (no open windows, d=5 => commits at cycle 5).
    # At cycle 4 (max_cycles=5): cid=1 is FENCED while live cid=0 is DEGRADED and cid=2 is RUNNING.
    mid = simulate(
        mlir_text,
        wit_text,
        stress_events=[(3, EpochRequestEvent(cycle=3, component_id=1, epoch_id=1))],
        max_cycles=5,
    )
    by_mid = {s.component_id: s for s in mid.final_component_states}
    assert by_mid[0].state == "DEGRADED"
    assert by_mid[1].state == "FENCED"
    assert by_mid[2].state == "RUNNING"  # Not started yet.
    assert by_mid[0].eps_remaining == pytest.approx(by_mid[1].eps_remaining, abs=1e-15)
    assert by_mid[1].eps_remaining == pytest.approx(by_mid[2].eps_remaining, abs=1e-15)

    # At cycle 5 (max_cycles=6): EpochCommitEvent fires on cid=1 and observes DEGRADED immediately upon exit.
    post_commit = simulate(
        mlir_text,
        wit_text,
        stress_events=[(3, EpochRequestEvent(cycle=3, component_id=1, epoch_id=1))],
        max_cycles=6,
    )
    by_post = {s.component_id: s for s in post_commit.final_component_states}
    assert by_post[1].state == "DEGRADED"

    # Also test live cid=0 & cid=1 transitioning RUNNING -> DEGRADED together on a single debit crossing eps_wc,
    # while paused cid=2 (REROUTING) retains REROUTING until RerouteComplete, then becomes DEGRADED.
    # Schedule: [(0, 2, 0.0030), (2, 3, 0.0), (1, 6, 0.0), (0, 4, 0.0), (3, 2, 0.0)]:
    # - eps_wc = 17*1e-4 + 0.0030 = 0.0047; eps_max = 0.0090 (before cycle 7: rem = 0.0060 - 7*1e-4 = 0.0053 > eps_wc).
    # - at cycle 7, VerdictLateEvent (d_eps_drop = 0.0015) pushes remaining to ~0.0037 <= 0.0047 (eps_wc)
    #   while preserving enough slack to pay reroute_hazard (0.0013) + remaining cycles!
    mlir_sync, wit_sync = _stamp_custom_program(
        [(0, 2, 0.0030), (2, 3, 0.0), (1, 6, 0.0), (0, 4, 0.0), (3, 2, 0.0)],
        d=5,
        p_cyc=p_cyc,
        d_eps_drop=0.0015,
        eps_max=0.0090,
    )
    pause_mid = simulate(
        mlir_sync,
        wit_sync,
        stress_events=[
            (3, DefectEvent(cycle=3, component_id=2, delta_new=(1,), fault_class="data")),
            (7, VerdictLateEvent(cycle=7, component_id=0, delta=(), w=11)),
        ],
        max_cycles=8,
    )
    by_pause = {s.component_id: s for s in pause_mid.final_component_states}
    assert by_pause[0].state == "DEGRADED"
    assert by_pause[1].state == "DEGRADED"
    assert by_pause[2].state == "REROUTING"
    assert by_pause[3].state == "RUNNING"  # Unstarted yet.

    # Full run with RerouteComplete at cycle 8: cid=2 exits REROUTING directly into DEGRADED,
    # and later cid=3 starts its first op directly in DEGRADED.
    full = simulate(
        mlir_sync,
        wit_sync,
        stress_events=[
            (3, DefectEvent(cycle=3, component_id=2, delta_new=(1,), fault_class="data")),
            (7, VerdictLateEvent(cycle=7, component_id=0, delta=(), w=11)),
            (8, RerouteCompleteEvent(cycle=8, component_id=2)),
        ],
    )
    assert full.verdict == "PASS"
    assert all(s.state == "DEGRADED" for s in full.final_component_states)
    assert full.accumulated_hazards == pytest.approx(0.0090 - full.eps_remaining_final, abs=1e-12)

    # Also verify RESETTING exits into DEGRADED when shared_eps_remaining <= eps_wc.
    reset_full = simulate(
        mlir_sync,
        wit_sync,
        stress_events=[
            (
                3,
                DefectEvent(
                    cycle=3,
                    component_id=2,
                    delta_new=(1,),
                    fault_class="ancilla",
                    confined_to_ancilla=True,
                ),
            ),
            (7, VerdictLateEvent(cycle=7, component_id=0, delta=(), w=11)),
            (8, ResetCompleteEvent(cycle=8, component_id=2)),
        ],
    )
    assert reset_full.verdict == "PASS"
    assert all(s.state == "DEGRADED" for s in reset_full.final_component_states)


def _branched_multi_component_bundle(*, p_cyc: float = 1.0e-4) -> tuple[str, str]:
    base = _golden_module()
    q_ty = LqubitType(family="rotated_surface", d=5, orient="xz")
    lut = (
        TemplateEntry(
            id=0,
            kind="clean",
            d_eff=5,
            w_cut=10,
            p_cyc=p_cyc,
            d_eps_drop=5.0e-4,
            t_dec_ns=2602,
        ),
    )

    def _op(res: str, operand: str, lat: int, err: float, suf: float, cid: int) -> MlirOp:
        return _patch_op(
            res, operand, q_ty, latency=lat, error_cost=err, eps_suffix=suf, component_id=cid
        )

    # entry: op0 (cid=0, lat=4, err=1e-6, suf=25*r+1e-6) -> branches to fast (5*r) or slow (21*r)
    r = p_cyc
    entry = MlirBlock(
        label="^entry",
        args=(("%q", q_ty), ("%c", "i1")),
        ops=(
            _op("%q0", "%q", 4, 1.0e-6, 25.0 * r + 1.0e-6, 0),
            MlirOp(
                op_name="cf.cond_br",
                results=(),
                operands=("%c",),
                attrs=(),
                successors=("^fast", "^slow"),
            ),
        ),
    )
    fast = MlirBlock(
        label="^fast",
        args=(),
        ops=(
            _op("%qf", "%q0", 5, 0.0, 5.0 * r, 1),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%qf",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    slow = MlirBlock(
        label="^slow",
        args=(),
        ops=(
            _op("%qs", "%q0", 21, 0.0, 21.0 * r, 1),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%qs",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    merge = MlirBlock(
        label="^merge",
        args=(("%qm", q_ty),),
        ops=(MlirOp(op_name="func.return", results=(), operands=("%qm",), attrs=()),),
    )
    fn = MlirFunc(
        sym_name="branched_mc",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(entry, fast, slow, merge)),
    )
    prof_b = replace(base.profile, d=5, D_hw_max_cyc=16)
    d_buf_b = max(10, compute_required_d_buf_cyc(prof_b, lut))
    mod = replace(
        base,
        active_patches=1,
        resid_tmpl_id=0,
        template_lut=lut,
        profile=prof_b,
        envelope=replace(base.envelope, k_resid=0),
        budget=replace(base.budget, eps_max=0.05),
        stall_model=replace(
            base.stall_model,
            mode="prefill",
            W_max_cyc=None,
            gamma_timeout=None,
            gamma_stall=None,
            plugin_id="builtin.prefill_v1",
        ),
        admitted=replace(
            base.admitted,
            admitted_d=5,
            admitted_pool=400,
            D_buf_cyc=d_buf_b,
            H_max_cyc=5,
            spec_cap_cyc=5,
            T_prog_cyc=25,
            M_max=0,
            eps_wc=25.0 * r + 1.0e-6,
            eps_slack=0.05 - (25.0 * r + 1.0e-6),
        ),
        functions=(fn,),
    )
    tmpl = copy.deepcopy(_golden_witness_template())
    inputs_obj = cast(dict[str, Any], tmpl["inputs"])
    cast(dict[str, Any], inputs_obj["envelope"])["k_resid"] = 0
    cast(dict[str, Any], inputs_obj["budget"])["eps_max"] = 0.05
    inputs_obj["stall_model"] = {
        "mode": "prefill",
        "W_max_cyc": None,
        "gamma_timeout": None,
        "gamma_stall": None,
        "plugin_id": "builtin.prefill_v1",
        "contention_group": base.stall_model.contention_group,
    }
    passes_obj = cast(list[dict[str, Any]], tmpl["passes"])
    passes_obj[0]["lut_entry_count"] = 1
    passes_obj[2]["program_eps_suffix_entry"] = mod.admitted.eps_wc
    passes_obj[2]["tail_excerpt_eps_suffix"] = mod.admitted.eps_wc
    sel = cast(dict[str, Any], tmpl["selected"])
    sel["admitted_d"] = 5
    sel["admitted_pool"] = 400
    sel["D_buf_cyc"] = d_buf_b
    sel["H_max_cyc"] = 5
    sel["spec_cap_cyc"] = 5
    sel["T_prog_cyc"] = 25
    sel["M_max"] = 0
    sel["resid_tmpl_id"] = 0
    sel["arithmetic"] = {
        "eps_max": 0.05,
        "program_eps_suffix_entry": mod.admitted.eps_wc,
        "eps_fault_events": 0.0,
        "eps_tail_overflow": 0.0,
        "eps_wc": mod.admitted.eps_wc,
        "eps_slack": mod.admitted.eps_slack,
    }
    sel["stall_verdict"] = {
        "mode": "prefill",
        "K_merges": 0,
        "required_pool": 0,
        "t_expire_cyc": compute_t_expire_for_fidelity(
            base.policy.f0_nominal, base.policy, base.profile.tau_se_ns
        ),
        "last_merge_end_cyc": 0,
        "passed": True,
    }
    artifact_scope: Literal["mlir_only"] = "mlir_only"
    bundle = assemble_and_stamp_artifacts(mod, tmpl, artifact_scope=artifact_scope)
    assert verify_artifacts(
        bundle.stamped_mlir_text, witness_text=bundle.stamped_witness_json
    ).passed
    return bundle.stamped_mlir_text, bundle.stamped_witness_json


def test_adr018_lock2_four_suffix_frontier_invariants() -> None:
    """Verify 1-op vs 31-op parity, interleaved queued reserve, CFG branch release, and >= 0 / == 0."""
    p_cyc = 1.0e-4

    # 1. Single-component 1-op (lat=31) vs 31-op (lat=1 each) frontier equivalence across cycles.
    mlir_1, wit_1 = _stamp_custom_program([(0, 31, 0.0)], p_cyc=p_cyc, eps_max=0.05)
    mlir_31, wit_31 = _stamp_custom_program([(0, 1, 0.0)] * 31, p_cyc=p_cyc, eps_max=0.05)
    for stop in (0, 5, 17, 30, 31):
        r1 = simulate(mlir_1, wit_1, max_cycles=stop)
        r31 = simulate(mlir_31, wit_31, max_cycles=stop)
        assert r1.final_component_states[0].eps_suffix == pytest.approx(
            r31.final_component_states[0].eps_suffix, abs=1e-15
        )
        assert r1.eps_remaining_final == pytest.approx(r31.eps_remaining_final, abs=1e-15)
        assert r1.final_component_states[0].eps_suffix >= 0.0

    # 2. Multi-component interleaved + FENCED queued ops: no double-counting, drains cleanly to 0.0.
    mlir_q, wit_q = _stamp_custom_program(
        [(0, 4, 0.0), (1, 4, 0.0), (0, 4, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=10,
    )
    # Fence at cycle 6 (d=5, commits at cycle 10): op2 queues at planned_start_cycles[2]=8 while FENCED.
    fence_stress = [(6, EpochRequestEvent(cycle=6, component_id=0, epoch_id=1))]
    q_mid = simulate(mlir_q, wit_q, stress_events=fence_stress, max_cycles=10)
    assert q_mid.final_component_states[0].eps_suffix == pytest.approx(4.0 * p_cyc, abs=1e-15)
    assert q_mid.final_component_states[1].eps_suffix == pytest.approx(4.0 * p_cyc, abs=1e-15)
    q_done = simulate(mlir_q, wit_q, stress_events=fence_stress)
    assert q_done.verdict == "PASS"
    assert q_done.total_cycles == 15
    assert all(s.eps_suffix == 0.0 for s in q_done.final_component_states)

    # 3. worst_case vs seeded CFG branching: fast branch retains heavy branch tail D_0 while op0
    #    is ACTIVE (cycles 0..3), releases to fast.eps_suffix (5*r) only after op0 completes.
    b_mlir, b_wit = _branched_multi_component_bundle(p_cyc=p_cyc)
    worst = simulate(b_mlir, b_wit, config=SimConfig(branch_policy="worst_case", seed=0))
    assert worst.total_cycles == 25
    assert all(s.eps_suffix == 0.0 for s in worst.final_component_states)

    # Cycle 3 end (max_cycles=3 -> op0 has 1 cycle left ACTIVE, T(1)=D_0=21*r): suffix = 22*r.
    fast_during_op0 = simulate(
        b_mlir, b_wit, config=SimConfig(branch_policy="seeded", seed=1), max_cycles=3
    )
    assert fast_during_op0.final_component_states[0].eps_suffix == pytest.approx(
        22.0 * p_cyc, abs=1e-15
    )
    # Cycle 4 end (max_cycles=4 -> op0 COMPLETED, branched into fast): suffix drops cleanly to 5*r!
    fast_after_op0 = simulate(
        b_mlir, b_wit, config=SimConfig(branch_policy="seeded", seed=1), max_cycles=4
    )
    assert fast_after_op0.final_component_states[0].eps_suffix == pytest.approx(
        5.0 * p_cyc, abs=1e-15
    )

    # 4. Non-negativity invariant and exact 0.0 completion across all seeded cycles.
    for cyc in range(1, 12):
        step_res = simulate(
            b_mlir, b_wit, config=SimConfig(branch_policy="seeded", seed=1), max_cycles=cyc
        )
        for comp in step_res.final_component_states:
            assert comp.eps_suffix >= 0.0
        if cyc >= 9:
            assert step_res.verdict == "PASS"
            assert step_res.total_cycles == 9
            assert all(comp.eps_suffix == 0.0 for comp in step_res.final_component_states)


def test_adr018_lock3_single_cycle_debit_max_p_cyc_owner_and_replay_dedup() -> None:
    """Concurrent live components charge active_patches*max(p_cyc) once/cycle & dedup replay."""
    p_base = 1.0e-4
    p_degraded = 4.0e-4
    extra = (
        TemplateEntry(
            id=1,
            kind="bulk_1_data",
            d_eff=4,
            w_cut=8,
            p_cyc=p_degraded,
            d_eps_drop=2.0e-4,
            t_dec_ns=3000,
        ),
    )

    # 1. Dynamic max(p_cyc) owner: cid=0(lat=2) -> cid=1(lat=5) -> cid=0(lat=4), reroute_mode=deform_in_place.
    #    At cycle 1, Defect(cid=1) + RerouteComplete(cid=1) switches cid=1 from p_base to p_degraded (4*p_base).
    #    During cycles 2..10 when cid=0 & cid=1 are live, cycle debit is active_patches * p_degraded ONCE/cycle.
    mlir_dyn, wit_dyn = _stamp_custom_program(
        [(0, 2, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_base,
        d_eps_drop=2.0e-4,
        eps_max=0.05,
        active_patches=10,
        reroute_mode="deform_in_place",
        extra_templates=extra,
    )
    # Wait: defect starts at cycle 2, completes reroute at cycle 4. At cycle 2..3 cid=1 is REROUTING (paused).
    # Re-run cleanly: defect on cid=1 at cycle 3 (op1 started cycle 2), RerouteComplete at cycle 4:
    # Cycle 0..1: cid=0 live -> p_base (2*10*p_base)
    # Cycle 2: cid=0 & cid=1 live -> p_base (10*p_base)
    # Cycle 3: Defect at prio 1 AFTER VerdictOntime(3, p_base) ran -> p_base (10*p_base)
    # Cycle 4: RerouteComplete(cid=1) at prio 0 after auto VerdictOntime? Auto is prio 0, Reroute is prio 0 AFTER
    # auto on seq, so auto(4) paid p_base, reroute complete pays reroute_hazard, then cycles 5..6 pay p_degraded!
    # Schedule Defect+RerouteComplete BEFORE cycle 5 check, and verify VerdictOntime owner = cid=1 for cycles 5..7!
    dyn_events: list[tuple[int, SimEvent]] = [
        (3, DefectEvent(cycle=3, component_id=1, delta_new=(1,), fault_class="data")),
        (4, RerouteCompleteEvent(cycle=4, component_id=1)),
    ]
    dyn_res = simulate(mlir_dyn, wit_dyn, stress_events=dyn_events)
    assert dyn_res.verdict == "PASS"
    assert dyn_res.total_cycles == 11
    # Confirm cid=1 ran through completion and switched to template 1 (p_degraded).
    assert dyn_res.final_component_states[1].active_template_id == 1
    assert dyn_res.final_component_states[1].p_cyc == pytest.approx(p_degraded, abs=1e-15)
    mod_dyn = parse_mlir(mlir_dyn)
    solve_cyc = (
        mod_dyn.profile.t_solve_wc_ns + mod_dyn.profile.tau_se_ns - 1
    ) // mod_dyn.profile.tau_se_ns
    expected_reroute = float(mod_dyn.profile.n_detect_cyc + solve_cyc + 5) * (10.0 * p_base)
    # Cycles 0..3 pay 10*p_base (4 ticks); cycle 4 switches cid=1 to p_degraded via RerouteComplete(4)
    # before VerdictOntime(4), so cycles 4..6 pay 10*p_degraded once/cycle (3 ticks), and cycles
    # 7..10 pay 10*p_base (4 ticks).
    expected_total = (
        (4.0 * 10.0 * p_base) + (3.0 * 10.0 * p_degraded) + (4.0 * 10.0 * p_base) + expected_reroute
    )
    assert dyn_res.accumulated_hazards == pytest.approx(expected_total, abs=1e-12)

    # Explicit VerdictOntimeEvent on cycle 2 prevents auto VerdictOntimeEvent double-charge on cycle 2.
    explicit_ontime_res = simulate(
        mlir_dyn,
        wit_dyn,
        stress_events=[(2, VerdictOntimeEvent(cycle=2, component_id=1, delta=(), w=0))],
    )
    assert explicit_ontime_res.verdict == "PASS"
    assert explicit_ontime_res.total_cycles == 11
    assert explicit_ontime_res.accumulated_hazards == pytest.approx(11.0 * 10.0 * p_base, abs=1e-12)

    # 2. Replay deduplication on interleaved 2-component module during live window:
    #    w=21 (> w_cut=10) on round 5 while BOTH cid=0 and cid=1 are live:
    #    emits 1 VerdictLateEvent (not 2), debits active_patches*p_cyc once per cycle + d_eps_drop once,
    #    propagates DEGRADED to BOTH cid=0 and cid=1, while base_stress_events remain additive.
    mlir_rep, wit_rep = _stamp_custom_program(
        [(0, 3, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_base,
        d_eps_drop=5.0e-4,
        w_cut=10,
        eps_max=0.0024,
        active_patches=1,
    )
    zero_tail = HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
    )

    weights = (
        1,
        1,
        1,
        1,
        1,
        21,
        1,
        1,
        1,
        1,
        1,
        1,
    )  # 12 planned rounds, burst at round 5 (both 0&1 live!)
    rep = replay_zenodo_slice(
        mlir_rep,
        wit_rep,
        [SyndromeShot(shot_index=0, round_weights=weights)],
        zero_tail,
    )
    assert rep.shots_passed == 1
    assert rep.tier_incident_totals["tier2"] == 1
    audit = rep.audit_logs[0]
    assert cast(list[dict[str, Any]], audit["incidents"])[0]["cycle"] == 5
    comps = cast(list[dict[str, Any]], audit["final_component_states"])
    assert comps[0]["state"] == "DEGRADED"
    assert comps[1]["state"] == "DEGRADED"
    assert cast(dict[str, Any], audit["summary"])["accumulated_hazards"] == pytest.approx(
        12.0 * p_base + 5.0e-4, abs=1e-12
    )

    # Explicit base_stress_events targeting both components remain additive.
    rep_additive = replay_zenodo_slice(
        mlir_rep,
        wit_rep,
        [SyndromeShot(shot_index=0, round_weights=weights)],
        zero_tail,
        base_stress_events=[(4, VerdictLateEvent(cycle=4, component_id=1, delta=(), w=15))],
    )
    assert rep_additive.tier_incident_totals["tier2"] == 2
    assert cast(dict[str, Any], rep_additive.audit_logs[0]["summary"])[
        "accumulated_hazards"
    ] == pytest.approx(12.0 * p_base + 1.0e-3, abs=1e-12)


def test_adr018_lock4_module_fatal_abort_precedence_and_truncation_schema() -> None:
    """Any component Tier-4 abort halts entire module; FAIL > ABORTED > PASS; truncation schema valid."""
    p_cyc = 1.0e-4

    # 1. HEADROOM_EXHAUSTED on cid=0 halts cid=1 immediately at cycle 4 (not running cycles 5..9).
    mlir_hr, wit_hr = _stamp_custom_program(
        [(0, 4, 0.0), (1, 6, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=0.0497,
        eps_max=0.05,
    )
    hr_res = simulate(
        mlir_hr,
        wit_hr,
        stress_events=[(3, VerdictLateEvent(cycle=3, component_id=0, delta=(), w=11))],
    )
    assert hr_res.verdict == "ABORTED"
    assert hr_res.truncated is False
    assert hr_res.total_cycles == 4
    assert [s.state for s in hr_res.final_component_states] == ["ABORTED", "ABORTED"]
    assert len(hr_res.incidents) == 1
    assert hr_res.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert hr_res.incidents[0].component_id == 0
    assert any(
        eff.component_id == 1
        and eff.effect == "MODULE_FATAL_ABORT:trigger_comp=0,target_comp=1,cycle=3"
        for eff in hr_res.effects
    )

    # 2. DEFECT_OUT_OF_ENVELOPE and PROFILE_MISMATCH_SLOWER on cid=0 halt running cid=1 immediately.
    mlir_def, wit_def = _stamp_custom_program(
        [(0, 2, 0.0), (1, 6, 0.0), (0, 4, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.05,
    )
    env_res = simulate(
        mlir_def,
        wit_def,
        stress_events=[
            (
                4,
                DefectEvent(
                    cycle=4,
                    component_id=0,
                    delta_new=(1, 2, 3, 4),
                    fault_class="data",
                    cluster_size=4,
                ),
            )
        ],
    )
    assert env_res.verdict == "ABORTED"
    assert env_res.truncated is False
    assert env_res.total_cycles == 5
    assert [s.state for s in env_res.final_component_states] == ["ABORTED", "ABORTED"]
    assert env_res.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"
    assert any(
        e.effect == "MODULE_FATAL_ABORT:trigger_comp=0,target_comp=1,cycle=4"
        for e in env_res.effects
    )

    prof_res = simulate(
        mlir_def,
        wit_def,
        stress_events=[
            (
                3,
                ProfileMismatchEvent(
                    cycle=3,
                    component_id=0,
                    faster=False,
                    new_profile_hash="sha256:regressed",
                    new_D_buf_cyc=12,
                ),
            )
        ],
    )
    assert prof_res.verdict == "ABORTED"
    assert prof_res.total_cycles == 4
    assert prof_res.incidents[0].kind == "PROFILE_MISMATCH_SLOWER"
    assert [s.state for s in prof_res.final_component_states] == ["ABORTED", "ABORTED"]

    # 3. Precedence negative test: guard violation + Tier-4 abort -> FAIL (NOT ABORTED).
    prec_res = simulate(
        mlir_def,
        wit_def,
        stress_events=[
            (1, Tier1DiscardEvent(cycle=1, component_id=1, slot_id=7, phase="MERGE_COMMITTED")),
            (
                4,
                DefectEvent(
                    cycle=4,
                    component_id=0,
                    delta_new=(1, 2, 3, 4),
                    fault_class="data",
                    cluster_size=4,
                ),
            ),
        ],
    )
    assert any(g.code is ErrorCode.SIM_TIER1_AFTER_COMMIT for g in prec_res.guard_violations)
    assert any(inc.tier == 4 for inc in prec_res.incidents)
    assert prec_res.verdict == "FAIL"

    # 4. Explicit max_cycles truncation on multi-component run validates against sim_audit_log.schema.json
    #    with identical synchronized shared eps_remaining across all final_component_states.
    schema_obj = json.loads(AUDIT_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema_obj)
    trunc_res = simulate(mlir_def, wit_def, max_cycles=5)
    assert trunc_res.verdict == "FAIL"
    assert trunc_res.truncated is True
    trunc_log = trunc_res.to_audit_log()
    validator.validate(trunc_log)
    assert validate_sim_audit_log_schema(trunc_log) is None
    f_states = cast(list[dict[str, Any]], trunc_log["final_component_states"])
    assert f_states[0]["eps_remaining"] == pytest.approx(f_states[1]["eps_remaining"], abs=1e-15)


@pytest.mark.determinism
def test_adr018_multicomponent_determinism() -> None:
    """Repeated multi-component runs with FENCED, deform_in_place reroute, and late bursts are byte-identical."""
    p_base = 1.0e-4
    extra = (
        TemplateEntry(
            id=1,
            kind="bulk_1_data",
            d_eff=4,
            w_cut=8,
            p_cyc=3.0e-4,
            d_eps_drop=2.0e-4,
            t_dec_ns=3000,
        ),
    )
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        d=5,
        p_cyc=p_base,
        d_eps_drop=2.0e-4,
        eps_max=0.05,
        d_buf_cyc=8,
        active_patches=5,
        reroute_mode="deform_in_place",
        extra_templates=extra,
    )
    events: list[tuple[int, SimEvent]] = [
        (3, DefectEvent(cycle=3, component_id=1, delta_new=(1,), fault_class="data")),
        (4, RerouteCompleteEvent(cycle=4, component_id=1)),
        (6, EpochRequestEvent(cycle=6, component_id=0, epoch_id=2)),
        (7, VerdictLateEvent(cycle=7, component_id=1, delta=(), w=12)),
    ]
    r1 = simulate(mlir_text, wit_text, stress_events=events, config=SimConfig(seed=17))
    r2 = simulate(mlir_text, wit_text, stress_events=events, config=SimConfig(seed=17))
    assert r1.verdict == r2.verdict == "PASS"
    assert canonicalize_jcs(r1.to_audit_log()) == canonicalize_jcs(r2.to_audit_log())
    assert sha256_jcs(r1.to_audit_log()) == sha256_jcs(r2.to_audit_log())


def test_adr018_explicit_overweight_ontime_parity_with_late() -> None:
    """Finding 3.1: explicit overweight VerdictOntimeEvent matches VerdictLateEvent identically."""
    p_cyc = 1.0e-4
    d_eps_drop = 5.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=d_eps_drop,
        w_cut=10,
        eps_max=0.05,
        active_patches=1,
    )
    clean = simulate(
        mlir_text,
        wit_text,
        stress_events=[(0, VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=0))],
        max_cycles=4,
    )
    late = simulate(
        mlir_text,
        wit_text,
        stress_events=[(0, VerdictLateEvent(cycle=0, component_id=0, delta=(), w=11))],
        max_cycles=4,
    )
    overweight_ontime = simulate(
        mlir_text,
        wit_text,
        stress_events=[(0, VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=11))],
        max_cycles=4,
    )
    assert clean.verdict == "PASS"
    assert clean.total_cycles == 4
    assert clean.accumulated_hazards == pytest.approx(4.0 * p_cyc, abs=1e-15)

    assert late.verdict == "PASS"
    assert late.total_cycles == 4
    assert late.truncated is False
    assert late.accumulated_hazards == pytest.approx(4.0 * p_cyc + d_eps_drop, abs=1e-15)

    assert overweight_ontime.verdict == "PASS"
    assert overweight_ontime.truncated is False
    assert overweight_ontime.total_cycles == 4
    assert overweight_ontime.accumulated_hazards == pytest.approx(
        late.accumulated_hazards, abs=1e-15
    )
    assert len(overweight_ontime.incidents) == 1
    assert overweight_ontime.incidents[0].kind == "LATE_VERDICT_FALLBACK"

    # Also verify multi-component overweight VerdictOntimeEvent advances both live components cleanly.
    mc_mlir, mc_wit = _stamp_custom_program(
        [(0, 2, 0.0), (1, 4, 0.0), (0, 2, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=d_eps_drop,
        w_cut=10,
        eps_max=0.05,
        active_patches=1,
    )
    mc_late = simulate(
        mc_mlir,
        mc_wit,
        stress_events=[(3, VerdictLateEvent(cycle=3, component_id=1, delta=(), w=11))],
    )
    mc_overweight = simulate(
        mc_mlir,
        mc_wit,
        stress_events=[(3, VerdictOntimeEvent(cycle=3, component_id=1, delta=(), w=11))],
    )
    assert mc_overweight.verdict == "PASS"
    assert mc_overweight.total_cycles == mc_late.total_cycles == 8
    assert mc_overweight.accumulated_hazards == pytest.approx(
        mc_late.accumulated_hazards, abs=1e-15
    )
    assert mc_overweight.eps_remaining_final == pytest.approx(
        mc_late.eps_remaining_final, abs=1e-15
    )


def test_adr018_explicit_ontime_low_p_cyc_charges_chip_max() -> None:
    """Finding 3.2: explicit clean VerdictOntimeEvent on low-p_cyc peer still charges max(p_cyc)."""
    p_base = 1.0e-4
    p_degraded = 4.0e-4
    extra = (
        TemplateEntry(
            id=1,
            kind="bulk_1_data",
            d_eff=4,
            w_cut=8,
            p_cyc=p_degraded,
            d_eps_drop=2.0e-4,
            t_dec_ns=3000,
        ),
    )
    mlir_dyn, wit_dyn = _stamp_custom_program(
        [(0, 2, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_base,
        d_eps_drop=2.0e-4,
        eps_max=0.05,
        active_patches=10,
        reroute_mode="deform_in_place",
        extra_templates=extra,
    )
    base_events: list[tuple[int, SimEvent]] = [
        (3, DefectEvent(cycle=3, component_id=1, delta_new=(1,), fault_class="data")),
        (4, RerouteCompleteEvent(cycle=4, component_id=1)),
    ]
    auto_res = simulate(mlir_dyn, wit_dyn, stress_events=base_events)
    override_low_res = simulate(
        mlir_dyn,
        wit_dyn,
        stress_events=[
            *base_events,
            (5, VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)),
        ],
    )
    assert override_low_res.verdict == "PASS"
    assert override_low_res.total_cycles == auto_res.total_cycles == 11
    assert override_low_res.accumulated_hazards == pytest.approx(
        auto_res.accumulated_hazards, abs=1e-12
    )
    assert override_low_res.eps_remaining_final == pytest.approx(
        auto_res.eps_remaining_final, abs=1e-12
    )

    # Headroom boundary check: at cycle 5, cid=0 p_cyc*10=0.001 leaves headroom > suffix,
    # while chip max p_degraded*10=0.004 crosses suffix -> MUST abort with HEADROOM_EXHAUSTED.
    # Spend through cycle 4 = 4*0.001 + 0.013 (reroute) + 0.004 (cycle 4) = 0.021.
    # Pick eps_max = 0.030 -> rem at cycle 5 start = 0.009; active_suffix = (2+4)*0.001 = 0.006;
    # 0.009 - 0.001 = 0.008 > 0.006, while 0.009 - 0.004 = 0.005 <= 0.006 -> triggers HEADROOM_EXHAUSTED!
    mlir_tight, wit_tight = _stamp_custom_program(
        [(0, 2, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_base,
        d_eps_drop=2.0e-4,
        eps_max=0.030,
        active_patches=10,
        reroute_mode="deform_in_place",
        extra_templates=extra,
    )
    tight_override = simulate(
        mlir_tight,
        wit_tight,
        stress_events=[
            *base_events,
            (5, VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)),
        ],
    )
    assert tight_override.verdict == "ABORTED"
    assert tight_override.total_cycles == 6
    assert tight_override.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert tight_override.incidents[0].component_id == 0


def test_adr018_explicit_ontime_on_paused_component_does_not_suppress_auto() -> None:
    """Finding 3.2: paused/queued explicit VerdictOntimeEvent does not starve live peer cycle debit."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 3, 0.0), (1, 4, 0.0), (0, 2, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.05,
        active_patches=1,
    )
    # Schedule: op0(cid=0) cycles 0..2, op1(cid=1) cycles 3..6, op2(cid=0) planned at cycle 7.
    # Defect on cid=0 at cycle 4 puts cid=0 into REROUTING during cycle 5 while cid=1 is RUNNING!
    # Explicit VerdictOntimeEvent targeting paused cid=0 at cycle 5 queues onto cid=0, so auto
    # VerdictOntimeEvent STILL fires for eligible cid=1 at cycle 5.
    res = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (4, DefectEvent(cycle=4, component_id=0, delta_new=(1,), fault_class="data")),
            (5, VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)),
            (6, RerouteCompleteEvent(cycle=6, component_id=0)),
        ],
    )
    assert res.verdict == "PASS"
    assert res.truncated is False
    # Check cycle 5 still advanced op1 cleanly inside 4..6 so cid=1 finishes by cycle 7:
    # mid-check right after cycle 5 (max_cycles=6) shows cycle 5 paid at least 1 cycle hazard
    # and op1 advanced all 3 cycles (cycles 3, 4, 5 -> 1 cycle left + 2 cycles op2 = 3*p_cyc).
    mid = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (4, DefectEvent(cycle=4, component_id=0, delta_new=(1,), fault_class="data")),
            (5, VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)),
        ],
        max_cycles=6,
    )
    assert mid.eps_remaining_final == pytest.approx(0.05 - 6.0 * p_cyc, abs=1e-15)
    assert mid.final_component_states[0].eps_suffix == pytest.approx(3.0 * p_cyc, abs=1e-15)


def test_adr018_same_cycle_late_above_eps_wc_keeps_live_states_symmetric() -> None:
    """Finding 3.3: same-cycle late fallback + clean auto ontime above eps_wc keeps live peers symmetric."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 3, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=2.0e-4,
        w_cut=10,
        eps_max=0.05,
        active_patches=1,
    )
    # At cycle 5 (max_cycles=6 truncation check), both cid=0 and cid=1 are live and shared_eps_remaining >> eps_wc.
    # VerdictLateEvent(5) debits 2e-4 and auto VerdictOntimeEvent(5) cleanly restores RUNNING
    # symmetrically across both live components instead of leaving mixed ['RUNNING', 'DEGRADED'].
    mid = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, VerdictLateEvent(cycle=5, component_id=0, delta=(), w=21))],
        max_cycles=6,
    )
    assert mid.truncated is True
    assert mid.verdict == "FAIL"
    assert [s.state for s in mid.final_component_states] == ["RUNNING", "RUNNING"]
    assert mid.accumulated_hazards == pytest.approx(6.0 * p_cyc + 2.0e-4, abs=1e-15)

    # Full un-truncated completion with late burst at cycle 5 while above eps_wc also ends PASS & symmetric.
    full = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, VerdictLateEvent(cycle=5, component_id=0, delta=(), w=21))],
    )
    assert full.verdict == "PASS"
    assert [s.state for s in full.final_component_states] == ["RUNNING", "RUNNING"]
    assert full.accumulated_hazards == pytest.approx(12.0 * p_cyc + 2.0e-4, abs=1e-15)


def test_adr018_explicit_nonlive_undeclared_and_duplicate_ontime_single_debit() -> None:
    """Findings 3.1-3.4: retired/undeclared/duplicate clean ontime ticks never double-debit cycles."""
    p_cyc = 1.0e-4
    # Two-component module: cid=0 runs cycles 0..1 and retires; cid=1 runs cycles 2..5 (total 6 cycles).
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 2, 0.0), (1, 4, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.05,
        active_patches=1,
    )
    base = simulate(mlir_text, wit_text)
    assert base.verdict == "PASS"
    assert base.total_cycles == 6
    assert base.accumulated_hazards == pytest.approx(6.0 * p_cyc, abs=1e-15)

    # 1. Explicit clean VerdictOntimeEvent at cycle 3 targeting retired cid=0 while cid=1 is live:
    #    ignored with IGNORED_NONLIVE_CLEAN_VERDICT, auto handles cid=1 -> exact 6*p_cyc (never 7*p_cyc).
    retired_target = simulate(
        mlir_text,
        wit_text,
        stress_events=[(3, VerdictOntimeEvent(cycle=3, component_id=0, delta=(), w=0))],
    )
    assert retired_target.verdict == "PASS"
    assert retired_target.accumulated_hazards == pytest.approx(6.0 * p_cyc, abs=1e-15)
    assert any(
        eff.cycle == 3 and eff.component_id == 0 and eff.effect == "IGNORED_NONLIVE_CLEAN_VERDICT"
        for eff in retired_target.effects
    )

    # 2. Explicit clean VerdictOntimeEvent targeting undeclared cid=2:
    #    fail-closed ingress validation rejects undeclared component_id=2 with ValueError.
    with pytest.raises(ValueError, match="undeclared component_id=2"):
        simulate(
            mlir_text,
            wit_text,
            stress_events=[(3, VerdictOntimeEvent(cycle=3, component_id=2, delta=(), w=0))],
        )

    # 3. Multiple explicit clean VerdictOntimeEvents on the same cycle while two components are live:
    #    charges active_patches * max(p_cyc) ONCE and suppresses the duplicate via IGNORED_DUPLICATE_CYCLE_VERDICT.
    p_degraded = 4.0e-4
    extra = (
        TemplateEntry(
            id=1,
            kind="bulk_1_data",
            d_eff=4,
            w_cut=8,
            p_cyc=p_degraded,
            d_eps_drop=2.0e-4,
            t_dec_ns=3000,
        ),
    )
    mlir_dyn, wit_dyn = _stamp_custom_program(
        [(0, 2, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=2.0e-4,
        eps_max=0.05,
        active_patches=10,
        reroute_mode="deform_in_place",
        extra_templates=extra,
    )
    base_dyn: list[tuple[int, SimEvent]] = [
        (3, DefectEvent(cycle=3, component_id=1, delta_new=(1,), fault_class="data")),
        (4, RerouteCompleteEvent(cycle=4, component_id=1)),
    ]
    ref_dyn = simulate(mlir_dyn, wit_dyn, stress_events=base_dyn)
    dup_clean = simulate(
        mlir_dyn,
        wit_dyn,
        stress_events=[
            *base_dyn,
            (5, VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)),
            (5, VerdictOntimeEvent(cycle=5, component_id=1, delta=(), w=0)),
        ],
    )
    assert dup_clean.verdict == "PASS"
    assert dup_clean.accumulated_hazards == pytest.approx(ref_dyn.accumulated_hazards, abs=1e-12)
    assert any(
        eff.cycle == 5 and eff.component_id == 1 and eff.effect == "IGNORED_DUPLICATE_CYCLE_VERDICT"
        for eff in dup_clean.effects
    )

    # 4. Post-horizon replay ticks on replay_owner_cid=0 after cid=1 deformed to p_degraded:
    #    post-horizon rounds (E_t empty) charge max(p_cyc) = 10*p_degraded once per round (Finding 3.3).
    mlir_rep, wit_rep = _stamp_custom_program(
        [(0, 3, 0.0), (1, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=2.0e-4,
        eps_max=0.05,
        active_patches=10,
        reroute_mode="deform_in_place",
        extra_templates=extra,
    )
    mod_rep = parse_mlir(mlir_rep)
    solve_cyc = (
        mod_rep.profile.t_solve_wc_ns + mod_rep.profile.tau_se_ns - 1
    ) // mod_rep.profile.tau_se_ns
    expected_reroute = float(mod_rep.profile.n_detect_cyc + solve_cyc + 5) * (10.0 * p_cyc)
    zero_tail = HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
    )
    post_rep = replay_zenodo_slice(
        mlir_rep,
        wit_rep,
        [SyndromeShot(shot_index=0, round_weights=(1,) * 10)],
        zero_tail,
        base_stress_events=[
            (3, DefectEvent(cycle=3, component_id=1, delta_new=(1,), fault_class="data")),
            (4, RerouteCompleteEvent(cycle=4, component_id=1)),
        ],
    )
    assert post_rep.shots_passed == 1
    rep_audit = post_rep.audit_logs[0]
    assert rep_audit["total_cycles"] == 10
    # Cycles 0..3 @ 10*p_cyc (4 ticks), cycle 4 paused during reroute (reroute hazard = expected_reroute),
    # cycles 5..7 active on cid=1 @ 10*p_degraded (3 ticks; cycle 7 ignores retired cid=0 replay tick),
    # and cycles 8..9 post-horizon @ 10*p_degraded via max(p_cyc) across non-aborted components (2 ticks).
    expected_rep_haz = expected_reroute + (4.0 * 10.0 * p_cyc) + (5.0 * 10.0 * p_degraded)
    assert any(
        eff["cycle"] == 7
        and eff["component_id"] == 0
        and eff["effect"] == "IGNORED_NONLIVE_CLEAN_VERDICT"
        for eff in cast(list[dict[str, Any]], rep_audit["effects"])
    )
    assert cast(dict[str, Any], rep_audit["summary"])["accumulated_hazards"] == pytest.approx(
        expected_rep_haz, abs=1e-12
    )


def test_adr018_undeclared_stress_events_raise_value_error() -> None:
    """Finding 3.1 Option A: any component-targeted event with undeclared component_id raises ValueError."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 2, 0.0), (1, 4, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.05,
        active_patches=1,
    )
    bad_events: tuple[SimEvent, ...] = (
        VerdictOntimeEvent(cycle=1, component_id=2, delta=(), w=0),
        VerdictOntimeEvent(cycle=1, component_id=2, delta=(), w=11),
        VerdictLateEvent(cycle=1, component_id=2, delta=(), w=11),
        DefectEvent(cycle=1, component_id=2, delta_new=(1,), fault_class="data"),
        EpochRequestEvent(cycle=1, component_id=2, epoch_id=1),
    )
    for bad_ev in bad_events:
        with pytest.raises(ValueError, match="undeclared component_id=2"):
            simulate(mlir_text, wit_text, stress_events=[(1, bad_ev)])

    # Global events without a component target remain accepted alongside declared components.
    global_res = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (0, HeraldEvent(cycle=0, f0=0.985, slot_id=1)),
            (1, BufferTickEvent(cycle=1)),
        ],
    )
    assert global_res.verdict == "PASS"
    assert cast(dict[str, Any], global_res.to_audit_log()["summary"])["pairs_heralded"] == 1
    assert global_res.accumulated_hazards == pytest.approx(6.0 * p_cyc, abs=1e-15)


def test_adr018_same_cycle_explicit_clean_and_late_seq_order() -> None:
    """Finding 3.2: same-cycle explicit late vs clean ontime follow deterministic input seq order."""
    p_cyc = 1.0e-4
    d_eps_drop = 2.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 3, 0.0), (1, 5, 0.0), (0, 4, 0.0)],
        p_cyc=p_cyc,
        d_eps_drop=d_eps_drop,
        w_cut=10,
        eps_max=0.05,
        active_patches=1,
    )
    late_ev = VerdictLateEvent(cycle=5, component_id=0, delta=(), w=21)
    clean_ev = VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)

    # Order A: [VerdictLateEvent, clean VerdictOntimeEvent] -> clean ontime follows above eps_wc,
    # restoring both live components to RUNNING (matching auto-ontime + explicit late).
    order_a_1 = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, late_ev), (5, clean_ev)],
        max_cycles=6,
    )
    order_a_2 = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, late_ev), (5, clean_ev)],
        max_cycles=6,
    )
    assert order_a_1.truncated is True
    assert [s.state for s in order_a_1.final_component_states] == ["RUNNING", "RUNNING"]
    assert order_a_1.accumulated_hazards == pytest.approx(6.0 * p_cyc + d_eps_drop, abs=1e-15)
    assert json.dumps(order_a_1.to_audit_log(), sort_keys=True) == json.dumps(
        order_a_2.to_audit_log(), sort_keys=True
    )

    # Order B: [clean VerdictOntimeEvent, VerdictLateEvent] -> late fallback leaves both live
    # components DEGRADED above eps_wc, with identical total hazard as Order A.
    order_b_1 = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, clean_ev), (5, late_ev)],
        max_cycles=6,
    )
    order_b_2 = simulate(
        mlir_text,
        wit_text,
        stress_events=[(5, clean_ev), (5, late_ev)],
        max_cycles=6,
    )
    assert order_b_1.truncated is True
    assert [s.state for s in order_b_1.final_component_states] == ["DEGRADED", "DEGRADED"]
    assert order_b_1.accumulated_hazards == pytest.approx(order_a_1.accumulated_hazards, abs=1e-15)
    assert json.dumps(order_b_1.to_audit_log(), sort_keys=True) == json.dumps(
        order_b_2.to_audit_log(), sort_keys=True
    )
