"""Unit tests for ADR-017: dynamic drain horizon and live-component idle-window debits."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest
from jsonschema import Draft202012Validator, ValidationError

from qt_ltc.admission.witness import assemble_and_stamp_artifacts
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
    DefectEvent,
    EpochRequestEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimConfig,
    SimEvent,
    VerdictLateEvent,
    compute_t_expire_for_fidelity,
    simulate,
)
from qt_ltc.sim.simulator import _PlannedOp, _SimRuntime
from qt_ltc.verifier import validate_sim_audit_log_schema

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
    d_buf_cyc: int = 8,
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
    )
    resid_entry = lut[0]
    active_patches = 1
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
        sym_name="adr017_program",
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

    profile = replace(base.profile, d=d, D_hw_max_cyc=max(d_buf_cyc, base.profile.D_hw_max_cyc))
    envelope = replace(base.envelope, k_resid=0, reroute_mode="relocate_clean")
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
        resid_tmpl_id=0,
        envelope=envelope,
        budget=budget,
        stall_model=stall_model,
        profile=profile,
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
    return bundle.stamped_mlir_text, bundle.stamped_witness_json


def test_adr017_dynamic_drain_past_planned_end_cycle_fenced_and_rerouted() -> None:
    """Queued ops behind FENCED and REROUTING drain past planned_end_cycle to eps_suffix == 0.0."""
    p_cyc = 1.0e-4
    # Schedule: op0(lat=2) cyc 0..1, op1(lat=4) planned at cyc 2..5.
    # EpochRequest at cyc 1 (d=5, no open windows => commit_cyc=5):
    # op1 queues at cyc 2, drains at cyc 5, and runs cycles 6..9 => total_cycles=10 > 6.
    mlir_fenced, wit_fenced = _stamp_custom_program(
        [(0, 2, 0.0), (0, 4, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )
    res_fenced = simulate(
        mlir_fenced,
        wit_fenced,
        stress_events=[(1, EpochRequestEvent(cycle=1, component_id=0, epoch_id=1))],
    )
    assert res_fenced.verdict == "PASS"
    assert res_fenced.truncated is False
    assert res_fenced.horizon_cap_exceeded is None
    assert res_fenced.total_cycles == 10
    assert res_fenced.epochs_committed == 1
    assert res_fenced.final_component_states[0].eps_suffix == 0.0
    assert res_fenced.final_component_states[0].eps_remaining == pytest.approx(
        0.05 - 10.0 * p_cyc, abs=1e-15
    )
    assert any(rec.cycle == 2 and rec.effect == "OP_START_QUEUED" for rec in res_fenced.effects)

    # Scheduled ops: op0(lat=4) cyc 0..3, op1(lat=4) blocked by REROUTING at cycle 4..9,
    # drained at cycle 10 -> runs cycles 11..14 (total_cycles = 15 > planned_end_cycle = 8).
    mlir_rr, wit_rr = _stamp_custom_program(
        [(0, 4, 0.0), (0, 4, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )
    res_rr = simulate(
        mlir_rr,
        wit_rr,
        stress_events=[
            (3, DefectEvent(cycle=3, component_id=0, delta_new=(1,), fault_class="data")),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
    )
    assert res_rr.verdict == "PASS"
    assert res_rr.truncated is False
    assert res_rr.total_cycles == 15
    assert res_rr.final_component_states[0].eps_suffix == 0.0
    assert any(rec.cycle == 4 and rec.effect == "OP_START_QUEUED" for rec in res_rr.effects)


def test_adr017_fail_closed_horizon_cap_explicit_and_default() -> None:
    """Reaching explicit or default cycle cap with incomplete work returns FAIL + HORIZON_CAP_EXCEEDED."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0), (0, 5, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )

    # 1. Explicit max_cycles=6 stops while op1 is incomplete.
    explicit_cap = simulate(mlir_text, wit_text, max_cycles=6)
    assert explicit_cap.verdict == "FAIL"
    assert explicit_cap.truncated is True
    assert explicit_cap.total_cycles == 6
    assert explicit_cap.horizon_cap_exceeded is not None
    assert explicit_cap.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
    assert explicit_cap.horizon_cap_exceeded["limit"] == 6
    incomplete_exp = cast(
        list[dict[str, Any]], explicit_cap.horizon_cap_exceeded["incomplete_components"]
    )
    assert len(incomplete_exp) == 1
    assert incomplete_exp[0]["component_id"] == 0
    assert incomplete_exp[0]["active_op_incomplete"] is True
    assert float(incomplete_exp[0]["eps_suffix"]) > 0.0
    assert any(rec.effect.startswith("HORIZON_CAP_EXCEEDED:") for rec in explicit_cap.effects)

    # 2. Deterministic default hard cap on stalled REROUTING with no completion event.
    default_cap = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (2, DefectEvent(cycle=2, component_id=0, delta_new=(1,), fault_class="data"))
        ],
    )
    assert default_cap.verdict == "FAIL"
    assert default_cap.truncated is True
    assert default_cap.total_cycles > 9
    assert default_cap.horizon_cap_exceeded is not None
    assert default_cap.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
    incomplete_def = cast(
        list[dict[str, Any]], default_cap.horizon_cap_exceeded["incomplete_components"]
    )
    assert incomplete_def[0]["state"] == "REROUTING"
    assert int(incomplete_def[0]["unstarted_ops"]) >= 1
    assert float(incomplete_def[0]["eps_suffix"]) > 0.0
    assert any(rec.effect.startswith("HORIZON_CAP_EXCEEDED:") for rec in default_cap.effects)


def test_adr017_post_retirement_termination_ignores_far_stress_events() -> None:
    """Run terminates cleanly once all program work finishes without spinning to late stress events."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program([(0, 6, 0.0)], p_cyc=p_cyc, eps_max=0.05)

    res = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (500, VerdictLateEvent(cycle=500, component_id=0, delta=(), w=50)),
            (
                1000,
                DefectEvent(
                    cycle=1000,
                    component_id=0,
                    delta_new=(1, 2, 3, 4),
                    fault_class="data",
                    cluster_size=4,
                ),
            ),
        ],
    )
    assert res.verdict == "PASS"
    assert res.truncated is False
    assert res.total_cycles == 6
    assert res.incidents == ()
    assert res.final_component_states[0].state == "RUNNING"
    assert res.final_component_states[0].eps_suffix == 0.0
    assert res.final_component_states[0].eps_remaining == pytest.approx(
        0.05 - 6.0 * p_cyc, abs=1e-15
    )


def test_adr017_live_window_pre_start_inter_op_fenced_retirement_and_zero_op() -> None:
    """Verify exact shared single-cycle debits across live, zero-op, and retired windows."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 3, 0.0), (1, 5, 0.0), (0, 2, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )
    res = simulate(mlir_text, wit_text)
    assert res.verdict == "PASS"
    assert res.total_cycles == 10
    assert res.accumulated_hazards == pytest.approx(10.0 * p_cyc, abs=1e-15)
    by_cid = {s.component_id: s for s in res.final_component_states}
    assert by_cid[0].eps_remaining == pytest.approx(0.05 - 10.0 * p_cyc, abs=1e-15)
    assert by_cid[0].eps_suffix == 0.0
    assert by_cid[1].eps_remaining == pytest.approx(0.05 - 10.0 * p_cyc, abs=1e-15)
    assert by_cid[1].eps_suffix == 0.0

    # Zero-planned-ops component cid=99 never enters live window, causes zero extra debits,
    # and reflects synchronized shared_eps_remaining at run end.
    mod = parse_mlir(mlir_text)
    rt = _SimRuntime(
        mod,
        {},
        SimConfig(),
        (_PlannedOp("ltc.patch_rotate", 3, 0.0, 3.0 * p_cyc, 0),),
        mod.admitted.admitted_d,
        "full_batch",
    )
    rt.components[99] = rt._initial_component(99)
    rt.queues[99] = []
    rt.run((), max_cycles=None)
    assert 99 not in rt.started_components
    assert 99 not in rt.live_components
    assert rt.accumulated_hazards == pytest.approx(3.0 * p_cyc, abs=1e-15)
    assert rt.components[99].eps_remaining == pytest.approx(0.05 - 3.0 * p_cyc, abs=1e-15)


def test_adr017_zero_latency_op_single_and_chained_boundaries() -> None:
    """Zero-latency single op retires immediately; chained latency=0 op pays single shared cycle debit."""
    p_cyc = 1.0e-4

    # (a) Single latency=0 op on cid=0 alongside active cid=1 (latency=5):
    #     cid=0 retires in cycle 0 with error_cost=0.002; cid=1 runs cycles 0..4 (5*p_cyc once).
    mlir_solo0, wit_solo0 = _stamp_custom_program(
        [(0, 0, 0.002), (1, 5, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.05,
    )
    res_a = simulate(mlir_solo0, wit_solo0)
    assert res_a.verdict == "PASS"
    assert res_a.total_cycles == 5
    assert res_a.accumulated_hazards == pytest.approx(0.002 + 5.0 * p_cyc, abs=1e-15)
    by_a = {s.component_id: s for s in res_a.final_component_states}
    assert by_a[0].eps_remaining == pytest.approx(0.05 - 0.002 - 5.0 * p_cyc, abs=1e-15)
    assert by_a[0].eps_suffix == 0.0
    assert by_a[1].eps_remaining == pytest.approx(0.05 - 0.002 - 5.0 * p_cyc, abs=1e-15)

    # (b) cid=0 starts with latency=0 op at cycle 0, followed by cid=1 (lat=5, cycles 0..4),
    #     then cid=0 runs op2 (lat=3, cycles 5..7). Single physical-cycle debit pays 8*p_cyc once + 0.002.
    mlir_chain0, wit_chain0 = _stamp_custom_program(
        [(0, 0, 0.002), (1, 5, 0.0), (0, 3, 0.0)],
        p_cyc=p_cyc,
        eps_max=0.05,
    )
    res_b = simulate(mlir_chain0, wit_chain0)
    assert res_b.verdict == "PASS"
    assert res_b.total_cycles == 8
    assert res_b.accumulated_hazards == pytest.approx(0.002 + 8.0 * p_cyc, abs=1e-15)
    by_b = {s.component_id: s for s in res_b.final_component_states}
    assert by_b[0].eps_remaining == pytest.approx(0.05 - 0.002 - 8.0 * p_cyc, abs=1e-15)
    assert by_b[0].eps_suffix == 0.0
    assert by_b[1].eps_remaining == pytest.approx(0.05 - 0.002 - 8.0 * p_cyc, abs=1e-15)


def test_adr017_single_component_idle_headroom_abort_and_tight_pass_boundary() -> None:
    """FENCED idle cycles consume eps_slack and abort via HEADROOM_EXHAUSTED when exhausted."""
    p_cyc = 1.0e-4
    ops = [(0, 2, 0.0), (0, 3, 0.0)]
    stress = [(1, EpochRequestEvent(cycle=1, component_id=0, epoch_id=1))]

    # Total debited cycles = 9 (2 active op0 + 4 idle FENCED + 3 active op1). Because pre-cycle
    # active reserve holds the un-decremented 3*p_cyc ceiling at op1 cycle 6 before
    # _advance_post_cycle_reserves() runs, staying strictly above eps_suffix requires > 10*p_cyc.
    mlir_abort, wit_abort = _stamp_custom_program(
        ops,
        d=5,
        p_cyc=p_cyc,
        eps_max=10.0 * p_cyc,
        d_buf_cyc=8,
    )
    res_abort = simulate(mlir_abort, wit_abort, stress_events=stress)
    assert res_abort.verdict == "ABORTED"
    assert res_abort.final_component_state(0) == "ABORTED"
    assert any(inc.kind == "HEADROOM_EXHAUSTED" and inc.tier == 4 for inc in res_abort.incidents)

    # Tight pass boundary right above: eps_max = 10*p_cyc + 1.0e-6 -> PASS (9 debits -> p_cyc + 1e-6 left).
    mlir_pass, wit_pass = _stamp_custom_program(
        ops,
        d=5,
        p_cyc=p_cyc,
        eps_max=10.0 * p_cyc + 1.0e-6,
        d_buf_cyc=8,
    )
    res_pass = simulate(mlir_pass, wit_pass, stress_events=stress)
    assert res_pass.verdict == "PASS"
    assert res_pass.total_cycles == 9
    assert res_pass.final_component_states[0].eps_suffix == 0.0
    assert res_pass.final_component_states[0].eps_remaining == pytest.approx(
        p_cyc + 1.0e-6, abs=1e-15
    )


def test_adr017_pause_states_rerouting_and_resetting_preserve_no_auto_debit() -> None:
    """Pause states charge zero auto ontime debits and resume queued work dynamically past nominal end."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 3, 0.0), (0, 4, 0.0)], d=5, p_cyc=p_cyc, eps_max=0.05
    )
    res = simulate(
        mlir_text,
        wit_text,
        stress_events=[
            (
                2,
                DefectEvent(
                    cycle=2,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="ancilla",
                    confined_to_ancilla=True,
                ),
            ),
            (7, ResetCompleteEvent(cycle=7, component_id=0)),
        ],
    )
    assert res.verdict == "PASS"
    assert res.total_cycles == 12
    assert res.final_component_states[0].eps_suffix == 0.0
    assert res.final_component_states[0].eps_remaining == pytest.approx(
        0.05 - 7.0 * p_cyc, abs=1e-15
    )


@pytest.mark.determinism
def test_adr017_multicomponent_fenced_drain_and_cap_exceeded_determinism() -> None:
    """Two runs of fenced multi-component drain and cap-exceeded stall produce identical digests."""
    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0), (1, 4, 0.0), (0, 4, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )
    ev: list[tuple[int, SimEvent]] = [
        (7, EpochRequestEvent(cycle=7, component_id=0, epoch_id=3)),
        (50, DefectEvent(cycle=50, component_id=1, delta_new=(1,), fault_class="data")),
    ]
    r1 = simulate(mlir_text, wit_text, stress_events=ev, config=SimConfig(seed=9))
    r2 = simulate(mlir_text, wit_text, stress_events=ev, config=SimConfig(seed=9))
    assert r1.total_cycles == r2.total_cycles
    assert r1.verdict == r2.verdict == "PASS"
    assert r1.final_component_states == r2.final_component_states
    assert canonicalize_jcs(r1.to_audit_log()) == canonicalize_jcs(r2.to_audit_log())
    assert sha256_jcs(r1.to_audit_log()) == sha256_jcs(r2.to_audit_log())

    cap_ev: list[tuple[int, SimEvent]] = [
        (2, DefectEvent(cycle=2, component_id=0, delta_new=(1,), fault_class="data"))
    ]
    c1 = simulate(mlir_text, wit_text, stress_events=cap_ev)
    c2 = simulate(mlir_text, wit_text, stress_events=cap_ev)
    assert c1.verdict == c2.verdict == "FAIL"
    assert c1.horizon_cap_exceeded == c2.horizon_cap_exceeded
    assert sha256_jcs(c1.to_audit_log()) == sha256_jcs(c2.to_audit_log())


def test_adr017_audit_log_schema_truncated_and_nontruncated() -> None:
    """Non-truncated logs omit truncation fields; truncated logs emit schema-valid metadata."""
    schema_obj = json.loads(AUDIT_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema_obj)
    validator = Draft202012Validator(schema_obj)

    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 4, 0.0), (0, 5, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )

    # 1. Passing non-truncated run omits truncated and horizon_cap_exceeded cleanly.
    ok_res = simulate(mlir_text, wit_text)
    ok_log = ok_res.to_audit_log()
    assert "truncated" not in ok_log
    assert "horizon_cap_exceeded" not in ok_log
    validator.validate(ok_log)
    assert validate_sim_audit_log_schema(ok_log) is None

    # 2. Explicit max_cycles truncation emits schema-valid truncated + horizon_cap_exceeded.
    cap_res = simulate(mlir_text, wit_text, max_cycles=6)
    cap_log = cap_res.to_audit_log()
    assert cap_log["verdict"] == "FAIL"
    assert cap_log["truncated"] is True
    cap_meta = cast(dict[str, Any], cap_log["horizon_cap_exceeded"])
    assert cap_meta["reason"] == "HORIZON_CAP_EXCEEDED"
    assert cap_meta["limit"] == 6
    assert cap_meta["total_cycles"] == 6
    assert cap_meta["replay_floor"] == 0
    assert cap_meta["trace_incomplete"] is False
    assert len(cast(list[Any], cap_meta["incomplete_components"])) == 1
    assert any(rec.effect.startswith("HORIZON_CAP_EXCEEDED:") for rec in cap_res.effects)
    validator.validate(cap_log)
    assert validate_sim_audit_log_schema(cap_log) is None

    # 3. Negative schema assertions: missing required sub-key and invalid field type fail schema.
    bad_missing = copy.deepcopy(cap_log)
    del cast(dict[str, Any], bad_missing["horizon_cap_exceeded"])["trace_incomplete"]
    with pytest.raises(ValidationError):
        validator.validate(bad_missing)
    assert validate_sim_audit_log_schema(bad_missing) is not None

    bad_type = copy.deepcopy(cap_log)
    cast(dict[str, Any], bad_type["horizon_cap_exceeded"])["replay_floor"] = "not-an-int"
    with pytest.raises(ValidationError):
        validator.validate(bad_type)
    assert validate_sim_audit_log_schema(bad_type) is not None


def test_adr017_replay_floor_cap_exhaustion_after_component_retirement() -> None:
    """Replay-floor truncation after all ops retire sets trace_incomplete=True and validates."""
    schema_obj = json.loads(AUDIT_SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = Draft202012Validator(schema_obj)

    p_cyc = 1.0e-4
    mlir_text, wit_text = _stamp_custom_program(
        [(0, 2, 0.0)],
        d=5,
        p_cyc=p_cyc,
        eps_max=0.05,
        d_buf_cyc=8,
    )
    res = simulate(mlir_text, wit_text, max_cycles=4, _replay_min_cycles=10)
    assert res.verdict == "FAIL"
    assert res.truncated is True
    assert res.total_cycles == 4
    assert res.horizon_cap_exceeded is not None
    assert res.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
    assert res.horizon_cap_exceeded["incomplete_components"] == []
    assert res.horizon_cap_exceeded["replay_floor"] == 10
    assert res.horizon_cap_exceeded["trace_incomplete"] is True

    fallback_effects = [
        rec.effect for rec in res.effects if rec.effect.startswith("HORIZON_CAP_EXCEEDED:")
    ]
    assert len(fallback_effects) == 1
    assert "trace_incomplete=true" in fallback_effects[0]
    assert "replay_floor=10" in fallback_effects[0]

    audit = res.to_audit_log()
    assert audit["verdict"] == "FAIL"
    assert audit["truncated"] is True
    assert audit["horizon_cap_exceeded"] == res.horizon_cap_exceeded
    validator.validate(audit)
    assert validate_sim_audit_log_schema(audit) is None
