"""Comprehensive unit and CLI tests for ADR-021 (Track 2A cultivation stress model)."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal, cast

import pytest

from qt_ltc.admission.witness import assemble_and_stamp_artifacts
from qt_ltc.cli.main import main as cli_main
from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue, canonicalize_jcs, sha256_jcs
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import (
    FactorySlotType,
    LqubitType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    TemplateEntry,
)
from qt_ltc.sim import (
    MAX_ATTEMPT_CYC,
    MAX_CULTIVATION_DISCARDS_PER_OP,
    MAX_CULTIVATION_DISCARDS_PER_RUN,
    MAX_CULTIVATION_WAIT_CYC,
    MAX_INITIAL_READY_STATES,
    MAX_PARALLEL_FACTORIES,
    BufferTickEvent,
    CultivationModel,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    HeavyTailLatencyModel,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimConfig,
    SimEvent,
    SyndromeShot,
    compute_t_expire_for_fidelity,
    load_cultivation_model,
    replay_zenodo_slice,
    simulate,
)
from qt_ltc.sim import types as sim_types
from qt_ltc.sim.simulator import (
    _build_planned_ops,
    _SimRuntime,
    _validate_seam_configuration,
)
from qt_ltc.verifier import validate_sim_audit_log_schema, verify_artifacts
from qt_ltc.verifier.checks_static import compute_required_d_buf_cyc

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
SIM_FIXTURES = REPO_ROOT / "tests" / "fixtures" / "sim"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
# Captured directly from tag v0.2.1 (2a903f51225fced94642ecac048c0ff2e9ce2960) via git archive.
V021_GOLDEN_AUDIT_SHA256 = "sha256:29921aa9177c19f3cb962f8854a0b88069f1c15d8be98a4094c2e50627a99456"
V021_GOLDEN_AUDIT_LEN = 1103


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


def _t_inject_op(
    result_q: str,
    result_m: str,
    operand_q: str,
    fac_ssa: str,
    q_ty: LqubitType,
    *,
    latency: int,
    error_cost: float,
    eps_suffix: float,
    component_id: int = 0,
) -> MlirOp:
    return MlirOp(
        op_name="ltc.t_inject",
        results=((result_q, q_ty), (result_m, "i1")),
        operands=(operand_q, fac_ssa),
        attrs=(
            ("branch_class", "hard_barrier"),
            ("component_id", component_id),
            ("eps_suffix", eps_suffix),
            ("error_cost", error_cost),
            ("latency_cyc", latency),
        ),
    )


def _stamp_cultivation_program(
    specs: list[tuple[str, int, int, float]],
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
    """Stamp a minimal prefill MLIR/witness pair with arbitrary patch_rotate/t_inject ops.

    Each spec tuple is ``(op_kind, component_id, latency_cyc, error_cost)``.
    """
    base = _golden_module()
    q_ty = LqubitType(family="rotated_surface", d=d, orient="xz")
    fac_ty = FactorySlotType(kind="magic_t", phase="isolated")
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
        _kind, _cid, lat, err = specs[idx]
        val = float(lat) * r_cyc_resid + err + downstream
        computed_suffixes[idx] = val
        downstream = val

    entry_suffix = computed_suffixes[0] if computed_suffixes else 0.0
    total_latency = sum(lat for _kind, _cid, lat, _err in specs)
    eps_wc = entry_suffix
    eps_slack = eps_max - eps_wc
    assert eps_slack >= 0.0

    ops: list[MlirOp] = []
    cur_ssa = "%q0"
    fac_params: list[tuple[str, FactorySlotType]] = []
    for idx, (kind, cid, lat, err) in enumerate(specs):
        out_ssa = f"%q{idx + 1}"
        if kind == "t_inject":
            fac_ssa = f"%fac{len(fac_params)}"
            fac_params.append((fac_ssa, fac_ty))
            ops.append(
                _t_inject_op(
                    out_ssa,
                    f"%m{idx + 1}",
                    cur_ssa,
                    fac_ssa,
                    q_ty,
                    latency=lat,
                    error_cost=err,
                    eps_suffix=computed_suffixes[idx],
                    component_id=cid,
                )
            )
        elif kind == "patch_rotate":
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
        else:
            raise ValueError(f"Unsupported spec op kind: {kind!r}")
        cur_ssa = out_ssa
    ops.append(MlirOp(op_name="func.return", results=(), operands=(cur_ssa,), attrs=()))

    func_params: tuple[tuple[str, LqubitType | FactorySlotType], ...] = (
        ("%q0", q_ty),
        *fac_params,
    )
    func = MlirFunc(
        sym_name="adr021_program",
        params=func_params,
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=func_params,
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


def _assert_schema_valid(audit: dict[str, JsonValue]) -> None:
    assert validate_sim_audit_log_schema(audit) is None


def test_adr021_disabled_parity_and_max_cycles_scope() -> None:
    mlir_text = GOLDEN_MLIR.read_text(encoding="utf-8")
    witness_text = GOLDEN_WITNESS.read_text(encoding="utf-8")
    res_default = simulate(mlir_text, witness_text)
    res_none = simulate(mlir_text, witness_text, cultivation_model=None)
    audit_default = res_default.to_audit_log()
    audit_none = res_none.to_audit_log()
    assert sha256_jcs(audit_default) == V021_GOLDEN_AUDIT_SHA256
    assert len(canonicalize_jcs(audit_default)) == V021_GOLDEN_AUDIT_LEN
    assert sha256_jcs(audit_none) == V021_GOLDEN_AUDIT_SHA256
    assert audit_default == audit_none
    _assert_schema_valid(audit_none)

    # Disabled mode preserves existing acceptance of max_cycles > MAX_SAFE_INT.
    res_big_disabled = simulate(
        mlir_text,
        witness_text,
        max_cycles=MAX_SAFE_INT + 1,
        cultivation_model=None,
    )
    assert res_big_disabled.verdict == "PASS"
    assert sha256_jcs(res_big_disabled.to_audit_log()) == V021_GOLDEN_AUDIT_SHA256

    # Active cultivation rejects max_cycles == MAX_SAFE_INT + 1.
    model = CultivationModel(p_accept=1.0, attempt_cyc=1, max_wait_cyc=10)
    with pytest.raises(ValueError, match=str(MAX_SAFE_INT)):
        simulate(
            mlir_text,
            witness_text,
            max_cycles=MAX_SAFE_INT + 1,
            cultivation_model=model,
        )

    # Active cultivation accepts explicit max_cycles == MAX_SAFE_INT and bypasses
    # default-horizon overflow check.
    overflow_stress: tuple[tuple[int, SimEvent], ...] = (
        (
            0,
            DefectEvent(
                cycle=0,
                component_id=0,
                delta_new=(1,),
                fault_class="data",
                slot_phase="MERGE_COMMITTED",
                slot_id=0,
            ),
        ),
        (MAX_SAFE_INT - 10, BufferTickEvent(cycle=MAX_SAFE_INT - 10)),
    )
    with pytest.raises(ValueError, match="Computed simulation horizon exceeds MAX_SAFE_INT"):
        simulate(
            mlir_text,
            witness_text,
            stress_events=overflow_stress,
            cultivation_model=model,
        )
    res_bypass = simulate(
        mlir_text,
        witness_text,
        stress_events=overflow_stress,
        max_cycles=MAX_SAFE_INT,
        cultivation_model=model,
    )
    assert res_bypass.verdict == "ABORTED"
    assert res_bypass.total_cycles == 1
    _assert_schema_valid(res_bypass.to_audit_log())

    # Default-horizon overflow guard applies to ALL active models, including max_wait_cyc=None.
    unbounded_model = CultivationModel(p_accept=1.0, attempt_cyc=1, max_wait_cyc=None)
    with pytest.raises(ValueError, match="Computed simulation horizon exceeds MAX_SAFE_INT"):
        simulate(
            mlir_text,
            witness_text,
            stress_events=overflow_stress,
            cultivation_model=unbounded_model,
        )
    res_unbounded_bypass = simulate(
        mlir_text,
        witness_text,
        stress_events=overflow_stress,
        max_cycles=MAX_SAFE_INT,
        cultivation_model=unbounded_model,
    )
    assert res_unbounded_bypass.verdict == "ABORTED"
    assert res_unbounded_bypass.total_cycles == 1
    _assert_schema_valid(res_unbounded_bypass.to_audit_log())


def test_adr021_p_accept_one_single_multi_factory_and_ready_precedence() -> None:
    mlir_text = GOLDEN_MLIR.read_text(encoding="utf-8")
    witness_text = GOLDEN_WITNESS.read_text(encoding="utf-8")
    base = simulate(mlir_text, witness_text)

    # Immediately dispatchable single-factory p_accept=1.0 preserves exact timing/hazard/verdict.
    single = simulate(
        mlir_text,
        witness_text,
        cultivation_model=CultivationModel(p_accept=1.0, attempt_cyc=5, parallel_factories=1),
    )
    assert single.verdict == base.verdict
    assert single.total_cycles == base.total_cycles
    assert single.eps_remaining_final == base.eps_remaining_final
    assert single.accumulated_hazards == base.accumulated_hazards
    assert single.incidents == ()
    assert [e.effect for e in single.effects] == [
        "CULTIVATION_ACCEPTED:op=3:wave=0:factory=0:wait_cyc=0"
    ]
    assert single.effects[0].cycle == 45
    assert single.effects[0].component_id == 0
    _assert_schema_valid(single.to_audit_log())

    # Multi-factory p_accept=1.0 emits k-1 unselected discards and 0 wait cycles.
    multi = simulate(
        mlir_text,
        witness_text,
        cultivation_model=CultivationModel(p_accept=1.0, attempt_cyc=5, parallel_factories=3),
    )
    assert multi.verdict == "PASS"
    assert multi.total_cycles == base.total_cycles
    assert [inc.kind for inc in multi.incidents] == [
        "TIER1_SLOT_ROTATED",
        "TIER1_SLOT_ROTATED",
    ]
    assert [e.effect for e in multi.effects] == [
        "ROTATE_SLOT:0",
        "ROTATE_SLOT:1",
        "CULTIVATION_ACCEPTED:op=3:wave=0:factory=0:wait_cyc=0",
    ]
    audit_multi = multi.to_audit_log()
    assert cast(dict[str, int], audit_multi["summary"])["tier1_incidents"] == 2
    _assert_schema_valid(audit_multi)

    # Ready-state consumption takes precedence over wave 0 even when p_accept=1.0 and k>1.
    ready = simulate(
        mlir_text,
        witness_text,
        cultivation_model=CultivationModel(
            p_accept=1.0,
            attempt_cyc=5,
            parallel_factories=4,
            initial_ready_states=2,
        ),
    )
    assert ready.verdict == "PASS"
    assert ready.incidents == ()
    assert [e.effect for e in ready.effects] == ["CULTIVATION_READY_CONSUMED:op=3:remaining=1"]
    assert ready.effects[0].cycle == 45
    audit_ready = ready.to_audit_log()
    assert cast(dict[str, int], audit_ready["summary"])["tier1_incidents"] == 0
    _assert_schema_valid(audit_ready)


def test_adr021_hand_verified_retry_and_ready_goldens() -> None:
    # Hand-verified RNG draws for SHA-256("qt-ltc:cultivation:v1:0:0:0")[:8]:
    # [0.2909, 0.7876, 0.0552, 0.1450, 0.0727, 0.0330, ...]
    # For p_accept=0.25, attempt_cyc=2, k=1:
    #   wave 0 (c=0, w=0): 0.2909 >= 0.25 -> fail, slot 0, shift -> 1
    #   c=1 (w=1): wait, shift -> 2
    #   wave 1 (c=2, w=2): 0.7876 >= 0.25 -> fail, slot 1, shift -> 3
    #   c=3 (w=3): wait, shift -> 4
    #   wave 2 (c=4, w=4): 0.0552 < 0.25 -> accept factory=0, dispatch at c=4, shift stays 4
    #   op 1 (planned start 5): launches at 5 + 4 = 9, finishes after 3 cycles -> total_cycles = 12
    mlir_text, witness_text = _stamp_cultivation_program(
        [("t_inject", 0, 5, 1.0e-3), ("patch_rotate", 0, 3, 2.0e-4)],
        p_cyc=1.0e-4,
        eps_max=0.05,
    )
    res = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=0.25, attempt_cyc=2, parallel_factories=1),
    )
    assert res.verdict == "PASS"
    assert res.total_cycles == 12
    assert [(inc.cycle, inc.tier, inc.kind, inc.debit) for inc in res.incidents] == [
        (0, 1, "TIER1_SLOT_ROTATED", 0.0),
        (2, 1, "TIER1_SLOT_ROTATED", 0.0),
    ]
    assert [(e.cycle, e.component_id, e.effect) for e in res.effects] == [
        (0, 0, "ROTATE_SLOT:0"),
        (2, 0, "ROTATE_SLOT:1"),
        (4, 0, "CULTIVATION_ACCEPTED:op=0:wave=2:factory=0:wait_cyc=4"),
    ]
    # Unstarted component 0 pays 0.0 during wait cycles 0..3; active cycles 4..11 pay 8 * 1e-4.
    # Plus error_cost 1e-3 (once!) + 2e-4 = 2.0e-3 total hazard.
    assert math_isclose(res.accumulated_hazards, 2.0e-3)
    assert math_isclose(res.eps_remaining_final, 0.05 - 2.0e-3)
    _assert_schema_valid(res.to_audit_log())


def math_isclose(actual: float, expected: float, tol: float = 1e-12) -> bool:
    return abs(actual - expected) <= tol


def test_adr021_parallel_factories_unbanked_surplus_and_slot_counter_scope() -> None:
    # Two consecutive t_inject ops at seed=0, p_accept=0.30, k=3, attempt_cyc=2:
    #   op 0 (c=0): draws [0.2909, 0.7876, 0.0552] -> f=0 & f=2 pass -> f*=0,
    #               discards f=1,2 (slots 0,1)
    #   op 1 (c=4): draws [0.2953, 0.4202, 0.4738] -> f=0 passes -> f*=0,
    #               discards f=1,2 (slots 2,3)
    #   Surplus pass f=2 in op 0 is NOT banked for op 1.
    mlir_text, witness_text = _stamp_cultivation_program(
        [("t_inject", 0, 4, 1.0e-3), ("t_inject", 0, 3, 1.0e-3)],
        p_cyc=1.0e-4,
        eps_max=0.05,
    )
    res = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=0.30, attempt_cyc=2, parallel_factories=3),
    )
    assert res.verdict == "PASS"
    assert [(e.cycle, e.effect) for e in res.effects] == [
        (0, "ROTATE_SLOT:0"),
        (0, "ROTATE_SLOT:1"),
        (0, "CULTIVATION_ACCEPTED:op=0:wave=0:factory=0:wait_cyc=0"),
        (4, "ROTATE_SLOT:2"),
        (4, "ROTATE_SLOT:3"),
        (4, "CULTIVATION_ACCEPTED:op=1:wave=0:factory=0:wait_cyc=0"),
    ]
    assert len(res.incidents) == 4
    assert all(inc.kind == "TIER1_SLOT_ROTATED" and inc.debit == 0.0 for inc in res.incidents)
    _assert_schema_valid(res.to_audit_log())

    # Failed wave (m=0) emits k discards strictly before passing wave (k-1 discards).
    # seed=0, op=0, p_accept=0.05, k=3:
    #   wave 0 (c=0): [0.2909, 0.7876, 0.0552] -> all fail, slots 0,1,2
    #   wave 1 (c=2): [0.1450, 0.0727, 0.0330] -> f*=2, discards f=0,1 (slots 3,4)
    res_fail_then_pass = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=0.05, attempt_cyc=2, parallel_factories=3),
    )
    assert [(e.cycle, e.effect) for e in res_fail_then_pass.effects[:6]] == [
        (0, "ROTATE_SLOT:0"),
        (0, "ROTATE_SLOT:1"),
        (0, "ROTATE_SLOT:2"),
        (2, "ROTATE_SLOT:3"),
        (2, "ROTATE_SLOT:4"),
        (2, "CULTIVATION_ACCEPTED:op=0:wave=1:factory=2:wait_cyc=2"),
    ]

    # initial_ready_states=1 consumes for op=0 only; op=1 starts slot_id at 0 (module-wide).
    res_ready = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(
            p_accept=0.30,
            attempt_cyc=2,
            parallel_factories=3,
            initial_ready_states=1,
        ),
    )
    assert [(e.cycle, e.effect) for e in res_ready.effects] == [
        (0, "CULTIVATION_READY_CONSUMED:op=0:remaining=0"),
        (4, "ROTATE_SLOT:0"),
        (4, "ROTATE_SLOT:1"),
        (4, "CULTIVATION_ACCEPTED:op=1:wave=0:factory=0:wait_cyc=0"),
    ]
    assert cast(dict[str, int], res_ready.to_audit_log()["summary"])["tier1_incidents"] == 2


def test_adr021_lifecycle_pause_fence_and_same_cycle_release() -> None:
    # 1. Another component (comp 1) stays live while unstarted comp 0 waits on op 1 (t_inject)
    # because comp 1 still has op 2 unstarted -> global debit charges on every wait cycle.
    mlir_two, witness_two = _stamp_cultivation_program(
        [
            ("patch_rotate", 1, 2, 0.0),
            ("t_inject", 0, 2, 1.0e-3),
            ("patch_rotate", 1, 2, 0.0),
        ],
        p_cyc=1.0e-4,
        eps_max=0.05,
    )
    res_two = simulate(
        mlir_two,
        witness_two,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=0.10, attempt_cyc=2, parallel_factories=1),
    )
    assert res_two.verdict == "PASS"
    # op 0 (comp 1) c=0..1; op 1 (comp 0, op_index=1, seed=0) draws wave 6 pass at w=12 -> c=14;
    # op 1 runs c=14..15; op 2 (comp 1) runs c=16..17 -> total_cycles = 18.
    assert res_two.total_cycles == 18
    assert any(
        e.cycle == 14 and e.effect == "CULTIVATION_ACCEPTED:op=1:wave=6:factory=0:wait_cyc=12"
        for e in res_two.effects
    )
    # Comp 1 stayed live through cycles 0..17 -> 18 * 1e-4 + 1e-3 error_cost = 2.8e-3.
    assert math_isclose(res_two.accumulated_hazards, 2.8e-3)
    assert math_isclose(res_two.eps_remaining_final, 0.05 - 2.8e-3)

    # 2. Other component (comp 1) still live while comp 0 waits on op 2 (t_inject):
    # comp 0 is live too, and active_patches=1 charges 1e-4 on every wait cycle.
    mlir_started, witness_started = _stamp_cultivation_program(
        [("patch_rotate", 0, 2, 0.0), ("t_inject", 0, 2, 1.0e-3)],
        p_cyc=1.0e-4,
        eps_max=0.05,
    )
    res_started = simulate(
        mlir_started,
        witness_started,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=0.10, attempt_cyc=2, parallel_factories=1),
    )
    # op 0 runs c=0..1; op 1 (op_index=1, seed=0) draws [0.2953, 0.4202, 0.4738, 0.7668, 0.3476,
    # 0.9662, 0.0151] -> wave 6 passes at w=12 -> c=2+12=14; runs c=14..15 -> total_cycles = 16.
    assert res_started.total_cycles == 16
    assert any(
        e.cycle == 14 and e.effect == "CULTIVATION_ACCEPTED:op=1:wave=6:factory=0:wait_cyc=12"
        for e in res_started.effects
    )
    # All 16 cycles had comp 0 live: 16 * 1e-4 + 1e-3 error_cost = 2.6e-3.
    assert math_isclose(res_started.accumulated_hazards, 2.6e-3)
    assert math_isclose(res_started.eps_remaining_final, 0.05 - 2.6e-3)

    # 3. REROUTING pause defers Wave 0; RESETTING pause freezes active wait timer;
    # same-cycle release at cycle c dispatches at cycle c + 1.
    mlir_pause, witness_pause = _stamp_cultivation_program(
        [("t_inject", 0, 2, 0.0), ("patch_rotate", 0, 2, 0.0)],
        p_cyc=1.0e-5,
        eps_max=0.05,
        reroute_mode="deform_in_place",
        extra_templates=(
            TemplateEntry(
                id=1,
                kind="bulk_1_data",
                d_eff=4,
                w_cut=10,
                p_cyc=2.0e-4,
                d_eps_drop=1.0e-4,
                t_dec_ns=2800,
            ),
        ),
    )
    # ProfileMismatch(faster=True) at c=0 puts comp 0 into REROUTING at c=0 -> wait:
    # cultivation gate runs BEFORE stress events on c=0, so trigger REROUTING on c=0 for op 1
    # (planned start c=2) OR use op 0 patch_rotate(c=0..1) and t_inject at c=2!
    mlir_pre, witness_pre = _stamp_cultivation_program(
        [("patch_rotate", 0, 2, 0.0), ("t_inject", 0, 2, 0.0), ("patch_rotate", 0, 2, 0.0)],
        p_cyc=1.0e-5,
        eps_max=0.05,
        reroute_mode="deform_in_place",
        extra_templates=(
            TemplateEntry(
                id=1,
                kind="bulk_1_data",
                d_eff=4,
                w_cut=10,
                p_cyc=2.0e-4,
                d_eps_drop=1.0e-4,
                t_dec_ns=2800,
            ),
        ),
    )
    # Enter REROUTING at c=1 via DefectEvent (data fault), release at c=4:
    # c=2,3,4 start in REROUTING -> Wave 0 deferred until c=5!
    # At c=5, p_accept=1.0 accepts immediately (wait_cyc=0) and dispatches at c=5 (c_rel + 1).
    reroute_stress: tuple[tuple[int, SimEvent], ...] = (
        (
            1,
            DefectEvent(
                cycle=1,
                component_id=0,
                delta_new=(1,),
                fault_class="data",
                cluster_size=1,
            ),
        ),
        (4, RerouteCompleteEvent(cycle=4, component_id=0)),
    )
    res_reroute = simulate(
        mlir_pre,
        witness_pre,
        stress_events=reroute_stress,
        cultivation_model=CultivationModel(p_accept=1.0, attempt_cyc=2, max_wait_cyc=0),
    )
    assert res_reroute.verdict == "PASS"
    assert any(
        e.cycle == 5 and e.effect == "CULTIVATION_ACCEPTED:op=1:wave=0:factory=0:wait_cyc=0"
        for e in res_reroute.effects
    )
    # op 2 (planned_start=4) shifted by 3 (cycles 2,3,4 held -> shift=3) -> starts at c=7, ends c=9.
    assert res_reroute.total_cycles == 9

    # 4. RESETTING pauses wave 1 without triggering timeout.
    # op 0 (t_inject, seed=0, p_accept=0.25, attempt_cyc=2, max_wait_cyc=5):
    # Without pause: wave 0 (c=0,w=0) fail, c=1(w=1), wave 1 (c=2,w=2) fail, c=3(w=3), wave 2 (c=4,w=4) pass.
    # With RESETTING entered at c=1 via confined ancilla DefectEvent and released at c=3:
    # c=2, c=3 paused; c=4 resumes at w=2 (wave 1 fail); c=5(w=3); c=6(w=4) passes!
    reset_stress: tuple[tuple[int, SimEvent], ...] = (
        (
            1,
            DefectEvent(
                cycle=1,
                component_id=0,
                delta_new=(1,),
                fault_class="ancilla",
                cluster_size=1,
                confined_to_ancilla=True,
            ),
        ),
        (3, ResetCompleteEvent(cycle=3, component_id=0)),
    )
    res_reset = simulate(
        mlir_pause,
        witness_pause,
        config=SimConfig(seed=0),
        stress_events=reset_stress,
        cultivation_model=CultivationModel(p_accept=0.25, attempt_cyc=2, max_wait_cyc=5),
    )
    assert res_reset.verdict == "PASS"
    assert [(inc.cycle, inc.kind) for inc in res_reset.incidents] == [
        (0, "TIER1_SLOT_ROTATED"),
        (1, "SEPARABLE_FAULT_RESET"),
        (4, "TIER1_SLOT_ROTATED"),
    ]
    assert any(
        e.cycle == 6 and e.effect == "CULTIVATION_ACCEPTED:op=0:wave=2:factory=0:wait_cyc=4"
        for e in res_reset.effects
    )

    # 5. FENCED evaluates wave & accepts during FENCED, then holds post-acceptance WITHOUT timeout
    # even past max_wait_cyc=0, dispatching at c_commit + 1.
    fence_stress: tuple[tuple[int, SimEvent], ...] = (
        (1, EpochRequestEvent(cycle=1, component_id=0, epoch_id=1)),
    )
    res_fence = simulate(
        mlir_pre,
        witness_pre,
        stress_events=fence_stress,
        cultivation_model=CultivationModel(p_accept=1.0, attempt_cyc=1, max_wait_cyc=0),
    )
    assert res_fence.verdict == "PASS"
    assert not any(inc.kind == "CULTIVATION_WAIT_TIMEOUT" for inc in res_fence.incidents)
    accepted_ev = next(e for e in res_fence.effects if e.effect.startswith("CULTIVATION_ACCEPTED:"))
    # Accepted at cycle 2 while still FENCED!
    assert accepted_ev.cycle == 2
    assert accepted_ev.effect == "CULTIVATION_ACCEPTED:op=1:wave=0:factory=0:wait_cyc=0"
    _assert_schema_valid(res_fence.to_audit_log())


def test_adr021_timeout_boundaries_module_fatal_abort_and_precedence() -> None:
    mlir_two_comp, witness_two_comp = _stamp_cultivation_program(
        [("t_inject", 0, 2, 1.0e-4), ("patch_rotate", 1, 2, 1.0e-4)],
        p_cyc=1.0e-5,
        eps_max=0.05,
    )
    # max_wait_cyc == 0: wave 0 fails -> discards emitted first, then timeout (active=0, waves=1).
    res_zero = simulate(
        mlir_two_comp,
        witness_two_comp,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(
            p_accept=0.10,
            attempt_cyc=2,
            parallel_factories=2,
            max_wait_cyc=0,
        ),
    )
    assert res_zero.verdict == "ABORTED"
    assert res_zero.total_cycles == 1
    assert [
        (inc.cycle, inc.tier, inc.kind, inc.debit, inc.detail) for inc in res_zero.incidents
    ] == [
        (
            0,
            1,
            "TIER1_SLOT_ROTATED",
            0.0,
            "Tier-1 discard on ISOLATED slot 0; rotated physical slot",
        ),
        (
            0,
            1,
            "TIER1_SLOT_ROTATED",
            0.0,
            "Tier-1 discard on ISOLATED slot 1; rotated physical slot",
        ),
        (0, 4, "CULTIVATION_WAIT_TIMEOUT", 0.0, "op=0;active_wait_cyc=0;max_wait_cyc=0;waves=1"),
    ]
    assert [e.effect for e in res_zero.effects] == [
        "ROTATE_SLOT:0",
        "ROTATE_SLOT:1",
        "MODULE_FATAL_ABORT:trigger_comp=0,target_comp=1,cycle=0",
    ]
    assert res_zero.final_component_state(0) == "ABORTED"
    assert res_zero.final_component_state(1) == "ABORTED"
    _assert_schema_valid(res_zero.to_audit_log())

    # Half-open [0, max_wait_cyc): attempt_cyc=2, max_wait_cyc=4 -> waves 0 (c=0) and 1 (c=2) only.
    res_half_open = simulate(
        mlir_two_comp,
        witness_two_comp,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(
            p_accept=0.01,
            attempt_cyc=2,
            parallel_factories=1,
            max_wait_cyc=4,
        ),
    )
    assert res_half_open.verdict == "ABORTED"
    assert res_half_open.total_cycles == 5
    timeout_inc = next(
        inc for inc in res_half_open.incidents if inc.kind == "CULTIVATION_WAIT_TIMEOUT"
    )
    assert (timeout_inc.cycle, timeout_inc.tier, timeout_inc.debit) == (4, 4, 0.0)
    assert timeout_inc.detail == "op=0;active_wait_cyc=4;max_wait_cyc=4;waves=2"
    assert [inc.cycle for inc in res_half_open.incidents if inc.kind == "TIER1_SLOT_ROTATED"] == [
        0,
        2,
    ]
    _assert_schema_valid(res_half_open.to_audit_log())

    # Default horizon includes n_t_inject_ops * max_wait_cyc (> 1024 base margin).
    res_long_wait = simulate(
        mlir_two_comp,
        witness_two_comp,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(
            p_accept=1.0e-12,
            attempt_cyc=500,
            parallel_factories=1,
            max_wait_cyc=2_000,
        ),
    )
    assert res_long_wait.verdict == "ABORTED"
    assert res_long_wait.truncated is False
    long_timeout = next(
        inc for inc in res_long_wait.incidents if inc.kind == "CULTIVATION_WAIT_TIMEOUT"
    )
    assert long_timeout.cycle == 2_000
    assert long_timeout.detail == "op=0;active_wait_cyc=2000;max_wait_cyc=2000;waves=4"
    _assert_schema_valid(res_long_wait.to_audit_log())

    # Explicit max_cycles=4 truncates BEFORE timeout at c=4 -> verdict FAIL / HORIZON_CAP_EXCEEDED.
    res_trunc = simulate(
        mlir_two_comp,
        witness_two_comp,
        config=SimConfig(seed=0),
        max_cycles=4,
        cultivation_model=CultivationModel(
            p_accept=0.01,
            attempt_cyc=2,
            parallel_factories=1,
            max_wait_cyc=4,
        ),
    )
    assert res_trunc.verdict == "FAIL"
    assert res_trunc.truncated is True
    assert res_trunc.horizon_cap_exceeded is not None
    assert res_trunc.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
    _assert_schema_valid(res_trunc.to_audit_log())


def test_adr021_unbounded_retry_outcomes_and_headroom_exhausted() -> None:
    # 1. Unbounded retry succeeding -> PASS
    mlir_ok, witness_ok = _stamp_cultivation_program(
        [("t_inject", 0, 2, 1.0e-3)],
        p_cyc=1.0e-4,
        eps_max=0.05,
    )
    res_pass = simulate(
        mlir_ok,
        witness_ok,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=0.25, attempt_cyc=2, max_wait_cyc=None),
    )
    assert res_pass.verdict == "PASS"

    # 2. Unbounded retry failing while component 0 is live with small slack -> HEADROOM_EXHAUSTED
    mlir_tight, witness_tight = _stamp_cultivation_program(
        [("patch_rotate", 0, 1, 0.0), ("t_inject", 0, 2, 1.0e-4)],
        p_cyc=1.0e-3,
        eps_max=0.01,
    )
    res_headroom = simulate(
        mlir_tight,
        witness_tight,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=1.0e-12, attempt_cyc=5, max_wait_cyc=None),
    )
    assert res_headroom.verdict == "ABORTED"
    assert any(inc.kind == "HEADROOM_EXHAUSTED" for inc in res_headroom.incidents)
    _assert_schema_valid(res_headroom.to_audit_log())

    # 3. Unbounded retry failing while unstarted (0.0 hazard) -> HORIZON_CAP_EXCEEDED (FAIL)
    res_horizon = simulate(
        mlir_ok,
        witness_ok,
        config=SimConfig(seed=0),
        cultivation_model=CultivationModel(p_accept=1.0e-12, attempt_cyc=5, max_wait_cyc=None),
    )
    assert res_horizon.verdict == "FAIL"
    assert res_horizon.truncated is True
    assert res_horizon.horizon_cap_exceeded is not None
    _assert_schema_valid(res_horizon.to_audit_log())


def test_adr021_guard_violation_plus_timeout_yields_fail_precedence() -> None:
    mlir_text, witness_text = _stamp_cultivation_program(
        [("patch_rotate", 0, 1, 0.0), ("t_inject", 0, 2, 0.0)],
        p_cyc=1.0e-5,
        eps_max=0.05,
    )

    # Unauthorized EpochCommitEvent at cycle 1 (after fencing at cycle 1) creates GuardViolation,
    # then cultivation timeout occurs at cycle 3 (max_wait_cyc=0 on first non-FENCED? FENCED counts!)
    stress: tuple[tuple[int, SimEvent], ...] = (
        (1, EpochRequestEvent(cycle=1, component_id=0, epoch_id=1)),
        (1, EpochCommitEvent(cycle=1, component_id=0, epoch_id=1)),
    )
    res = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=0),
        stress_events=stress,
        cultivation_model=CultivationModel(p_accept=0.01, attempt_cyc=1, max_wait_cyc=2),
    )
    assert res.guard_violations
    assert any(inc.kind == "CULTIVATION_WAIT_TIMEOUT" for inc in res.incidents)
    assert res.verdict == "FAIL"
    _assert_schema_valid(res.to_audit_log())


def test_adr021_constructor_loader_and_resource_boundaries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exact per-op aggregate equality accepted, +1 rejected.
    eq_single = CultivationModel(
        p_accept=0.5,
        attempt_cyc=1,
        parallel_factories=1,
        max_wait_cyc=MAX_CULTIVATION_DISCARDS_PER_OP,
    )
    assert eq_single.max_wait_cyc == MAX_CULTIVATION_DISCARDS_PER_OP
    with pytest.raises(ValueError, match="MAX_CULTIVATION_DISCARDS_PER_OP"):
        CultivationModel(
            p_accept=0.5,
            attempt_cyc=1,
            parallel_factories=1,
            max_wait_cyc=MAX_CULTIVATION_DISCARDS_PER_OP + 1,
        )

    eq_multi = CultivationModel(
        p_accept=0.5,
        attempt_cyc=10,
        parallel_factories=1_000,
        max_wait_cyc=1_000,
    )
    assert eq_multi.parallel_factories == 1_000
    with pytest.raises(ValueError, match="MAX_CULTIVATION_DISCARDS_PER_OP"):
        CultivationModel(
            p_accept=0.5,
            attempt_cyc=10,
            parallel_factories=1_001,
            max_wait_cyc=1_000,
        )

    # Field negative mutations on CultivationModel.__post_init__
    bad_kwargs_list: list[dict[str, Any]] = [
        {"p_accept": 0.0, "attempt_cyc": 1},
        {"p_accept": -0.1, "attempt_cyc": 1},
        {"p_accept": 1.1, "attempt_cyc": 1},
        {"p_accept": float("nan"), "attempt_cyc": 1},
        {"p_accept": float("inf"), "attempt_cyc": 1},
        {"p_accept": True, "attempt_cyc": 1},
        {"p_accept": 0.5, "attempt_cyc": 0},
        {"p_accept": 0.5, "attempt_cyc": -1},
        {"p_accept": 0.5, "attempt_cyc": True},
        {"p_accept": 0.5, "attempt_cyc": MAX_ATTEMPT_CYC + 1},
        {"p_accept": 0.5, "attempt_cyc": 1, "parallel_factories": 0},
        {"p_accept": 0.5, "attempt_cyc": 1, "parallel_factories": True},
        {"p_accept": 0.5, "attempt_cyc": 1, "parallel_factories": MAX_PARALLEL_FACTORIES + 1},
        {"p_accept": 0.5, "attempt_cyc": 1, "initial_ready_states": -1},
        {"p_accept": 0.5, "attempt_cyc": 1, "initial_ready_states": False},
        {"p_accept": 0.5, "attempt_cyc": 1, "initial_ready_states": MAX_INITIAL_READY_STATES + 1},
        {"p_accept": 0.5, "attempt_cyc": 1, "max_wait_cyc": -1},
        {"p_accept": 0.5, "attempt_cyc": 1, "max_wait_cyc": True},
        {"p_accept": 0.5, "attempt_cyc": 1, "max_wait_cyc": MAX_CULTIVATION_WAIT_CYC + 1},
        {"p_accept": 0.5, "attempt_cyc": 1, "max_wait_cyc": MAX_SAFE_INT + 1},
    ]
    for bad_kwargs in bad_kwargs_list:
        with pytest.raises(ValueError):
            CultivationModel(**bad_kwargs)

    # TypeError on wrong cultivation_model type and ValueError on bad shot_index
    mlir_text = GOLDEN_MLIR.read_text(encoding="utf-8")
    witness_text = GOLDEN_WITNESS.read_text(encoding="utf-8")
    with pytest.raises(TypeError, match="CultivationModel"):
        simulate(mlir_text, witness_text, cultivation_model=cast(Any, {}))
    with pytest.raises(TypeError, match="CultivationModel"):
        replay_zenodo_slice(
            mlir_text,
            witness_text,
            [SyndromeShot(shot_index=0, round_weights=(0,))],
            HeavyTailLatencyModel(
                p_tail=0.0, tail_dist="pareto", tail_scale_ns=1.0, tail_alpha=2.0
            ),
            cultivation_model=cast(Any, "bad"),
        )
    for bad_shot in (-1, True, MAX_SAFE_INT + 1):
        with pytest.raises(ValueError, match="shot_index"):
            simulate(mlir_text, witness_text, shot_index=bad_shot)

    # Runtime per-run aggregate cap: exact equality accepted, +1 rejected.
    module = parse_mlir(mlir_text)
    seam_d, seam_mode = _validate_seam_configuration(module)
    planned = _build_planned_ops(module, SimConfig(seed=0))
    witness_obj = cast(dict[str, object], json.loads(witness_text))
    model_k1 = CultivationModel(p_accept=1.0, attempt_cyc=1, parallel_factories=1)
    rt_eq = _SimRuntime(
        module,
        witness_obj,
        SimConfig(seed=0),
        planned,
        seam_d,
        seam_mode,
        cultivation_model=model_k1,
    )
    rt_eq.cultivation_discards_emitted = MAX_CULTIVATION_DISCARDS_PER_RUN - 1
    from qt_ltc.sim.simulator import _CultivationOpState

    assert rt_eq._evaluate_cultivation_wave(0, rt_eq.planned[3], _CultivationOpState(3), wave_idx=0)
    rt_over = _SimRuntime(
        module,
        witness_obj,
        SimConfig(seed=0),
        planned,
        seam_d,
        seam_mode,
        cultivation_model=model_k1,
    )
    rt_over.cultivation_discards_emitted = MAX_CULTIVATION_DISCARDS_PER_RUN
    with pytest.raises(ValueError, match="MAX_CULTIVATION_DISCARDS_PER_RUN"):
        rt_over._evaluate_cultivation_wave(
            0, rt_over.planned[3], _CultivationOpState(3), wave_idx=0
        )

    # Loader edge cases (valid, NaN, duplicate keys, unknown key, null optional, deep nesting)
    good_file = tmp_path / "good.json"
    good_file.write_text('{"p_accept": 0.5, "attempt_cyc": 3}\n', encoding="utf-8")
    loaded = load_cultivation_model(good_file)
    assert loaded == CultivationModel(
        p_accept=0.5,
        attempt_cyc=3,
        parallel_factories=1,
        initial_ready_states=0,
        max_wait_cyc=None,
    )

    bad_payloads = [
        "[]",
        '{"p_accept": NaN, "attempt_cyc": 1}',
        '{"p_accept": Infinity, "attempt_cyc": 1}',
        '{"p_accept": 0.5, "attempt_cyc": 1, "extra": 1}',
        '{"p_accept": 0.5}',
        '{"attempt_cyc": 1}',
        '{"p_accept": 0.5, "attempt_cyc": 1, "parallel_factories": null}',
        '{"p_accept": 0.5, "attempt_cyc": 1, "initial_ready_states": null}',
        '{"p_accept": 0.5, "attempt_cyc": 1, "p_accept": 0.6}',
        '{"p_accept": "0.5", "attempt_cyc": 1}',
        '{"p_accept": 0.5, "attempt_cyc": 1.0}',
        '{"p_accept": 0.5, "attempt_cyc": 1, "max_wait_cyc": []}',
        '{"a":' * 1200 + "1" + "}" * 1200,
    ]
    for idx, payload in enumerate(bad_payloads):
        bad_path = tmp_path / f"bad_{idx}.json"
        bad_path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError):
            load_cultivation_model(bad_path)

    # Programmatic non-string / mixed mapping keys raise ValueError (not raw TypeError).
    mixed_keys: dict[object, object] = {"p_accept": 0.5, "attempt_cyc": 1, 1: 2, "x": 3}
    with pytest.raises(ValueError, match="keys must be strings"):
        CultivationModel.from_dict(cast(Any, mixed_keys))
    with pytest.raises(ValueError, match="must be an object"):
        CultivationModel.from_dict(cast(Any, ["not", "a", "dict"]))

    # Explicitly exercise the RecursionError -> ValueError handler independent of host C parser.
    orig_loads = json.loads

    def _raise_recursion(*args: Any, **kwargs: Any) -> object:
        if "parse_constant" in kwargs:
            raise RecursionError("maximum recursion depth exceeded")
        return orig_loads(*args, **kwargs)

    monkeypatch.setattr(json, "loads", _raise_recursion)
    with pytest.raises(ValueError, match="nesting too deep"):
        load_cultivation_model(good_file)


def test_adr021_replay_seed_parity_isolation_and_cross_hashseed() -> None:
    mlir_text, witness_text = _stamp_cultivation_program(
        [("t_inject", 0, 2, 1.0e-3)],
        p_cyc=1.0e-4,
        eps_max=0.05,
    )
    model = CultivationModel(p_accept=0.25, attempt_cyc=2, parallel_factories=2)
    lat_model = HeavyTailLatencyModel(
        p_tail=0.2,
        tail_dist="pareto",
        tail_scale_ns=500.0,
        tail_alpha=2.5,
    )
    shots = [
        SyndromeShot(shot_index=0, round_weights=(0, 0)),
        SyndromeShot(shot_index=3, round_weights=(0, 0)),
    ]
    # Explicit config.seed != seed: cultivation uses config.seed (7), latency uses seed (99).
    summary = replay_zenodo_slice(
        mlir_text,
        witness_text,
        shots,
        lat_model,
        config=SimConfig(seed=7),
        seed=99,
        cultivation_model=model,
    )
    single_s0 = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=7),
        shot_index=0,
        cultivation_model=model,
        _replay_min_cycles=2,
    )
    single_s3 = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(seed=7),
        shot_index=3,
        cultivation_model=model,
        _replay_min_cycles=2,
    )
    assert summary.audit_logs[0].get("effects") == single_s0.to_audit_log().get("effects")
    assert summary.audit_logs[1].get("effects") == single_s3.to_audit_log().get("effects")

    # Per-shot reset of initial_ready_states and slot_id counter across replay shots.
    ready_model = CultivationModel(
        p_accept=0.30,
        attempt_cyc=2,
        parallel_factories=3,
        initial_ready_states=1,
    )
    ready_replay = replay_zenodo_slice(
        mlir_text,
        witness_text,
        shots,
        lat_model,
        config=SimConfig(seed=7),
        seed=99,
        cultivation_model=ready_model,
    )
    for log in ready_replay.audit_logs:
        effects = cast(list[dict[str, Any]], log["effects"])
        assert [e["effect"] for e in effects] == ["CULTIVATION_READY_CONSUMED:op=0:remaining=0"]
        assert cast(dict[str, int], log["summary"])["tier1_incidents"] == 0

    # Per-shot reset of cultivation slot_id counter WITH emitted discards (initial_ready_states=0).
    discard_model = CultivationModel(
        p_accept=0.30,
        attempt_cyc=2,
        parallel_factories=3,
        initial_ready_states=0,
    )
    discard_replay = replay_zenodo_slice(
        mlir_text,
        witness_text,
        shots,
        lat_model,
        config=SimConfig(seed=0),
        seed=99,
        cultivation_model=discard_model,
    )
    for shot_pos, log in enumerate(discard_replay.audit_logs):
        effects = cast(list[dict[str, Any]], log["effects"])
        rotate_effects = [
            e["effect"] for e in effects if str(e["effect"]).startswith("ROTATE_SLOT:")
        ]
        assert rotate_effects[:2] == ["ROTATE_SLOT:0", "ROTATE_SLOT:1"], (
            f"shot position {shot_pos} did not reset cultivation slot_id to 0: {rotate_effects}"
        )
        assert cast(dict[str, int], log["summary"])["tier1_incidents"] >= 2

    # Latency stream is unaffected by cultivation_model presence when seed matches.
    summary_no_cult = replay_zenodo_slice(
        mlir_text,
        witness_text,
        shots,
        lat_model,
        config=SimConfig(seed=7),
        seed=99,
        cultivation_model=None,
    )
    assert summary.latency_summary_ns == summary_no_cult.latency_summary_ns

    # Cross-PYTHONHASHSEED determinism check.
    code = (
        "from pathlib import Path; "
        "from qt_ltc.core.jcs_hash import sha256_jcs; "
        "from qt_ltc.sim import CultivationModel, SimConfig, simulate; "
        f"m=Path({str(GOLDEN_MLIR)!r}).read_text(encoding='utf-8'); "
        f"w=Path({str(GOLDEN_WITNESS)!r}).read_text(encoding='utf-8'); "
        "r=simulate(m,w,config=SimConfig(seed=42),shot_index=5,"
        "cultivation_model=CultivationModel(p_accept=0.35,attempt_cyc=2,parallel_factories=3)); "
        "print(sha256_jcs(r.to_audit_log()))"
    )
    digests: list[str] = []
    for hash_seed in ("1", "42", "99991"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        digests.append(proc.stdout.strip())
    assert len(set(digests)) == 1


def test_adr021_cli_single_shot_replay_and_runtime_cap_exit_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mlir_text, witness_text = _stamp_cultivation_program(
        [("t_inject", 0, 2, 1.0e-4)],
        p_cyc=1.0e-5,
        eps_max=0.05,
    )
    ir_file = tmp_path / "prog.mlir"
    wit_file = tmp_path / "prog.witness.json"
    ir_file.write_text(mlir_text, encoding="utf-8", newline="\n")
    wit_file.write_text(witness_text, encoding="utf-8", newline="\n")

    # Single-shot timeout returns exit code 0 with ABORTED.
    cult_timeout = tmp_path / "cult_timeout.json"
    cult_timeout.write_text(
        json.dumps({"p_accept": 0.01, "attempt_cyc": 2, "max_wait_cyc": 0}),
        encoding="utf-8",
        newline="\n",
    )
    rc_single = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--cultivation-model",
            str(cult_timeout),
            "--json",
        ]
    )
    assert rc_single == 0
    out_single = json.loads(capsys.readouterr().out)
    assert out_single["verdict"] == "ABORTED"
    _assert_schema_valid(out_single)

    # Replay timeout shots increment shots_aborted and return exit code 0.
    replay_file = SIM_FIXTURES / "syndrome_weights_sample.jsonl"
    rc_replay = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--replay",
            str(replay_file),
            "--shots",
            "2",
            "--cultivation-model",
            str(cult_timeout),
            "--json",
        ]
    )
    assert rc_replay == 0
    out_replay = json.loads(capsys.readouterr().out)
    assert out_replay["shots_aborted"] == 2
    assert out_replay["shots_invariant_violation"] == 0

    # Replay truncation yields exit code 1.
    rc_replay_fail = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--replay",
            str(replay_file),
            "--shots",
            "1",
            "--cultivation-model",
            str(cult_timeout),
            "--max-cycles",
            "0",
            "--json",
        ]
    )
    assert rc_replay_fail == 1
    out_replay_fail = json.loads(capsys.readouterr().out)
    assert out_replay_fail["shots_invariant_violation"] == 1

    # Replay runtime MAX_CULTIVATION_DISCARDS_PER_RUN overflow -> CLI_IO_ERROR exit code 2.
    cult_run_cap_replay = tmp_path / "cult_run_cap_replay.json"
    cult_run_cap_replay.write_text(
        json.dumps(
            {
                "p_accept": 1.0e-12,
                "attempt_cyc": 1,
                "parallel_factories": 1_000,
                "max_wait_cyc": None,
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rc_replay_cap = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--replay",
            str(replay_file),
            "--shots",
            "1",
            "--cultivation-model",
            str(cult_run_cap_replay),
            "--max-cycles",
            "251",
            "--json",
        ]
    )
    assert rc_replay_cap == 2
    replay_cap_err = json.loads(capsys.readouterr().out)
    assert replay_cap_err["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert "MAX_CULTIVATION_DISCARDS_PER_RUN" in replay_cap_err["diagnostics"][0]["message"]

    # Valid deeply nested JSON object -> CLI_IO_ERROR exit code 2.
    deep_file = tmp_path / "deep.json"
    deep_file.write_text('{"a":' * 1200 + "1" + "}" * 1200, encoding="utf-8", newline="\n")
    rc_deep = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--cultivation-model",
            str(deep_file),
            "--json",
        ]
    )
    assert rc_deep == 2
    deep_err = json.loads(capsys.readouterr().out)
    assert deep_err["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

    # Explicitly verify RecursionError -> CLI_IO_ERROR exit code 2 in both loader and CLI layers.
    orig_loads = json.loads

    def _raise_recursion(*args: Any, **kwargs: Any) -> object:
        if "parse_constant" in kwargs:
            raise RecursionError("maximum recursion depth exceeded")
        return orig_loads(*args, **kwargs)

    def _raise_recursion_direct(*_args: object, **_kwargs: object) -> object:
        raise RecursionError("maximum recursion depth exceeded")

    with monkeypatch.context() as mp:
        mp.setattr(json, "loads", _raise_recursion)
        rc_rec_loader = cli_main(
            [
                "sim",
                "--ir",
                str(ir_file),
                "--witness",
                str(wit_file),
                "--cultivation-model",
                str(cult_timeout),
                "--json",
            ]
        )
    assert rc_rec_loader == 2
    rec_loader_err = json.loads(capsys.readouterr().out)
    assert rec_loader_err["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert "nesting too deep" in rec_loader_err["diagnostics"][0]["message"]

    with monkeypatch.context() as mp:
        mp.setattr(sim_types, "load_cultivation_model", _raise_recursion_direct)
        rc_rec_cli = cli_main(
            [
                "sim",
                "--ir",
                str(ir_file),
                "--witness",
                str(wit_file),
                "--cultivation-model",
                str(cult_timeout),
                "--json",
            ]
        )
    assert rc_rec_cli == 2
    rec_cli_err = json.loads(capsys.readouterr().out)
    assert rec_cli_err["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert "maximum recursion depth exceeded" in rec_cli_err["diagnostics"][0]["message"]

    # Missing file -> CLI_IO_ERROR exit code 2.
    rc_missing = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--cultivation-model",
            str(tmp_path / "missing.json"),
            "--json",
        ]
    )
    assert rc_missing == 2
    missing_err = json.loads(capsys.readouterr().out)
    assert missing_err["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

    # Runtime MAX_CULTIVATION_DISCARDS_PER_RUN overflow -> CLI_IO_ERROR exit code 2.
    cult_run_cap = tmp_path / "cult_run_cap.json"
    cult_run_cap.write_text(
        json.dumps(
            {
                "p_accept": 1.0e-12,
                "attempt_cyc": 1,
                "parallel_factories": 1_000,
                "max_wait_cyc": None,
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rc_cap = cli_main(
        [
            "sim",
            "--ir",
            str(ir_file),
            "--witness",
            str(wit_file),
            "--cultivation-model",
            str(cult_run_cap),
            "--max-cycles",
            "251",
            "--json",
        ]
    )
    assert rc_cap == 2
    cap_err = json.loads(capsys.readouterr().out)
    assert cap_err["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert "MAX_CULTIVATION_DISCARDS_PER_RUN" in cap_err["diagnostics"][0]["message"]
