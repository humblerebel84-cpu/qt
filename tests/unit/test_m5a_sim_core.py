from __future__ import annotations

import ast
import copy
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator, ValidationError

from qt_ltc.core import (
    ErrorCode,
    LtcError,
    canonicalize_mlir,
    compute_verified_ir_hash,
    compute_witness_hash,
    parse_mlir,
)
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import (
    LqubitType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
)
from qt_ltc.sim import (
    PRIORITY_BUFFER,
    PRIORITY_DEFECT,
    PRIORITY_EPOCH,
    PRIORITY_TIMEOUT,
    PRIORITY_VERDICT,
    ActiveMerge,
    BufferManager,
    BufferSlot,
    BufferTickEvent,
    CommitSeamEvent,
    ComponentState,
    DefectEvent,
    EpochCommitEvent,
    EpochFence,
    EpochRequestEvent,
    HeadroomExhaustedEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimConfig,
    SimEvent,
    SimScheduler,
    Tier1DiscardEvent,
    TransitionContext,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
    advance_aging,
    assert_awg_commit_aligned,
    buffer_tick,
    check_active_merges,
    compute_t_cross_cyc,
    compute_t_expire_for_fidelity,
    delta_in_envelope,
    delta_union,
    eps_reroute_hazard,
    event_priority,
    herald_pair,
    pop_batch_at_cycle,
    ready_direct_slots,
    request_epoch,
    round_up_to_logical_boundary,
    simulate,
    transition,
    try_commit_full_batch,
    try_complete_epoch,
    validate_seam_mode,
)
from qt_ltc.verifier import verify_artifacts

REPO_ROOT = Path(__file__).resolve().parents[2]
SIM_DIR = REPO_ROOT / "src" / "qt_ltc" / "sim"
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
AUDIT_SCHEMA_PATH = REPO_ROOT / "schemas" / "sim_audit_log.schema.json"

EPS_MAX = 1.0e-2
EPS_WC = 6.40e-3
EPS_SUFFIX = 6.18e-3
EPS_SLACK = 3.60e-3
CYCLE_HAZARD = 1.9e-7
REROUTE_HAZARD = 3.23e-6
GOLDEN_ACCUMULATED = 7.529e-5
GOLDEN_FINAL_EPS = EPS_MAX - GOLDEN_ACCUMULATED


def _golden_texts() -> tuple[str, str]:
    return (
        GOLDEN_MLIR.read_text(encoding="utf-8"),
        GOLDEN_WITNESS.read_text(encoding="utf-8"),
    )


def _golden_witness_map() -> dict[str, Any]:
    loaded: Any = json.loads(GOLDEN_WITNESS.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError("golden witness must be a JSON object")
    return cast(dict[str, Any], loaded)


def _golden_module() -> MlirModule:
    return parse_mlir(GOLDEN_MLIR.read_text(encoding="utf-8"))


def _golden_context(module: MlirModule | None = None) -> TransitionContext:
    mod = _golden_module() if module is None else module
    return TransitionContext(
        envelope=mod.envelope,
        policy=mod.policy,
        profile=mod.profile,
        admitted=mod.admitted,
        templates=mod.template_lut,
        active_patches=mod.active_patches,
        resid_template_id=mod.resid_tmpl_id,
    )


def _initial_state(module: MlirModule | None = None) -> ComponentState:
    mod = _golden_module() if module is None else module
    template = next(entry for entry in mod.template_lut if entry.id == mod.resid_tmpl_id)
    return ComponentState(
        component_id=0,
        state="RUNNING",
        eps_remaining=mod.budget.eps_max,
        delta=(),
        residual_delta=(),
        active_template_id=template.id,
        d_eff=template.d_eff,
        p_cyc=template.p_cyc,
        w_cut=template.w_cut,
        t_dec_ns=template.t_dec_ns,
        eps_suffix=EPS_SUFFIX,
        n_idle_cyc=0,
        d_buf_effective=mod.admitted.D_buf_cyc,
        pending_delta=None,
    )


def _resign_mlir_witness(
    mlir_text: str,
    witness_map: dict[str, Any],
) -> tuple[str, str]:
    parsed = parse_mlir(mlir_text)
    signed = copy.deepcopy(witness_map)
    old_hash = str(signed["witness_hash"])
    signed["verified_ir_hash"] = compute_verified_ir_hash(parsed)
    signed["witness_hash"] = compute_witness_hash(cast(dict[str, JsonValue], signed))
    new_hash = str(signed["witness_hash"])
    assert mlir_text.count(old_hash) == 1
    return mlir_text.replace(old_hash, new_hash), json.dumps(signed)


def _schema_validator() -> Draft202012Validator:
    global _VALIDATOR_CACHE
    if _VALIDATOR_CACHE is None:
        raw: Any = json.loads(AUDIT_SCHEMA_PATH.read_text(encoding="utf-8"))
        Draft202012Validator.check_schema(raw)
        _VALIDATOR_CACHE = Draft202012Validator(raw)
    return _VALIDATOR_CACHE


_VALIDATOR_CACHE: Draft202012Validator | None = None


def _inject_slot(
    manager: BufferManager,
    slot_id: int,
    *,
    arrival_cycle: int = 0,
    t_expire_cyc: int,
    t_cross_cyc: int = 0,
    f0: float = 0.94,
    state: str = "HERALDED_DIRECT",
) -> None:
    typed_state = cast(Any, state)
    manager.slots[slot_id] = BufferSlot(
        slot_id=slot_id,
        f0=f0,
        arrival_cycle=arrival_cycle,
        t_expire_cyc=t_expire_cyc,
        t_cross_cyc=t_cross_cyc,
        state=typed_state,
    )
    manager.next_slot_id = max(manager.next_slot_id, slot_id + 1)


def test_m5a_golden_anchor_schema_valid_and_repeatable_determinism() -> None:
    mlir_text, witness_text = _golden_texts()
    result = simulate(mlir_text, witness_text)
    assert result.sim_version == "1.0"
    assert result.verdict == "PASS"
    assert result.total_cycles == 72
    assert result.final_component_state(0) == "RUNNING"
    assert len(result.final_component_states) == 1
    assert result.incidents == ()
    assert result.guard_violations == ()
    assert result.epochs_committed == 0
    assert result.active_merges_at_end == 0
    assert abs(result.accumulated_hazards - GOLDEN_ACCUMULATED) <= 1e-15
    assert abs(result.eps_remaining_final - GOLDEN_FINAL_EPS) <= 1e-15
    assert abs(result.eps_remaining_final - (EPS_MAX - result.accumulated_hazards)) <= 1e-15
    assert result.eps_remaining_final >= EPS_SLACK

    component = result.final_component_states[0]
    assert component.component_id == 0
    assert component.state == "RUNNING"
    assert component.eps_remaining == result.eps_remaining_final
    assert component.delta == ()
    assert component.residual_delta == ()
    assert component.active_template_id == 1
    assert component.d_eff == 8
    assert component.p_cyc == pytest.approx(3.8e-9, abs=1e-15)
    assert component.w_cut == 20
    assert component.t_dec_ns == 7120
    assert component.n_idle_cyc == 0
    assert component.d_buf_effective == 14
    assert component.pending_delta is None

    audit = result.to_audit_log()
    validator = _schema_validator()
    validator.validate(audit)
    assert set(audit.keys()) == {
        "sim_version",
        "verdict",
        "input",
        "total_cycles",
        "eps_remaining_final",
        "summary",
        "incidents",
        "guard_violations",
        "final_component_states",
    }
    assert audit["sim_version"] == "1.0"
    assert audit["verdict"] == "PASS"
    assert audit["total_cycles"] == 72
    assert audit["eps_remaining_final"] == result.eps_remaining_final
    assert audit["incidents"] == []
    assert audit["guard_violations"] == []
    summary = cast(dict[str, Any], audit["summary"])
    assert summary["accumulated_hazards"] == result.accumulated_hazards
    for tier_key in (
        "tier1_incidents",
        "tier2_incidents",
        "tier3_incidents",
        "tier4_incidents",
        "pairs_heralded",
        "pairs_distilled",
        "pairs_consumed",
        "pairs_evicted",
        "pairs_dropped_below_discard",
        "merges_committed",
        "epochs_committed",
        "active_merges_at_end",
    ):
        assert summary[tier_key] == 0
    input_obj = cast(dict[str, Any], audit["input"])
    assert input_obj["admitted_d"] == 9
    assert input_obj["admitted_pool"] == 400
    assert input_obj["D_buf_cyc"] == 14
    assert input_obj["T_prog_cyc"] == 100000000
    assert input_obj["eps_max"] == pytest.approx(EPS_MAX, abs=1e-15)
    assert input_obj["eps_wc"] == pytest.approx(EPS_WC, abs=1e-15)
    assert input_obj["eps_slack"] == pytest.approx(EPS_SLACK, abs=1e-15)
    assert input_obj["seam_d"] == 9
    assert input_obj["seam_mode"] == "full_batch"
    assert input_obj["branch_policy"] == "worst_case"
    assert input_obj["seed"] == 0
    assert input_obj["distillation_ratio"] == 5
    assert isinstance(input_obj["profile_hash"], str)
    assert isinstance(input_obj["witness_hash"], str)
    assert len(cast(list[dict[str, Any]], audit["final_component_states"])) == 1
    state_obj = cast(list[dict[str, Any]], audit["final_component_states"])[0]
    assert state_obj["component_id"] == 0
    assert state_obj["state"] == "RUNNING"
    assert state_obj["delta"] == []
    assert state_obj["active_template_id"] == 1
    assert state_obj["d_eff"] == 8
    assert state_obj["w_cut"] == 20
    assert state_obj["t_dec_ns"] == 7120
    assert state_obj["n_idle_cyc"] == 0
    assert state_obj["eps_remaining"] == result.eps_remaining_final
    assert state_obj["p_cyc"] == component.p_cyc

    encoded = json.dumps(audit, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    assert "\r" not in encoded
    assert "\n" not in encoded
    second = simulate(mlir_text, witness_text)
    assert second.to_audit_log() == audit
    assert second == result


def test_m5a_audit_log_schema_contract_negatives() -> None:
    raw_bytes = AUDIT_SCHEMA_PATH.read_bytes()
    assert b"\r" not in raw_bytes
    assert raw_bytes.endswith(b"\n")
    validator = _schema_validator()
    base = simulate(*_golden_texts()).to_audit_log()
    validator.validate(base)

    def _mutated_root(extra_key: str, value: Any) -> dict[str, Any]:
        mutated = copy.deepcopy(base)
        mutated[extra_key] = value
        return mutated

    invalid_docs: list[dict[str, Any]] = []
    invalid_docs.append(_mutated_root("unexpected_root_field", True))
    missing_verdict = copy.deepcopy(base)
    del missing_verdict["verdict"]
    invalid_docs.append(missing_verdict)
    bad_tier = copy.deepcopy(base)
    bad_tier["incidents"] = [
        {
            "cycle": 1,
            "tier": 5,
            "kind": "BOGUS",
            "component_id": 0,
            "detail": "",
            "debit": 0.0,
        }
    ]
    invalid_docs.append(bad_tier)
    bad_seam = copy.deepcopy(base)
    cast(dict[str, Any], bad_seam["input"])["seam_mode"] = "refill"
    invalid_docs.append(bad_seam)
    bad_summary = copy.deepcopy(base)
    cast(dict[str, Any], bad_summary["summary"])["extra_counter"] = 1
    invalid_docs.append(bad_summary)
    bad_incident_extra = copy.deepcopy(base)
    bad_incident_extra["incidents"] = [
        {
            "cycle": 1,
            "tier": 2,
            "kind": "LATE_VERDICT_FALLBACK",
            "component_id": 0,
            "detail": "x",
            "debit": 0.0,
            "extra": 1,
        }
    ]
    invalid_docs.append(bad_incident_extra)
    bad_guard_extra = copy.deepcopy(base)
    bad_guard_extra["guard_violations"] = [
        {"cycle": 1, "code": "SIM_SEAM_STARVATION", "message": "m", "extra": 0}
    ]
    invalid_docs.append(bad_guard_extra)
    bad_component_state = copy.deepcopy(base)
    comps = cast(list[dict[str, Any]], bad_component_state["final_component_states"])
    comps[0]["state"] = "UNKNOWN_STATE"
    invalid_docs.append(bad_component_state)
    bad_component_keys = copy.deepcopy(base)
    comps2 = cast(list[dict[str, Any]], bad_component_keys["final_component_states"])
    comps2[0]["d_buf_effective"] = 14
    invalid_docs.append(bad_component_keys)
    empty_components = copy.deepcopy(base)
    empty_components["final_component_states"] = []
    invalid_docs.append(empty_components)
    for doc in invalid_docs:
        with pytest.raises(ValidationError):
            validator.validate(doc)


def test_m5a_unsupported_refill_mode_fails_closed() -> None:
    module = _golden_module()
    for mode in ("refill", "refill_seam_batch", "unknown_mode"):
        with pytest.raises(LtcError) as exc_info:
            validate_seam_mode(mode)
        assert exc_info.value.diagnostic.code is ErrorCode.SIM_UNSUPPORTED_SEAM_MODE
        assert exc_info.value.diagnostic.expected == "full_batch"
        assert exc_info.value.diagnostic.actual == mode

    with pytest.raises(LtcError) as ctor_exc:
        BufferManager(module.policy, module.profile.tau_se_ns, mode=cast(Any, "refill"))
    assert ctor_exc.value.diagnostic.code is ErrorCode.SIM_UNSUPPORTED_SEAM_MODE

    manager = BufferManager(module.policy, module.profile.tau_se_ns)
    with pytest.raises(LtcError) as commit_exc:
        try_commit_full_batch(manager, 9, 0, mode=cast(Any, "refill"))
    assert commit_exc.value.diagnostic.code is ErrorCode.SIM_UNSUPPORTED_SEAM_MODE

    mlir_text, _ = _golden_texts()
    mutated = mlir_text.replace('mode="full_batch"', 'mode="refill"')
    assert mutated != mlir_text
    assert mutated.count('mode="refill"') == 2
    stamped, mutated_witness = _resign_mlir_witness(mutated, _golden_witness_map())
    verification = verify_artifacts(stamped, witness_text=mutated_witness)
    assert verification.passed, verification.diagnostics
    with pytest.raises(LtcError) as sim_exc:
        simulate(stamped, mutated_witness)
    assert sim_exc.value.diagnostic.code is ErrorCode.SIM_UNSUPPORTED_SEAM_MODE

    policy_mutated = mlir_text.replace(
        'batch_commit = "full_seam_batch"',
        'batch_commit = "refill_seam_batch"',
    )
    assert policy_mutated != mlir_text
    witness_map = _golden_witness_map()
    inputs_obj = cast(dict[str, Any], witness_map["inputs"])
    policy_obj = cast(dict[str, Any], inputs_obj["policy"])
    policy_obj["batch_commit"] = "refill_seam_batch"
    stamped2, mutated_witness2 = _resign_mlir_witness(policy_mutated, witness_map)
    verification2 = verify_artifacts(stamped2, witness_text=mutated_witness2)
    assert verification2.passed, verification2.diagnostics
    with pytest.raises(LtcError) as sim_exc2:
        simulate(stamped2, mutated_witness2)
    assert sim_exc2.value.diagnostic.code is ErrorCode.SIM_UNSUPPORTED_SEAM_MODE


def test_m5a_buffer_golden_vectors_discard_and_irreversible_aging() -> None:
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns
    assert compute_t_expire_for_fidelity(0.94, policy, tau) == 3494
    assert compute_t_expire_for_fidelity(0.985, policy, tau) == 5073
    assert compute_t_cross_cyc(0.985, policy, tau) == 794
    assert compute_t_cross_cyc(0.94, policy, tau) == 0
    for bad_f0 in (float("nan"), float("inf"), float("-inf"), 0.25, 0.1, -1.0):
        assert compute_t_expire_for_fidelity(bad_f0, policy, tau) is None
    assert compute_t_expire_for_fidelity(cast(Any, True), policy, tau) is None

    manager = BufferManager(policy, tau)
    raw = herald_pair(manager, 0.94, 0)
    assert raw.accepted is True
    assert raw.code is None
    assert raw.slot is not None
    assert raw.slot.slot_id == 0
    assert raw.slot.state == "HERALDED_DISTILL"
    assert raw.slot.t_expire_cyc == 3494
    assert raw.slot.t_cross_cyc == 0
    assert manager.pairs_heralded == 1

    distilled = herald_pair(manager, 0.985, 0)
    assert distilled.accepted is True
    assert distilled.slot is not None
    assert distilled.slot.slot_id == 1
    assert distilled.slot.state == "HERALDED_DIRECT"
    assert distilled.slot.t_expire_cyc == 5073
    assert distilled.slot.t_cross_cyc == 794
    assert manager.pairs_heralded == 2
    assert ready_direct_slots(manager, 0) == (distilled.slot,)

    before_discard = manager.pairs_dropped_below_discard
    discard_values: tuple[float, ...] = (
        float("nan"),
        float("inf"),
        float("-inf"),
        0.25,
        0.1,
        0.85,
    )
    for offset, bad_f0 in enumerate(discard_values):
        dropped = herald_pair(manager, bad_f0, 1)
        assert dropped.accepted is False
        assert dropped.slot is None
        assert dropped.code is ErrorCode.SIM_PAIR_BELOW_DISCARD
        assert "not a guard violation" in dropped.message
        assert manager.pairs_dropped_below_discard == before_discard + offset + 1
    assert manager.pairs_heralded == 2

    aging_manager = BufferManager(policy, tau)
    distilled_aging = herald_pair(aging_manager, 0.985, 0)
    assert distilled_aging.accepted and distilled_aging.slot is not None
    direct = distilled_aging.slot
    advance_aging(aging_manager, 794)
    assert aging_manager.slots[direct.slot_id].state == "HERALDED_DIRECT"
    advance_aging(aging_manager, 795)
    assert aging_manager.slots[direct.slot_id].state == "HERALDED_DISTILL"
    advance_aging(aging_manager, 5073)
    assert aging_manager.slots[direct.slot_id].state == "HERALDED_DISTILL"
    assert aging_manager.pairs_evicted == 0
    advance_aging(aging_manager, 5074)
    assert aging_manager.slots[direct.slot_id].state == "EVICTED"
    assert aging_manager.pairs_evicted == 1
    advance_aging(aging_manager, 1)
    assert aging_manager.slots[direct.slot_id].state == "EVICTED"
    assert aging_manager.pairs_evicted == 1

    with pytest.raises(ValueError):
        herald_pair(manager, 0.94, -1)
    with pytest.raises(ValueError):
        herald_pair(manager, 0.94, 0, slot_id=1)


def test_m5a_buffer_async_distillation_watermark_gating() -> None:
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns
    assert policy.watermark_pairs == 200

    manager = BufferManager(policy, tau)
    for _ in range(5):
        result = herald_pair(manager, 0.94, 0)
        assert result.accepted and result.slot is not None
        assert result.slot.state == "HERALDED_DISTILL"
        assert result.slot.t_expire_cyc == 3494
    assert manager.pairs_distilled == 0
    assert manager.pairs_consumed == 0
    assert manager.ready_count(0) == 0

    added = buffer_tick(manager, 0)
    assert len(added) == 1
    distilled = added[0]
    assert distilled.slot_id == 5
    assert distilled.f0 == pytest.approx(0.985, abs=1e-12)
    assert distilled.state == "HERALDED_DIRECT"
    assert distilled.t_expire_cyc == 5073
    assert distilled.t_cross_cyc == 794
    assert manager.pairs_distilled == 1
    assert manager.pairs_consumed == 5
    assert all(manager.slots[i].state == "CONSUMED" for i in range(5))
    assert manager.ready_count(0) == 1
    assert manager.buffer_tick(0) == ()

    gate_policy = replace(policy, watermark_pairs=1)
    gated = BufferManager(gate_policy, tau)
    for _ in range(10):
        herald_pair(gated, 0.94, 0)
    gated_added = buffer_tick(gated, 0)
    assert len(gated_added) == 1
    assert gated.pairs_distilled == 1
    assert gated.pairs_consumed == 5
    assert gated.ready_count(0) == 1
    assert gated.buffer_tick(0) == ()
    assert sum(1 for slot in gated.slots.values() if slot.state == "HERALDED_DISTILL") == 5

    too_few = BufferManager(policy, tau)
    for _ in range(4):
        herald_pair(too_few, 0.94, 0)
    assert too_few.buffer_tick(0) == ()
    assert too_few.pairs_distilled == 0
    assert too_few.pairs_consumed == 0

    with pytest.raises(ValueError):
        BufferManager(policy, 0)
    with pytest.raises(ValueError):
        BufferManager(policy, tau, distillation_ratio=0)
    with pytest.raises(ValueError):
        BufferManager(policy, tau, distillation_ratio=cast(Any, True))
    with pytest.raises(ValueError):
        BufferManager(replace(policy, select=cast(Any, "bogus")), tau)


def test_m5a_buffer_full_batch_commit_guard_boundaries_and_selection() -> None:
    module = _golden_module()
    policy = module.policy
    tau = module.profile.tau_se_ns

    passing = BufferManager(policy, tau)
    for slot_id in range(153):
        _inject_slot(
            passing,
            slot_id,
            arrival_cycle=0,
            t_expire_cyc=3494,
            t_cross_cyc=3494,
        )
    committed = try_commit_full_batch(passing, 9, 3485)
    assert committed.committed is True
    assert committed.reason == "committed"
    assert committed.min_remaining_ttl_cyc == 9
    assert len(committed.slot_ids) == 153
    assert committed.merge is not None
    assert committed.merge.commit_cycle == 3485
    assert committed.merge.end_cycle == 3494
    assert committed.merge.safe_expiry_cycle == 3494
    assert passing.merges_committed == 1
    assert passing.pairs_consumed == 153
    assert len(passing.active_merges) == 1
    assert all(passing.slots[i].state == "CONSUMED" for i in range(153))
    assert len(check_active_merges(passing, 3485)) == 1
    assert len(check_active_merges(passing, 3493)) == 1
    assert check_active_merges(passing, 3494) == ()

    failing = BufferManager(policy, tau)
    for slot_id in range(153):
        _inject_slot(
            failing,
            slot_id,
            arrival_cycle=0,
            t_expire_cyc=3494,
            t_cross_cyc=3494,
        )
    rejected = try_commit_full_batch(failing, 9, 3486)
    assert rejected.committed is False
    assert rejected.reason == "ttl_guard"
    assert rejected.slot_ids == ()
    assert rejected.min_remaining_ttl_cyc == 8
    assert rejected.merge is None
    assert failing.merges_committed == 0
    assert failing.pairs_consumed == 0
    assert failing.active_merges == []
    assert len(ready_direct_slots(failing, 3486)) == 153

    insufficient = BufferManager(policy, tau)
    for slot_id in range(152):
        _inject_slot(
            insufficient,
            slot_id,
            arrival_cycle=0,
            t_expire_cyc=3494,
            t_cross_cyc=3494,
        )
    short = try_commit_full_batch(insufficient, 9, 3485)
    assert short.committed is False
    assert short.reason == "insufficient_pairs"
    assert short.slot_ids == ()
    assert short.min_remaining_ttl_cyc == 9
    assert short.merge is None
    assert insufficient.merges_committed == 0

    select_oldest = BufferManager(policy, tau)
    for slot_id in range(154):
        ttl = 8 if slot_id == 0 else 100
        _inject_slot(select_oldest, slot_id, arrival_cycle=0, t_expire_cyc=ttl)
    oldest_result = try_commit_full_batch(select_oldest, 9, 0, select="oldest_direct")
    assert oldest_result.committed is False
    assert oldest_result.reason == "ttl_guard"
    assert oldest_result.min_remaining_ttl_cyc == 8

    select_freshest = BufferManager(policy, tau)
    for slot_id in range(154):
        ttl = 8 if slot_id == 0 else 100
        _inject_slot(select_freshest, slot_id, arrival_cycle=0, t_expire_cyc=ttl)
    freshest_result = try_commit_full_batch(select_freshest, 9, 0, select="freshest_direct")
    assert freshest_result.committed is True
    assert freshest_result.reason == "committed"
    assert freshest_result.min_remaining_ttl_cyc == 100
    assert len(freshest_result.slot_ids) == 153
    assert 0 not in freshest_result.slot_ids
    assert select_freshest.slots[0].state == "HERALDED_DIRECT"

    with pytest.raises(ValueError):
        try_commit_full_batch(passing, 0, 0)
    with pytest.raises(ValueError):
        try_commit_full_batch(passing, cast(Any, True), 0)
    with pytest.raises(ValueError):
        try_commit_full_batch(passing, 9, -1)
    with pytest.raises(ValueError):
        try_commit_full_batch(passing, 9, 0, select="bogus")


def test_m5a_buffer_starvation_guard() -> None:
    module = _golden_module()
    manager = BufferManager(module.policy, module.profile.tau_se_ns)
    starved = ActiveMerge(
        merge_id=0,
        slot_ids=(0,),
        commit_cycle=0,
        seam_d=9,
        end_cycle=9,
        safe_expiry_cycle=8,
    )
    manager.active_merges.append(starved)
    with pytest.raises(LtcError) as exc_info:
        check_active_merges(manager, 1)
    assert exc_info.value.diagnostic.code is ErrorCode.SIM_SEAM_STARVATION
    assert exc_info.value.diagnostic.location == "sim.buffer.merge[0]"

    healthy = BufferManager(module.policy, module.profile.tau_se_ns)
    merge = ActiveMerge(
        merge_id=0,
        slot_ids=(0,),
        commit_cycle=0,
        seam_d=9,
        end_cycle=9,
        safe_expiry_cycle=9,
    )
    healthy.active_merges.append(merge)
    assert check_active_merges(healthy, 0) == (merge,)
    assert check_active_merges(healthy, 8) == (merge,)
    assert check_active_merges(healthy, 9) == ()
    with pytest.raises(ValueError):
        check_active_merges(healthy, -1)


def test_m5a_buffer_simulator_integration_herald_distill_commit_and_discard() -> None:
    validator = _schema_validator()
    mlir_text, witness_text = _golden_texts()

    commit_events: list[tuple[int, SimEvent]] = [
        (0, HeraldEvent(cycle=0, f0=0.985)) for _ in range(153)
    ]
    commit_events.append((1, CommitSeamEvent(cycle=1, seam_d=9)))
    commit_result = simulate(mlir_text, witness_text, stress_events=commit_events)
    assert commit_result.verdict == "PASS"
    assert commit_result.total_cycles == 72
    assert commit_result.incidents == ()
    assert commit_result.guard_violations == ()
    assert commit_result.summary_counts["pairs_heralded"] == 153
    assert commit_result.summary_counts["pairs_consumed"] == 153
    assert commit_result.summary_counts["merges_committed"] == 1
    assert commit_result.summary_counts["active_merges_at_end"] == 0
    assert abs(commit_result.eps_remaining_final - GOLDEN_FINAL_EPS) <= 1e-15
    validator.validate(commit_result.to_audit_log())

    distill_events: list[tuple[int, SimEvent]] = [
        (0, HeraldEvent(cycle=0, f0=0.94)) for _ in range(5)
    ]
    distill_result = simulate(mlir_text, witness_text, stress_events=distill_events)
    assert distill_result.verdict == "PASS"
    assert distill_result.total_cycles == 72
    assert distill_result.incidents == ()
    assert distill_result.summary_counts["pairs_heralded"] == 5
    assert distill_result.summary_counts["pairs_distilled"] == 1
    assert distill_result.summary_counts["pairs_consumed"] == 5
    assert distill_result.summary_counts["pairs_evicted"] == 0
    validator.validate(distill_result.to_audit_log())

    discard_events: list[tuple[int, SimEvent]] = [
        (1, HeraldEvent(cycle=1, f0=0.85)),
        (1, HeraldEvent(cycle=1, f0=0.1)),
    ]
    discard_result = simulate(mlir_text, witness_text, stress_events=discard_events)
    assert discard_result.verdict == "PASS"
    assert discard_result.incidents == ()
    assert discard_result.guard_violations == ()
    assert discard_result.summary_counts["pairs_heralded"] == 0
    assert discard_result.summary_counts["pairs_dropped_below_discard"] == 2
    validator.validate(discard_result.to_audit_log())


def test_m5a_epoch_fence_alignment_drain_timeout_and_retirement() -> None:
    assert round_up_to_logical_boundary(0, 9) == 0
    assert round_up_to_logical_boundary(1, 9) == 9
    assert round_up_to_logical_boundary(9, 9) == 9
    assert round_up_to_logical_boundary(19, 9) == 27
    assert_awg_commit_aligned(0, 9)
    assert_awg_commit_aligned(27, 9)
    for unaligned in (1, 8, 10, 26):
        with pytest.raises(LtcError) as exc_info:
            assert_awg_commit_aligned(unaligned, 9)
        assert exc_info.value.diagnostic.code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED
    for bad_cycle, bad_d in ((cast(Any, True), 9), (-1, 9), (0, 0), (0, cast(Any, True))):
        with pytest.raises(LtcError) as invalid_exc:
            assert_awg_commit_aligned(bad_cycle, bad_d)
        assert invalid_exc.value.diagnostic.code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED
    for bad_round_cycle, bad_round_d in (
        (cast(Any, True), 9),
        (-1, 9),
        (0, 0),
        (0, cast(Any, True)),
    ):
        with pytest.raises(ValueError):
            round_up_to_logical_boundary(bad_round_cycle, bad_round_d)

    win2 = OpenWindow(window_id=2, issued_depth=1, d_eps_drop=0.0004)
    win1 = OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0006)
    fence = EpochFence(admitted_d=9, D_buf_cyc=14, epoch_id=0, opened_cycle=0)
    assert fence.state == "OPEN"
    assert fence.epoch_id == 0
    requested = request_epoch(fence, 5, (win2, win1))
    assert requested.state == "DRAINING"
    assert requested.request_cycle == 5
    assert requested.deadline_cycle == 19
    assert fence.state == "DRAINING"
    assert fence.deadline_cycle == 19
    assert fence.open_windows == (win1, win2)
    assert try_complete_epoch(fence, 18) is None
    with pytest.raises(ValueError):
        fence.request_epoch(6, ())
    completion = try_complete_epoch(fence, 19)
    assert completion is not None
    assert completion.epoch_id == 0
    assert completion.commit_cycle == 27
    assert completion.commit_cycle % 9 == 0
    assert completion.timed_out_windows == (win1, win2)
    assert completion.tier2_debit == pytest.approx(0.001, abs=1e-15)
    assert fence.epochs_committed == 1
    assert fence.last_commit_cycle == 27
    assert fence.state == "OPEN"
    assert fence.epoch_id == 1
    assert len(fence.history) == 1

    retired_fence = EpochFence(admitted_d=9, D_buf_cyc=14)
    retired_fence.request_epoch(5, (win1, win2))
    retired_fence.retire_windows([1])
    assert retired_fence.open_windows == (win2,)
    assert retired_fence.try_complete_epoch(18) is None
    retired_fence.retire_windows([2])
    retired_early = retired_fence.try_complete_epoch(6)
    assert retired_early is not None
    assert retired_early.commit_cycle == 9
    assert retired_early.timed_out_windows == ()
    assert retired_early.tier2_debit == 0.0
    assert retired_fence.epochs_committed == 1

    no_window = EpochFence(admitted_d=9, D_buf_cyc=14)
    no_window.request_epoch(5, ())
    immediate = no_window.try_complete_epoch(5)
    assert immediate is not None
    assert immediate.commit_cycle == 9
    assert immediate.timed_out_windows == ()
    assert immediate.tier2_debit == 0.0
    assert no_window.try_complete_epoch(6) is None

    early = EpochFence(admitted_d=9, D_buf_cyc=14)
    early.request_epoch(5, (win1,))
    with pytest.raises(ValueError):
        early.try_complete_epoch(4)
    with pytest.raises(ValueError):
        EpochFence(admitted_d=0, D_buf_cyc=14)
    with pytest.raises(ValueError):
        EpochFence(admitted_d=9, D_buf_cyc=0)
    with pytest.raises(ValueError):
        EpochFence(admitted_d=9, D_buf_cyc=14, epoch_id=-1)
    with pytest.raises(ValueError):
        EpochFence(admitted_d=9, D_buf_cyc=14, opened_cycle=-1)


def test_m5a_epoch_fence_simulator_timeout_guard_and_no_window() -> None:
    validator = _schema_validator()
    mlir_text, witness_text = _golden_texts()

    timeout_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                EpochRequestEvent(
                    cycle=5,
                    component_id=0,
                    open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.001),),
                ),
            )
        ],
    )
    assert timeout_result.verdict == "PASS"
    assert timeout_result.total_cycles == 72
    assert timeout_result.final_component_state(0) == "RUNNING"
    assert timeout_result.guard_violations == ()
    assert timeout_result.epochs_committed == 1
    assert len(timeout_result.incidents) == 1
    incident = timeout_result.incidents[0]
    assert incident.cycle == 27
    assert incident.tier == 2
    assert incident.kind == "EPOCH_DRAIN_TIMEOUT"
    assert incident.debit == pytest.approx(0.001, abs=1e-15)
    assert abs(timeout_result.eps_remaining_final - (GOLDEN_FINAL_EPS - 0.001)) <= 1e-15
    validator.validate(timeout_result.to_audit_log())

    no_window_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[(5, EpochRequestEvent(cycle=5, component_id=0))],
    )
    assert no_window_result.verdict == "PASS"
    assert no_window_result.total_cycles == 72
    assert no_window_result.final_component_state(0) == "RUNNING"
    assert no_window_result.epochs_committed == 1
    assert no_window_result.incidents == ()
    assert no_window_result.guard_violations == ()
    assert abs(no_window_result.eps_remaining_final - GOLDEN_FINAL_EPS) <= 1e-15
    validator.validate(no_window_result.to_audit_log())

    unaligned_result = simulate(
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
            ),
            (10, EpochCommitEvent(cycle=10, component_id=0)),
        ],
    )
    assert unaligned_result.verdict == "FAIL"
    assert unaligned_result.total_cycles == 72
    assert len(unaligned_result.guard_violations) == 1
    guard = unaligned_result.guard_violations[0]
    assert guard.cycle == 10
    assert guard.code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED
    assert len(unaligned_result.incidents) == 1
    assert unaligned_result.incidents[0].cycle == 27
    assert unaligned_result.incidents[0].tier == 2
    assert unaligned_result.incidents[0].kind == "EPOCH_DRAIN_TIMEOUT"
    assert unaligned_result.incidents[0].debit == 0.0
    validator.validate(unaligned_result.to_audit_log())


def test_m5a_fsm_tier1_isolated_and_after_commit_guard() -> None:
    ctx = _golden_context()
    state = _initial_state()

    defect_result = transition(
        state,
        DefectEvent(
            cycle=1,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            slot_phase="ISOLATED",
            slot_id=7,
        ),
        ctx,
    )
    assert defect_result.state == state
    assert defect_result.effects == ("ROTATE_PHYSICAL_SLOT",)
    assert defect_result.guard_violations == ()
    assert len(defect_result.incidents) == 1
    defect_incident = defect_result.incidents[0]
    assert defect_incident.cycle == 1
    assert defect_incident.tier == 1
    assert defect_incident.kind == "TIER1_SLOT_ROTATED"
    assert defect_incident.component_id == 0
    assert defect_incident.debit == 0.0

    discard_result = transition(
        state,
        Tier1DiscardEvent(cycle=2, component_id=0, slot_id=7, phase="ISOLATED"),
        ctx,
    )
    assert discard_result.state == state
    assert discard_result.effects == ("ROTATE_SLOT:7",)
    assert discard_result.guard_violations == ()
    assert len(discard_result.incidents) == 1
    assert discard_result.incidents[0].tier == 1
    assert discard_result.incidents[0].kind == "TIER1_SLOT_ROTATED"

    for phase in ("MERGE_COMMITTED", "ENTANGLED"):
        guard_result = transition(
            state,
            Tier1DiscardEvent(
                cycle=3,
                component_id=0,
                slot_id=7,
                phase=cast(Any, phase),
            ),
            ctx,
        )
        assert guard_result.state == state
        assert guard_result.incidents == ()
        assert len(guard_result.guard_violations) == 1
        guard = guard_result.guard_violations[0]
        assert guard.cycle == 3
        assert guard.code is ErrorCode.SIM_TIER1_AFTER_COMMIT
        assert phase in guard.message

    for phase in ("MERGE_COMMITTED", "ENTANGLED"):
        abort_result = transition(
            state,
            DefectEvent(
                cycle=4,
                component_id=0,
                delta_new=(1,),
                fault_class="data",
                slot_phase=cast(Any, phase),
                slot_id=7,
            ),
            ctx,
        )
        assert abort_result.state.state == "ABORTED"
        assert len(abort_result.incidents) == 1
        tier4 = abort_result.incidents[0]
        assert tier4.cycle == 4
        assert tier4.tier == 4
        assert tier4.kind == "TIER4_COMMITTED_SLOT_DEFECT"
        assert abort_result.guard_violations == ()


def test_m5a_fsm_tier2_late_verdict_and_overweight_fallback() -> None:
    ctx = _golden_context()
    state = _initial_state()
    assert state.d_eff == 8
    assert state.w_cut == 20
    assert state.eps_suffix == EPS_SUFFIX

    late_result = transition(
        state,
        VerdictLateEvent(cycle=4, component_id=0, delta=(1,), w=21),
        ctx,
    )
    assert late_result.state.state == "DEGRADED"
    assert abs(late_result.state.eps_remaining - (EPS_MAX - 1.1e-5)) <= 1e-15
    assert late_result.guard_violations == ()
    assert len(late_result.incidents) == 1
    late_incident = late_result.incidents[0]
    assert late_incident.cycle == 4
    assert late_incident.tier == 2
    assert late_incident.kind == "LATE_VERDICT_FALLBACK"
    assert late_incident.debit == pytest.approx(1.1e-5, abs=1e-15)

    overweight_result = transition(
        state,
        VerdictOntimeEvent(cycle=5, component_id=0, delta=(1,), w=21),
        ctx,
    )
    assert overweight_result.state.state == "DEGRADED"
    assert abs(overweight_result.state.eps_remaining - (EPS_MAX - 1.1e-5)) <= 1e-15
    assert overweight_result.state.delta == ()
    assert len(overweight_result.incidents) == 1
    assert overweight_result.incidents[0].tier == 2
    assert overweight_result.incidents[0].kind == "LATE_VERDICT_FALLBACK"
    assert "w=21" in overweight_result.incidents[0].detail

    boundary_ontime = transition(
        state,
        VerdictOntimeEvent(cycle=6, component_id=0, delta=(2, 1), w=20),
        ctx,
    )
    assert boundary_ontime.incidents == ()
    assert boundary_ontime.state.state == "RUNNING"
    assert boundary_ontime.state.delta == (1, 2)
    assert abs(boundary_ontime.state.eps_remaining - (EPS_MAX - CYCLE_HAZARD)) <= 1e-15

    out_of_envelope = transition(
        state,
        VerdictLateEvent(cycle=7, component_id=0, delta=(1, 2, 3, 4), w=21),
        ctx,
    )
    assert out_of_envelope.state.state == "ABORTED"
    assert len(out_of_envelope.incidents) == 1
    assert out_of_envelope.incidents[0].tier == 4
    assert out_of_envelope.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"
    assert out_of_envelope.state.eps_remaining == state.eps_remaining

    low_state = replace(state, eps_remaining=EPS_SUFFIX + 5.5e-6)
    headroom_abort = transition(
        low_state,
        VerdictLateEvent(cycle=8, component_id=0, delta=(1,), w=21),
        ctx,
    )
    assert headroom_abort.state.state == "ABORTED"
    assert len(headroom_abort.incidents) == 1
    assert headroom_abort.incidents[0].tier == 4
    assert headroom_abort.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert headroom_abort.incidents[0].debit == 0.0
    assert headroom_abort.state.eps_remaining == low_state.eps_remaining

    with pytest.raises(ValueError):
        transition(
            state,
            VerdictOntimeEvent(cycle=4, component_id=1, delta=(), w=0),
            ctx,
        )


def test_m5a_fsm_tier3_reset_paths_and_wait_timeout_single_debit() -> None:
    ctx = _golden_context()
    state = _initial_state()

    confined_defect = transition(
        state,
        DefectEvent(
            cycle=5,
            component_id=0,
            delta_new=(1,),
            fault_class="ancilla",
            confined_to_ancilla=True,
        ),
        ctx,
    )
    assert confined_defect.state.state == "RESETTING"
    assert confined_defect.effects == ("RESET_TO_MEASUREMENT_BOUNDARY",)
    assert len(confined_defect.incidents) == 1
    assert confined_defect.incidents[0].tier == 3
    assert confined_defect.incidents[0].kind == "SEPARABLE_FAULT_RESET"
    assert confined_defect.state.eps_remaining == state.eps_remaining
    reset_complete = transition(
        confined_defect.state,
        ResetCompleteEvent(cycle=6, component_id=0),
        ctx,
    )
    assert reset_complete.state.state == "RUNNING"
    assert reset_complete.state.delta == ()
    assert reset_complete.state.active_template_id == 1
    assert reset_complete.state.d_eff == 8
    assert reset_complete.effects == ("RESET_COMPLETE",)
    assert reset_complete.incidents == ()

    separable_defect = transition(
        state,
        DefectEvent(
            cycle=5,
            component_id=0,
            delta_new=(2,),
            fault_class="coupler",
            separable=True,
        ),
        ctx,
    )
    assert separable_defect.state.state == "RESETTING"
    assert separable_defect.incidents[0].tier == 3
    assert separable_defect.incidents[0].kind == "SEPARABLE_FAULT_RESET"

    out_of_envelope_confined = transition(
        state,
        DefectEvent(
            cycle=6,
            component_id=0,
            delta_new=(1, 2, 3, 4),
            fault_class="ancilla",
            confined_to_ancilla=True,
        ),
        ctx,
    )
    assert out_of_envelope_confined.state.state == "ABORTED"
    assert out_of_envelope_confined.incidents[0].tier == 4
    assert out_of_envelope_confined.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"

    plain_wait = transition(
        state,
        WaitTimeoutEvent(cycle=7, component_id=0, reason="link_wait", confined=False),
        ctx,
    )
    assert plain_wait.state.state == "RUNNING"
    assert plain_wait.state.eps_remaining == state.eps_remaining
    assert plain_wait.state.n_idle_cyc == 1
    assert plain_wait.effects == ("WAIT_TIMEOUT_NO_DOUBLE_DEBIT",)
    assert plain_wait.incidents == ()
    repeated_wait = transition(
        plain_wait.state,
        WaitTimeoutEvent(cycle=8, component_id=0, reason="link_wait", confined=False),
        ctx,
    )
    assert repeated_wait.state.eps_remaining == state.eps_remaining
    assert repeated_wait.state.n_idle_cyc == 2

    degraded_wait = transition(
        replace(state, eps_remaining=EPS_WC),
        WaitTimeoutEvent(cycle=8, component_id=0, reason="link_wait", confined=False),
        ctx,
    )
    assert degraded_wait.state.state == "DEGRADED"
    assert degraded_wait.state.eps_remaining == EPS_WC
    assert degraded_wait.state.n_idle_cyc == 1

    confined_wait = transition(
        state,
        WaitTimeoutEvent(cycle=9, component_id=0, reason="link_wait", confined=True),
        ctx,
    )
    assert confined_wait.state.state == "RESETTING"
    assert confined_wait.state.eps_remaining == state.eps_remaining
    assert confined_wait.state.n_idle_cyc == 1
    assert len(confined_wait.incidents) == 1
    assert confined_wait.incidents[0].tier == 3
    assert confined_wait.incidents[0].kind == "WAIT_TIMEOUT_RESET"

    low_wait = transition(
        replace(state, eps_remaining=EPS_SUFFIX),
        WaitTimeoutEvent(cycle=10, component_id=0, reason="link_wait", confined=False),
        ctx,
    )
    assert low_wait.state.state == "ABORTED"
    assert low_wait.incidents[0].tier == 4
    assert low_wait.incidents[0].kind == "HEADROOM_EXHAUSTED"

    stale_reset = transition(state, ResetCompleteEvent(cycle=11, component_id=0), ctx)
    assert stale_reset.state == state
    assert stale_reset.effects == ("IGNORED_STALE_RESET_COMPLETE",)
    stale_reroute = transition(state, RerouteCompleteEvent(cycle=11, component_id=0), ctx)
    assert stale_reroute.state == state
    assert stale_reroute.effects == ("IGNORED_STALE_REROUTE_COMPLETE",)


def test_m5a_fsm_tier4_abort_headroom_and_terminal_aborted() -> None:
    ctx = _golden_context()
    state = _initial_state()
    assert delta_in_envelope((1, 2, 3), "data", 2, ctx) is True
    assert delta_in_envelope((1, 2, 3, 4), "data", 1, ctx) is False
    assert delta_in_envelope((1,), "data", 3, ctx) is False
    assert delta_in_envelope((1,), cast(Any, "bogus"), 1, ctx) is False
    assert delta_union((1, 3), (2, 3)) == (1, 2, 3)

    available = transition(state, HeadroomExhaustedEvent(cycle=7, component_id=0), ctx)
    assert available.state == state
    assert available.effects == ("HEADROOM_AVAILABLE",)
    assert available.incidents == ()

    at_boundary = transition(
        replace(state, eps_remaining=EPS_SUFFIX),
        HeadroomExhaustedEvent(cycle=7, component_id=0),
        ctx,
    )
    assert at_boundary.state.state == "ABORTED"
    assert at_boundary.state.pending_delta is None
    assert len(at_boundary.incidents) == 1
    assert at_boundary.incidents[0].tier == 4
    assert at_boundary.incidents[0].kind == "HEADROOM_EXHAUSTED"

    overflow = transition(
        replace(state, delta=(1, 2)),
        DefectEvent(
            cycle=8,
            component_id=0,
            delta_new=(3, 4),
            fault_class="data",
        ),
        ctx,
    )
    assert overflow.state.state == "ABORTED"
    assert overflow.incidents[0].tier == 4
    assert overflow.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"

    bad_cluster = transition(
        state,
        DefectEvent(
            cycle=8,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            cluster_size=3,
        ),
        ctx,
    )
    assert bad_cluster.state.state == "ABORTED"
    assert bad_cluster.incidents[0].tier == 4
    assert bad_cluster.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"

    aborted = transition(
        state,
        DefectEvent(
            cycle=9,
            component_id=0,
            delta_new=(1, 2, 3, 4),
            fault_class="data",
        ),
        ctx,
    )
    assert aborted.state.state == "ABORTED"
    terminal = transition(
        aborted.state,
        VerdictOntimeEvent(cycle=10, component_id=0, delta=(), w=0),
        ctx,
    )
    assert terminal.state == aborted.state
    assert terminal.incidents == ()
    assert terminal.guard_violations == ()
    assert terminal.effects == ("ABORTED_TERMINAL",)

    async_result = transition(
        state,
        HeraldEvent(cycle=11, f0=0.94),
        ctx,
    )
    assert async_result.state == state
    assert async_result.effects == ("ASYNC_BUFFER_EVENT_ASYNC",)
    tick_result = transition(state, BufferTickEvent(cycle=11), ctx)
    assert tick_result.state == state
    assert tick_result.effects == ("ASYNC_BUFFER_EVENT_ASYNC",)


def test_m5a_fsm_epoch_fence_fenced_queue_and_commit_debit() -> None:
    ctx = _golden_context()
    state = _initial_state()
    window = OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0001)

    fenced_result = transition(
        state,
        EpochRequestEvent(cycle=5, component_id=0, epoch_id=3, open_windows=(window,)),
        ctx,
    )
    assert fenced_result.state.state == "FENCED"
    assert fenced_result.effects == ("EPOCH_FENCE_STARTED:3",)
    fenced = fenced_result.state

    queued_defect = DefectEvent(
        cycle=6,
        component_id=0,
        delta_new=(1,),
        fault_class="data",
    )
    queued_defect_result = transition(fenced, queued_defect, ctx)
    assert queued_defect_result.state == fenced
    assert queued_defect_result.queued_events == (queued_defect,)
    queued_epoch = EpochRequestEvent(cycle=6, component_id=0, epoch_id=4)
    queued_epoch_result = transition(fenced, queued_epoch, ctx)
    assert queued_epoch_result.state == fenced
    assert queued_epoch_result.queued_events == (queued_epoch,)
    queued_wait = WaitTimeoutEvent(cycle=6, component_id=0, reason="link", confined=False)
    queued_wait_result = transition(fenced, queued_wait, ctx)
    assert queued_wait_result.state == fenced
    assert queued_wait_result.queued_events == (queued_wait,)

    fence_wait = transition(
        fenced,
        WaitTimeoutEvent(cycle=7, component_id=0, reason="fence_deadline", confined=False),
        ctx,
    )
    assert fence_wait.state.state == "FENCED"
    assert fence_wait.state.n_idle_cyc == 1
    assert fence_wait.effects == ("FENCE_DEADLINE_WAIT_TIMEOUT",)
    assert fence_wait.state.eps_remaining == fenced.eps_remaining
    assert fence_wait.incidents == ()

    fence_timeout_out_of_envelope = transition(
        fenced,
        DefectEvent(
            cycle=8,
            component_id=0,
            delta_new=(1, 2, 3, 4),
            fault_class="data",
        ),
        ctx,
    )
    assert fence_timeout_out_of_envelope.state.state == "ABORTED"
    assert fence_timeout_out_of_envelope.incidents[0].tier == 4
    assert fence_timeout_out_of_envelope.incidents[0].kind == "DEFECT_OUT_OF_ENVELOPE"

    fence_verdict = transition(
        fenced,
        VerdictOntimeEvent(cycle=8, component_id=0, delta=(), w=0),
        ctx,
    )
    assert fence_verdict.state.state == "FENCED"
    assert abs(fence_verdict.state.eps_remaining - (fenced.eps_remaining - CYCLE_HAZARD)) <= 1e-15
    assert fence_verdict.incidents == ()

    fence_tier1_iso = transition(
        fenced,
        DefectEvent(
            cycle=9,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            slot_phase="ISOLATED",
            slot_id=2,
        ),
        ctx,
    )
    assert fence_tier1_iso.state == fenced
    assert fence_tier1_iso.incidents[0].tier == 1
    assert fence_tier1_iso.incidents[0].kind == "TIER1_SLOT_ROTATED"

    unaligned = transition(
        fenced,
        EpochCommitEvent(cycle=10, component_id=0, epoch_id=3),
        ctx,
    )
    assert unaligned.state == fenced
    assert unaligned.incidents == ()
    assert len(unaligned.guard_violations) == 1
    assert unaligned.guard_violations[0].code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED
    assert unaligned.guard_violations[0].cycle == 10

    aligned = transition(
        replace(fenced, n_idle_cyc=2),
        EpochCommitEvent(
            cycle=18,
            component_id=0,
            epoch_id=3,
            tier2_debit=0.0001,
            timed_out_windows=(window,),
        ),
        ctx,
    )
    assert aligned.state.state == "RUNNING"
    assert aligned.state.n_idle_cyc == 0
    assert abs(aligned.state.eps_remaining - (fenced.eps_remaining - 0.0001)) <= 1e-15
    assert aligned.effects == ("EPOCH_COMMITTED:3",)
    assert len(aligned.incidents) == 1
    assert aligned.incidents[0].cycle == 18
    assert aligned.incidents[0].tier == 2
    assert aligned.incidents[0].kind == "EPOCH_DRAIN_TIMEOUT"
    assert aligned.incidents[0].debit == pytest.approx(0.0001, abs=1e-15)

    degraded_aligned = transition(
        replace(fenced, eps_remaining=EPS_WC + 0.0001),
        EpochCommitEvent(cycle=18, component_id=0, epoch_id=3, tier2_debit=0.0001),
        ctx,
    )
    assert degraded_aligned.state.state == "DEGRADED"
    assert abs(degraded_aligned.state.eps_remaining - EPS_WC) <= 1e-15
    assert len(degraded_aligned.incidents) == 1
    assert degraded_aligned.incidents[0].cycle == 18
    assert degraded_aligned.incidents[0].tier == 2
    assert degraded_aligned.incidents[0].kind == "EPOCH_DRAIN_TIMEOUT"
    assert degraded_aligned.incidents[0].debit == pytest.approx(0.0001, abs=1e-15)

    headroom_abort = transition(
        replace(fenced, eps_remaining=EPS_SUFFIX + 0.0005),
        EpochCommitEvent(
            cycle=18,
            component_id=0,
            epoch_id=3,
            tier2_debit=0.001,
            timed_out_windows=(window,),
        ),
        ctx,
    )
    assert headroom_abort.state.state == "ABORTED"
    assert len(headroom_abort.incidents) == 1
    assert headroom_abort.incidents[0].tier == 4
    assert headroom_abort.incidents[0].kind == "HEADROOM_EXHAUSTED"

    aligned_but_idle = transition(
        state,
        EpochCommitEvent(cycle=18, component_id=0, epoch_id=3),
        ctx,
    )
    assert aligned_but_idle.state == state
    assert aligned_but_idle.incidents == ()
    assert aligned_but_idle.effects == ()


def test_m5a_profile_mismatch_monotonic_shrink_and_slower_abort() -> None:
    ctx = _golden_context()
    state = _initial_state()
    assert state.d_buf_effective == 14

    shrink = transition(
        state,
        ProfileMismatchEvent(
            cycle=1,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:faster12",
            new_D_buf_cyc=12,
            oldest_open_window_depth=10,
        ),
        ctx,
    )
    assert shrink.state.state == "RUNNING"
    assert shrink.state.d_buf_effective == 12
    assert shrink.state.eps_remaining == state.eps_remaining
    assert shrink.effects == ("DBUF_MONOTONIC_SHRINK:14->12",)
    assert shrink.incidents == ()
    assert shrink.guard_violations == ()

    bounded = transition(
        state,
        ProfileMismatchEvent(
            cycle=2,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:faster8",
            new_D_buf_cyc=8,
            oldest_open_window_depth=10,
        ),
        ctx,
    )
    assert bounded.state.d_buf_effective == 10
    assert bounded.effects == ("DBUF_MONOTONIC_SHRINK:14->10",)

    for bad_event in (
        ProfileMismatchEvent(
            cycle=3,
            component_id=0,
            faster=False,
            new_profile_hash="sha256:slower",
            new_D_buf_cyc=12,
        ),
        ProfileMismatchEvent(
            cycle=3,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:regressed",
            new_D_buf_cyc=12,
            latency_regressed=True,
        ),
        ProfileMismatchEvent(
            cycle=3,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:same",
            new_D_buf_cyc=14,
        ),
        ProfileMismatchEvent(
            cycle=3,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:larger",
            new_D_buf_cyc=15,
        ),
        ProfileMismatchEvent(
            cycle=3,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:zero",
            new_D_buf_cyc=0,
        ),
    ):
        aborted = transition(state, bad_event, ctx)
        assert aborted.state.state == "ABORTED"
        assert len(aborted.incidents) == 1
        assert aborted.incidents[0].tier == 4
        assert aborted.incidents[0].kind == "PROFILE_MISMATCH_SLOWER"
        assert aborted.guard_violations == ()

    fenced_state = replace(state, state="FENCED")
    still_fenced = transition(
        fenced_state,
        ProfileMismatchEvent(
            cycle=4,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:fencedfast",
            new_D_buf_cyc=11,
            oldest_open_window_depth=9,
        ),
        ctx,
    )
    assert still_fenced.state.state == "FENCED"
    assert still_fenced.state.d_buf_effective == 11
    assert still_fenced.effects == ("DBUF_MONOTONIC_SHRINK:14->11",)

    fenced_abort = transition(
        fenced_state,
        ProfileMismatchEvent(
            cycle=5,
            component_id=0,
            faster=False,
            new_profile_hash="sha256:fencedslow",
            new_D_buf_cyc=11,
        ),
        ctx,
    )
    assert fenced_abort.state.state == "ABORTED"
    assert fenced_abort.incidents[0].kind == "PROFILE_MISMATCH_SLOWER"


def test_m5a_profile_mismatch_simulator_fifo_and_monotonicity() -> None:
    validator = _schema_validator()
    mlir_text, witness_text = _golden_texts()

    shrink_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                6,
                ProfileMismatchEvent(
                    cycle=6,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:a",
                    new_D_buf_cyc=12,
                    oldest_open_window_depth=10,
                ),
            ),
            (
                9,
                ProfileMismatchEvent(
                    cycle=9,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:b",
                    new_D_buf_cyc=9,
                    oldest_open_window_depth=10,
                ),
            ),
        ],
    )
    assert shrink_result.verdict == "PASS"
    assert shrink_result.total_cycles == 72
    assert shrink_result.incidents == ()
    assert shrink_result.guard_violations == ()
    assert shrink_result.final_component_states[0].d_buf_effective == 10
    assert abs(shrink_result.eps_remaining_final - GOLDEN_FINAL_EPS) <= 1e-15
    validator.validate(shrink_result.to_audit_log())

    slower_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                5,
                ProfileMismatchEvent(
                    cycle=5,
                    component_id=0,
                    faster=False,
                    new_profile_hash="sha256:slow",
                    new_D_buf_cyc=12,
                ),
            )
        ],
    )
    assert slower_result.verdict == "ABORTED"
    assert slower_result.total_cycles == 6
    assert slower_result.final_component_state(0) == "ABORTED"
    assert len(slower_result.incidents) == 1
    assert slower_result.incidents[0].cycle == 5
    assert slower_result.incidents[0].tier == 4
    assert slower_result.incidents[0].kind == "PROFILE_MISMATCH_SLOWER"
    validator.validate(slower_result.to_audit_log())

    fifo_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
            (
                6,
                ProfileMismatchEvent(
                    cycle=6,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:a",
                    new_D_buf_cyc=12,
                ),
            ),
            (
                7,
                ProfileMismatchEvent(
                    cycle=7,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:b",
                    new_D_buf_cyc=11,
                ),
            ),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
    )
    assert fifo_result.verdict == "PASS"
    assert fifo_result.total_cycles == 72
    assert fifo_result.final_component_state(0) == "RUNNING"
    assert fifo_result.final_component_states[0].d_buf_effective == 11
    assert fifo_result.incidents == ()
    assert fifo_result.guard_violations == ()
    assert abs(fifo_result.eps_remaining_final - 0.00992243) <= 1e-15
    validator.validate(fifo_result.to_audit_log())

    reverse_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
            (
                6,
                ProfileMismatchEvent(
                    cycle=6,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:b",
                    new_D_buf_cyc=11,
                ),
            ),
            (
                7,
                ProfileMismatchEvent(
                    cycle=7,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:a",
                    new_D_buf_cyc=12,
                ),
            ),
            (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        ],
    )
    assert reverse_result.verdict == "ABORTED"
    assert reverse_result.total_cycles == 11
    assert reverse_result.final_component_state(0) == "ABORTED"
    assert reverse_result.final_component_states[0].d_buf_effective == 11
    assert len(reverse_result.incidents) == 1
    assert reverse_result.incidents[0].cycle == 10
    assert reverse_result.incidents[0].tier == 4
    assert reverse_result.incidents[0].kind == "PROFILE_MISMATCH_SLOWER"
    expected_reverse = EPS_MAX - (1.4e-6 + 6 * CYCLE_HAZARD + REROUTE_HAZARD)
    assert abs(reverse_result.eps_remaining_final - expected_reverse) <= 1e-15
    assert abs(reverse_result.eps_remaining_final - 0.00999423) <= 1e-15
    validator.validate(reverse_result.to_audit_log())

    fenced_result = simulate(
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
            ),
            (
                6,
                ProfileMismatchEvent(
                    cycle=6,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:fenced",
                    new_D_buf_cyc=12,
                    oldest_open_window_depth=10,
                ),
            ),
        ],
    )
    assert fenced_result.verdict == "PASS"
    assert fenced_result.total_cycles == 72
    assert fenced_result.epochs_committed == 1
    assert fenced_result.final_component_state(0) == "RUNNING"
    assert fenced_result.final_component_states[0].d_buf_effective == 12
    assert fenced_result.guard_violations == ()
    validator.validate(fenced_result.to_audit_log())


def test_m5a_reroute_relocate_clean_deform_in_place_and_fifo() -> None:
    ctx = _golden_context()
    state = _initial_state()
    assert eps_reroute_hazard(ctx) == pytest.approx(REROUTE_HAZARD, abs=1e-15)

    defect_event = DefectEvent(
        cycle=5,
        component_id=0,
        delta_new=(1,),
        fault_class="data",
    )
    started = transition(state, defect_event, ctx)
    assert started.state.state == "REROUTING"
    assert started.state.pending_delta == (1,)
    assert started.state.delta == ()
    assert started.effects == ("REROUTE_STARTED",)
    assert started.incidents == ()
    assert started.guard_violations == ()
    rerouting = started.state

    queued_verdict = VerdictOntimeEvent(cycle=6, component_id=0, delta=(), w=0)
    queued_late = VerdictLateEvent(cycle=6, component_id=0, delta=(1,), w=21)
    queued_epoch = EpochRequestEvent(cycle=6, component_id=0)
    queued_reset = ResetCompleteEvent(cycle=6, component_id=0)
    for queued_event in (queued_verdict, queued_late, queued_epoch, queued_reset):
        queued_result = transition(rerouting, queued_event, ctx)
        assert queued_result.state == rerouting
        assert queued_result.queued_events == (queued_event,)
        assert queued_result.incidents == ()
        assert queued_result.guard_violations == ()

    resumed = transition(
        rerouting,
        RerouteCompleteEvent(cycle=10, component_id=0),
        ctx,
    )
    assert resumed.state.state == "RUNNING"
    assert resumed.state.pending_delta is None
    assert resumed.state.delta == ()
    assert resumed.state.active_template_id == 1
    assert resumed.state.d_eff == 8
    assert resumed.state.p_cyc == pytest.approx(3.8e-9, abs=1e-15)
    assert resumed.state.w_cut == 20
    assert resumed.state.t_dec_ns == 7120
    assert abs(resumed.state.eps_remaining - (EPS_MAX - REROUTE_HAZARD)) <= 1e-15
    assert resumed.effects == ("RELOCATE_CLEAN_APPLIED",)
    assert resumed.incidents == ()
    assert resumed.guard_violations == ()

    residual_state = replace(state, delta=(1,), residual_delta=(2,))
    residual_defect = transition(
        residual_state,
        DefectEvent(
            cycle=5,
            component_id=0,
            delta_new=(3,),
            fault_class="data",
        ),
        ctx,
    )
    assert residual_defect.state.state == "REROUTING"
    assert residual_defect.state.pending_delta == (1, 3)
    residual_complete = transition(
        residual_defect.state,
        RerouteCompleteEvent(cycle=10, component_id=0),
        ctx,
    )
    assert residual_complete.state.state == "RUNNING"
    assert residual_complete.state.delta == (2,)

    deform_ctx = replace(
        ctx,
        envelope=replace(ctx.envelope, reroute_mode="deform_in_place"),
    )
    deform_one = transition(
        state,
        DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data"),
        deform_ctx,
    )
    deform_one_done = transition(
        deform_one.state,
        RerouteCompleteEvent(cycle=10, component_id=0),
        deform_ctx,
    )
    assert deform_one_done.state.state == "RUNNING"
    assert deform_one_done.state.delta == (1,)
    assert deform_one_done.state.active_template_id == 1
    assert deform_one_done.state.d_eff == 8
    assert deform_one_done.effects == ("DEFORM_IN_PLACE_APPLIED",)

    deform_two = transition(
        replace(state, delta=(1,)),
        DefectEvent(cycle=5, component_id=0, delta_new=(2,), fault_class="data"),
        deform_ctx,
    )
    deform_two_done = transition(
        deform_two.state,
        RerouteCompleteEvent(cycle=10, component_id=0),
        deform_ctx,
    )
    assert deform_two_done.state.state == "RUNNING"
    assert deform_two_done.state.delta == (1, 2)
    assert deform_two_done.state.active_template_id == 2
    assert deform_two_done.state.d_eff == 7
    assert deform_two_done.state.p_cyc == pytest.approx(1.2e-8, abs=1e-15)
    assert deform_two_done.state.w_cut == 22
    assert deform_two_done.state.t_dec_ns == 7890
    assert deform_two_done.effects == ("DEFORM_IN_PLACE_APPLIED",)

    poor_state = replace(state, eps_remaining=EPS_SUFFIX + 0.5 * REROUTE_HAZARD)
    poor_start = transition(
        poor_state,
        DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data"),
        ctx,
    )
    poor_done = transition(
        poor_start.state,
        RerouteCompleteEvent(cycle=10, component_id=0),
        ctx,
    )
    assert poor_done.state.state == "ABORTED"
    assert len(poor_done.incidents) == 1
    assert poor_done.incidents[0].tier == 4
    assert poor_done.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert poor_done.incidents[0].debit == 0.0
    assert poor_done.state.eps_remaining == poor_state.eps_remaining


def test_m5a_reroute_simulator_integration_and_schema() -> None:
    validator = _schema_validator()
    mlir_text, witness_text = _golden_texts()
    reroute_result = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (10, DefectEvent(cycle=10, component_id=0, delta_new=(1,), fault_class="data")),
            (15, RerouteCompleteEvent(cycle=15, component_id=0)),
        ],
    )
    assert reroute_result.verdict == "PASS"
    assert reroute_result.total_cycles == 72
    assert reroute_result.final_component_state(0) == "RUNNING"
    assert reroute_result.incidents == ()
    assert reroute_result.guard_violations == ()
    expected = EPS_MAX - (6.161e-5 + (72 - 5) * CYCLE_HAZARD + REROUTE_HAZARD)
    assert abs(reroute_result.eps_remaining_final - expected) <= 1e-15
    assert abs(reroute_result.eps_remaining_final - 0.00992243) <= 1e-15
    assert reroute_result.final_component_states[0].delta == ()
    assert reroute_result.final_component_states[0].active_template_id == 1
    validator.validate(reroute_result.to_audit_log())


def test_m5a_single_debit_headroom_truncation_and_golden_accounting() -> None:
    validator = _schema_validator()
    ctx = _golden_context()
    state = _initial_state()

    ontime = transition(
        state,
        VerdictOntimeEvent(cycle=0, component_id=0, delta=(3, 1), w=0),
        ctx,
    )
    assert ontime.state.state == "RUNNING"
    assert ontime.state.delta == (1, 3)
    assert abs(ontime.state.eps_remaining - (EPS_MAX - CYCLE_HAZARD)) <= 1e-15
    assert ontime.incidents == ()
    assert ontime.guard_violations == ()

    degraded = transition(
        replace(state, eps_remaining=EPS_WC + 1e-7),
        VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=0),
        ctx,
    )
    assert degraded.state.state == "DEGRADED"
    assert abs(degraded.state.eps_remaining - (EPS_WC + 1e-7 - CYCLE_HAZARD)) <= 1e-15

    at_suffix = transition(
        replace(state, eps_remaining=EPS_SUFFIX),
        VerdictOntimeEvent(cycle=1, component_id=0, delta=(), w=0),
        ctx,
    )
    assert at_suffix.state.state == "ABORTED"
    assert at_suffix.incidents[0].tier == 4
    assert at_suffix.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert at_suffix.incidents[0].debit == 0.0
    assert at_suffix.state.eps_remaining == EPS_SUFFIX

    crosses_suffix = transition(
        replace(state, eps_remaining=EPS_SUFFIX + 1e-7),
        VerdictOntimeEvent(cycle=1, component_id=0, delta=(), w=0),
        ctx,
    )
    assert crosses_suffix.state.state == "ABORTED"
    assert crosses_suffix.incidents[0].tier == 4
    assert crosses_suffix.incidents[0].kind == "HEADROOM_EXHAUSTED"
    assert crosses_suffix.incidents[0].debit == pytest.approx(CYCLE_HAZARD, abs=1e-15)
    expected_eps_after = max(0.0, EPS_SUFFIX + 1e-7 - CYCLE_HAZARD)
    assert abs(crosses_suffix.state.eps_remaining - expected_eps_after) <= 1e-15

    mlir_text, witness_text = _golden_texts()
    golden = simulate(mlir_text, witness_text)
    expected_error_cost = 1.4e-6 + 2.1e-7 + 5.0e-5 + 1.0e-5
    expected_cycles = 9 + 27 + 9 + 18 + 9
    assert expected_cycles == 72
    assert golden.total_cycles == expected_cycles
    assert abs(expected_error_cost - 6.161e-5) <= 1e-15
    assert (
        abs(golden.accumulated_hazards - (expected_error_cost + expected_cycles * CYCLE_HAZARD))
        <= 1e-15
    )
    assert abs(golden.accumulated_hazards - GOLDEN_ACCUMULATED) <= 1e-15
    assert abs(golden.eps_remaining_final - (EPS_MAX - golden.accumulated_hazards)) <= 1e-15
    assert golden.eps_remaining_final >= EPS_SLACK

    truncated = simulate(mlir_text, witness_text, max_cycles=5)
    assert truncated.total_cycles == 5
    assert truncated.verdict == "FAIL"
    assert truncated.final_component_state(0) == "RUNNING"
    expected_truncated = 1.4e-6 + 5 * CYCLE_HAZARD
    assert abs(truncated.accumulated_hazards - expected_truncated) <= 1e-15
    validator.validate(truncated.to_audit_log())


def _branched_bundle() -> tuple[str, str]:
    base = _golden_module()
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)

    def patch(
        result: str,
        operand: str,
        latency: int,
        error_cost: float,
        eps_suffix: float,
    ) -> MlirOp:
        return MlirOp(
            op_name="ltc.patch_rotate",
            results=((result, q_ty),),
            operands=(operand,),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("error_cost", error_cost),
                ("eps_suffix", eps_suffix),
                ("latency_cyc", latency),
            ),
        )

    entry = MlirBlock(
        label="^entry",
        args=(("%q", q_ty), ("%c", "i1")),
        ops=(
            patch("%q0", "%q", 9, 1.0e-6, 2.0e-5),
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
            patch("%q_fast", "%q0", 9, 0.0, 1.71e-6),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_fast",),
                attrs=(),
                successors=("^merge",),
            ),
        ),
    )
    slow = MlirBlock(
        label="^slow",
        args=(),
        ops=(
            patch("%q_slow", "%q0", 27, 1.0e-5, 1.513e-5),
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=("%q_slow",),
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
        sym_name="branched_gadget",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(entry, fast, slow, merge)),
    )
    custom = replace(base, functions=(fn,))
    witness_map = _golden_witness_map()
    signed = copy.deepcopy(witness_map)
    signed["verified_ir_hash"] = compute_verified_ir_hash(custom)
    signed["witness_hash"] = compute_witness_hash(cast(dict[str, JsonValue], signed))
    new_hash = str(signed["witness_hash"])
    stamped = replace(custom, admitted=replace(custom.admitted, witness_hash=new_hash))
    mlir_text = canonicalize_mlir(stamped, blank_witness_hash=False)
    return mlir_text, json.dumps(signed)


def test_m5a_cfg_branch_policies_worst_case_and_seeded() -> None:
    validator = _schema_validator()
    mlir_text, witness_text = _branched_bundle()
    verification = verify_artifacts(mlir_text, witness_text=witness_text)
    assert verification.passed, verification.diagnostics

    worst = simulate(mlir_text, witness_text)
    assert worst.verdict == "PASS"
    assert worst.total_cycles == 36
    assert worst.final_component_state(0) == "RUNNING"
    assert worst.incidents == ()
    assert worst.guard_violations == ()
    expected_worst_hazard = 1.1e-5 + 36 * CYCLE_HAZARD
    assert abs(worst.accumulated_hazards - expected_worst_hazard) <= 1e-15
    assert abs(worst.eps_remaining_final - (EPS_MAX - expected_worst_hazard)) <= 1e-15
    worst_audit = worst.to_audit_log()
    validator.validate(worst_audit)
    assert cast(dict[str, Any], worst_audit["input"])["branch_policy"] == "worst_case"

    seeded_slow = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(branch_policy="seeded", seed=0),
    )
    assert seeded_slow.verdict == "PASS"
    assert seeded_slow.total_cycles == 36
    assert abs(seeded_slow.accumulated_hazards - expected_worst_hazard) <= 1e-15
    seeded_audit = seeded_slow.to_audit_log()
    validator.validate(seeded_audit)
    seeded_input = cast(dict[str, Any], seeded_audit["input"])
    assert seeded_input["branch_policy"] == "seeded"
    assert seeded_input["seed"] == 0

    seeded_fast = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(branch_policy="seeded", seed=1),
    )
    assert seeded_fast.verdict == "PASS"
    assert seeded_fast.total_cycles == 18
    expected_fast_hazard = 1.0e-6 + 18 * CYCLE_HAZARD
    assert abs(seeded_fast.accumulated_hazards - expected_fast_hazard) <= 1e-15
    assert abs(seeded_fast.eps_remaining_final - (EPS_MAX - expected_fast_hazard)) <= 1e-15

    seeded_fast_repeat = simulate(
        mlir_text,
        witness_text,
        config=SimConfig(branch_policy="seeded", seed=1),
    )
    assert seeded_fast_repeat.to_audit_log() == seeded_fast.to_audit_log()
    assert simulate(mlir_text, witness_text).to_audit_log() == worst_audit


def test_m5a_sim_config_validation_and_invalid_artifacts() -> None:
    assert SimConfig() == SimConfig(distillation_ratio=5, branch_policy="worst_case", seed=0)
    with pytest.raises(ValueError):
        SimConfig(distillation_ratio=0)
    with pytest.raises(ValueError):
        SimConfig(distillation_ratio=cast(Any, True))
    with pytest.raises(ValueError):
        SimConfig(branch_policy=cast(Any, "bogus"))
    with pytest.raises(ValueError):
        SimConfig(seed=cast(Any, 1.5))
    with pytest.raises(ValueError):
        SimConfig(seed=cast(Any, True))

    with pytest.raises(LtcError) as mlir_exc:
        simulate("not valid mlir")
    assert mlir_exc.value.diagnostics[0].code is ErrorCode.PARSE_MLIR_SYNTAX

    mlir_text, _ = _golden_texts()
    with pytest.raises(LtcError) as witness_exc:
        simulate(mlir_text, "{}")
    assert witness_exc.value.diagnostics[0].code is ErrorCode.SCHEMA_VALIDATION_FAILED

    no_witness_result = simulate(mlir_text)
    assert no_witness_result.verdict == "PASS"
    assert no_witness_result.total_cycles == 72

    with pytest.raises(LtcError) as witness_shape_exc:
        simulate(mlir_text, "[]")
    assert witness_shape_exc.value.diagnostics[0].code is ErrorCode.SCHEMA_VALIDATION_FAILED

    with pytest.raises(ValueError):
        simulate(*_golden_texts(), max_cycles=-1)


_SCHED_EVENT_KINDS: tuple[str, ...] = (
    "ontime",
    "late",
    "defect",
    "profile",
    "epoch_request",
    "epoch_commit",
    "herald",
    "tick",
    "commit_seam",
    "timeout",
)


def _make_scheduler_event(kind: str, cycle: int) -> SimEvent:
    if kind == "ontime":
        return VerdictOntimeEvent(cycle=cycle, component_id=0, delta=(), w=0)
    if kind == "late":
        return VerdictLateEvent(cycle=cycle, component_id=0, delta=(), w=21)
    if kind == "defect":
        return DefectEvent(cycle=cycle, component_id=0, delta_new=(1,), fault_class="data")
    if kind == "profile":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:sched",
            new_D_buf_cyc=12,
        )
    if kind == "epoch_request":
        return EpochRequestEvent(cycle=cycle, component_id=0)
    if kind == "epoch_commit":
        return EpochCommitEvent(cycle=cycle, component_id=0)
    if kind == "herald":
        return HeraldEvent(cycle=cycle, f0=0.94)
    if kind == "tick":
        return BufferTickEvent(cycle=cycle)
    if kind == "commit_seam":
        return CommitSeamEvent(cycle=cycle, seam_d=9)
    if kind == "timeout":
        return WaitTimeoutEvent(cycle=cycle, component_id=0)
    raise ValueError(f"Unknown scheduler test event kind: {kind}")


def test_m5a_scheduler_priorities_validation_and_pop_batch() -> None:
    assert PRIORITY_VERDICT == 0
    assert PRIORITY_DEFECT == 1
    assert PRIORITY_EPOCH == 2
    assert PRIORITY_BUFFER == 3
    assert PRIORITY_TIMEOUT == 4
    expected_priorities = {
        "ontime": PRIORITY_VERDICT,
        "late": PRIORITY_VERDICT,
        "defect": PRIORITY_DEFECT,
        "profile": PRIORITY_DEFECT,
        "epoch_request": PRIORITY_EPOCH,
        "epoch_commit": PRIORITY_EPOCH,
        "herald": PRIORITY_BUFFER,
        "tick": PRIORITY_BUFFER,
        "commit_seam": PRIORITY_BUFFER,
        "timeout": PRIORITY_TIMEOUT,
    }
    for kind, expected_priority in expected_priorities.items():
        assert event_priority(_make_scheduler_event(kind, 3)) == expected_priority
    assert event_priority(RerouteCompleteEvent(cycle=1, component_id=0)) == PRIORITY_VERDICT
    assert event_priority(ResetCompleteEvent(cycle=1, component_id=0)) == PRIORITY_VERDICT
    assert (
        event_priority(Tier1DiscardEvent(cycle=1, component_id=0, slot_id=0, phase="ISOLATED"))
        == PRIORITY_DEFECT
    )
    assert event_priority(HeadroomExhaustedEvent(cycle=1, component_id=0)) == PRIORITY_DEFECT
    with pytest.raises(TypeError):
        event_priority(cast(SimEvent, object()))

    scheduler = SimScheduler()
    assert len(scheduler) == 0
    assert scheduler.peek_cycle() is None
    assert scheduler.pop_next() is None
    first = scheduler.schedule(5, PRIORITY_TIMEOUT, WaitTimeoutEvent(cycle=5, component_id=0))
    second = scheduler.schedule(
        5, PRIORITY_VERDICT, VerdictOntimeEvent(cycle=5, component_id=0, delta=(), w=0)
    )
    third = scheduler.schedule(5, PRIORITY_TIMEOUT, WaitTimeoutEvent(cycle=5, component_id=0))
    fourth = scheduler.schedule(1, PRIORITY_BUFFER, HeraldEvent(cycle=1, f0=0.94))
    assert [first.seq, second.seq, third.seq, fourth.seq] == [0, 1, 2, 3]
    assert scheduler.peek_cycle() == 1
    batch1 = pop_batch_at_cycle(scheduler, 1)
    assert batch1 == (fourth,)
    assert scheduler.peek_cycle() == 5
    batch5 = scheduler.pop_batch_at_cycle(5)
    assert batch5 == (second, first, third)
    assert len(scheduler) == 0
    assert scheduler.peek_cycle() is None

    with pytest.raises(ValueError):
        scheduler.schedule(
            -1, PRIORITY_VERDICT, VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=0)
        )
    with pytest.raises(ValueError):
        scheduler.schedule(0, 5, VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=0))
    with pytest.raises(ValueError):
        scheduler.schedule(
            cast(Any, True),
            PRIORITY_VERDICT,
            VerdictOntimeEvent(cycle=0, component_id=0, delta=(), w=0),
        )


def test_m5a_scheduler_determinism_bulk_10000_events() -> None:
    scheduler = SimScheduler()
    expected_keys: list[tuple[int, int, int, str]] = []
    per_cycle: dict[int, int] = {}
    total = 10000
    for index in range(total):
        cycle = (index * 7919) % 251
        kind = _SCHED_EVENT_KINDS[(index * 13) % len(_SCHED_EVENT_KINDS)]
        event = _make_scheduler_event(kind, cycle)
        scheduled = scheduler.schedule_event(cycle, event)
        assert scheduled.seq == index
        expected_keys.append(
            (scheduled.cycle, scheduled.priority, scheduled.seq, type(scheduled.event).__name__)
        )
        per_cycle[cycle] = per_cycle.get(cycle, 0) + 1
    assert len(scheduler) == total
    popped_keys: list[tuple[int, int, int, str]] = []
    while True:
        next_item = scheduler.pop_next()
        if next_item is None:
            break
        popped_keys.append(
            (next_item.cycle, next_item.priority, next_item.seq, type(next_item.event).__name__)
        )
    assert popped_keys == sorted(expected_keys)
    assert popped_keys[0][0] == 0
    assert popped_keys[-1][0] == 250
    assert len(scheduler) == 0

    batch_scheduler = SimScheduler()
    for index in range(total):
        cycle = (index * 104729) % 97
        kind = _SCHED_EVENT_KINDS[(index * 17) % len(_SCHED_EVENT_KINDS)]
        batch_scheduler.schedule_event(cycle, _make_scheduler_event(kind, cycle))
    batch_counts: dict[int, int] = {}
    for cycle in range(97):
        batch = batch_scheduler.pop_batch_at_cycle(cycle)
        assert all(item.cycle == cycle for item in batch)
        keys = [(item.priority, item.seq) for item in batch]
        assert keys == sorted(keys)
        batch_counts[cycle] = len(batch)
    assert sum(batch_counts.values()) == total
    assert len(batch_scheduler) == 0


@settings(max_examples=100, deadline=None)
@given(
    items=st.lists(
        st.tuples(
            st.sampled_from(_SCHED_EVENT_KINDS),
            st.integers(min_value=0, max_value=120),
        ),
        min_size=100,
        max_size=150,
    )
)
def test_m5a_scheduler_determinism_hypothesis(items: list[tuple[str, int]]) -> None:
    scheduler = SimScheduler()
    scheduled_items = []
    for index, (kind, cycle) in enumerate(items):
        event = _make_scheduler_event(kind, cycle)
        scheduled = scheduler.schedule_event(cycle, event)
        assert scheduled.seq == index
        assert scheduled.priority == event_priority(event)
        scheduled_items.append(scheduled)
    popped = []
    while True:
        next_item = scheduler.pop_next()
        if next_item is None:
            break
        popped.append(next_item)
    expected_order = sorted(
        scheduled_items,
        key=lambda item: (item.cycle, item.priority, item.seq),
    )
    assert [item.seq for item in popped] == [item.seq for item in expected_order]
    assert [(item.cycle, item.priority) for item in popped] == [
        (item.cycle, item.priority) for item in expected_order
    ]

    repeat_scheduler = SimScheduler()
    for kind, cycle in items:
        repeat_scheduler.schedule_event(cycle, _make_scheduler_event(kind, cycle))
    repeat_order: list[tuple[int, int, int, str]] = []
    while True:
        repeated = repeat_scheduler.pop_next()
        if repeated is None:
            break
        repeat_order.append(
            (repeated.cycle, repeated.priority, repeated.seq, type(repeated.event).__name__)
        )
    assert repeat_order == [
        (item.cycle, item.priority, item.seq, type(item.event).__name__) for item in expected_order
    ]

    batch_scheduler = SimScheduler()
    for kind, cycle in items:
        batch_scheduler.schedule_event(cycle, _make_scheduler_event(kind, cycle))
    collected = 0
    while (next_cycle := batch_scheduler.peek_cycle()) is not None:
        batch = batch_scheduler.pop_batch_at_cycle(next_cycle)
        assert all(item.cycle == next_cycle for item in batch)
        batch_keys = [(item.priority, item.seq) for item in batch]
        assert batch_keys == sorted(batch_keys)
        collected += len(batch)
    assert collected == len(items)


_FSM_EVENT_KINDS: tuple[str, ...] = (
    "ontime_small",
    "ontime_overweight",
    "late",
    "defect_iso",
    "defect_data",
    "defect_confined",
    "defect_separable",
    "defect_merge",
    "defect_entangled",
    "defect_big",
    "headroom",
    "epoch_req_open",
    "epoch_req_empty",
    "epoch_commit_aligned",
    "epoch_commit_unaligned",
    "profile_faster",
    "profile_shrink_bound",
    "profile_slower",
    "profile_regressed",
    "wait_fence",
    "wait_confined",
    "wait_plain",
    "reroute_complete",
    "reset_complete",
    "tier1_isolated",
    "tier1_merge",
    "tier1_entangled",
    "commit_seam",
)


def _make_fsm_event(kind: str, cycle: int) -> SimEvent:
    window = OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0001)
    if kind == "ontime_small":
        return VerdictOntimeEvent(cycle=cycle, component_id=0, delta=(1,), w=0)
    if kind == "ontime_overweight":
        return VerdictOntimeEvent(cycle=cycle, component_id=0, delta=(), w=21)
    if kind == "late":
        return VerdictLateEvent(cycle=cycle, component_id=0, delta=(1,), w=21)
    if kind == "defect_iso":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            slot_phase="ISOLATED",
            slot_id=1,
        )
    if kind == "defect_data":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
        )
    if kind == "defect_confined":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="ancilla",
            confined_to_ancilla=True,
        )
    if kind == "defect_separable":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="coupler",
            separable=True,
        )
    if kind == "defect_merge":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            slot_phase="MERGE_COMMITTED",
            slot_id=2,
        )
    if kind == "defect_entangled":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            slot_phase="ENTANGLED",
            slot_id=2,
        )
    if kind == "defect_big":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1, 2, 3, 4),
            fault_class="data",
        )
    if kind == "headroom":
        return HeadroomExhaustedEvent(cycle=cycle, component_id=0)
    if kind == "epoch_req_open":
        return EpochRequestEvent(
            cycle=cycle,
            component_id=0,
            epoch_id=1,
            open_windows=(window,),
        )
    if kind == "epoch_req_empty":
        return EpochRequestEvent(cycle=cycle, component_id=0, epoch_id=2)
    if kind == "epoch_commit_aligned":
        aligned_cycle = cycle - (cycle % 9)
        return EpochCommitEvent(
            cycle=aligned_cycle,
            component_id=0,
            epoch_id=1,
            tier2_debit=0.0001,
            timed_out_windows=(window,),
        )
    if kind == "epoch_commit_unaligned":
        unaligned_cycle = cycle - (cycle % 9) + 1
        return EpochCommitEvent(
            cycle=unaligned_cycle,
            component_id=0,
            epoch_id=1,
            tier2_debit=0.0001,
            timed_out_windows=(window,),
        )
    if kind == "profile_faster":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:faster1",
            new_D_buf_cyc=12,
            oldest_open_window_depth=10,
        )
    if kind == "profile_shrink_bound":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:faster2",
            new_D_buf_cyc=8,
            oldest_open_window_depth=10,
        )
    if kind == "profile_slower":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=False,
            new_profile_hash="sha256:slower",
            new_D_buf_cyc=12,
        )
    if kind == "profile_regressed":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:regressed",
            new_D_buf_cyc=12,
            latency_regressed=True,
        )
    if kind == "wait_fence":
        return WaitTimeoutEvent(
            cycle=cycle,
            component_id=0,
            reason="fence_deadline",
            confined=False,
        )
    if kind == "wait_confined":
        return WaitTimeoutEvent(
            cycle=cycle,
            component_id=0,
            reason="link_wait",
            confined=True,
        )
    if kind == "wait_plain":
        return WaitTimeoutEvent(
            cycle=cycle,
            component_id=0,
            reason="link_wait",
            confined=False,
        )
    if kind == "reroute_complete":
        return RerouteCompleteEvent(cycle=cycle, component_id=0)
    if kind == "reset_complete":
        return ResetCompleteEvent(cycle=cycle, component_id=0)
    if kind == "tier1_isolated":
        return Tier1DiscardEvent(cycle=cycle, component_id=0, slot_id=3, phase="ISOLATED")
    if kind == "tier1_merge":
        return Tier1DiscardEvent(
            cycle=cycle,
            component_id=0,
            slot_id=3,
            phase="MERGE_COMMITTED",
        )
    if kind == "tier1_entangled":
        return Tier1DiscardEvent(cycle=cycle, component_id=0, slot_id=3, phase="ENTANGLED")
    if kind == "commit_seam":
        return CommitSeamEvent(cycle=cycle, seam_d=9)
    raise ValueError(f"Unknown FSM test event kind: {kind}")


@settings(max_examples=100, deadline=None)
@given(
    kinds=st.lists(st.sampled_from(_FSM_EVENT_KINDS), min_size=100, max_size=150),
    start_cycle=st.integers(min_value=0, max_value=50),
)
def test_m5a_fsm_guard_invariants_hypothesis(
    kinds: list[str],
    start_cycle: int,
) -> None:
    module = _golden_module()
    ctx = _golden_context(module)
    state = _initial_state(module)
    cycle = start_cycle
    for kind in kinds:
        cycle += 1
        event = _make_fsm_event(kind, cycle)
        previous = state
        result = transition(previous, event, ctx)
        new_state = result.state
        assert new_state.component_id == 0
        assert math.isfinite(new_state.eps_remaining)
        assert 0.0 <= new_state.eps_remaining <= previous.eps_remaining + 1e-15
        assert new_state.d_buf_effective <= previous.d_buf_effective
        if kind in ("wait_fence", "wait_confined", "wait_plain"):
            assert new_state.eps_remaining == previous.eps_remaining
        for violation in result.guard_violations:
            assert violation.code in (
                ErrorCode.SIM_TIER1_AFTER_COMMIT,
                ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
            )

        if previous.state == "ABORTED":
            assert new_state == previous
            assert result.incidents == ()
            assert result.guard_violations == ()
            assert result.effects == ("ABORTED_TERMINAL",)
            continue

        if previous.state == "REROUTING" and kind != "reroute_complete":
            assert new_state == previous
            assert result.queued_events == (event,)
            continue
        if previous.state == "RESETTING" and kind != "reset_complete":
            assert new_state == previous
            assert result.queued_events == (event,)
            continue

        if kind in ("tier1_merge", "tier1_entangled") and previous.state in (
            "RUNNING",
            "DEGRADED",
            "FENCED",
        ):
            assert len(result.guard_violations) == 1
            assert result.guard_violations[0].code is ErrorCode.SIM_TIER1_AFTER_COMMIT
            assert new_state == previous
            continue

        if kind in ("defect_merge", "defect_entangled") and previous.state in (
            "RUNNING",
            "DEGRADED",
            "FENCED",
        ):
            assert new_state.state == "ABORTED"
            assert result.incidents
            assert result.incidents[-1].tier == 4
            assert result.incidents[-1].kind == "TIER4_COMMITTED_SLOT_DEFECT"
            state = new_state
            continue

        if kind in ("profile_slower", "profile_regressed") and previous.state in (
            "RUNNING",
            "DEGRADED",
            "FENCED",
        ):
            assert new_state.state == "ABORTED"
            assert result.incidents
            assert result.incidents[-1].tier == 4
            assert result.incidents[-1].kind == "PROFILE_MISMATCH_SLOWER"

        if kind in ("profile_faster", "profile_shrink_bound"):
            assert isinstance(event, ProfileMismatchEvent)
            if new_state.state != "ABORTED":
                assert new_state.d_buf_effective >= 10
                assert new_state.d_buf_effective >= event.new_D_buf_cyc

        if kind == "epoch_commit_unaligned" and previous.state == "FENCED":
            assert len(result.guard_violations) == 1
            assert result.guard_violations[0].code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED
            assert new_state == previous
            assert result.incidents == ()
        if kind == "epoch_commit_aligned" and previous.state == "FENCED":
            assert result.guard_violations == ()
            assert len(result.incidents) == 1
            if new_state.state == "ABORTED":
                assert result.incidents[0].tier == 4
                assert result.incidents[0].kind == "HEADROOM_EXHAUSTED"
            else:
                assert result.incidents[0].tier == 2
                assert result.incidents[0].kind == "EPOCH_DRAIN_TIMEOUT"
        state = new_state


@settings(max_examples=100, deadline=None)
@given(
    seam_d=st.integers(min_value=1, max_value=15),
    arrival_cycle=st.integers(min_value=0, max_value=50),
    age_cyc=st.integers(min_value=0, max_value=100),
    min_remaining_ttl=st.integers(min_value=0, max_value=30),
    extra_pairs=st.integers(min_value=0, max_value=5),
)
def test_m5a_full_batch_guard_starvation_property_determinism(
    seam_d: int,
    arrival_cycle: int,
    age_cyc: int,
    min_remaining_ttl: int,
    extra_pairs: int,
) -> None:
    module = _golden_module()
    manager = BufferManager(module.policy, module.profile.tau_se_ns)
    required_batch = seam_d * (2 * seam_d - 1)
    commit_cycle = arrival_cycle + age_cyc
    t_expire_cyc = age_cyc + min_remaining_ttl
    for slot_id in range(required_batch + extra_pairs):
        _inject_slot(
            manager,
            slot_id,
            arrival_cycle=arrival_cycle,
            t_expire_cyc=t_expire_cyc,
            t_cross_cyc=t_expire_cyc,
        )
    result = try_commit_full_batch(manager, seam_d, commit_cycle)
    assert result.min_remaining_ttl_cyc == min_remaining_ttl
    if min_remaining_ttl < seam_d:
        assert result.committed is False
        assert result.reason == "ttl_guard"
        assert result.slot_ids == ()
        assert result.merge is None
        assert manager.active_merges == []
        assert manager.merges_committed == 0
        return
    assert result.committed is True
    assert result.reason == "committed"
    assert len(result.slot_ids) == required_batch
    merge = result.merge
    assert merge is not None
    assert merge.end_cycle == commit_cycle + seam_d
    assert merge.safe_expiry_cycle >= merge.end_cycle
    assert manager.merges_committed == 1
    for check_cycle in range(commit_cycle, merge.end_cycle):
        active = check_active_merges(manager, check_cycle)
        assert active == (merge,)
    assert check_active_merges(manager, merge.end_cycle) == ()


@settings(max_examples=100, deadline=None)
@given(
    admitted_d=st.integers(min_value=1, max_value=12),
    d_buf_cyc=st.integers(min_value=1, max_value=20),
    request_cycle=st.integers(min_value=0, max_value=30),
    window_specs=st.lists(
        st.tuples(
            st.integers(min_value=1, max_value=10),
            st.integers(min_value=1, max_value=20),
            st.floats(
                min_value=0.0,
                max_value=0.005,
                allow_nan=False,
                allow_infinity=False,
            ),
        ),
        max_size=4,
        unique_by=lambda item: item[0],
    ),
    retire_early=st.booleans(),
    retire_delay=st.integers(min_value=0, max_value=25),
)
def test_m5a_epoch_fence_no_midwindow_commit_property_determinism(
    admitted_d: int,
    d_buf_cyc: int,
    request_cycle: int,
    window_specs: list[tuple[int, int, float]],
    retire_early: bool,
    retire_delay: int,
) -> None:
    windows = tuple(
        OpenWindow(window_id=window_id, issued_depth=depth, d_eps_drop=drop)
        for window_id, depth, drop in window_specs
    )
    fence = EpochFence(admitted_d=admitted_d, D_buf_cyc=d_buf_cyc)
    requested = request_epoch(fence, request_cycle, windows)
    deadline_cycle = request_cycle + d_buf_cyc
    assert requested.state == "DRAINING"
    assert requested.deadline_cycle == deadline_cycle
    retire_at = min(request_cycle + retire_delay, deadline_cycle - 1)
    completed = False
    for cycle in range(request_cycle, deadline_cycle + 1):
        if retire_early and windows and cycle == retire_at and fence.open_windows:
            fence.retire_windows(window.window_id for window in windows)
        if cycle < deadline_cycle and fence.open_windows:
            assert try_complete_epoch(fence, cycle) is None
            continue
        remaining = fence.open_windows
        completion = try_complete_epoch(fence, cycle)
        assert completion is not None
        assert completion.commit_cycle == round_up_to_logical_boundary(cycle, admitted_d)
        assert completion.commit_cycle % admitted_d == 0
        assert completion.commit_cycle >= cycle
        if cycle >= deadline_cycle:
            assert completion.timed_out_windows == remaining
            expected_debit = sum(window.d_eps_drop for window in remaining)
            assert abs(completion.tier2_debit - expected_debit) <= 1e-15
        else:
            assert fence.open_windows == ()
            assert completion.timed_out_windows == ()
            assert completion.tier2_debit == 0.0
        assert fence.epochs_committed == 1
        assert fence.epoch_id == 1
        assert fence.state == "OPEN"
        assert fence.last_commit_cycle == completion.commit_cycle
        completed = True
        break
    assert completed is True


@settings(max_examples=100, deadline=None)
@given(
    current_d_buf=st.integers(min_value=1, max_value=30),
    new_d_buf=st.integers(min_value=0, max_value=35),
    oldest_open_depth=st.integers(min_value=0, max_value=40),
    faster=st.booleans(),
    latency_regressed=st.booleans(),
)
def test_m5a_profile_shrink_no_premature_truncation_property_determinism(
    current_d_buf: int,
    new_d_buf: int,
    oldest_open_depth: int,
    faster: bool,
    latency_regressed: bool,
) -> None:
    ctx = _golden_context()
    assume(oldest_open_depth <= current_d_buf)
    state = replace(_initial_state(), d_buf_effective=current_d_buf)
    event = ProfileMismatchEvent(
        cycle=4,
        component_id=0,
        faster=faster,
        new_profile_hash="sha256:property",
        new_D_buf_cyc=new_d_buf,
        oldest_open_window_depth=oldest_open_depth,
        latency_regressed=latency_regressed,
    )
    result = transition(state, event, ctx)
    if latency_regressed or not faster or new_d_buf <= 0 or new_d_buf >= current_d_buf:
        assert result.state.state == "ABORTED"
        assert len(result.incidents) == 1
        assert result.incidents[0].tier == 4
        assert result.incidents[0].kind == "PROFILE_MISMATCH_SLOWER"
        assert result.state.d_buf_effective == current_d_buf
        return
    assert result.state.state in ("RUNNING", "DEGRADED")
    expected_effective = max(new_d_buf, oldest_open_depth)
    assert result.state.d_buf_effective == expected_effective
    assert result.state.d_buf_effective >= new_d_buf
    assert result.state.d_buf_effective >= oldest_open_depth
    assert result.state.d_buf_effective <= current_d_buf
    assert result.incidents == ()
    assert result.guard_violations == ()


def test_m5a_sim_ast_import_isolation_and_no_stubs() -> None:
    expected_files = {
        "__init__.py",
        "buffer.py",
        "fence.py",
        "fsm.py",
        "scheduler.py",
        "simulator.py",
        "types.py",
        "zenodo_replay.py",
    }
    py_files = sorted(SIM_DIR.glob("*.py"))
    assert {path.name for path in py_files} == expected_files
    allowed_internal_prefixes = ("qt_ltc.core", "qt_ltc.verifier", "qt_ltc.sim")
    forbidden_external = {
        "llvmlite",
        "stim",
        "pymatching",
        "numpy",
        "scipy",
    }
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        assert "\r" not in source, f"CRLF line ending in {py_file.name}"
        assert "TODO" not in source, f"TODO placeholder in {py_file.name}"
        assert "FIXME" not in source, f"FIXME placeholder in {py_file.name}"
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Pass), f"pass stub in {py_file.name}"
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and node.value.value is Ellipsis
            ):
                raise AssertionError(f"ellipsis stub in {py_file.name}")
            if isinstance(node, ast.Name):
                assert node.id != "NotImplementedError", f"NotImplementedError in {py_file.name}"
            if isinstance(node, ast.Attribute):
                assert node.attr != "NotImplementedError", (
                    f"NotImplementedError attribute in {py_file.name}"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported = alias.name
                    top = imported.split(".", 1)[0]
                    assert top not in forbidden_external, (
                        f"{py_file.name} imports forbidden external module {imported}"
                    )
                    if top == "qt_ltc":
                        assert imported.startswith(allowed_internal_prefixes), (
                            f"{py_file.name} imports forbidden internal module {imported}"
                        )
                    else:
                        assert top == "__future__" or top in sys.stdlib_module_names, (
                            f"{py_file.name} imports non-stdlib external module {imported}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                imported_from = node.module
                top = imported_from.split(".", 1)[0]
                assert top not in forbidden_external, (
                    f"{py_file.name} imports from forbidden external module {imported_from}"
                )
                if top == "qt_ltc":
                    assert imported_from.startswith(allowed_internal_prefixes), (
                        f"{py_file.name} imports from forbidden internal module {imported_from}"
                    )
                else:
                    assert top == "__future__" or top in sys.stdlib_module_names, (
                        f"{py_file.name} imports from non-stdlib module {imported_from}"
                    )


_ISOLATION_SUBPROCESS_SCRIPT = """
import sys
from pathlib import Path

import qt_ltc.sim

FORBIDDEN = (
    "llvmlite",
    "qt_ltc.qir",
    "stim",
    "pymatching",
    "qt_ltc.physics",
    "qt_ltc.admission",
)


def assert_clean(phase: str) -> None:
    loaded = [name for name in FORBIDDEN if name in sys.modules]
    if loaded:
        raise AssertionError(f"{phase}: forbidden modules loaded: {loaded}")


assert_clean("after_import")
mlir_text = Path("tests/fixtures/valid/distributed_t_gadget_tail.mlir").read_text(encoding="utf-8")
witness_text = Path("tests/fixtures/valid/distributed_t_gadget_tail.witness.json").read_text(
    encoding="utf-8"
)
result = qt_ltc.sim.simulate(mlir_text, witness_text)
assert_clean("after_simulate")
assert result.total_cycles == 72
assert result.verdict == "PASS"
sys.stdout.write("SIM_IMPORT_ISOLATION_OK")
"""


def test_m5a_fresh_import_does_not_load_qir_or_llvmlite() -> None:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run(
        [sys.executable, "-c", _ISOLATION_SUBPROCESS_SCRIPT],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "SIM_IMPORT_ISOLATION_OK"


_DETERMINISM_SUBPROCESS_SCRIPT = """
import json
import sys
from pathlib import Path

import qt_ltc.sim

mlir_text = Path("tests/fixtures/valid/distributed_t_gadget_tail.mlir").read_text(encoding="utf-8")
witness_text = Path("tests/fixtures/valid/distributed_t_gadget_tail.witness.json").read_text(
    encoding="utf-8"
)
result = qt_ltc.sim.simulate(
    mlir_text,
    witness_text,
    stress_events=[
        (
            5,
            qt_ltc.sim.DefectEvent(
                cycle=5,
                component_id=0,
                delta_new=(1,),
                fault_class="data",
            ),
        ),
        (
            7,
            qt_ltc.sim.ProfileMismatchEvent(
                cycle=7,
                component_id=0,
                faster=True,
                new_profile_hash="sha256:determinism",
                new_D_buf_cyc=12,
            ),
        ),
        (10, qt_ltc.sim.RerouteCompleteEvent(cycle=10, component_id=0)),
        (
            25,
            qt_ltc.sim.EpochRequestEvent(
                cycle=25,
                component_id=0,
                open_windows=(
                    qt_ltc.sim.OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0005),
                ),
            ),
        ),
    ],
)
payload = json.dumps(
    result.to_audit_log(),
    ensure_ascii=False,
    separators=(",", ":"),
    sort_keys=True,
)
sys.stdout.write(payload)
"""


@pytest.mark.determinism
def test_m5a_simulation_determinism_across_pythonhashseed() -> None:
    outputs: list[str] = []
    for seed in ("1", "2"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        env["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(
            [sys.executable, "-c", _DETERMINISM_SUBPROCESS_SCRIPT],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        outputs.append(completed.stdout)
    assert outputs[0] == outputs[1]
    loaded: Any = json.loads(outputs[0])
    validator = _schema_validator()
    validator.validate(loaded)
    assert cast(dict[str, Any], loaded)["verdict"] == "PASS"
    assert cast(dict[str, Any], loaded)["total_cycles"] == 72
    input_obj = cast(dict[str, Any], cast(dict[str, Any], loaded)["input"])
    assert input_obj["branch_policy"] == "worst_case"
    assert input_obj["seam_mode"] == "full_batch"
    assert cast(dict[str, Any], loaded)["guard_violations"] == []
    incidents = cast(list[dict[str, Any]], cast(dict[str, Any], loaded)["incidents"])
    assert len(incidents) == 1
    assert incidents[0]["cycle"] == 45
    assert incidents[0]["tier"] == 2
    assert incidents[0]["kind"] == "EPOCH_DRAIN_TIMEOUT"
    assert incidents[0]["debit"] == pytest.approx(0.0005, abs=1e-15)
