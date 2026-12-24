from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator

from qt_ltc.core import ErrorCode
from qt_ltc.sim import (
    BufferTickEvent,
    CommitSeamEvent,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimEvent,
    Tier1DiscardEvent,
    VerdictLateEvent,
    WaitTimeoutEvent,
    simulate,
)
from qt_ltc.verifier import validate_sim_audit_log_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
AUDIT_SCHEMA_PATH = REPO_ROOT / "schemas" / "sim_audit_log.schema.json"


def _validator() -> Draft202012Validator:
    schema = json.loads(AUDIT_SCHEMA_PATH.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _golden_texts() -> tuple[str, str]:
    return (
        GOLDEN_MLIR.read_text(encoding="utf-8"),
        GOLDEN_WITNESS.read_text(encoding="utf-8"),
    )


def test_m5b_audit_schema_clean_golden_20_seeded_stressed_and_fail_runs() -> None:
    validator = _validator()
    mlir_text, witness_text = _golden_texts()

    # (a) Clean golden run
    clean = simulate(mlir_text, witness_text)
    clean_audit = clean.to_audit_log()
    validator.validate(clean_audit)
    assert validate_sim_audit_log_schema(clean_audit) is None
    assert clean_audit["verdict"] == "PASS"
    assert clean_audit["guard_violations"] == []

    # (b) 20 distinct seeded stressed runs covering Tier 1-4, drops, epoch commits, shrinks, merges
    for seed in range(20):
        rng = random.Random(1000 + seed)
        events: list[tuple[int, SimEvent]] = []
        # Populate heralds including below-discard drops and distillable pairs.
        for _ in range(155):
            events.append((0, HeraldEvent(cycle=0, f0=0.985)))
        for idx in range(6):
            events.append((idx + 1, HeraldEvent(cycle=idx + 1, f0=rng.choice([0.50, 0.94, 1.05]))))
        events.append((2, CommitSeamEvent(cycle=2, seam_d=9, component_id=0)))
        events.append((3, BufferTickEvent(cycle=3)))

        mode = seed % 5
        if mode == 0:
            # Tier-1 isolated rotation + Tier-2 late verdict + faster D_buf shrink
            events.append(
                (
                    10,
                    DefectEvent(
                        cycle=10,
                        component_id=0,
                        delta_new=(1,),
                        fault_class="data",
                        slot_phase="ISOLATED",
                        slot_id=500 + seed,
                    ),
                )
            )
            events.append((15, VerdictLateEvent(cycle=15, component_id=0, delta=(), w=25)))
            events.append(
                (
                    20,
                    ProfileMismatchEvent(
                        cycle=20,
                        component_id=0,
                        faster=True,
                        new_profile_hash=f"sha256:s{seed}",
                        new_D_buf_cyc=11,
                        oldest_open_window_depth=9,
                    ),
                )
            )
        elif mode == 1:
            # Epoch fence with open window timeout (Tier-2) + wait timeouts
            events.append(
                (
                    8,
                    EpochRequestEvent(
                        cycle=8,
                        component_id=0,
                        epoch_id=seed + 1,
                        open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0005),),
                    ),
                )
            )
            events.append(
                (
                    12,
                    WaitTimeoutEvent(
                        cycle=12, component_id=0, reason="fence_deadline", confined=False
                    ),
                )
            )
        elif mode == 2:
            # In-envelope defect reroute + completion
            events.append(
                (12, DefectEvent(cycle=12, component_id=0, delta_new=(1,), fault_class="data"))
            )
            events.append((20, RerouteCompleteEvent(cycle=20, component_id=0)))
        elif mode == 3:
            # Ancilla confined reset + completion
            events.append(
                (
                    14,
                    DefectEvent(
                        cycle=14,
                        component_id=0,
                        delta_new=(1,),
                        fault_class="ancilla",
                        confined_to_ancilla=True,
                    ),
                )
            )
            events.append((20, ResetCompleteEvent(cycle=20, component_id=0)))
        else:
            # Tier-4 abort via out-of-envelope defect
            events.append(
                (
                    25,
                    DefectEvent(
                        cycle=25,
                        component_id=0,
                        delta_new=(1, 2, 3, 4),
                        fault_class="data",
                        cluster_size=4,
                    ),
                )
            )

        res = simulate(mlir_text, witness_text, stress_events=events)
        audit = res.to_audit_log()
        validator.validate(audit)
        assert validate_sim_audit_log_schema(audit) is None
        assert res.guard_violations == ()
        if mode == 4:
            assert audit["verdict"] == "ABORTED"
        else:
            assert audit["verdict"] == "PASS"

    # (c) Intentional guard-violation audit logs: FAIL verdict iff guard_violations non-empty
    guard_cases: list[tuple[ErrorCode, list[tuple[int, SimEvent]]]] = [
        (
            ErrorCode.SIM_TIER1_AFTER_COMMIT,
            [(5, Tier1DiscardEvent(cycle=5, component_id=0, slot_id=1, phase="MERGE_COMMITTED"))],
        ),
        (
            ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
            [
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
        ),
        (
            ErrorCode.SIM_EPOCH_UNAUTHORIZED_COMMIT,
            [
                (
                    5,
                    EpochRequestEvent(
                        cycle=5,
                        component_id=0,
                        epoch_id=7,
                        open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
                    ),
                ),
                (18, EpochCommitEvent(cycle=18, component_id=0, epoch_id=99)),
            ],
        ),
    ]
    for expected_code, evs in guard_cases:
        fail_res = simulate(mlir_text, witness_text, stress_events=evs)
        fail_audit = fail_res.to_audit_log()
        validator.validate(fail_audit)
        assert validate_sim_audit_log_schema(fail_audit) is None
        assert fail_audit["verdict"] == "FAIL"
        gvs = cast(list[dict[str, Any]], fail_audit["guard_violations"])
        assert len(gvs) >= 1
        assert any(gv["code"] == expected_code.value for gv in gvs)

    # (d) Unresolved non-terminal states / undrained queues fail closed with HORIZON_CAP_EXCEEDED
    stuck_cases: list[tuple[str, int | None, int | None, list[tuple[int, SimEvent]]]] = [
        (
            "REROUTING",
            None,
            None,
            [
                (12, DefectEvent(cycle=12, component_id=0, delta_new=(1,), fault_class="data")),
                (
                    13,
                    ProfileMismatchEvent(
                        cycle=13,
                        component_id=0,
                        faster=True,
                        new_profile_hash="sha256:queued",
                        new_D_buf_cyc=12,
                    ),
                ),
            ],
        ),
        (
            "RESETTING",
            None,
            None,
            [
                (
                    14,
                    DefectEvent(
                        cycle=14,
                        component_id=0,
                        delta_new=(1,),
                        fault_class="ancilla",
                        confined_to_ancilla=True,
                    ),
                )
            ],
        ),
        (
            "FENCED",
            7,
            7,
            [
                (
                    5,
                    EpochRequestEvent(
                        cycle=5,
                        component_id=0,
                        epoch_id=11,
                        open_windows=(),
                    ),
                )
            ],
        ),
    ]
    for expected_state, max_cyc, expected_cycles, stuck_events in stuck_cases:
        stuck_res = simulate(
            mlir_text, witness_text, stress_events=stuck_events, max_cycles=max_cyc
        )
        stuck_audit = stuck_res.to_audit_log()
        validator.validate(stuck_audit)
        assert validate_sim_audit_log_schema(stuck_audit) is None
        assert stuck_res.verdict == "FAIL"
        assert stuck_res.truncated is True
        assert stuck_res.horizon_cap_exceeded is not None
        assert stuck_res.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
        assert any(rec.effect.startswith("HORIZON_CAP_EXCEEDED:") for rec in stuck_res.effects)
        assert stuck_audit["verdict"] == "FAIL"
        if expected_cycles is not None:
            assert stuck_res.total_cycles == expected_cycles
        else:
            assert stuck_res.total_cycles > 72
        assert stuck_res.guard_violations == ()
        assert stuck_res.final_component_states[0].state == expected_state
