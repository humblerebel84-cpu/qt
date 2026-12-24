from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from conftest import SIM_PROPERTY_SETTINGS
from hypothesis import given
from hypothesis import strategies as st

from qt_ltc.core import ErrorCode, parse_mlir
from qt_ltc.core.model import MlirBlock, MlirFunc, MlirOp, MlirRegion
from qt_ltc.sim import (
    BufferTickEvent,
    CommitSeamEvent,
    DefectEvent,
    EpochRequestEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimConfig,
    SimEvent,
    Tier1DiscardEvent,
    VerdictLateEvent,
    WaitTimeoutEvent,
    simulate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"

CYCLE_HAZARD = 1.9e-7
PLANNED_OP_ERRORS = 6.161e-5
EPS_WC = 6.40e-3
EPS_SLACK = 3.60e-3

_TEXT_CACHE: tuple[str, str] | None = None


def _golden_texts() -> tuple[str, str]:
    global _TEXT_CACHE
    if _TEXT_CACHE is None:
        _TEXT_CACHE = (
            GOLDEN_MLIR.read_text(encoding="utf-8"),
            GOLDEN_WITNESS.read_text(encoding="utf-8"),
        )
    return _TEXT_CACHE


# ---------------------------------------------------------------------------
# 5 End-to-End Safety Properties
# ---------------------------------------------------------------------------


@SIM_PROPERTY_SETTINGS
@given(
    fault_cycles=st.lists(
        st.integers(min_value=0, max_value=60), min_size=1, max_size=5, unique=True
    ),
    slot_base=st.integers(min_value=0, max_value=500),
    n_heralds=st.integers(min_value=153, max_value=165),
)
def test_m5b_sim_safety_1_no_tier1_after_commit(
    fault_cycles: list[int],
    slot_base: int,
    n_heralds: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    events: list[tuple[int, SimEvent]] = [
        (0, HeraldEvent(cycle=0, f0=0.985, slot_id=slot_base + idx)) for idx in range(n_heralds)
    ]
    events.append((1, CommitSeamEvent(cycle=1, seam_d=9, component_id=0)))
    for offset, cyc in enumerate(fault_cycles):
        events.append(
            (
                cyc,
                DefectEvent(
                    cycle=cyc,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="data",
                    slot_phase="ISOLATED",
                    slot_id=slot_base + n_heralds + offset,
                ),
            )
        )
    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert res.guard_violations == ()
    assert cast(dict[str, Any], res.to_audit_log()["summary"])["tier1_incidents"] == len(
        fault_cycles
    )

    # Probe committed-slot Tier1Discard guard fails closed with zero Tier-1 incidents.
    probe_cyc = fault_cycles[0]
    guard_res = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                probe_cyc,
                Tier1DiscardEvent(
                    cycle=probe_cyc, component_id=0, slot_id=slot_base, phase="MERGE_COMMITTED"
                ),
            )
        ],
    )
    assert guard_res.verdict == "FAIL"
    assert any(gv.code is ErrorCode.SIM_TIER1_AFTER_COMMIT for gv in guard_res.guard_violations)
    assert cast(dict[str, Any], guard_res.to_audit_log()["summary"])["tier1_incidents"] == 0


@SIM_PROPERTY_SETTINGS
@given(
    wait_cycles=st.lists(st.integers(min_value=0, max_value=70), min_size=5, max_size=30),
    late_cycles=st.lists(
        st.integers(min_value=0, max_value=70), min_size=0, max_size=3, unique=True
    ),
    herald_count=st.integers(min_value=10, max_value=60),
)
def test_m5b_sim_safety_2_zero_double_debited_idle_ticks(
    wait_cycles: list[int],
    late_cycles: list[int],
    herald_count: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    events: list[tuple[int, SimEvent]] = []
    for idx in range(herald_count):
        events.append((idx % 30, HeraldEvent(cycle=idx % 30, f0=0.94 if idx % 2 == 0 else 0.985)))
    for cyc in wait_cycles:
        events.append(
            (cyc, WaitTimeoutEvent(cycle=cyc, component_id=0, reason="link_wait", confined=False))
        )
    for cyc in late_cycles:
        events.append((cyc, VerdictLateEvent(cycle=cyc, component_id=0, delta=(), w=21)))

    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert res.eps_remaining_final >= 0.0
    assert res.guard_violations == ()
    assert res.final_component_states[0].n_idle_cyc == len(wait_cycles)

    expected_hazard = (
        PLANNED_OP_ERRORS + 72.0 * CYCLE_HAZARD + sum(inc.debit for inc in res.incidents)
    )
    assert abs(res.accumulated_hazards - expected_hazard) <= 1e-12


@SIM_PROPERTY_SETTINGS
@given(
    req_cycles=st.lists(st.integers(min_value=0, max_value=65), min_size=1, max_size=6),
    with_window=st.booleans(),
    drop_val=st.floats(min_value=0.0, max_value=0.0002, allow_nan=False, allow_infinity=False),
)
def test_m5b_sim_safety_3_zero_midwindow_or_unaligned_awg_commits(
    req_cycles: list[int],
    with_window: bool,
    drop_val: float,
) -> None:
    mlir_text, witness_text = _golden_texts()
    admitted_d = 9
    events: list[tuple[int, SimEvent]] = []
    for idx, cyc in enumerate(sorted(req_cycles)):
        windows = (
            (OpenWindow(window_id=idx + 1, issued_depth=1, d_eps_drop=drop_val),)
            if with_window
            else ()
        )
        events.append(
            (
                cyc,
                EpochRequestEvent(
                    cycle=cyc, component_id=0, epoch_id=idx + 1, open_windows=windows
                ),
            )
        )
    # Mix in filler buffer events so each simulation exceeds ~100 events.
    for cyc in range(60):
        events.append((cyc, BufferTickEvent(cycle=cyc)))

    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert not any(
        gv.code in (ErrorCode.SIM_EPOCH_FENCE_UNALIGNED, ErrorCode.SIM_EPOCH_UNAUTHORIZED_COMMIT)
        for gv in res.guard_violations
    )
    commit_effects = [rec for rec in res.effects if rec.effect.startswith("EPOCH_COMMITTED:")]
    assert len(commit_effects) == res.epochs_committed
    for rec in commit_effects:
        assert rec.cycle % admitted_d == 0


@SIM_PROPERTY_SETTINGS
@given(
    step_depths=st.lists(st.integers(min_value=4, max_value=13), min_size=1, max_size=4),
    oldest_open=st.integers(min_value=1, max_value=12),
)
def test_m5b_sim_safety_4_no_premature_truncation_on_dbuf_shrink(
    step_depths: list[int],
    oldest_open: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    current_eff = 14
    events: list[tuple[int, SimEvent]] = []
    expected_final = current_eff
    for idx, candidate in enumerate(sorted(step_depths, reverse=True)):
        cyc = 5 + idx * 5
        new_d = max(candidate, oldest_open)
        if new_d < current_eff:
            events.append(
                (
                    cyc,
                    ProfileMismatchEvent(
                        cycle=cyc,
                        component_id=0,
                        faster=True,
                        new_profile_hash=f"sha256:fast_{idx}_{new_d}",
                        new_D_buf_cyc=new_d,
                        oldest_open_window_depth=oldest_open,
                    ),
                )
            )
            current_eff = new_d
            expected_final = max(new_d, oldest_open)
    for cyc in range(60):
        events.append((cyc, BufferTickEvent(cycle=cyc)))

    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert res.guard_violations == ()
    assert res.final_component_states[0].d_buf_effective == expected_final
    if events and expected_final < 14:
        assert res.final_component_states[0].d_buf_effective >= oldest_open


@SIM_PROPERTY_SETTINGS
@given(
    direct_f=st.lists(
        st.floats(min_value=0.985, max_value=1.0, allow_nan=False, allow_infinity=False),
        min_size=153,
        max_size=165,
    ),
    extra_f=st.lists(
        st.floats(min_value=0.50, max_value=0.961999, allow_nan=False, allow_infinity=False),
        min_size=10,
        max_size=25,
    ),
    n_ticks=st.integers(min_value=1, max_value=5),
    commit_cycle=st.integers(min_value=6, max_value=45),
)
def test_m5b_sim_safety_5_zero_midmerge_starvation_under_full_batch(
    direct_f: list[float],
    extra_f: list[float],
    n_ticks: int,
    commit_cycle: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    events: list[tuple[int, SimEvent]] = [
        (0, HeraldEvent(cycle=0, f0=fval)) for fval in (*direct_f, *extra_f)
    ]
    for tick_cyc in range(1, n_ticks + 1):
        events.append((tick_cyc, BufferTickEvent(cycle=tick_cyc)))
    events.append((commit_cycle, CommitSeamEvent(cycle=commit_cycle, seam_d=9, component_id=0)))

    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert not any(gv.code is ErrorCode.SIM_SEAM_STARVATION for gv in res.guard_violations)
    assert res.guard_violations == ()
    assert res.buffer_counters["merges_committed"] == 1
    assert res.buffer_counters["pairs_consumed"] == (
        153 + 5 * res.buffer_counters["pairs_distilled"]
    )
    assert res.active_merges_at_end == 0


# ---------------------------------------------------------------------------
# 5 End-to-End Liveness Properties
# ---------------------------------------------------------------------------


@SIM_PROPERTY_SETTINGS
@given(
    branch_policy=st.sampled_from(("worst_case", "seeded")),
    seed=st.integers(min_value=0, max_value=10000),
)
def test_m5b_sim_liveness_1_clean_golden_completion(
    branch_policy: str,
    seed: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    typed_policy = cast(Any, branch_policy)
    res = simulate(mlir_text, witness_text, config=SimConfig(branch_policy=typed_policy, seed=seed))
    assert res.verdict == "PASS"
    assert res.total_cycles == 72
    assert res.final_component_state(0) == "RUNNING"
    assert res.incidents == ()
    assert res.guard_violations == ()
    assert res.eps_remaining_final >= EPS_SLACK


@SIM_PROPERTY_SETTINGS
@given(
    trigger=st.sampled_from(("overflow_defect", "slower_profile")),
    cyc=st.integers(min_value=1, max_value=60),
)
def test_m5b_sim_liveness_2_tier4_abort_sets_aborted_verdict(
    trigger: str,
    cyc: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    if trigger == "overflow_defect":
        ev: SimEvent = DefectEvent(
            cycle=cyc,
            component_id=0,
            delta_new=(1, 2, 3, 4),
            fault_class="data",
            cluster_size=4,
        )
    else:
        ev = ProfileMismatchEvent(
            cycle=cyc,
            component_id=0,
            faster=False,
            new_profile_hash="sha256:slower",
            new_D_buf_cyc=16,
        )
    res = simulate(mlir_text, witness_text, stress_events=[(cyc, ev)])
    assert res.verdict == "ABORTED"
    assert res.guard_violations == ()
    assert res.final_component_state(0) == "ABORTED"
    audit = res.to_audit_log()
    assert cast(dict[str, Any], audit["summary"])["tier4_incidents"] >= 1


@SIM_PROPERTY_SETTINGS
@given(
    cyc=st.integers(min_value=0, max_value=65),
    w=st.integers(min_value=21, max_value=40),
)
def test_m5b_sim_liveness_3_tier2_late_verdict_debit(cyc: int, w: int) -> None:
    mlir_text, witness_text = _golden_texts()
    res = simulate(
        mlir_text,
        witness_text,
        stress_events=[(cyc, VerdictLateEvent(cycle=cyc, component_id=0, delta=(), w=w))],
    )
    assert res.verdict == "PASS"
    assert res.guard_violations == ()
    audit = res.to_audit_log()
    assert cast(dict[str, Any], audit["summary"])["tier2_incidents"] >= 1
    assert len(res.incidents) == 1
    assert res.incidents[0].kind == "LATE_VERDICT_FALLBACK"
    assert abs(res.incidents[0].debit - 1.1e-5) <= 1e-15


@SIM_PROPERTY_SETTINGS
@given(
    req_cyc=st.integers(min_value=0, max_value=40),
    window_drop=st.floats(min_value=0.0, max_value=0.0005, allow_nan=False, allow_infinity=False),
)
def test_m5b_sim_liveness_4_epoch_commit_exact_boundary_and_no_phantom_commit(
    req_cyc: int,
    window_drop: float,
) -> None:
    mlir_text, witness_text = _golden_texts()
    admitted_d = 9
    d_buf_cyc = 14
    expected_commit = ((req_cyc + d_buf_cyc + admitted_d - 1) // admitted_d) * admitted_d
    req = (
        req_cyc,
        EpochRequestEvent(
            cycle=req_cyc,
            component_id=0,
            epoch_id=3,
            open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=window_drop),),
        ),
    )

    full = simulate(mlir_text, witness_text, stress_events=[req])
    assert full.verdict == "PASS"
    assert full.epochs_committed == 1
    assert (expected_commit, "EPOCH_COMMITTED:3") in [(r.cycle, r.effect) for r in full.effects]

    trunc = simulate(mlir_text, witness_text, stress_events=[req], max_cycles=expected_commit)
    assert trunc.verdict == "FAIL"
    assert trunc.epochs_committed == 0
    assert not any(r.effect.startswith("EPOCH_COMMITTED:") for r in trunc.effects)


@SIM_PROPERTY_SETTINGS
@given(
    n_direct=st.integers(min_value=153, max_value=175),
    commit_cyc=st.integers(min_value=1, max_value=40),
)
def test_m5b_sim_liveness_5_full_batch_seam_merge_completion(
    n_direct: int,
    commit_cyc: int,
) -> None:
    mlir_text, witness_text = _golden_texts()
    events: list[tuple[int, SimEvent]] = [
        (0, HeraldEvent(cycle=0, f0=0.985)) for _ in range(n_direct)
    ]
    events.append((commit_cyc, CommitSeamEvent(cycle=commit_cyc, seam_d=9, component_id=0)))

    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert res.guard_violations == ()
    assert res.buffer_counters["merges_committed"] == 1
    assert res.buffer_counters["pairs_consumed"] == (
        153 + 5 * res.buffer_counters["pairs_distilled"]
    )
    assert res.active_merges_at_end == 0
    assert (commit_cyc, "SEAM_BATCH_COMMITTED") in [(r.cycle, r.effect) for r in res.effects]


@SIM_PROPERTY_SETTINGS
@given(
    reroute_start=st.integers(min_value=2, max_value=8),
    reroute_len=st.integers(min_value=8, max_value=15),
    epoch_id=st.integers(min_value=1, max_value=500),
)
def test_m5b_sim_liveness_6_rerouting_queue_drains_strictly_fifo(
    reroute_start: int,
    reroute_len: int,
    epoch_id: int,
) -> None:
    """Verify _SimRuntime FIFO queue ordering across heterogeneous events queued during REROUTING."""
    mlir_text, witness_text = _golden_texts()
    done_cycle = reroute_start + reroute_len
    events: list[tuple[int, SimEvent]] = [(0, HeraldEvent(cycle=0, f0=0.985)) for _ in range(155)]
    events.extend(
        [
            (
                reroute_start,
                DefectEvent(
                    cycle=reroute_start,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="data",
                ),
            ),
            (
                reroute_start + 1,
                ProfileMismatchEvent(
                    cycle=reroute_start + 1,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:fifo12",
                    new_D_buf_cyc=12,
                ),
            ),
            (
                reroute_start + 2,
                CommitSeamEvent(cycle=reroute_start + 2, seam_d=9, component_id=0),
            ),
            (
                reroute_start + 3,
                ProfileMismatchEvent(
                    cycle=reroute_start + 3,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:fifo10",
                    new_D_buf_cyc=10,
                ),
            ),
            (
                reroute_start + 4,
                EpochRequestEvent(
                    cycle=reroute_start + 4,
                    component_id=0,
                    epoch_id=epoch_id,
                    open_windows=(),
                ),
            ),
            (done_cycle, RerouteCompleteEvent(cycle=done_cycle, component_id=0)),
        ]
    )

    res = simulate(mlir_text, witness_text, stress_events=events)
    assert res.verdict == "PASS"
    assert res.guard_violations == ()
    assert res.buffer_counters["merges_committed"] == 1
    assert res.buffer_counters["pairs_consumed"] == 153
    assert res.final_component_states[0].d_buf_effective == 10

    effs = [rec.effect for rec in res.effects]
    expected_subseq = [
        "DBUF_MONOTONIC_SHRINK:14->12",
        "SEAM_COMMIT_ISSUED",
        "SEAM_BATCH_COMMITTED",
        "DBUF_MONOTONIC_SHRINK:12->10",
        f"EPOCH_FENCE_STARTED:{epoch_id}",
        f"EPOCH_COMMITTED:{epoch_id}",
    ]
    start_idx = effs.index("RELOCATE_CLEAN_APPLIED")
    post_reroute = effs[start_idx + 1 :]
    cursor = 0
    for marker in expected_subseq:
        found = post_reroute.index(marker, cursor)
        cursor = found + 1


def test_m5b_sim_unresolved_state_fails_closed() -> None:
    """Stuck REROUTING/RESETTING/FENCED or undrained queues must FAIL instead of PASS."""
    mlir_text, witness_text = _golden_texts()

    stuck_reroute = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (10, DefectEvent(cycle=10, component_id=0, delta_new=(1,), fault_class="data")),
            (
                11,
                ProfileMismatchEvent(
                    cycle=11,
                    component_id=0,
                    faster=True,
                    new_profile_hash="sha256:stuck",
                    new_D_buf_cyc=12,
                ),
            ),
        ],
    )
    assert stuck_reroute.verdict == "FAIL"
    assert stuck_reroute.truncated is True
    assert stuck_reroute.horizon_cap_exceeded is not None
    assert stuck_reroute.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
    assert stuck_reroute.total_cycles > 72
    assert stuck_reroute.final_component_states[0].state == "REROUTING"
    assert stuck_reroute.final_component_states[0].d_buf_effective == 14

    stuck_reset = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                10,
                DefectEvent(
                    cycle=10,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="ancilla",
                    confined_to_ancilla=True,
                ),
            )
        ],
    )
    assert stuck_reset.verdict == "FAIL"
    assert stuck_reset.truncated is True
    assert stuck_reset.horizon_cap_exceeded is not None
    assert stuck_reset.horizon_cap_exceeded["reason"] == "HORIZON_CAP_EXCEEDED"
    assert stuck_reset.total_cycles > 72
    assert stuck_reset.final_component_states[0].state == "RESETTING"

    # Under ADR-017, stress events scheduled strictly after program retirement (cycle 80 > 72)
    # do NOT extend execution cleanly past program retirement.
    post_retire_event = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (80, DefectEvent(cycle=80, component_id=0, delta_new=(1,), fault_class="data"))
        ],
    )
    assert post_retire_event.verdict == "PASS"
    assert post_retire_event.truncated is False
    assert post_retire_event.total_cycles == 72
    assert post_retire_event.final_component_states[0].state == "RUNNING"

    # A defect arriving during a live cycle (cycle 70 < 72) without completion hits hard cap and FAILS.
    late_stuck_reroute = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (70, DefectEvent(cycle=70, component_id=0, delta_new=(1,), fault_class="data"))
        ],
    )
    assert late_stuck_reroute.verdict == "FAIL"
    assert late_stuck_reroute.truncated is True
    assert late_stuck_reroute.horizon_cap_exceeded is not None
    assert late_stuck_reroute.total_cycles > 72
    assert late_stuck_reroute.final_component_states[0].state == "REROUTING"

    completed_reset = simulate(
        mlir_text,
        witness_text,
        stress_events=[
            (
                10,
                DefectEvent(
                    cycle=10,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="ancilla",
                    confined_to_ancilla=True,
                ),
            ),
            (18, ResetCompleteEvent(cycle=18, component_id=0)),
        ],
    )
    assert completed_reset.verdict == "PASS"
    assert completed_reset.total_cycles == 72
    assert completed_reset.final_component_states[0].state in ("RUNNING", "DEGRADED")


def _unused_import_guard() -> tuple[Any, ...]:
    # Reference module/block AST helpers cleanly if extended later.
    base = parse_mlir(_golden_texts()[0])
    assert isinstance(base.functions[0], MlirFunc)
    assert isinstance(base.functions[0].body, MlirRegion)
    assert isinstance(base.functions[0].body.blocks[0], MlirBlock)
    assert isinstance(base.functions[0].body.blocks[0].ops[0], MlirOp)
    mod2 = replace(base, functions=base.functions)
    return (RerouteCompleteEvent, mod2)
