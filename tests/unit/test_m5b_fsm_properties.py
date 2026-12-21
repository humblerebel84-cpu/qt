from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, cast

from conftest import FSM_PROPERTY_SETTINGS
from hypothesis import given
from hypothesis import strategies as st

from qt_ltc.core import ErrorCode, parse_mlir
from qt_ltc.core.model import MlirModule
from qt_ltc.sim import (
    CommitSeamEvent,
    ComponentState,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimEvent,
    SlotPhase,
    Tier1DiscardEvent,
    TransitionContext,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
    compute_n_idle_max_cyc,
    eps_reroute_hazard,
    round_up_to_logical_boundary,
    transition,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_MLIR = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"

_MODULE: MlirModule | None = None


def _golden_module() -> MlirModule:
    global _MODULE
    if _MODULE is None:
        _MODULE = parse_mlir(GOLDEN_MLIR.read_text(encoding="utf-8"))
    return _MODULE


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


def _initial_state(
    *, eps_remaining: float | None = None, eps_suffix: float = 1.0e-5
) -> ComponentState:
    module = _golden_module()
    template = next(e for e in module.template_lut if e.id == module.resid_tmpl_id)
    return ComponentState(
        component_id=0,
        state="RUNNING",
        eps_remaining=module.budget.eps_max if eps_remaining is None else eps_remaining,
        delta=(),
        residual_delta=(),
        active_template_id=template.id,
        d_eff=template.d_eff,
        p_cyc=template.p_cyc,
        w_cut=template.w_cut,
        t_dec_ns=template.t_dec_ns,
        eps_suffix=eps_suffix,
        n_idle_cyc=0,
        d_buf_effective=module.admitted.D_buf_cyc,
        pending_delta=None,
    )


def event_strategy_for(
    data: st.DataObject,
    state: ComponentState,
    cycle: int,
    ctx: TransitionContext,
) -> SimEvent:
    """Draw a weighted state-aware SimEvent keeping multi-step traces expressive."""
    admitted_d = ctx.admitted.admitted_d
    if state.state == "ABORTED":
        choice = data.draw(
            st.sampled_from(
                (
                    "ontime",
                    "late",
                    "defect_env",
                    "epoch_req",
                    "epoch_commit",
                    "profile_fast",
                    "profile_slow",
                    "wait",
                    "reroute_done",
                    "reset_done",
                    "tier1_iso",
                )
            )
        )
    elif state.state == "FENCED":
        choice = data.draw(
            st.sampled_from(
                (
                    "ontime",
                    "ontime",
                    "ontime",
                    "wait_fence",
                    "wait_fence",
                    "defect_env",
                    "commit_seam",
                    "epoch_commit_aligned",
                    "epoch_commit_aligned",
                    "profile_fast",
                )
            )
        )
    elif state.state == "REROUTING":
        choice = data.draw(
            st.sampled_from(
                (
                    "reroute_done",
                    "reroute_done",
                    "reroute_done",
                    "ontime",
                    "defect_env",
                    "profile_fast",
                )
            )
        )
    elif state.state == "RESETTING":
        choice = data.draw(
            st.sampled_from(
                (
                    "reset_done",
                    "reset_done",
                    "reset_done",
                    "ontime",
                    "wait",
                    "defect_env",
                )
            )
        )
    else:
        choice = data.draw(
            st.sampled_from(
                (
                    "ontime",
                    "ontime",
                    "ontime",
                    "ontime",
                    "ontime",
                    "wait",
                    "wait",
                    "tier1_iso",
                    "late",
                    "defect_env",
                    "defect_confined",
                    "epoch_req",
                    "profile_fast",
                )
            )
        )

    if choice == "ontime":
        return VerdictOntimeEvent(cycle=cycle, component_id=0, delta=state.delta, w=0)
    if choice == "late":
        return VerdictLateEvent(cycle=cycle, component_id=0, delta=state.delta, w=state.w_cut + 1)
    if choice == "wait":
        return WaitTimeoutEvent(cycle=cycle, component_id=0, reason="link_wait", confined=False)
    if choice == "wait_fence":
        return WaitTimeoutEvent(
            cycle=cycle, component_id=0, reason="fence_deadline", confined=False
        )
    if choice == "defect_env":
        q = data.draw(st.integers(min_value=1, max_value=3))
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(q,),
            fault_class=data.draw(st.sampled_from(("ancilla", "coupler", "data"))),
            cluster_size=1,
        )
    if choice == "defect_confined":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="ancilla",
            confined_to_ancilla=True,
        )
    if choice == "tier1_iso":
        return DefectEvent(
            cycle=cycle,
            component_id=0,
            delta_new=(1,),
            fault_class="data",
            slot_phase="ISOLATED",
            slot_id=data.draw(st.integers(min_value=0, max_value=10)),
        )
    if choice == "epoch_req":
        return EpochRequestEvent(
            cycle=cycle,
            component_id=0,
            epoch_id=1,
            open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0),),
        )
    if choice == "epoch_commit_aligned":
        aligned_cyc = round_up_to_logical_boundary(cycle, admitted_d)
        return EpochCommitEvent(cycle=aligned_cyc, component_id=0, epoch_id=1, tier2_debit=0.0)
    if choice == "epoch_commit":
        return EpochCommitEvent(cycle=cycle, component_id=0, epoch_id=1, tier2_debit=0.0)
    if choice == "commit_seam":
        return CommitSeamEvent(cycle=cycle, seam_d=ctx.admitted.admitted_d, component_id=0)
    if choice == "profile_fast":
        new_d = max(1, state.d_buf_effective - 1)
        if new_d >= state.d_buf_effective:
            return VerdictOntimeEvent(cycle=cycle, component_id=0, delta=state.delta, w=0)
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=True,
            new_profile_hash=f"sha256:fast_{cycle}",
            new_D_buf_cyc=new_d,
            oldest_open_window_depth=data.draw(
                st.integers(min_value=0, max_value=state.d_buf_effective)
            ),
        )
    if choice == "profile_slow":
        return ProfileMismatchEvent(
            cycle=cycle,
            component_id=0,
            faster=False,
            new_profile_hash="sha256:slow",
            new_D_buf_cyc=state.d_buf_effective + 1,
        )
    if choice == "reroute_done":
        return RerouteCompleteEvent(cycle=cycle, component_id=0)
    return ResetCompleteEvent(cycle=cycle, component_id=0)


# ---------------------------------------------------------------------------
# 5 Safety Properties
# ---------------------------------------------------------------------------


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_safety_1_no_tier1_after_commit(data: st.DataObject) -> None:
    ctx = _golden_context()
    state = _initial_state()
    committed_phases: tuple[SlotPhase, ...] = ("MERGE_COMMITTED", "ENTANGLED")
    for step in range(100):
        probe_phase = data.draw(st.sampled_from(("ISOLATED", *committed_phases)))
        use_committed_defect = (
            state.state in ("RUNNING", "DEGRADED") and data.draw(st.integers(0, 9)) == 0
        )
        if use_committed_defect:
            phase = data.draw(st.sampled_from(committed_phases))
            res = transition(
                state,
                DefectEvent(
                    cycle=step,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="data",
                    slot_phase=phase,
                    slot_id=step,
                ),
                ctx,
            )
            assert "ROTATE_PHYSICAL_SLOT" not in res.effects
            assert all(inc.tier != 1 for inc in res.incidents)
            assert res.state.state == "ABORTED"
            state = res.state
        else:
            event = event_strategy_for(data, state, step, ctx)
            res = transition(state, event, ctx)
            if not (isinstance(event, DefectEvent) and event.slot_phase == "ISOLATED"):
                assert "ROTATE_PHYSICAL_SLOT" not in res.effects
            state = res.state
        if probe_phase in committed_phases and state.state in ("RUNNING", "DEGRADED", "FENCED"):
            guard_res = transition(
                state,
                Tier1DiscardEvent(cycle=step, component_id=0, slot_id=step, phase=probe_phase),
                ctx,
            )
            assert guard_res.state == state
            assert guard_res.incidents == ()
            assert not any(e.startswith("ROTATE") for e in guard_res.effects)
            assert any(
                gv.code is ErrorCode.SIM_TIER1_AFTER_COMMIT for gv in guard_res.guard_violations
            )


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_safety_2_zero_double_debited_idle_ticks(data: st.DataObject) -> None:
    ctx = _golden_context()
    state = _initial_state()
    cycle_hazard = float(ctx.active_patches) * state.p_cyc
    for step in range(100):
        action = data.draw(st.sampled_from(("ontime", "wait", "wait", "fence_toggle")))
        before_eps = state.eps_remaining
        if action == "wait":
            reason = "fence_deadline" if state.state == "FENCED" else "link_wait"
            res = transition(
                state,
                WaitTimeoutEvent(cycle=step, component_id=0, reason=reason, confined=False),
                ctx,
            )
            if res.state.state != "ABORTED":
                assert res.state.eps_remaining == before_eps
                assert res.state.n_idle_cyc == state.n_idle_cyc + 1
            state = res.state
        elif action == "fence_toggle":
            if state.state in ("RUNNING", "DEGRADED"):
                res = transition(state, EpochRequestEvent(cycle=step, component_id=0), ctx)
            elif state.state == "FENCED":
                aligned = round_up_to_logical_boundary(step, ctx.admitted.admitted_d)
                res = transition(
                    state,
                    EpochCommitEvent(cycle=aligned, component_id=0, epoch_id=0, tier2_debit=0.0),
                    ctx,
                )
            else:
                res = transition(
                    state, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx
                )
            assert res.state.eps_remaining >= 0.0
            state = res.state
        else:
            res = transition(
                state, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx
            )
            if res.state.state != "ABORTED":
                assert abs((before_eps - res.state.eps_remaining) - cycle_hazard) <= 1e-15
            state = res.state
        assert state.eps_remaining >= 0.0


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_safety_3_fenced_dispatch_and_awg_alignment(data: st.DataObject) -> None:
    ctx = _golden_context()
    admitted_d = ctx.admitted.admitted_d
    state = _initial_state()
    for step in range(100):
        if state.state in ("RUNNING", "DEGRADED") and data.draw(st.booleans()):
            state = transition(state, EpochRequestEvent(cycle=step, component_id=0), ctx).state
            assert state.state == "FENCED"
            continue
        event = event_strategy_for(data, state, step, ctx)
        if state.state == "FENCED":
            sub = data.draw(
                st.sampled_from(
                    ("unaligned_commit", "aligned_commit", "queue_defect", "queue_seam", "ontime")
                )
            )
            if sub == "unaligned_commit":
                bad_cyc = step if step % admitted_d != 0 else step + 1
                res = transition(state, EpochCommitEvent(cycle=bad_cyc, component_id=0), ctx)
                assert res.state == state
                assert not any(e.startswith("EPOCH_COMMITTED:") for e in res.effects)
                assert any(
                    gv.code is ErrorCode.SIM_EPOCH_FENCE_UNALIGNED for gv in res.guard_violations
                )
            elif sub == "queue_defect":
                ev = DefectEvent(cycle=step, component_id=0, delta_new=(1,), fault_class="data")
                res = transition(state, ev, ctx)
                assert res.queued_events == (ev,)
                assert res.state == state
            elif sub == "queue_seam":
                ev_seam = CommitSeamEvent(cycle=step, seam_d=admitted_d, component_id=0)
                res = transition(state, ev_seam, ctx)
                assert res.queued_events == (ev_seam,)
                assert res.state == state
            elif sub == "aligned_commit":
                good_cyc = round_up_to_logical_boundary(step, admitted_d)
                res = transition(state, EpochCommitEvent(cycle=good_cyc, component_id=0), ctx)
                assert any(e.startswith("EPOCH_COMMITTED:") for e in res.effects)
                state = res.state
            else:
                res = transition(
                    state,
                    VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0),
                    ctx,
                )
                assert res.queued_events == ()
                assert res.state.state in ("FENCED", "ABORTED")
                state = res.state
        else:
            state = transition(state, event, ctx).state


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_safety_4_monotonic_dbuf_no_premature_truncation(data: st.DataObject) -> None:
    ctx = _golden_context()
    state = _initial_state()
    for step in range(100):
        open_depths = data.draw(
            st.lists(
                st.integers(min_value=0, max_value=state.d_buf_effective),
                min_size=0,
                max_size=4,
            )
        )
        max_open = max(open_depths, default=0)
        new_d = data.draw(st.integers(min_value=1, max_value=state.d_buf_effective))
        regress = new_d >= state.d_buf_effective
        res = transition(
            state,
            ProfileMismatchEvent(
                cycle=step,
                component_id=0,
                faster=not regress,
                new_profile_hash=f"sha256:p{step}",
                new_D_buf_cyc=new_d,
                oldest_open_window_depth=max_open,
            ),
            ctx,
        )
        if regress:
            assert res.state.state == "ABORTED"
            # Continue from fresh active state for remaining steps to probe multiple shrink sequences.
            state = _initial_state()
        else:
            assert res.state.d_buf_effective <= state.d_buf_effective
            assert res.state.d_buf_effective == max(new_d, max_open)
            assert res.state.d_buf_effective >= max_open
            state = res.state


def test_m5b_fsm_safety_4_rejects_increasing_oldest_open_window_depth() -> None:
    ctx = _golden_context()
    state = _initial_state()
    for bad_open_depth in (state.d_buf_effective + 1, state.d_buf_effective + 6, -1):
        res = transition(
            state,
            ProfileMismatchEvent(
                cycle=5,
                component_id=0,
                faster=True,
                new_profile_hash="sha256:nonmono",
                new_D_buf_cyc=max(1, state.d_buf_effective - 2),
                oldest_open_window_depth=bad_open_depth,
            ),
            ctx,
        )
        assert res.state.state == "ABORTED"
        assert res.state.d_buf_effective == state.d_buf_effective
        assert any(inc.kind == "PROFILE_MISMATCH_SLOWER" for inc in res.incidents)


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_safety_5_reserve_enforcement_and_aborted_terminal(data: st.DataObject) -> None:
    ctx = _golden_context()
    cycle_hazard = float(ctx.active_patches) * _initial_state().p_cyc
    # Start near suffix reserve with small positive margin so traces traverse both boundary and ABORTED.
    margin_mult = data.draw(st.integers(min_value=0, max_value=30))
    eps_suffix = 0.005
    state = _initial_state(
        eps_remaining=eps_suffix + float(margin_mult) * cycle_hazard, eps_suffix=eps_suffix
    )
    aborted_snapshot: ComponentState | None = None
    for step in range(100):
        if aborted_snapshot is not None:
            ev = event_strategy_for(data, state, step, ctx)
            res = transition(state, ev, ctx)
            assert res.state == aborted_snapshot
            assert res.incidents == ()
            assert res.guard_violations == ()
            assert res.effects == ("ABORTED_TERMINAL",)
            state = res.state
            continue
        ev = event_strategy_for(data, state, step, ctx)
        res = transition(state, ev, ctx)
        assert res.state.eps_remaining >= 0.0
        for inc in res.incidents:
            assert inc.debit <= state.eps_remaining + 1e-15
        if res.state.state == "ABORTED":
            aborted_snapshot = res.state
        state = res.state


# ---------------------------------------------------------------------------
# 5 Liveness Properties
# ---------------------------------------------------------------------------


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_liveness_1_clean_progress_no_spurious_aborts(data: st.DataObject) -> None:
    ctx = _golden_context()
    cycle_hazard = float(ctx.active_patches) * _initial_state().p_cyc
    eps_suffix = data.draw(
        st.floats(min_value=1.0e-5, max_value=0.002, allow_nan=False, allow_infinity=False)
    )
    start_eps = data.draw(
        st.floats(
            min_value=ctx.admitted.eps_wc + 200 * cycle_hazard,
            max_value=0.01,
            allow_nan=False,
            allow_infinity=False,
        )
    )
    state = _initial_state(eps_remaining=start_eps, eps_suffix=eps_suffix)
    for step in range(100):
        res = transition(state, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx)
        assert res.state.state == "RUNNING"
        assert res.incidents == ()
        assert res.guard_violations == ()
        state = res.state
    assert abs((start_eps - state.eps_remaining) - 100.0 * cycle_hazard) <= 1e-14


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_liveness_2_tier4_triggers_actually_abort(data: st.DataObject) -> None:
    ctx = _golden_context()
    pre_steps = data.draw(st.integers(min_value=1, max_value=20))
    trigger = data.draw(st.sampled_from(("envelope", "slower_profile", "zero_headroom")))
    state = _initial_state()
    for step in range(pre_steps):
        state = transition(
            state, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx
        ).state
        assert state.state != "ABORTED"

    # Pad remainder of 100 steps post-trigger to prove terminal convergence within trace budget.
    if trigger == "envelope":
        t_res = transition(
            state,
            DefectEvent(
                cycle=pre_steps, component_id=0, delta_new=(1, 2, 3, 4), fault_class="data"
            ),
            ctx,
        )
    elif trigger == "slower_profile":
        t_res = transition(
            state,
            ProfileMismatchEvent(
                cycle=pre_steps,
                component_id=0,
                faster=False,
                new_profile_hash="sha256:regress",
                new_D_buf_cyc=state.d_buf_effective + 1,
            ),
            ctx,
        )
    else:
        low = replace(state, eps_remaining=state.eps_suffix)
        t_res = transition(low, WaitTimeoutEvent(cycle=pre_steps, component_id=0), ctx)

    assert t_res.state.state == "ABORTED"
    assert len(t_res.incidents) >= 1
    assert t_res.incidents[0].tier == 4

    cur = t_res.state
    for step in range(pre_steps + 1, 100):
        cur = transition(
            cur, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx
        ).state
        assert cur.state == "ABORTED"


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_liveness_3_tier2_late_or_overweight_debit(data: st.DataObject) -> None:
    ctx = _golden_context()
    state = _initial_state(eps_remaining=0.01, eps_suffix=1.0e-5)
    expected_drop = next(e for e in ctx.templates if e.id == state.active_template_id).d_eps_drop
    assert expected_drop > 0.0
    total_tier2 = 0
    for step in range(100):
        kind = "late" if step == 0 else data.draw(st.sampled_from(("late", "overweight", "ontime")))
        if kind == "ontime":
            res = transition(
                state, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx
            )
        elif kind == "late":
            before = state.eps_remaining
            res = transition(
                state,
                VerdictLateEvent(cycle=step, component_id=0, delta=(), w=state.w_cut),
                ctx,
            )
            if before - expected_drop > state.eps_suffix:
                assert res.state.state == "DEGRADED"
                assert len(res.incidents) == 1
                assert res.incidents[0].tier == 2
                assert abs(res.incidents[0].debit - expected_drop) <= 1e-15
                assert abs((before - res.state.eps_remaining) - expected_drop) <= 1e-15
                total_tier2 += 1
        else:
            before = state.eps_remaining
            res = transition(
                state,
                VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=state.w_cut + 1),
                ctx,
            )
            if before - expected_drop > state.eps_suffix:
                assert res.state.state == "DEGRADED"
                assert len(res.incidents) == 1
                assert res.incidents[0].tier == 2
                assert abs(res.incidents[0].debit - expected_drop) <= 1e-15
                total_tier2 += 1
        state = res.state
    assert total_tier2 >= 1


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_liveness_4_queued_events_drain_fifo_on_exit(data: st.DataObject) -> None:
    """Verify pure transition() queuing + sequential FIFO replay (see M5b sim suite for _SimRuntime FIFO)."""
    ctx = _golden_context()
    state = _initial_state(eps_remaining=0.01, eps_suffix=1.0e-5)
    assert eps_reroute_hazard(ctx) > 0.0
    for round_idx in range(10):
        base_cyc = round_idx * 10
        mode = data.draw(st.sampled_from(("reroute", "fenced")))
        fifo_queue: list[SimEvent] = []
        if mode == "reroute":
            state = transition(
                state,
                DefectEvent(cycle=base_cyc, component_id=0, delta_new=(1,), fault_class="data"),
                ctx,
            ).state
            if state.state != "REROUTING":
                continue
        else:
            state = transition(state, EpochRequestEvent(cycle=base_cyc, component_id=0), ctx).state
            if state.state != "FENCED":
                continue

        num_queued = data.draw(st.integers(min_value=1, max_value=6))
        projected_d = state.d_buf_effective
        for q_idx in range(num_queued):
            sub_cyc = base_cyc + 1 + q_idx
            new_d = max(1, projected_d - 1)
            if mode == "reroute" and data.draw(st.booleans()) and new_d < projected_d:
                projected_d = new_d
                q_ev: SimEvent = ProfileMismatchEvent(
                    cycle=sub_cyc,
                    component_id=0,
                    faster=True,
                    new_profile_hash=f"sha256:q{round_idx}_{q_idx}",
                    new_D_buf_cyc=new_d,
                )
            else:
                q_ev = CommitSeamEvent(
                    cycle=sub_cyc, seam_d=ctx.admitted.admitted_d, component_id=0
                )
            res = transition(state, q_ev, ctx)
            assert res.queued_events == (q_ev,)
            fifo_queue.extend(res.queued_events)

        if mode == "reroute":
            done_res = transition(
                state, RerouteCompleteEvent(cycle=base_cyc + 8, component_id=0), ctx
            )
            state = done_res.state
        else:
            aligned_c = round_up_to_logical_boundary(base_cyc + 8, ctx.admitted.admitted_d)
            done_res = transition(state, EpochCommitEvent(cycle=aligned_c, component_id=0), ctx)
            state = done_res.state
        assert state.state in ("RUNNING", "DEGRADED")

        # Drain FIFO sequentially and verify every queued event applies cleanly in exact order.
        drained_effects: list[str] = []
        for idx, pending in enumerate(fifo_queue):
            d_res = transition(state, replace(pending, cycle=base_cyc + 9 + idx), ctx)
            assert d_res.queued_events == ()
            drained_effects.extend(d_res.effects)
            state = d_res.state
        assert len(drained_effects) == len(fifo_queue)
        assert compute_n_idle_max_cyc(state, ctx) > 0


@FSM_PROPERTY_SETTINGS
@given(data=st.data())
def test_m5b_fsm_liveness_5_isolated_tier1_rotation_preserves_compute(data: st.DataObject) -> None:
    ctx = _golden_context()
    state = _initial_state()
    tier1_count = 0
    for step in range(100):
        do_fault = step == 0 or data.draw(st.booleans())
        if do_fault:
            res = transition(
                state,
                DefectEvent(
                    cycle=step,
                    component_id=0,
                    delta_new=(1,),
                    fault_class=data.draw(st.sampled_from(("ancilla", "coupler", "data"))),
                    slot_phase="ISOLATED",
                    slot_id=step,
                ),
                ctx,
            )
            assert res.state == state
            assert len(res.incidents) == 1
            assert res.incidents[0].tier == 1
            assert res.incidents[0].kind == "TIER1_SLOT_ROTATED"
            assert res.incidents[0].debit == 0.0
            assert res.effects == ("ROTATE_PHYSICAL_SLOT",)
            tier1_count += 1
            state = res.state
        else:
            res = transition(
                state, VerdictOntimeEvent(cycle=step, component_id=0, delta=(), w=0), ctx
            )
            assert res.state.state in ("RUNNING", "DEGRADED")
            state = res.state
    assert tier1_count >= 1
    assert cast(Any, state).state != "ABORTED"
