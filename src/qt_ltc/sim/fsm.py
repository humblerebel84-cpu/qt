from __future__ import annotations

import math
from dataclasses import replace

from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import MAX_SAFE_INT
from qt_ltc.core.model import FaultClass, TemplateEntry
from qt_ltc.sim.types import (
    BufferTickEvent,
    CommitSeamEvent,
    ComponentState,
    ComponentStateName,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    GuardViolation,
    HeadroomExhaustedEvent,
    HeraldEvent,
    Incident,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    SimEvent,
    Tier1DiscardEvent,
    TransitionContext,
    TransitionResult,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
)

_ASYNC_BUFFER_EVENTS = (HeraldEvent, BufferTickEvent)


def delta_union(left: tuple[int, ...], right: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(sorted(set(left).union(right)))


def delta_in_envelope(
    delta: tuple[int, ...],
    fault_class: FaultClass | None,
    cluster_size: int,
    context: TransitionContext,
) -> bool:
    envelope = context.envelope
    if len(delta) > envelope.k_max:
        return False
    if fault_class is not None and fault_class not in envelope.classes:
        return False
    return 1 <= cluster_size <= envelope.c_max


def _template_for_id(context: TransitionContext, template_id: int) -> TemplateEntry:
    for template in context.templates:
        if template.id == template_id:
            return template
    if context.templates:
        return sorted(context.templates, key=lambda item: item.id)[0]
    raise ValueError("TransitionContext requires at least one template entry")


def _template_for_delta(context: TransitionContext, delta_len: int) -> TemplateEntry:
    ordered = sorted(context.templates, key=lambda item: item.id)
    if delta_len == 0:
        return _template_for_id(context, context.resid_template_id)
    index = min(delta_len, len(ordered) - 1)
    return ordered[index]


def _incident(
    event_cycle: int,
    tier: int,
    kind: str,
    component_id: int,
    detail: str,
    debit: float = 0.0,
) -> Incident:
    return Incident(
        cycle=event_cycle,
        tier=tier,
        kind=kind,
        component_id=component_id,
        detail=detail,
        debit=debit,
    )


def _abort(
    state: ComponentState,
    event_cycle: int,
    kind: str,
    detail: str,
    *,
    debit: float = 0.0,
    eps_after: float | None = None,
    guard_violations: tuple[GuardViolation, ...] = (),
) -> TransitionResult:
    next_state = replace(
        state,
        state="ABORTED",
        eps_remaining=state.eps_remaining if eps_after is None else eps_after,
        pending_delta=None,
    )
    incident = _incident(event_cycle, 4, kind, state.component_id, detail, debit)
    return TransitionResult(
        state=next_state,
        incidents=(incident,),
        guard_violations=guard_violations,
    )


def _cycle_hazard(context: TransitionContext, state: ComponentState) -> float:
    return float(context.active_patches) * state.p_cyc


def compute_n_idle_max_cyc(state: ComponentState, context: TransitionContext) -> int:
    """Compute SPEC Declaration 5 idle stall headroom N_idle_max_cyc."""
    rate = _cycle_hazard(context, state)
    headroom = state.eps_remaining - state.eps_suffix
    if headroom <= 0.0 or not math.isfinite(headroom):
        return 0
    if rate <= 0.0 or not math.isfinite(rate):
        return 0
    quotient = headroom / rate
    if not math.isfinite(quotient):
        return MAX_SAFE_INT
    return math.floor(quotient)


def eps_reroute_hazard(context: TransitionContext) -> float:
    resid_template = _template_for_id(context, context.resid_template_id)
    r_cyc_resid = float(context.active_patches) * resid_template.p_cyc
    tau_ns = context.profile.tau_se_ns
    t_solve_ns = context.profile.t_solve_wc_ns
    solve_cyc = (t_solve_ns + tau_ns - 1) // tau_ns
    return (
        float(context.profile.n_detect_cyc + solve_cyc + context.admitted.admitted_d) * r_cyc_resid
    )


def _watermark_state(
    eps_remaining: float,
    context: TransitionContext,
    *,
    preserve_fenced: bool,
    previous_state: str,
) -> ComponentStateName:
    if preserve_fenced or previous_state == "FENCED":
        return "FENCED"
    if eps_remaining <= context.admitted.eps_wc:
        return "DEGRADED"
    return "RUNNING"


def _handle_ontime(
    state: ComponentState,
    event: VerdictOntimeEvent,
    context: TransitionContext,
    *,
    preserve_fenced: bool,
) -> TransitionResult:
    template = _template_for_id(context, state.active_template_id)
    if event.w > template.w_cut:
        return _handle_late(
            state,
            VerdictLateEvent(
                cycle=event.cycle,
                component_id=event.component_id,
                delta=event.delta,
                w=event.w,
            ),
            context,
            preserve_fenced=preserve_fenced,
        )
    if state.eps_remaining <= state.eps_suffix:
        return _abort(
            state,
            event.cycle,
            "HEADROOM_EXHAUSTED",
            (
                f"Suffix reserve hit before verdict debit: eps_remaining="
                f"{state.eps_remaining!r} <= eps_suffix={state.eps_suffix!r}"
            ),
        )
    hazard = _cycle_hazard(context, state)
    new_eps = state.eps_remaining - hazard
    if new_eps <= state.eps_suffix:
        actual_debit = min(hazard, max(0.0, state.eps_remaining))
        new_eps = max(0.0, state.eps_remaining - actual_debit)
        return _abort(
            state,
            event.cycle,
            "HEADROOM_EXHAUSTED",
            "Single-debit cycle hazard exhausted suffix reserve",
            debit=actual_debit,
            eps_after=new_eps,
        )
    next_state_name = _watermark_state(
        new_eps,
        context,
        preserve_fenced=preserve_fenced,
        previous_state=state.state,
    )
    return TransitionResult(
        state=replace(
            state,
            state=next_state_name,
            eps_remaining=new_eps,
            delta=tuple(sorted(event.delta)),
        ),
    )


def _handle_late(
    state: ComponentState,
    event: VerdictLateEvent,
    context: TransitionContext,
    *,
    preserve_fenced: bool,
) -> TransitionResult:
    if not delta_in_envelope(event.delta, None, 1, context):
        return _abort(
            state,
            event.cycle,
            "DEFECT_OUT_OF_ENVELOPE",
            f"Late verdict delta {event.delta!r} outside admissible envelope",
        )
    template = _template_for_id(context, state.active_template_id)
    drop = template.d_eps_drop
    if not (state.eps_remaining - drop > state.eps_suffix):
        return _abort(
            state,
            event.cycle,
            "HEADROOM_EXHAUSTED",
            (
                f"Late verdict debit {drop!r} would violate suffix reserve "
                f"(eps_remaining={state.eps_remaining!r}, eps_suffix={state.eps_suffix!r})"
            ),
        )
    new_eps = state.eps_remaining - drop
    next_state_name = _watermark_state(
        new_eps,
        context,
        preserve_fenced=preserve_fenced,
        previous_state=state.state,
    )
    if preserve_fenced or state.state == "FENCED":
        next_state_name = "FENCED"
    elif next_state_name == "RUNNING":
        next_state_name = "DEGRADED"
    incident = _incident(
        event.cycle,
        2,
        "LATE_VERDICT_FALLBACK",
        state.component_id,
        (
            f"Late/overweight verdict (w={event.w}); retained LUT fallback and debited "
            f"d_eps_drop={drop!r}"
        ),
        debit=drop,
    )
    return TransitionResult(
        state=replace(
            state,
            state=next_state_name,
            eps_remaining=new_eps,
        ),
        incidents=(incident,),
    )


def _handle_defect(
    state: ComponentState,
    event: DefectEvent,
    context: TransitionContext,
) -> TransitionResult:
    delta_next = delta_union(state.delta, event.delta_new)
    if event.slot_phase == "ISOLATED":
        incident = _incident(
            event.cycle,
            1,
            "TIER1_SLOT_ROTATED",
            state.component_id,
            (
                f"Tier-1 isolated slot {event.slot_id!r} evicted and fresh physical slot "
                "rotated behind same logical handle"
            ),
        )
        return TransitionResult(
            state=state,
            incidents=(incident,),
            effects=("ROTATE_PHYSICAL_SLOT",),
        )
    if event.slot_phase in ("MERGE_COMMITTED", "ENTANGLED"):
        return _abort(
            state,
            event.cycle,
            "TIER4_COMMITTED_SLOT_DEFECT",
            (
                f"Defect on slot {event.slot_id!r} in phase {event.slot_phase} "
                "cannot be Tier-1 discarded"
            ),
        )
    envelope_ok = delta_in_envelope(
        delta_next,
        event.fault_class,
        event.cluster_size,
        context,
    )
    if not envelope_ok:
        return _abort(
            state,
            event.cycle,
            "DEFECT_OUT_OF_ENVELOPE",
            f"delta_next={delta_next!r} not in admissible defect envelope D",
        )
    if event.confined_to_ancilla or event.separable:
        incident = _incident(
            event.cycle,
            3,
            "SEPARABLE_FAULT_RESET",
            state.component_id,
            (
                "Fault confined to uncomputed ancilla/separable subroutine; "
                "transitioning to RESETTING"
            ),
        )
        return TransitionResult(
            state=replace(state, state="RESETTING", pending_delta=None),
            incidents=(incident,),
            effects=("RESET_TO_MEASUREMENT_BOUNDARY",),
        )
    return TransitionResult(
        state=replace(state, state="REROUTING", pending_delta=delta_next),
        effects=("REROUTE_STARTED",),
    )


def _handle_reroute_complete(
    state: ComponentState,
    event: RerouteCompleteEvent,
    context: TransitionContext,
) -> TransitionResult:
    delta_next = state.pending_delta if state.pending_delta is not None else state.delta
    reroute_mode = context.envelope.reroute_mode
    if reroute_mode == "relocate_clean":
        new_delta = state.residual_delta
        template = _template_for_id(context, context.resid_template_id)
        effect = "RELOCATE_CLEAN_APPLIED"
    else:
        new_delta = delta_next
        template = _template_for_delta(context, len(new_delta))
        effect = "DEFORM_IN_PLACE_APPLIED"
    debit = eps_reroute_hazard(context)
    if not (state.eps_remaining - debit > state.eps_suffix):
        return _abort(
            state,
            event.cycle,
            "HEADROOM_EXHAUSTED",
            (
                f"Reroute debit {debit!r} would violate suffix reserve "
                f"(eps_remaining={state.eps_remaining!r}, eps_suffix={state.eps_suffix!r})"
            ),
        )
    new_eps = state.eps_remaining - debit
    next_state_name: ComponentStateName = (
        "DEGRADED" if new_eps <= context.admitted.eps_wc else "RUNNING"
    )
    return TransitionResult(
        state=replace(
            state,
            state=next_state_name,
            eps_remaining=new_eps,
            delta=new_delta,
            active_template_id=template.id,
            d_eff=template.d_eff,
            p_cyc=template.p_cyc,
            w_cut=template.w_cut,
            t_dec_ns=template.t_dec_ns,
            pending_delta=None,
        ),
        effects=(effect,),
    )


def _handle_epoch_request(
    state: ComponentState,
    event: EpochRequestEvent,
) -> TransitionResult:
    return TransitionResult(
        state=replace(state, state="FENCED"),
        effects=(f"EPOCH_FENCE_STARTED:{event.epoch_id}",),
    )


def _handle_epoch_commit(
    state: ComponentState,
    event: EpochCommitEvent,
    context: TransitionContext,
) -> TransitionResult:
    if state.state != "FENCED":
        return TransitionResult(state=state)
    admitted_d = context.admitted.admitted_d
    if event.cycle % admitted_d != 0:
        violation = GuardViolation(
            cycle=event.cycle,
            code=ErrorCode.SIM_EPOCH_FENCE_UNALIGNED,
            message=(
                f"AWG write commit at cycle {event.cycle} is not a multiple of "
                f"admitted_d={admitted_d}"
            ),
        )
        return TransitionResult(state=state, guard_violations=(violation,))
    debit = event.tier2_debit
    new_eps = state.eps_remaining
    incidents: tuple[Incident, ...] = ()
    if debit > 0.0:
        if not (new_eps - debit > state.eps_suffix):
            return _abort(
                state,
                event.cycle,
                "HEADROOM_EXHAUSTED",
                (
                    f"Epoch deadline window debit {debit!r} would violate suffix reserve "
                    f"(eps_remaining={new_eps!r}, eps_suffix={state.eps_suffix!r})"
                ),
            )
        new_eps = new_eps - debit
    if debit > 0.0 or event.timed_out_windows:
        incidents = (
            _incident(
                event.cycle,
                2,
                "EPOCH_DRAIN_TIMEOUT",
                state.component_id,
                (
                    f"{len(event.timed_out_windows)} open window(s) force-retired at "
                    f"fence deadline; debited {debit!r}"
                ),
                debit=debit,
            ),
        )
    next_state_name: ComponentStateName = (
        "DEGRADED" if new_eps <= context.admitted.eps_wc else "RUNNING"
    )
    return TransitionResult(
        state=replace(
            state,
            state=next_state_name,
            eps_remaining=new_eps,
            n_idle_cyc=0,
        ),
        incidents=incidents,
        effects=(f"EPOCH_COMMITTED:{event.epoch_id}",),
    )


def _handle_profile_mismatch(
    state: ComponentState,
    event: ProfileMismatchEvent,
    context: TransitionContext,
) -> TransitionResult:
    current_effective = (
        state.d_buf_effective if state.d_buf_effective > 0 else context.admitted.D_buf_cyc
    )
    if (
        event.latency_regressed
        or not event.faster
        or event.new_D_buf_cyc <= 0
        or event.new_D_buf_cyc >= current_effective
        or event.oldest_open_window_depth < 0
        or event.oldest_open_window_depth > current_effective
    ):
        return _abort(
            state,
            event.cycle,
            "PROFILE_MISMATCH_SLOWER",
            (
                f"Live profile mismatch {event.new_profile_hash!r} regressed or did not "
                f"strictly shrink D_buf (new={event.new_D_buf_cyc}, "
                f"oldest_open={event.oldest_open_window_depth}, current={current_effective})"
            ),
        )
    effective = max(event.new_D_buf_cyc, event.oldest_open_window_depth)
    return TransitionResult(
        state=replace(
            state,
            d_buf_effective=effective,
            eps_remaining=state.eps_remaining,
        ),
        effects=(f"DBUF_MONOTONIC_SHRINK:{current_effective}->{effective}",),
    )


def _handle_wait_timeout(
    state: ComponentState,
    event: WaitTimeoutEvent,
    context: TransitionContext,
    *,
    preserve_fenced: bool,
) -> TransitionResult:
    if preserve_fenced or state.state == "FENCED":
        if state.eps_remaining <= state.eps_suffix or compute_n_idle_max_cyc(state, context) <= 0:
            return _abort(
                state,
                event.cycle,
                "HEADROOM_EXHAUSTED",
                "Fence-deadline wait timeout exhausted idle stall headroom",
            )
        return TransitionResult(
            state=replace(state, n_idle_cyc=state.n_idle_cyc + 1),
            effects=("FENCE_DEADLINE_WAIT_TIMEOUT",),
        )
    if state.eps_remaining <= state.eps_suffix or compute_n_idle_max_cyc(state, context) <= 0:
        return _abort(
            state,
            event.cycle,
            "HEADROOM_EXHAUSTED",
            "Wait timeout exhausted idle stall headroom",
        )
    if event.confined:
        incident = _incident(
            event.cycle,
            3,
            "WAIT_TIMEOUT_RESET",
            state.component_id,
            f"Wait timeout ({event.reason or 'unspecified'}) confined to separable region",
        )
        return TransitionResult(
            state=replace(
                state,
                state="RESETTING",
                n_idle_cyc=state.n_idle_cyc + 1,
                pending_delta=None,
            ),
            incidents=(incident,),
            effects=("RESET_TO_MEASUREMENT_BOUNDARY",),
        )
    next_state_name: ComponentStateName = (
        "DEGRADED" if state.eps_remaining <= context.admitted.eps_wc else state.state
    )
    return TransitionResult(
        state=replace(
            state,
            state=next_state_name,
            n_idle_cyc=state.n_idle_cyc + 1,
        ),
        effects=("WAIT_TIMEOUT_NO_DOUBLE_DEBIT",),
    )


def _handle_tier1_discard(state: ComponentState, event: Tier1DiscardEvent) -> TransitionResult:
    if event.phase == "ISOLATED":
        incident = _incident(
            event.cycle,
            1,
            "TIER1_SLOT_ROTATED",
            state.component_id,
            f"Tier-1 discard on ISOLATED slot {event.slot_id}; rotated physical slot",
        )
        return TransitionResult(
            state=state,
            incidents=(incident,),
            effects=(f"ROTATE_SLOT:{event.slot_id}",),
        )
    violation = GuardViolation(
        cycle=event.cycle,
        code=ErrorCode.SIM_TIER1_AFTER_COMMIT,
        message=(
            f"Tier-1 discard attempted on slot {event.slot_id} in phase {event.phase}; "
            "discard is forbidden after MERGE_COMMITTED"
        ),
    )
    return TransitionResult(state=state, guard_violations=(violation,))


def _process_component_event(
    state: ComponentState,
    event: SimEvent,
    context: TransitionContext,
    *,
    preserve_fenced: bool,
) -> TransitionResult:
    if isinstance(event, VerdictOntimeEvent):
        return _handle_ontime(state, event, context, preserve_fenced=preserve_fenced)
    if isinstance(event, VerdictLateEvent):
        return _handle_late(state, event, context, preserve_fenced=preserve_fenced)
    if isinstance(event, DefectEvent):
        return _handle_defect(state, event, context)
    if isinstance(event, HeadroomExhaustedEvent):
        if state.eps_remaining > state.eps_suffix:
            return TransitionResult(state=state, effects=("HEADROOM_AVAILABLE",))
        return _abort(
            state,
            event.cycle,
            "HEADROOM_EXHAUSTED",
            (
                f"HEADROOM_EXHAUSTED: eps_remaining={state.eps_remaining!r} <= "
                f"eps_suffix={state.eps_suffix!r}"
            ),
        )
    if isinstance(event, EpochRequestEvent):
        return _handle_epoch_request(state, event)
    if isinstance(event, EpochCommitEvent):
        return _handle_epoch_commit(state, event, context)
    if isinstance(event, ProfileMismatchEvent):
        return _handle_profile_mismatch(state, event, context)
    if isinstance(event, WaitTimeoutEvent):
        return _handle_wait_timeout(
            state,
            event,
            context,
            preserve_fenced=preserve_fenced,
        )
    if isinstance(event, RerouteCompleteEvent):
        if state.state == "REROUTING":
            return _handle_reroute_complete(state, event, context)
        return TransitionResult(state=state, effects=("IGNORED_STALE_REROUTE_COMPLETE",))
    if isinstance(event, ResetCompleteEvent):
        if state.state == "RESETTING":
            resid_template = _template_for_id(context, context.resid_template_id)
            next_state_name: ComponentStateName = (
                "DEGRADED" if state.eps_remaining <= context.admitted.eps_wc else "RUNNING"
            )
            return TransitionResult(
                state=replace(
                    state,
                    state=next_state_name,
                    delta=state.residual_delta,
                    active_template_id=resid_template.id,
                    d_eff=resid_template.d_eff,
                    p_cyc=resid_template.p_cyc,
                    w_cut=resid_template.w_cut,
                    t_dec_ns=resid_template.t_dec_ns,
                    pending_delta=None,
                ),
                effects=("RESET_COMPLETE",),
            )
        return TransitionResult(state=state, effects=("IGNORED_STALE_RESET_COMPLETE",))
    if isinstance(event, Tier1DiscardEvent):
        return _handle_tier1_discard(state, event)
    if isinstance(event, CommitSeamEvent):
        return TransitionResult(state=state, effects=("SEAM_COMMIT_ISSUED",))
    if isinstance(event, _ASYNC_BUFFER_EVENTS):
        return TransitionResult(state=state, effects=("ASYNC_BUFFER_EVENT",))
    raise TypeError(f"Unsupported simulator event type: {type(event).__name__}")


def transition(
    state: ComponentState,
    event: SimEvent,
    context: TransitionContext,
) -> TransitionResult:
    """Pure-functional supervisor transition ``(state, event, context) -> result``."""
    if isinstance(event, _ASYNC_BUFFER_EVENTS):
        return TransitionResult(state=state, effects=("ASYNC_BUFFER_EVENT_ASYNC",))
    if state.state == "ABORTED":
        return TransitionResult(state=state, effects=("ABORTED_TERMINAL",))
    if (
        isinstance(
            event,
            (
                VerdictOntimeEvent,
                VerdictLateEvent,
                DefectEvent,
                HeadroomExhaustedEvent,
                EpochRequestEvent,
                EpochCommitEvent,
                ProfileMismatchEvent,
                WaitTimeoutEvent,
                RerouteCompleteEvent,
                ResetCompleteEvent,
                Tier1DiscardEvent,
                CommitSeamEvent,
            ),
        )
        and event.component_id != state.component_id
    ):
        raise ValueError(
            f"Event component_id={event.component_id} does not match state "
            f"component_id={state.component_id}"
        )

    if state.state == "FENCED":
        if isinstance(event, (VerdictOntimeEvent, VerdictLateEvent)):
            return _process_component_event(
                state,
                event,
                context,
                preserve_fenced=True,
            )
        if isinstance(event, EpochCommitEvent):
            return _process_component_event(
                state,
                event,
                context,
                preserve_fenced=True,
            )
        if isinstance(event, ProfileMismatchEvent):
            return _process_component_event(
                state,
                event,
                context,
                preserve_fenced=True,
            )
        if isinstance(event, DefectEvent):
            if event.slot_phase in ("ISOLATED", "MERGE_COMMITTED", "ENTANGLED"):
                return _process_component_event(
                    state,
                    event,
                    context,
                    preserve_fenced=True,
                )
            delta_next = delta_union(state.delta, event.delta_new)
            if not delta_in_envelope(delta_next, event.fault_class, event.cluster_size, context):
                return _abort(
                    state,
                    event.cycle,
                    "DEFECT_OUT_OF_ENVELOPE",
                    f"Envelope-overflowing defect during FENCED -> immediate Tier-4 abort: "
                    f"{delta_next!r}",
                )
            return TransitionResult(state=state, queued_events=(event,))
        if isinstance(event, WaitTimeoutEvent):
            if event.reason in ("fence_deadline", "epoch_deadline", ""):
                return _process_component_event(
                    state,
                    event,
                    context,
                    preserve_fenced=True,
                )
            return TransitionResult(state=state, queued_events=(event,))
        if isinstance(event, (EpochRequestEvent, CommitSeamEvent)):
            return TransitionResult(state=state, queued_events=(event,))
        if isinstance(event, Tier1DiscardEvent):
            return _process_component_event(
                state,
                event,
                context,
                preserve_fenced=True,
            )
        return TransitionResult(state=state, queued_events=(event,))

    if state.state == "REROUTING":
        if isinstance(event, RerouteCompleteEvent):
            return _process_component_event(
                state,
                event,
                context,
                preserve_fenced=False,
            )
        if isinstance(event, ResetCompleteEvent):
            return TransitionResult(state=state, queued_events=(event,))
        return TransitionResult(state=state, queued_events=(event,))

    if state.state == "RESETTING":
        if isinstance(event, ResetCompleteEvent):
            return _process_component_event(
                state,
                event,
                context,
                preserve_fenced=False,
            )
        if isinstance(event, RerouteCompleteEvent):
            return TransitionResult(state=state, queued_events=(event,))
        return TransitionResult(state=state, queued_events=(event,))

    return _process_component_event(
        state,
        event,
        context,
        preserve_fenced=False,
    )
