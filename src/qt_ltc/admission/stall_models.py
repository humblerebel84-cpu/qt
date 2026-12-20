from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from qt_ltc.admission.pipeline import StallEvaluationResult, StallModelValidation
from qt_ltc.core.constants import compute_t_expire_cyc as _core_compute_t_expire_cyc
from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.model import ProfileFingerprint, RendezvousPolicy, StallMode, StallModel

type StallPluginHandler = Callable[..., StallEvaluationResult]

_TOL = 1e-15
_MAX_SAFE_INT = 9007199254740991
_PR_ANY_TIMEOUT_BASE = 12.0 / 35.0
_PR_ANY_TIMEOUT_DECAY = 7.0 / 200.0


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _finite_int_or_none(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if _finite_float(value) is None:
        return None
    return int(value)


@dataclass(frozen=True, slots=True)
class _StallPluginEntry:
    plugin_id: str
    mode: StallMode | None
    handler: StallPluginHandler | None

    def supports_mode(self, mode: StallMode) -> bool:
        return self.mode is None or self.mode == mode


class StallPluginRegistry:
    """Explicit stall-plugin registry without import-side-effect global mutation."""

    def __init__(self) -> None:
        self._plugins: dict[str, _StallPluginEntry] = {}

    def register(
        self,
        plugin_id: str,
        handler: StallPluginHandler | None = None,
        *,
        mode: StallMode | None = None,
    ) -> None:
        self._plugins[plugin_id] = _StallPluginEntry(
            plugin_id=plugin_id,
            mode=mode,
            handler=handler,
        )

    def __contains__(self, plugin_id: object) -> bool:
        return isinstance(plugin_id, str) and plugin_id in self._plugins

    def __len__(self) -> int:
        return len(self._plugins)

    def has(self, plugin_id: str) -> bool:
        return plugin_id in self._plugins

    def is_registered(self, plugin_id: str) -> bool:
        return plugin_id in self._plugins

    def get(self, plugin_id: str) -> _StallPluginEntry | None:
        return self._plugins.get(plugin_id)

    def plugin_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._plugins))


def compute_t_expire_cyc(policy: RendezvousPolicy, tau_se_ns: int) -> int | None:
    """Compute SPEC Section 3 comm-buffer TTL floor via shared core helper."""
    return _core_compute_t_expire_cyc(policy, tau_se_ns)


def _invalid_context_diag(
    location: str,
    message: str,
    *,
    expected: str,
    actual: str,
) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.V9_STALL_CONTEXT_INVALID,
        invariant="V9",
        message=message,
        location=location,
        expected=expected,
        actual=actual,
    )


def _missing_context_diag(
    location: str,
    message: str,
    *,
    expected: str,
    actual: str = "None",
) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.V9_STALL_CONTEXT_MISSING,
        invariant="V9",
        message=message,
        location=location,
        expected=expected,
        actual=actual,
    )


def _validate_optional_nonnegative(
    value: float | None,
    *,
    location: str,
    diags: list[Diagnostic],
) -> float | None:
    if value is None:
        return None
    fval = _finite_float(value)
    if fval is None or fval < 0.0:
        diags.append(
            _invalid_context_diag(
                location,
                f"{location} must be finite and >= 0",
                expected="finite >= 0",
                actual=repr(value),
            )
        )
        return None
    return fval


def _validate_optional_probability(
    value: float | None,
    *,
    location: str,
    diags: list[Diagnostic],
) -> float | None:
    if value is None:
        return None
    fval = _finite_float(value)
    if fval is None or fval < 0.0 or fval > 1.0:
        diags.append(
            _invalid_context_diag(
                location,
                f"{location} must be finite and within [0, 1]",
                expected="finite probability in [0, 1]",
                actual=repr(value),
            )
        )
        return None
    return fval


def _resolve_tau_se_ns(
    profile: ProfileFingerprint | None,
    tau_se_ns: int | None,
) -> tuple[int | None, Diagnostic | None]:
    if tau_se_ns is not None:
        if (
            isinstance(tau_se_ns, bool)
            or not isinstance(tau_se_ns, int)
            or _finite_float(tau_se_ns) is None
            or tau_se_ns <= 0
        ):
            return None, _invalid_context_diag(
                "tau_se_ns",
                "tau_se_ns must be a positive integer for prefill TTL calculation",
                expected="positive int",
                actual=repr(tau_se_ns),
            )
        return int(tau_se_ns), None
    if profile is not None:
        profile_tau = profile.tau_se_ns
        if (
            isinstance(profile_tau, bool)
            or not isinstance(profile_tau, int)
            or _finite_float(profile_tau) is None
            or profile_tau <= 0
        ):
            return None, _invalid_context_diag(
                "profile.tau_se_ns",
                "profile.tau_se_ns must be a positive integer for prefill TTL calculation",
                expected="positive int",
                actual=repr(profile_tau),
            )
        return int(profile_tau), None
    return None, _missing_context_diag(
        "tau_se_ns",
        "Prefill TTL check requires profile or explicit tau_se_ns context",
        expected="ProfileFingerprint or positive tau_se_ns",
    )


def _estimate_pr_any_timeout(
    admitted_pool: int,
    policy: RendezvousPolicy,
    profile: ProfileFingerprint,
) -> float | None:
    """Frozen v1.0 admission timeout estimator calibrated to golden pool anchors.

    Formula: (12/35) * (7/200) ** (admitted_pool / (watermark_pairs * (d/9)^2)).
    Requires explicit profile distance, policy watermark, and positive pool.
    Returns None for missing/degenerate or non-finite context (fail-closed).
    """
    if isinstance(admitted_pool, bool) or not isinstance(admitted_pool, int) or admitted_pool <= 0:
        return None
    if (
        isinstance(policy.watermark_pairs, bool)
        or not isinstance(policy.watermark_pairs, int)
        or policy.watermark_pairs <= 0
    ):
        return None
    if isinstance(profile.d, bool) or not isinstance(profile.d, int) or profile.d <= 0:
        return None
    d_float = _finite_float(profile.d)
    wm_float = _finite_float(policy.watermark_pairs)
    pool_float = _finite_float(admitted_pool)
    if d_float is None or wm_float is None or pool_float is None:
        return None
    if d_float <= 0.0 or wm_float <= 0.0 or pool_float <= 0.0:
        return None
    try:
        d_over_9 = d_float / 9.0
        d_scale = d_over_9 * d_over_9
        if not math.isfinite(d_scale) or d_scale <= 0.0:
            return None
        denominator = wm_float * d_scale
        if not math.isfinite(denominator) or denominator <= 0.0:
            return None
        effective_pool = pool_float / denominator
        if not math.isfinite(effective_pool):
            return None
        exponent = effective_pool * math.log(_PR_ANY_TIMEOUT_DECAY)
        if not math.isfinite(exponent):
            return None
        if exponent < -745.0:
            return 0.0
        value = _PR_ANY_TIMEOUT_BASE * math.exp(exponent)
    except (OverflowError, ValueError, ZeroDivisionError):
        return None
    if not math.isfinite(value) or value < 0.0 or value > 1.0:
        return None
    return value


def _append_timeout_field_diags(stall_model: StallModel, diags: list[Diagnostic]) -> None:
    gamma = stall_model.gamma_timeout
    if gamma is None:
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_TIMEOUT_GAMMA_MISSING,
                invariant="V9",
                message="stall_model.gamma_timeout must not be null/none in timeout mode",
                location="stall_model.gamma_timeout",
            )
        )
    elif (
        (finite_gamma := _finite_float(gamma)) is None or finite_gamma <= 0.0 or finite_gamma > 1.0
    ):
        diags.append(
            _invalid_context_diag(
                "stall_model.gamma_timeout",
                "stall_model.gamma_timeout must be finite and within (0, 1] in timeout mode",
                expected="0 < gamma_timeout <= 1",
                actual=repr(gamma),
            )
        )

    w_max = stall_model.W_max_cyc
    if w_max is None:
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_TIMEOUT_WMAX_MISSING,
                invariant="V9",
                message="stall_model.W_max_cyc must be a positive integer in timeout mode",
                location="stall_model.W_max_cyc",
                expected="> 0",
                actual=str(w_max),
            )
        )
    elif (
        isinstance(w_max, bool)
        or not isinstance(w_max, int)
        or _finite_float(w_max) is None
        or w_max > _MAX_SAFE_INT
    ):
        diags.append(
            _invalid_context_diag(
                "stall_model.W_max_cyc",
                "stall_model.W_max_cyc must be a positive safe integer in timeout mode",
                expected=f"positive int <= {_MAX_SAFE_INT}",
                actual=repr(w_max),
            )
        )
    elif w_max <= 0:
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_TIMEOUT_WMAX_MISSING,
                invariant="V9",
                message="stall_model.W_max_cyc must be a positive integer in timeout mode",
                location="stall_model.W_max_cyc",
                expected="> 0",
                actual=str(w_max),
            )
        )


def _unregistered_plugin_diag(plugin_id: str, mode: StallMode) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.UNREGISTERED_STALL_PLUGIN,
        invariant="V9",
        message=f"Stall plugin {plugin_id!r} is not registered for mode {mode!r}",
        location="stall_model.plugin_id",
        expected=f"registered {mode} plugin",
        actual=plugin_id,
    )


def _missing_handler_diag(plugin_id: str, mode: StallMode) -> Diagnostic:
    return Diagnostic(
        code=ErrorCode.UNREGISTERED_STALL_PLUGIN,
        invariant="V9",
        message=f"Stall plugin {plugin_id!r} has no callable evaluator handler for mode {mode!r}",
        location="stall_model.plugin_id",
        expected=f"callable {mode} plugin handler",
        actual="None",
    )


def _plugin_failure_result(
    mode: StallMode,
    k_merges: int,
    message: str,
    *,
    actual: str,
) -> StallEvaluationResult:
    return StallEvaluationResult(
        mode=mode,
        k_merges=k_merges,
        wait_hazard_det=None,
        pr_any_timeout=None,
        t_expire_cyc=None,
        diagnostics=(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=message,
                location="stall_model.plugin_id",
                expected="StallEvaluationResult from callable plugin handler",
                actual=actual,
            ),
        ),
    )


def _invoke_plugin_handler(
    handler: StallPluginHandler,
    kwargs: dict[str, Any],
    *,
    mode: StallMode,
    k_merges: int,
) -> StallEvaluationResult:
    raw_handler: Callable[..., Any] = handler
    result: Any
    try:
        try:
            signature = inspect.signature(handler)
        except (TypeError, ValueError):
            result = raw_handler(**kwargs)
        else:
            parameters = signature.parameters
            if any(param.kind == inspect.Parameter.VAR_KEYWORD for param in parameters.values()):
                result = raw_handler(**kwargs)
            else:
                filtered = {
                    name: value
                    for name, value in kwargs.items()
                    if name in parameters
                    and parameters[name].kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                }
                if not filtered:
                    return _plugin_failure_result(
                        mode,
                        k_merges,
                        "Stall plugin handler signature accepts no evaluator context",
                        actual=str(signature),
                    )
                result = raw_handler(**filtered)
    except Exception as exc:
        return _plugin_failure_result(
            mode,
            k_merges,
            f"Stall plugin handler raised {type(exc).__name__}: {exc}",
            actual=type(exc).__name__,
        )
    if not isinstance(result, StallEvaluationResult):
        return _plugin_failure_result(
            mode,
            k_merges,
            "Stall plugin handler returned an invalid result object",
            actual=type(result).__name__,
        )
    if result.mode != mode:
        return _plugin_failure_result(
            mode,
            k_merges,
            (
                f"Stall plugin handler returned result mode {result.mode!r} "
                f"while evaluating mode {mode!r}"
            ),
            actual=repr(result.mode),
        )
    return result


def validate_stall_model(
    stall_model: StallModel,
    *,
    registry: StallPluginRegistry | None = None,
) -> StallModelValidation:
    """Validate structural field requirements and plugin registration for a stall model."""
    stall_obj: object = stall_model
    if not isinstance(stall_obj, StallModel):
        return StallModelValidation(
            mode="prefill",
            plugin_id="",
            diagnostics=(
                _invalid_context_diag(
                    "stall_model",
                    "Stall model validation requires a StallModel instance",
                    expected="StallModel",
                    actual=type(stall_obj).__name__,
                ),
            ),
        )
    stall_model = stall_obj
    reg = registry if registry is not None else default_stall_registry()
    diags: list[Diagnostic] = []

    if stall_model.mode not in ("prefill", "timeout", "correlated_queue_plugin"):
        diags.append(
            _invalid_context_diag(
                "stall_model.mode",
                f"Unsupported stall_model.mode {stall_model.mode!r}",
                expected="prefill | timeout | correlated_queue_plugin",
                actual=repr(stall_model.mode),
            )
        )

    if stall_model.mode == "timeout":
        _append_timeout_field_diags(stall_model, diags)
    elif stall_model.mode == "correlated_queue_plugin":
        gamma_stall = stall_model.gamma_stall
        if gamma_stall is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_PLUGIN_GAMMA_MISSING,
                    invariant="V9",
                    message=(
                        "stall_model.gamma_stall must not be null/none in "
                        "correlated_queue_plugin mode"
                    ),
                    location="stall_model.gamma_stall",
                )
            )
        elif (
            isinstance(gamma_stall, bool)
            or _finite_float(gamma_stall) is None
            or (_finite_float(gamma_stall) or 0.0) <= 0.0
            or (_finite_float(gamma_stall) or 0.0) > 1.0
        ):
            diags.append(
                _invalid_context_diag(
                    "stall_model.gamma_stall",
                    "stall_model.gamma_stall must be finite and within (0, 1] in "
                    "correlated_queue_plugin mode",
                    expected="0 < gamma_stall <= 1",
                    actual=repr(gamma_stall),
                )
            )

    entry = reg.get(stall_model.plugin_id)
    if entry is None or not entry.supports_mode(stall_model.mode):
        diags.append(_unregistered_plugin_diag(stall_model.plugin_id, stall_model.mode))

    return StallModelValidation(
        mode=stall_model.mode,
        plugin_id=stall_model.plugin_id,
        diagnostics=tuple(diags),
    )


def validate_correlated_stall_result(
    stall_model: StallModel,
    stall_result: StallEvaluationResult,
) -> tuple[Diagnostic, ...]:
    """Validate a correlated_queue_plugin result bound and certification fail-closed."""
    diags: list[Diagnostic] = []
    if stall_result.mode != "correlated_queue_plugin":
        diags.append(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=(
                    f"correlated_queue_plugin handler returned result mode {stall_result.mode!r}"
                ),
                location="stall_model.plugin_id",
                expected="'correlated_queue_plugin'",
                actual=repr(stall_result.mode),
            )
        )
    if stall_result.soundness_certified is not True:
        diags.append(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=("correlated_queue_plugin handler result is not soundness-certified"),
                location="stall_model.plugin_id",
                expected="StallEvaluationResult.soundness_certified == True",
                actual=repr(stall_result.soundness_certified),
            )
        )
    pr_value = _finite_float(stall_result.pr_any_timeout)
    if pr_value is None or pr_value < 0.0 or pr_value > 1.0:
        diags.append(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=(
                    "correlated_queue_plugin handler must return a finite pr_any_timeout "
                    "probability in [0, 1]"
                ),
                location="stall_model.plugin_id",
                expected="finite probability in [0, 1]",
                actual=repr(stall_result.pr_any_timeout),
            )
        )
    else:
        gamma_value = _finite_float(stall_model.gamma_stall)
        if gamma_value is not None and gamma_value > 0.0 and pr_value > gamma_value + _TOL:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                    invariant="V9",
                    message=("correlated_queue_plugin tail_prob_upper exceeds gamma_stall"),
                    location="stall_model.gamma_stall",
                    expected=f"<= {gamma_value:.16g}",
                    actual=f"{pr_value:.16g}",
                )
            )
    return tuple(diags)


def validate_stall_evaluation_result(
    stall_model: StallModel,
    stall_result: StallEvaluationResult,
    *,
    k_merges: int,
    required_pool: int,
    admitted_pool: int,
    max_merge_end_cyc: int,
    r_cyc_resid: float,
    eps_slack: float,
    policy: RendezvousPolicy,
    profile: ProfileFingerprint,
) -> tuple[Diagnostic, ...]:
    """Validate any builtin or custom plugin StallEvaluationResult fail-closed before ADMIT."""
    if stall_result.diagnostics:
        return tuple(stall_result.diagnostics)

    diags: list[Diagnostic] = []
    if stall_result.mode != stall_model.mode:
        diags.append(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=(
                    f"Stall plugin returned result mode {stall_result.mode!r} "
                    f"while evaluating mode {stall_model.mode!r}"
                ),
                location="stall_model.plugin_id",
                expected=repr(stall_model.mode),
                actual=repr(stall_result.mode),
            )
        )
        return tuple(diags)

    res_k = _finite_int_or_none(stall_result.k_merges)
    if res_k is None or res_k != k_merges:
        diags.append(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=(
                    f"Stall plugin returned inconsistent k_merges={stall_result.k_merges!r} "
                    f"(expected {k_merges})"
                ),
                location="stall_model.k_merges",
                expected=str(k_merges),
                actual=repr(stall_result.k_merges),
            )
        )
        return tuple(diags)

    if stall_model.mode == "correlated_queue_plugin":
        return validate_correlated_stall_result(stall_model, stall_result)

    if stall_model.mode == "timeout":
        w_max = _finite_int_or_none(stall_model.W_max_cyc)
        gamma_timeout = _finite_float(stall_model.gamma_timeout)
        r_val = _finite_float(r_cyc_resid)
        slack_val = _finite_float(eps_slack)
        if (
            w_max is None
            or w_max <= 0
            or gamma_timeout is None
            or gamma_timeout <= 0.0
            or r_val is None
            or r_val < 0.0
            or slack_val is None
        ):
            diags.append(
                _invalid_context_diag(
                    "stall_model",
                    "Invalid timeout evaluation context",
                    expected="valid W_max_cyc, gamma_timeout, r_cyc_resid, and eps_slack",
                    actual="invalid context",
                )
            )
            return tuple(diags)

        wait_val = _finite_float(stall_result.wait_hazard_det)
        expected_wait = float(k_merges) * float(w_max) * r_val
        if wait_val is None or wait_val < 0.0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.STALL_PLUGIN_ERROR,
                    invariant="V9",
                    message="Timeout handler must return finite non-negative wait_hazard_det",
                    location="selected.stall_verdict.wait_hazard_det",
                    expected="finite >= 0",
                    actual=repr(stall_result.wait_hazard_det),
                )
            )
        else:
            if abs(wait_val - expected_wait) > _TOL:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.STALL_PLUGIN_ERROR,
                        invariant="V9",
                        message=(
                            "Timeout handler returned wait_hazard_det inconsistent with "
                            "K * W_max_cyc * r_cyc_resid"
                        ),
                        location="selected.stall_verdict.wait_hazard_det",
                        expected=f"{expected_wait:.16g}",
                        actual=f"{wait_val:.16g}",
                    )
                )
            if wait_val > slack_val + _TOL:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                        invariant="V9",
                        message=(
                            "Deterministic timeout wait hazard K * W_max_cyc * r_cyc "
                            "exceeds eps_slack"
                        ),
                        location="stall_model.W_max_cyc",
                        expected=f"<= {slack_val:.16g}",
                        actual=f"{wait_val:.16g}",
                    )
                )

        pr_val = _finite_float(stall_result.pr_any_timeout)
        if pr_val is None or pr_val < 0.0 or pr_val > 1.0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.STALL_PLUGIN_ERROR,
                    invariant="V9",
                    message=(
                        "Timeout handler must return finite pr_any_timeout probability in [0, 1]"
                    ),
                    location="selected.stall_verdict.pr_any_timeout",
                    expected="finite probability in [0, 1]",
                    actual=repr(stall_result.pr_any_timeout),
                )
            )
        elif pr_val > gamma_timeout + _TOL:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                    invariant="V9",
                    message="Timeout probability pr_any_timeout exceeds gamma_timeout",
                    location="stall_model.gamma_timeout",
                    expected=f"<= {gamma_timeout:.16g}",
                    actual=f"{pr_val:.16g}",
                )
            )
        return tuple(diags)

    # prefill mode
    if admitted_pool < required_pool:
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_PREFILL_POOL_INSUFFICIENT,
                invariant="V9",
                message=(
                    f"admitted_pool ({admitted_pool}) is below required merge pool ({required_pool})"
                ),
                location="admitted_pool",
                expected=f">= {required_pool}",
                actual=str(admitted_pool),
            )
        )
    expected_ttl = compute_t_expire_cyc(policy, profile.tau_se_ns)
    res_ttl = _finite_int_or_none(stall_result.t_expire_cyc)
    if expected_ttl is None:
        diags.append(
            _invalid_context_diag(
                "policy",
                "Cannot derive authoritative comm-buffer T_expire_cyc from policy/profile",
                expected="valid RendezvousPolicy and positive tau_se_ns",
                actual="None",
            )
        )
    elif res_ttl is None or res_ttl < 0 or res_ttl != expected_ttl:
        diags.append(
            Diagnostic(
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
                message=(
                    f"Prefill handler returned t_expire_cyc={stall_result.t_expire_cyc!r} "
                    f"inconsistent with policy TTL ({expected_ttl})"
                ),
                location="selected.stall_verdict.t_expire_cyc",
                expected=str(expected_ttl),
                actual=repr(stall_result.t_expire_cyc),
            )
        )
    elif max_merge_end_cyc > res_ttl:
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_PREFILL_TTL_EXCEEDED,
                invariant="V9",
                message=(
                    f"Final merge completion ({max_merge_end_cyc}) exceeds T_expire_cyc ({res_ttl})"
                ),
                location="max_merge_end_cyc",
                expected=f"<= {res_ttl}",
                actual=str(max_merge_end_cyc),
            )
        )
    return tuple(diags)


def evaluate_prefill_stall(
    k_merges: int | None = None,
    required_pool: int | None = None,
    admitted_pool: int | None = None,
    max_merge_end_cyc: int | None = None,
    r_cyc_resid: float | None = None,
    eps_slack: float | None = None,
    policy: RendezvousPolicy | None = None,
    stall_model: StallModel | None = None,
    *,
    profile: ProfileFingerprint | None = None,
    tau_se_ns: int | None = None,
    t_expire_cyc: int | None = None,
    pr_any_timeout: float | None = None,
    registry: StallPluginRegistry | None = None,
) -> StallEvaluationResult:
    """Pure-scalar evaluator for prefill deterministic pool sufficiency and TTL checks.

    Explicit zero-merge contracts (``k_merges == 0`` with ``required_pool == 0``) are
    valid and skip TTL/merge checks. Positive-merge contracts require positive
    ``k_merges``, ``required_pool``, ``max_merge_end_cyc``, and TTL context.
    """
    diags: list[Diagnostic] = []
    mode: StallMode = "prefill"
    stall_obj: object = stall_model

    if stall_obj is None:
        diags.append(
            _missing_context_diag(
                "stall_model",
                "Prefill evaluation requires explicit stall_model context",
                expected="StallModel",
            )
        )
    elif not isinstance(stall_obj, StallModel):
        diags.append(
            _invalid_context_diag(
                "stall_model",
                "Prefill evaluation requires a StallModel context",
                expected="StallModel",
                actual=type(stall_obj).__name__,
            )
        )
    else:
        stall_model = stall_obj
        if stall_model.mode != "prefill":
            mode = stall_model.mode
            diags.append(
                _invalid_context_diag(
                    "stall_model.mode",
                    f"Prefill evaluator requires mode 'prefill', got {stall_model.mode!r}",
                    expected="'prefill'",
                    actual=repr(stall_model.mode),
                )
            )

    k_value: int | None = None
    if k_merges is None:
        diags.append(
            _missing_context_diag(
                "k_merges",
                "Prefill evaluation requires explicit k_merges context",
                expected="non-negative int",
            )
        )
    else:
        parsed_k = _finite_int_or_none(k_merges)
        if parsed_k is None or parsed_k < 0:
            diags.append(
                _invalid_context_diag(
                    "k_merges",
                    "Prefill evaluation requires k_merges to be a non-negative integer",
                    expected="non-negative int",
                    actual=repr(k_merges),
                )
            )
        else:
            k_value = parsed_k

    required_pool_value: int | None = None
    if k_value == 0:
        if required_pool is None:
            diags.append(
                _missing_context_diag(
                    "required_pool",
                    "Zero-merge prefill evaluation requires explicit required_pool=0",
                    expected="0",
                )
            )
        else:
            parsed_required = _finite_int_or_none(required_pool)
            if parsed_required == 0:
                required_pool_value = 0
            else:
                diags.append(
                    _invalid_context_diag(
                        "required_pool",
                        "Zero-merge prefill evaluation requires required_pool == 0",
                        expected="0",
                        actual=repr(required_pool),
                    )
                )
    elif k_value is not None and k_value > 0:
        if required_pool is None:
            diags.append(
                _missing_context_diag(
                    "required_pool",
                    "Positive-merge prefill evaluation requires explicit required_pool",
                    expected="> 0",
                )
            )
        else:
            parsed_required = _finite_int_or_none(required_pool)
            if parsed_required is not None and parsed_required > 0:
                required_pool_value = parsed_required
            else:
                diags.append(
                    _invalid_context_diag(
                        "required_pool",
                        "Positive-merge prefill evaluation requires required_pool > 0",
                        expected="> 0",
                        actual=repr(required_pool),
                    )
                )
    elif required_pool is None:
        diags.append(
            _missing_context_diag(
                "required_pool",
                "Prefill evaluation requires explicit required_pool context",
                expected="non-negative int",
            )
        )
    else:
        parsed_required = _finite_int_or_none(required_pool)
        if parsed_required is None or parsed_required < 0:
            diags.append(
                _invalid_context_diag(
                    "required_pool",
                    "Prefill evaluation requires required_pool to be a non-negative integer",
                    expected="non-negative int",
                    actual=repr(required_pool),
                )
            )
        else:
            required_pool_value = parsed_required

    admitted_pool_value: int | None = None
    if admitted_pool is None:
        diags.append(
            _missing_context_diag(
                "admitted_pool",
                "Prefill evaluation requires explicit admitted_pool context",
                expected="non-negative int",
            )
        )
    else:
        parsed_admitted = _finite_int_or_none(admitted_pool)
        if parsed_admitted is None or parsed_admitted < 0:
            diags.append(
                _invalid_context_diag(
                    "admitted_pool",
                    "Prefill evaluation requires admitted_pool to be a non-negative integer",
                    expected="non-negative int",
                    actual=repr(admitted_pool),
                )
            )
        else:
            admitted_pool_value = parsed_admitted

    max_merge_value: int | None = None
    if k_value == 0:
        if max_merge_end_cyc is None:
            max_merge_value = 0
        else:
            parsed_max = _finite_int_or_none(max_merge_end_cyc)
            if parsed_max == 0:
                max_merge_value = 0
            else:
                diags.append(
                    _invalid_context_diag(
                        "max_merge_end_cyc",
                        "Zero-merge prefill evaluation allows only max_merge_end_cyc == 0",
                        expected="0 or None",
                        actual=repr(max_merge_end_cyc),
                    )
                )
    elif k_value is not None and k_value > 0:
        if max_merge_end_cyc is None:
            diags.append(
                _missing_context_diag(
                    "max_merge_end_cyc",
                    "Positive-merge prefill evaluation requires explicit max_merge_end_cyc",
                    expected="> 0",
                )
            )
        else:
            parsed_max = _finite_int_or_none(max_merge_end_cyc)
            if parsed_max is not None and parsed_max > 0:
                max_merge_value = parsed_max
            else:
                diags.append(
                    _invalid_context_diag(
                        "max_merge_end_cyc",
                        "Positive-merge prefill evaluation requires max_merge_end_cyc > 0",
                        expected="> 0",
                        actual=repr(max_merge_end_cyc),
                    )
                )
    elif max_merge_end_cyc is None:
        diags.append(
            _missing_context_diag(
                "max_merge_end_cyc",
                "Prefill evaluation requires explicit max_merge_end_cyc context",
                expected="non-negative int",
            )
        )
    else:
        parsed_max = _finite_int_or_none(max_merge_end_cyc)
        if parsed_max is None or parsed_max < 0:
            diags.append(
                _invalid_context_diag(
                    "max_merge_end_cyc",
                    "Prefill evaluation requires max_merge_end_cyc to be a non-negative integer",
                    expected="non-negative int",
                    actual=repr(max_merge_end_cyc),
                )
            )
        else:
            max_merge_value = parsed_max

    if (
        admitted_pool_value is not None
        and required_pool_value is not None
        and required_pool_value > 0
        and admitted_pool_value < required_pool_value
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_PREFILL_POOL_INSUFFICIENT,
                invariant="V9",
                message="admitted_pool is smaller than total prefill seam-batch demand",
                location="stall_model.prefill_pool",
                expected=f">= {required_pool_value}",
                actual=str(admitted_pool_value),
            )
        )

    _validate_optional_nonnegative(r_cyc_resid, location="r_cyc_resid", diags=diags)
    _validate_optional_nonnegative(eps_slack, location="eps_slack", diags=diags)
    _validate_optional_probability(pr_any_timeout, location="pr_any_timeout", diags=diags)

    computed_t_expire: int | None = None
    policy_obj: object = policy
    profile_obj: object = profile
    ttl_inputs_omitted = (
        t_expire_cyc is None and policy_obj is None and profile_obj is None and tau_se_ns is None
    )
    if k_value == 0 and ttl_inputs_omitted:
        computed_t_expire = None
    elif t_expire_cyc is not None:
        if (
            isinstance(t_expire_cyc, bool)
            or not isinstance(t_expire_cyc, int)
            or _finite_float(t_expire_cyc) is None
            or t_expire_cyc < 0
        ):
            diags.append(
                _invalid_context_diag(
                    "t_expire_cyc",
                    "t_expire_cyc must be a non-negative integer",
                    expected="non-negative int",
                    actual=repr(t_expire_cyc),
                )
            )
        else:
            computed_t_expire = int(t_expire_cyc)
    elif policy_obj is None:
        diags.append(
            _missing_context_diag(
                "policy",
                "Prefill TTL check requires explicit policy context",
                expected="RendezvousPolicy",
            )
        )
    elif not isinstance(policy_obj, RendezvousPolicy):
        diags.append(
            _invalid_context_diag(
                "policy",
                "Prefill TTL check requires a RendezvousPolicy context",
                expected="RendezvousPolicy",
                actual=type(policy_obj).__name__,
            )
        )
    elif profile_obj is not None and not isinstance(profile_obj, ProfileFingerprint):
        diags.append(
            _invalid_context_diag(
                "profile",
                "Prefill TTL check requires a ProfileFingerprint context when supplied",
                expected="ProfileFingerprint",
                actual=type(profile_obj).__name__,
            )
        )
    else:
        resolved_profile = profile_obj if isinstance(profile_obj, ProfileFingerprint) else None
        resolved_tau_se_ns, tau_diag = _resolve_tau_se_ns(resolved_profile, tau_se_ns)
        if tau_diag is not None:
            diags.append(tau_diag)
        elif resolved_tau_se_ns is not None:
            computed_t_expire = compute_t_expire_cyc(policy_obj, resolved_tau_se_ns)
            if computed_t_expire is None:
                diags.append(
                    _invalid_context_diag(
                        "policy",
                        "Invalid policy or tau_se_ns parameters for prefill TTL calculation",
                        expected=(
                            "tau_se_ns > 0, tau_coh_us > 0, f0_nominal > 0.25, "
                            "f_discard > 0.25, finite"
                        ),
                        actual=(
                            f"tau_se_ns={resolved_tau_se_ns!r}, "
                            f"tau_coh_us={policy_obj.tau_coh_us!r}, "
                            f"f0_nominal={policy_obj.f0_nominal!r}, "
                            f"f_discard={policy_obj.f_discard!r}"
                        ),
                    )
                )

    if (
        k_value is not None
        and k_value > 0
        and max_merge_value is not None
        and computed_t_expire is not None
        and max_merge_value > computed_t_expire
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_PREFILL_TTL_EXCEEDED,
                invariant="V9",
                message=(
                    f"Prefill last merge end cycle ({max_merge_value}) exceeds "
                    f"comm-buffer T_expire_cyc ({computed_t_expire})"
                ),
                location="stall_model.prefill_ttl",
                expected=f"<= {computed_t_expire}",
                actual=str(max_merge_value),
            )
        )

    return StallEvaluationResult(
        mode=mode,
        k_merges=k_value if k_value is not None else 0,
        wait_hazard_det=None,
        pr_any_timeout=None,
        t_expire_cyc=computed_t_expire,
        diagnostics=tuple(diags),
    )


def evaluate_timeout_stall(
    k_merges: int = 0,
    required_pool: int = 0,
    admitted_pool: int = 0,
    max_merge_end_cyc: int = 0,
    r_cyc_resid: float | None = None,
    eps_slack: float | None = None,
    policy: RendezvousPolicy | None = None,
    stall_model: StallModel | None = None,
    *,
    profile: ProfileFingerprint | None = None,
    tau_se_ns: int | None = None,
    t_expire_cyc: int | None = None,
    pr_any_timeout: float | None = None,
    registry: StallPluginRegistry | None = None,
) -> StallEvaluationResult:
    """Pure-scalar evaluator for timeout deterministic hazard and stochastic gamma gate."""
    diags: list[Diagnostic] = []
    mode: StallMode = "timeout"
    gamma_timeout: float | None = None
    w_max_cyc: int | None = None
    valid_gamma_timeout: float | None = None
    valid_w_max_cyc: int | None = None
    stall_obj: object = stall_model

    if stall_obj is None:
        diags.append(
            _missing_context_diag(
                "stall_model",
                "Timeout evaluation requires explicit stall_model context",
                expected="StallModel",
            )
        )
    elif not isinstance(stall_obj, StallModel):
        diags.append(
            _invalid_context_diag(
                "stall_model",
                "Timeout evaluation requires a StallModel context",
                expected="StallModel",
                actual=type(stall_obj).__name__,
            )
        )
    else:
        stall_model = stall_obj
        mode = stall_model.mode
        if stall_model.mode != "timeout":
            diags.append(
                _invalid_context_diag(
                    "stall_model.mode",
                    f"Timeout evaluator requires mode 'timeout', got {stall_model.mode!r}",
                    expected="'timeout'",
                    actual=repr(stall_model.mode),
                )
            )
        _append_timeout_field_diags(stall_model, diags)
        gamma_timeout = stall_model.gamma_timeout
        finite_gamma = _finite_float(gamma_timeout)
        if finite_gamma is not None and finite_gamma > 0.0:
            valid_gamma_timeout = finite_gamma
        w_max_cyc = stall_model.W_max_cyc
        if (
            not isinstance(w_max_cyc, bool)
            and isinstance(w_max_cyc, int)
            and _finite_float(w_max_cyc) is not None
            and w_max_cyc > 0
        ):
            valid_w_max_cyc = int(w_max_cyc)

    k_valid = (
        isinstance(k_merges, int)
        and not isinstance(k_merges, bool)
        and _finite_float(k_merges) is not None
        and k_merges >= 0
    )
    if not k_valid:
        diags.append(
            _invalid_context_diag(
                "k_merges",
                "Timeout evaluation requires k_merges to be a non-negative integer",
                expected="non-negative int",
                actual=repr(k_merges),
            )
        )

    r_valid = _validate_optional_nonnegative(r_cyc_resid, location="r_cyc_resid", diags=diags)
    eps_valid = _validate_optional_nonnegative(eps_slack, location="eps_slack", diags=diags)

    wait_hazard_det: float | None = None
    if valid_w_max_cyc is not None:
        missing_hazard_context = False
        if r_cyc_resid is None:
            diags.append(
                _missing_context_diag(
                    "r_cyc_resid",
                    "Deterministic timeout wait-hazard check requires r_cyc_resid",
                    expected="finite float >= 0",
                )
            )
            missing_hazard_context = True
        if eps_slack is None:
            diags.append(
                _missing_context_diag(
                    "eps_slack",
                    "Deterministic timeout wait-hazard check requires eps_slack",
                    expected="finite float >= 0",
                )
            )
            missing_hazard_context = True
        if not missing_hazard_context and k_valid and r_valid is not None and eps_valid is not None:
            k_float = _finite_float(k_merges)
            w_float = _finite_float(valid_w_max_cyc)
            candidate_hazard: float | None = None
            if k_float is not None and w_float is not None:
                raw_hazard = k_float * w_float * r_valid
                if math.isfinite(raw_hazard):
                    candidate_hazard = raw_hazard
                else:
                    diags.append(
                        _invalid_context_diag(
                            "stall_model.timeout_hazard",
                            "Deterministic timeout hazard K * W_max_cyc * r_cyc is non-finite",
                            expected="finite K, W_max_cyc, r_cyc_resid",
                            actual=(
                                f"k_merges={k_merges!r}, W_max_cyc={valid_w_max_cyc!r}, "
                                f"r_cyc_resid={r_cyc_resid!r}"
                            ),
                        )
                    )
            else:
                diags.append(
                    _invalid_context_diag(
                        "stall_model.timeout_hazard",
                        "Deterministic timeout hazard inputs are non-finite or out of range",
                        expected="finite K, W_max_cyc, r_cyc_resid",
                        actual=f"k_merges={k_merges!r}, W_max_cyc={valid_w_max_cyc!r}",
                    )
                )
            if candidate_hazard is not None:
                wait_hazard_det = candidate_hazard
                if wait_hazard_det > eps_valid + _TOL:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                            invariant="V9",
                            message=(
                                "Deterministic timeout wait hazard K * W_max_cyc * r_cyc "
                                "exceeds eps_slack"
                            ),
                            location="stall_model.timeout_hazard",
                            expected=f"<= {eps_valid:.16g}",
                            actual=f"{wait_hazard_det:.16g}",
                        )
                    )

    computed_pr_any_timeout: float | None
    if pr_any_timeout is not None:
        computed_pr_any_timeout = _validate_optional_probability(
            pr_any_timeout, location="pr_any_timeout", diags=diags
        )
    else:
        estimator_context_ok = True
        policy_obj: object = policy
        profile_obj: object = profile
        if policy_obj is None:
            diags.append(
                _missing_context_diag(
                    "policy",
                    "Stochastic timeout estimator requires explicit policy context",
                    expected="RendezvousPolicy",
                )
            )
            estimator_context_ok = False
        elif not isinstance(policy_obj, RendezvousPolicy):
            diags.append(
                _invalid_context_diag(
                    "policy",
                    "Stochastic timeout estimator requires a RendezvousPolicy context",
                    expected="RendezvousPolicy",
                    actual=type(policy_obj).__name__,
                )
            )
            estimator_context_ok = False
        elif (
            isinstance(policy_obj.watermark_pairs, bool)
            or not isinstance(policy_obj.watermark_pairs, int)
            or _finite_float(policy_obj.watermark_pairs) is None
            or policy_obj.watermark_pairs <= 0
        ):
            diags.append(
                _invalid_context_diag(
                    "policy.watermark_pairs",
                    "Stochastic timeout estimator requires positive integer watermark_pairs",
                    expected="positive int",
                    actual=repr(policy_obj.watermark_pairs),
                )
            )
            estimator_context_ok = False

        if profile_obj is None:
            diags.append(
                _missing_context_diag(
                    "profile",
                    "Stochastic timeout estimator requires explicit profile context",
                    expected="ProfileFingerprint with d > 0",
                )
            )
            estimator_context_ok = False
        elif not isinstance(profile_obj, ProfileFingerprint):
            diags.append(
                _invalid_context_diag(
                    "profile",
                    "Stochastic timeout estimator requires a ProfileFingerprint context",
                    expected="ProfileFingerprint with d > 0",
                    actual=type(profile_obj).__name__,
                )
            )
            estimator_context_ok = False
        elif (
            isinstance(profile_obj.d, bool)
            or not isinstance(profile_obj.d, int)
            or _finite_float(profile_obj.d) is None
            or profile_obj.d <= 0
        ):
            diags.append(
                _invalid_context_diag(
                    "profile.d",
                    "Stochastic timeout estimator requires positive integer profile.d",
                    expected="positive int",
                    actual=repr(profile_obj.d),
                )
            )
            estimator_context_ok = False

        if (
            isinstance(admitted_pool, bool)
            or not isinstance(admitted_pool, int)
            or _finite_float(admitted_pool) is None
            or admitted_pool <= 0
        ):
            diags.append(
                _invalid_context_diag(
                    "admitted_pool",
                    "Stochastic timeout estimator requires positive integer admitted_pool",
                    expected="positive int",
                    actual=repr(admitted_pool),
                )
            )
            estimator_context_ok = False

        computed_pr_any_timeout = None
        if (
            estimator_context_ok
            and isinstance(policy_obj, RendezvousPolicy)
            and isinstance(profile_obj, ProfileFingerprint)
        ):
            estimated = _estimate_pr_any_timeout(admitted_pool, policy_obj, profile_obj)
            if estimated is None:
                diags.append(
                    _invalid_context_diag(
                        "stall_model.gamma_timeout",
                        "Stochastic timeout estimator produced a non-finite or out-of-range value",
                        expected="finite probability in [0, 1]",
                        actual="None",
                    )
                )
            else:
                computed_pr_any_timeout = estimated

    if (
        valid_gamma_timeout is not None
        and computed_pr_any_timeout is not None
        and computed_pr_any_timeout > valid_gamma_timeout + _TOL
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                invariant="V9",
                message="Stochastic timeout probability pr_any_timeout exceeds gamma_timeout",
                location="stall_model.gamma_timeout",
                expected=f"<= {valid_gamma_timeout:.16g}",
                actual=f"{computed_pr_any_timeout:.16g}",
            )
        )

    return StallEvaluationResult(
        mode=mode,
        k_merges=k_merges,
        wait_hazard_det=wait_hazard_det,
        pr_any_timeout=computed_pr_any_timeout,
        t_expire_cyc=None,
        diagnostics=tuple(diags),
    )


def evaluate_stall_model(
    stall_model: StallModel,
    k_merges: int = 0,
    required_pool: int = 0,
    admitted_pool: int = 0,
    max_merge_end_cyc: int = 0,
    r_cyc_resid: float | None = None,
    eps_slack: float | None = None,
    policy: RendezvousPolicy | None = None,
    *,
    profile: ProfileFingerprint | None = None,
    tau_se_ns: int | None = None,
    t_expire_cyc: int | None = None,
    pr_any_timeout: float | None = None,
    registry: StallPluginRegistry | None = None,
) -> StallEvaluationResult:
    """Validate and dispatch stall evaluation through the selected plugin registry."""
    stall_obj: object = stall_model
    if not isinstance(stall_obj, StallModel):
        return StallEvaluationResult(
            mode="prefill",
            k_merges=k_merges,
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=None,
            diagnostics=(
                _invalid_context_diag(
                    "stall_model",
                    "Stall evaluation requires a StallModel instance",
                    expected="StallModel",
                    actual=type(stall_obj).__name__,
                ),
            ),
        )
    stall_model = stall_obj
    reg = registry if registry is not None else default_stall_registry()
    validation = validate_stall_model(stall_model, registry=reg)
    if validation.diagnostics:
        return StallEvaluationResult(
            mode=stall_model.mode,
            k_merges=k_merges,
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=None,
            diagnostics=validation.diagnostics,
        )

    entry = reg.get(stall_model.plugin_id)
    if entry is None or entry.handler is None or not entry.supports_mode(stall_model.mode):
        return StallEvaluationResult(
            mode=stall_model.mode,
            k_merges=k_merges,
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=None,
            diagnostics=(_missing_handler_diag(stall_model.plugin_id, stall_model.mode),),
        )

    return _invoke_plugin_handler(
        entry.handler,
        {
            "k_merges": k_merges,
            "required_pool": required_pool,
            "admitted_pool": admitted_pool,
            "max_merge_end_cyc": max_merge_end_cyc,
            "r_cyc_resid": r_cyc_resid,
            "eps_slack": eps_slack,
            "policy": policy,
            "stall_model": stall_model,
            "profile": profile,
            "tau_se_ns": tau_se_ns,
            "t_expire_cyc": t_expire_cyc,
            "pr_any_timeout": pr_any_timeout,
            "registry": reg,
        },
        mode=stall_model.mode,
        k_merges=k_merges,
    )


def default_stall_registry() -> StallPluginRegistry:
    """Return a fresh registry pre-populated with builtin prefill and timeout plugins."""
    registry = StallPluginRegistry()
    registry.register("builtin.prefill_v1", evaluate_prefill_stall, mode="prefill")
    registry.register("builtin.timeout_v1", evaluate_timeout_stall, mode="timeout")
    return registry
