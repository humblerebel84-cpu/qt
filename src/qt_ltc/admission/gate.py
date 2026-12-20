from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal, cast

from qt_ltc.admission.pass_envelope import run_pass_envelope
from qt_ltc.admission.pass_hazard import run_pass_hazard
from qt_ltc.admission.pass_qsink import run_pass_qsink
from qt_ltc.admission.pipeline import (
    _MAX_SAFE_INT,
    AdmissionGateResult,
    CandidateTraceEntry,
    CatalogEntry,
    EnvelopeSynthResult,
    HazardVerifyResult,
    ProfileCatalog,
    QsinkScheduleResult,
    StallEvaluationResult,
    _is_safe_int,
    _is_sha256_digest,
    _is_valid_lut_sym,
    _template_to_canonical_dict,
    _validate_profile_fields,
    _validate_required_d_buf_domain,
    _validate_template_entries,
    build_profile_catalog,
    compute_profile_catalog_hash,
)
from qt_ltc.admission.stall_models import (
    StallPluginRegistry,
    evaluate_stall_model,
    validate_stall_evaluation_result,
    validate_stall_model,
)
from qt_ltc.admission.witness import assemble_and_stamp_artifacts
from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError
from qt_ltc.core.jcs_hash import JsonValue, compute_witness_hash, sha256_jcs
from qt_ltc.core.mlir_printer import compute_verified_ir_hash
from qt_ltc.core.model import (
    AdmittedContract,
    ArtifactScope,
    DefectEnvelope,
    ErrorBudget,
    MlirModule,
    ProfileFingerprint,
    RendezvousPolicy,
    StallModel,
)
from qt_ltc.verifier.checks_static import compute_t_prog_cyc
from qt_ltc.verifier.engine import validate_witness_bundle_schema

_ALLOWED_ARTIFACT_SCOPES: frozenset[str] = frozenset({"mlir_only", "mlir_and_qir"})
_ALLOWED_SWEEP_OBJECTIVES: frozenset[str] = frozenset(
    {"min_eps_wc", "min_t_prog", "min_t_prog_x_eps_wc"}
)
_ALLOWED_FAULT_CLASSES: frozenset[str] = frozenset({"ancilla", "coupler", "data"})
_ALLOWED_REROUTE_MODES: frozenset[str] = frozenset({"relocate_clean", "deform_in_place"})
_ALLOWED_STALL_MODES: frozenset[str] = frozenset({"prefill", "timeout", "correlated_queue_plugin"})
_ALLOWED_SELECT_MODES: frozenset[str] = frozenset({"oldest_direct", "freshest_direct"})
_ALLOWED_BATCH_COMMITS: frozenset[str] = frozenset({"full_seam_batch", "refill_seam_batch"})
_ALLOWED_DECAY_MODELS: frozenset[str] = frozenset({"depolarizing_0.25"})
_ALLOWED_DISTILL_TRIGGERS: frozenset[str] = frozenset({"async_below_watermark"})

_FROZEN_HASH_SPEC: dict[str, JsonValue] = {
    "algorithm": "sha256",
    "witness_canonicalization": "rfc8785_jcs_omit_witness_hash",
    "ir_canonicalization": "mlir_generic_canonical_ssa_v1",
    "qir_canonicalization": "qir_ltc_projection_jcs_v1",
    "blank_witness_hash_literal": "",
}


@dataclass(frozen=True, slots=True)
class _FeasibleCandidate:
    d: int
    pool: int
    objective_value: float
    d_buf_cyc: int
    entry: CatalogEntry
    env_result: EnvelopeSynthResult
    qsink_result: QsinkScheduleResult
    hazard_result: HazardVerifyResult
    stall_result: StallEvaluationResult
    candidate_ir_hash: str
    qsink_dag_hash: str
    lut_hash: str

    def sort_key(self) -> tuple[float, int, int, int, str]:
        return (
            self.objective_value,
            self.d,
            self.pool,
            self.d_buf_cyc,
            self.entry.profile.profile_hash,
        )


def _finite_nonneg_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fval = float(val)
    except (OverflowError, ValueError):
        return None
    if not math.isfinite(fval) or fval < 0.0:
        return None
    return fval


def _finite_any_float(val: object) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        fval = float(val)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _finite_prob_float(val: object) -> float | None:
    fval = _finite_any_float(val)
    if fval is None or fval < 0.0 or fval > 1.0:
        return None
    return fval


def _domain_error(
    message: str,
    *,
    location: str,
    expected: str | None = None,
    actual: str | None = None,
    code: ErrorCode = ErrorCode.PARSE_MLIR_SYNTAX,
    invariant: str = "ADMIT",
) -> LtcError:
    return LtcError.create(
        code,
        invariant,
        message,
        location=location,
        expected=expected,
        actual=actual,
    )


def _require_gate_int(
    value: object,
    *,
    field: str,
    location: str,
    minimum: int = 0,
) -> int:
    if not _is_safe_int(value, min_value=minimum):
        raise _domain_error(
            f"{field} must be a safe integer in [{minimum}, {_MAX_SAFE_INT}]",
            location=location,
            expected=f"int in [{minimum}, {_MAX_SAFE_INT}]",
            actual=repr(value),
        )
    return cast(int, value)


def _require_gate_finite(value: object, *, field: str, location: str) -> float:
    fval = _finite_any_float(value)
    if fval is None:
        raise _domain_error(
            f"{field} must be a finite number",
            location=location,
            expected="finite number",
            actual=repr(value),
        )
    return fval


def _require_gate_probability(
    value: object,
    *,
    field: str,
    location: str,
    lower_bound: float = 0.0,
    lower_inclusive: bool = True,
) -> float:
    fval = _finite_any_float(value)
    lower_ok = fval is not None and (fval >= lower_bound if lower_inclusive else fval > lower_bound)
    if fval is None or not lower_ok or fval > 1.0:
        if lower_inclusive:
            expected = f"{lower_bound} <= {field} <= 1"
        else:
            expected = f"{lower_bound} < {field} <= 1"
        raise _domain_error(
            f"{field} must satisfy {expected}",
            location=location,
            expected=expected,
            actual=repr(value),
        )
    return fval


def _require_gate_nonempty_str(value: object, *, field: str, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise _domain_error(
            f"{field} must be a non-empty string",
            location=location,
            expected="non-empty string",
            actual=repr(value),
        )
    return value


def _utf8_key(value: str) -> bytes:
    return value.encode("utf-8")


def _envelope_to_dict(envelope: DefectEnvelope) -> dict[str, JsonValue]:
    sorted_classes = sorted(envelope.classes, key=_utf8_key)
    classes: list[JsonValue] = list(sorted_classes)
    return {
        "k_max": envelope.k_max,
        "k_resid": envelope.k_resid,
        "c_max": envelope.c_max,
        "classes": classes,
        "reroute_mode": envelope.reroute_mode,
        "template_scope": envelope.template_scope,
    }


def _budget_to_dict(budget: ErrorBudget) -> dict[str, JsonValue]:
    return {
        "eps_max": budget.eps_max,
        "alpha_cut": budget.alpha_cut,
        "beta_fault": budget.beta_fault,
        "sweep_objective": budget.sweep_objective,
        "sweep_candidates": [[d, pool] for d, pool in budget.sweep_candidates],
    }


def _policy_to_dict(policy: RendezvousPolicy) -> dict[str, JsonValue]:
    unsigned: dict[str, JsonValue] = {
        "select": policy.select,
        "batch_commit": policy.batch_commit,
        "distill_trigger": policy.distill_trigger,
        "watermark_pairs": policy.watermark_pairs,
        "f0_nominal": policy.f0_nominal,
        "f_cross": policy.f_cross,
        "f_discard": policy.f_discard,
        "tau_coh_us": policy.tau_coh_us,
        "decay_model": policy.decay_model,
        "link_rate_hz": policy.link_rate_hz,
    }
    return {
        "hash": sha256_jcs(unsigned),
        **unsigned,
    }


def _stall_model_to_dict(stall_model: StallModel) -> dict[str, JsonValue]:
    return {
        "mode": stall_model.mode,
        "W_max_cyc": stall_model.W_max_cyc,
        "gamma_timeout": stall_model.gamma_timeout,
        "gamma_stall": stall_model.gamma_stall,
        "plugin_id": stall_model.plugin_id,
        "contention_group": stall_model.contention_group,
    }


def _compute_objective_value(
    objective: str,
    *,
    t_prog_cyc: int,
    eps_wc: float,
) -> float:
    if objective == "min_eps_wc":
        eps_value = _finite_nonneg_float(eps_wc)
        if eps_value is None:
            raise _domain_error(
                "eps_wc must be finite and >= 0 for sweep objective evaluation",
                location="budget.sweep_objective",
                expected="finite >= 0",
                actual=repr(eps_wc),
            )
        return eps_value
    if objective in ("min_t_prog", "min_t_prog_x_eps_wc"):
        try:
            t_prog_value = float(t_prog_cyc)
        except (OverflowError, ValueError) as exc:
            raise _domain_error(
                "t_prog_cyc cannot be represented as a finite float",
                location="module.functions",
                expected="finite float",
                actual=repr(t_prog_cyc),
            ) from exc
        if not math.isfinite(t_prog_value) or t_prog_value < 0.0:
            raise _domain_error(
                "t_prog_cyc must map to a finite non-negative float",
                location="module.functions",
                expected="finite >= 0",
                actual=repr(t_prog_cyc),
            )
        if objective == "min_t_prog":
            return t_prog_value
        eps_value = _finite_nonneg_float(eps_wc)
        if eps_value is None:
            raise _domain_error(
                "eps_wc must be finite and >= 0 for sweep objective evaluation",
                location="budget.sweep_objective",
                expected="finite >= 0",
                actual=repr(eps_wc),
            )
        product = t_prog_value * eps_value
        if not math.isfinite(product):
            raise _domain_error(
                "Non-finite sweep objective value min_t_prog_x_eps_wc",
                location="budget.sweep_objective",
                expected="finite number",
                actual=repr(product),
            )
        return product
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "ADMIT",
        f"Unsupported sweep_objective {objective!r}",
        location="budget.sweep_objective",
        expected="min_eps_wc | min_t_prog | min_t_prog_x_eps_wc",
        actual=repr(objective),
    )


def _build_stall_verdict_dict(
    module: MlirModule,
    *,
    r_cyc_resid: float,
    haz_res: HazardVerifyResult,
    stall_res: StallEvaluationResult,
) -> dict[str, JsonValue]:
    mode = module.stall_model.mode
    if mode == "prefill":
        if (
            stall_res.t_expire_cyc is None
            or haz_res.required_pool is None
            or haz_res.max_merge_end_cyc is None
        ):
            raise _domain_error(
                "Prefill stall verdict requires complete TTL and merge context",
                location="selected.stall_verdict",
                expected="complete prefill evaluation context",
                actual="missing field",
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
            )
        return {
            "mode": "prefill",
            "K_merges": stall_res.k_merges,
            "required_pool": haz_res.required_pool,
            "t_expire_cyc": stall_res.t_expire_cyc,
            "last_merge_end_cyc": haz_res.max_merge_end_cyc,
            "passed": stall_res.passed,
        }
    if mode == "timeout":
        w_max = module.stall_model.W_max_cyc
        gamma_timeout = module.stall_model.gamma_timeout
        wait_hazard_det = _finite_nonneg_float(stall_res.wait_hazard_det)
        pr_any_timeout = _finite_prob_float(stall_res.pr_any_timeout)
        eps_slack = _finite_any_float(haz_res.eps_slack)
        if (
            w_max is None
            or gamma_timeout is None
            or wait_hazard_det is None
            or pr_any_timeout is None
            or eps_slack is None
        ):
            raise _domain_error(
                "Timeout stall verdict requires finite validated hazard outputs",
                location="selected.stall_verdict",
                expected="complete timeout evaluation context",
                actual="missing or non-finite field",
                code=ErrorCode.STALL_PLUGIN_ERROR,
                invariant="V9",
            )
        return {
            "mode": "timeout",
            "K_merges": stall_res.k_merges,
            "W_max_cyc": w_max,
            "r_cyc_resid_wc": r_cyc_resid,
            "wait_hazard_det": wait_hazard_det,
            "eps_slack": eps_slack,
            "pr_any_timeout": pr_any_timeout,
            "gamma_timeout": gamma_timeout,
            "passed": stall_res.passed,
        }

    tail_prob_upper = _finite_prob_float(stall_res.pr_any_timeout)
    gamma_stall = _finite_any_float(module.stall_model.gamma_stall)
    if (
        stall_res.mode != "correlated_queue_plugin"
        or tail_prob_upper is None
        or gamma_stall is None
        or stall_res.soundness_certified is not True
    ):
        raise _domain_error(
            "Correlated queue stall verdict requires a certified finite probability bound",
            location="selected.stall_verdict",
            expected="certified finite tail_prob_upper in [0, 1]",
            actual=repr(
                {
                    "mode": stall_res.mode,
                    "tail_prob_upper": stall_res.pr_any_timeout,
                    "soundness_certified": stall_res.soundness_certified,
                }
            ),
            code=ErrorCode.STALL_PLUGIN_ERROR,
            invariant="V9",
        )
    return {
        "mode": "correlated_queue_plugin",
        "plugin_id": module.stall_model.plugin_id,
        "tail_prob_upper": tail_prob_upper,
        "gamma_stall": gamma_stall,
        "soundness_certified": stall_res.soundness_certified,
        "passed": stall_res.passed,
    }


def _validate_envelope_domain(envelope: object) -> DefectEnvelope:
    if not isinstance(envelope, DefectEnvelope):
        raise _domain_error(
            f"envelope must be DefectEnvelope, got {type(envelope).__name__}",
            location="envelope",
            expected="DefectEnvelope",
            actual=type(envelope).__name__,
        )
    _require_gate_int(envelope.k_max, field="envelope.k_max", location="envelope.k_max")
    _require_gate_int(envelope.k_resid, field="envelope.k_resid", location="envelope.k_resid")
    if envelope.k_resid < 0 or envelope.k_resid > envelope.k_max:
        raise _domain_error(
            "envelope.k_resid must satisfy 0 <= k_resid <= k_max",
            location="envelope.k_resid",
            expected=f"0 <= k_resid <= {envelope.k_max}",
            actual=str(envelope.k_resid),
            code=ErrorCode.V1_INVALID_K_RESID,
            invariant="V1",
        )
    _require_gate_int(
        envelope.c_max,
        field="envelope.c_max",
        location="envelope.c_max",
        minimum=1,
    )
    classes_obj: object = envelope.classes
    if (
        not isinstance(classes_obj, (tuple, list))
        or len(classes_obj) == 0
        or any(
            not isinstance(item, str) or item not in _ALLOWED_FAULT_CLASSES for item in classes_obj
        )
        or len(set(classes_obj)) != len(classes_obj)
    ):
        raise _domain_error(
            "envelope.classes must be a non-empty unique subset of {ancilla, coupler, data}",
            location="envelope.classes",
            expected="non-empty unique subset of {ancilla, coupler, data}",
            actual=repr(classes_obj),
            code=ErrorCode.V1_EMPTY_FAULT_CLASSES,
            invariant="V1",
        )
    if envelope.reroute_mode not in _ALLOWED_REROUTE_MODES:
        raise _domain_error(
            f"Unsupported envelope.reroute_mode {envelope.reroute_mode!r}",
            location="envelope.reroute_mode",
            expected="relocate_clean | deform_in_place",
            actual=repr(envelope.reroute_mode),
        )
    if envelope.template_scope != "bulk_edge_corner":
        raise _domain_error(
            f"Unsupported envelope.template_scope {envelope.template_scope!r}",
            location="envelope.template_scope",
            expected="bulk_edge_corner",
            actual=repr(envelope.template_scope),
        )
    return envelope


def _validate_budget_domain(budget: object) -> ErrorBudget:
    if not isinstance(budget, ErrorBudget):
        raise _domain_error(
            f"budget must be ErrorBudget, got {type(budget).__name__}",
            location="budget",
            expected="ErrorBudget",
            actual=type(budget).__name__,
        )
    eps_max = _require_gate_finite(
        budget.eps_max, field="budget.eps_max", location="budget.eps_max"
    )
    if eps_max <= 0.0:
        raise _domain_error(
            "budget.eps_max must be finite and > 0",
            location="budget.eps_max",
            expected="finite > 0",
            actual=repr(budget.eps_max),
        )
    _require_gate_probability(
        budget.alpha_cut,
        field="budget.alpha_cut",
        location="budget.alpha_cut",
        lower_bound=0.0,
        lower_inclusive=False,
    )
    _require_gate_probability(
        budget.beta_fault,
        field="budget.beta_fault",
        location="budget.beta_fault",
        lower_bound=0.0,
        lower_inclusive=False,
    )
    obj = budget.sweep_objective
    if not isinstance(obj, str) or obj not in _ALLOWED_SWEEP_OBJECTIVES:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "ADMIT",
            f"Unsupported budget.sweep_objective {obj!r}",
            location="budget.sweep_objective",
            expected="min_eps_wc | min_t_prog | min_t_prog_x_eps_wc",
            actual=repr(obj),
        )
    candidates: object = budget.sweep_candidates
    if not isinstance(candidates, Sequence) or isinstance(candidates, (str, bytes, bytearray)):
        raise _domain_error(
            "budget.sweep_candidates must be a non-empty sequence of (d, pool_size) pairs",
            location="budget.sweep_candidates",
        )
    if len(candidates) == 0:
        raise _domain_error(
            "budget.sweep_candidates must not be empty",
            location="budget.sweep_candidates",
            expected=">= 1 candidate",
            actual="0",
        )
    for idx, pair in enumerate(candidates):
        if (
            not isinstance(pair, Sequence)
            or isinstance(pair, (str, bytes, bytearray))
            or len(pair) != 2
        ):
            raise _domain_error(
                f"budget.sweep_candidates[{idx}] must be a (d, pool_size) pair",
                location=f"budget.sweep_candidates[{idx}]",
                actual=repr(pair),
            )
        cand_d, cand_pool = pair[0], pair[1]
        if not _is_safe_int(cand_d, min_value=3):
            raise _domain_error(
                f"Candidate distance d={cand_d!r} must be an integer in [3, {_MAX_SAFE_INT}]",
                location=f"budget.sweep_candidates[{idx}][0]",
                expected=f"int in [3, {_MAX_SAFE_INT}]",
                actual=repr(cand_d),
            )
        if not _is_safe_int(cand_pool, min_value=0):
            raise _domain_error(
                f"Candidate pool_size={cand_pool!r} must be an integer in [0, {_MAX_SAFE_INT}]",
                location=f"budget.sweep_candidates[{idx}][1]",
                expected=f"int in [0, {_MAX_SAFE_INT}]",
                actual=repr(cand_pool),
            )
    return budget


def _validate_policy_domain(policy: object) -> RendezvousPolicy:
    if not isinstance(policy, RendezvousPolicy):
        raise _domain_error(
            f"policy must be RendezvousPolicy, got {type(policy).__name__}",
            location="policy",
            expected="RendezvousPolicy",
            actual=type(policy).__name__,
        )
    if policy.select not in _ALLOWED_SELECT_MODES:
        raise _domain_error(
            f"Unsupported policy.select {policy.select!r}",
            location="policy.select",
            expected="oldest_direct | freshest_direct",
            actual=repr(policy.select),
        )
    if policy.batch_commit not in _ALLOWED_BATCH_COMMITS:
        raise _domain_error(
            f"Unsupported policy.batch_commit {policy.batch_commit!r}",
            location="policy.batch_commit",
            expected="full_seam_batch | refill_seam_batch",
            actual=repr(policy.batch_commit),
        )
    if policy.distill_trigger not in _ALLOWED_DISTILL_TRIGGERS:
        raise _domain_error(
            f"Unsupported policy.distill_trigger {policy.distill_trigger!r}",
            location="policy.distill_trigger",
            expected="async_below_watermark",
            actual=repr(policy.distill_trigger),
        )
    _require_gate_int(
        policy.watermark_pairs,
        field="policy.watermark_pairs",
        location="policy.watermark_pairs",
    )
    _require_gate_probability(
        policy.f0_nominal,
        field="policy.f0_nominal",
        location="policy.f0_nominal",
        lower_bound=0.25,
        lower_inclusive=False,
    )
    _require_gate_probability(
        policy.f_cross,
        field="policy.f_cross",
        location="policy.f_cross",
        lower_bound=0.25,
        lower_inclusive=False,
    )
    _require_gate_probability(
        policy.f_discard,
        field="policy.f_discard",
        location="policy.f_discard",
        lower_bound=0.25,
        lower_inclusive=False,
    )
    tau_coh = _require_gate_finite(
        policy.tau_coh_us,
        field="policy.tau_coh_us",
        location="policy.tau_coh_us",
    )
    if tau_coh <= 0.0:
        raise _domain_error(
            "policy.tau_coh_us must be finite and > 0",
            location="policy.tau_coh_us",
            expected="finite > 0",
            actual=repr(policy.tau_coh_us),
        )
    if policy.decay_model not in _ALLOWED_DECAY_MODELS:
        raise _domain_error(
            f"Unsupported policy.decay_model {policy.decay_model!r}",
            location="policy.decay_model",
            expected="depolarizing_0.25",
            actual=repr(policy.decay_model),
        )
    link_rate = _require_gate_finite(
        policy.link_rate_hz,
        field="policy.link_rate_hz",
        location="policy.link_rate_hz",
    )
    if link_rate <= 0.0:
        raise _domain_error(
            "policy.link_rate_hz must be finite and > 0",
            location="policy.link_rate_hz",
            expected="finite > 0",
            actual=repr(policy.link_rate_hz),
        )
    return policy


def _validate_stall_domain(stall_model: object) -> StallModel:
    if not isinstance(stall_model, StallModel):
        raise _domain_error(
            f"stall_model must be StallModel, got {type(stall_model).__name__}",
            location="stall_model",
            expected="StallModel",
            actual=type(stall_model).__name__,
        )
    if not isinstance(stall_model.mode, str) or stall_model.mode not in _ALLOWED_STALL_MODES:
        raise _domain_error(
            f"Unsupported stall_model.mode {stall_model.mode!r}",
            location="stall_model.mode",
            expected="prefill | timeout | correlated_queue_plugin",
            actual=repr(stall_model.mode),
        )
    _require_gate_nonempty_str(
        stall_model.plugin_id,
        field="stall_model.plugin_id",
        location="stall_model.plugin_id",
    )
    _require_gate_nonempty_str(
        stall_model.contention_group,
        field="stall_model.contention_group",
        location="stall_model.contention_group",
    )
    if stall_model.W_max_cyc is not None and stall_model.mode != "timeout":
        _require_gate_int(
            stall_model.W_max_cyc,
            field="stall_model.W_max_cyc",
            location="stall_model.W_max_cyc",
        )
    if stall_model.mode == "prefill":
        if stall_model.gamma_timeout is not None:
            raise _domain_error(
                "stall_model.gamma_timeout must be null in prefill mode",
                location="stall_model.gamma_timeout",
                expected="null",
                actual=repr(stall_model.gamma_timeout),
            )
        if stall_model.gamma_stall is not None:
            raise _domain_error(
                "stall_model.gamma_stall must be null in prefill mode",
                location="stall_model.gamma_stall",
                expected="null",
                actual=repr(stall_model.gamma_stall),
            )
    elif stall_model.mode == "timeout":
        if stall_model.gamma_stall is not None:
            raise _domain_error(
                "stall_model.gamma_stall must be null in timeout mode",
                location="stall_model.gamma_stall",
                expected="null",
                actual=repr(stall_model.gamma_stall),
            )
    elif stall_model.gamma_timeout is not None:
        gamma_timeout = _finite_any_float(stall_model.gamma_timeout)
        if gamma_timeout is None or gamma_timeout <= 0.0 or gamma_timeout > 1.0:
            raise _domain_error(
                "stall_model.gamma_timeout must be null or a finite probability in (0, 1]",
                location="stall_model.gamma_timeout",
                expected="0 < gamma_timeout <= 1 or null",
                actual=repr(stall_model.gamma_timeout),
                code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                invariant="V9",
            )
    return stall_model


def _validate_admitted_domain(admitted: object) -> AdmittedContract:
    if not isinstance(admitted, AdmittedContract):
        raise _domain_error(
            f"admitted must be AdmittedContract, got {type(admitted).__name__}",
            location="admitted",
            expected="AdmittedContract",
            actual=type(admitted).__name__,
        )
    if not _is_sha256_digest(admitted.profile_hash):
        raise _domain_error(
            f"Invalid admitted.profile_hash {admitted.profile_hash!r}",
            location="admitted.profile_hash",
            expected="^sha256:[0-9a-f]{64}$",
            actual=repr(admitted.profile_hash),
        )
    _require_gate_int(
        admitted.admitted_d, field="admitted.admitted_d", location="admitted.admitted_d", minimum=3
    )
    _require_gate_int(
        admitted.admitted_pool, field="admitted.admitted_pool", location="admitted.admitted_pool"
    )
    _require_gate_int(
        admitted.D_buf_cyc, field="admitted.D_buf_cyc", location="admitted.D_buf_cyc", minimum=1
    )
    _require_gate_int(admitted.H_max_cyc, field="admitted.H_max_cyc", location="admitted.H_max_cyc")
    _require_gate_int(
        admitted.spec_cap_cyc, field="admitted.spec_cap_cyc", location="admitted.spec_cap_cyc"
    )
    _require_gate_int(
        admitted.T_prog_cyc, field="admitted.T_prog_cyc", location="admitted.T_prog_cyc", minimum=1
    )
    _require_gate_int(admitted.M_max, field="admitted.M_max", location="admitted.M_max")
    eps_wc = _require_gate_finite(
        admitted.eps_wc, field="admitted.eps_wc", location="admitted.eps_wc"
    )
    if eps_wc < 0.0:
        raise _domain_error(
            "admitted.eps_wc must be finite and >= 0",
            location="admitted.eps_wc",
            expected="finite >= 0",
            actual=repr(admitted.eps_wc),
        )
    eps_slack = _require_gate_finite(
        admitted.eps_slack,
        field="admitted.eps_slack",
        location="admitted.eps_slack",
    )
    if eps_slack < 0.0:
        raise _domain_error(
            "admitted.eps_slack must be finite and >= 0",
            location="admitted.eps_slack",
            expected="finite >= 0",
            actual=repr(admitted.eps_slack),
        )
    if not _is_valid_lut_sym(admitted.template_lut_sym):
        raise _domain_error(
            f"Invalid admitted.template_lut_sym {admitted.template_lut_sym!r}",
            location="admitted.template_lut_sym",
            expected="^[A-Za-z_][A-Za-z0-9_.$]*$",
            actual=repr(admitted.template_lut_sym),
        )
    if not isinstance(admitted.witness_hash, str):
        raise _domain_error(
            "admitted.witness_hash must be a string",
            location="admitted.witness_hash",
            expected="string",
            actual=repr(admitted.witness_hash),
        )
    return admitted


def _validate_gate_preconditions(
    module: MlirModule,
    artifact_scope: object,
    registry: StallPluginRegistry | None,
) -> None:
    mod_obj: object = module
    if not isinstance(mod_obj, MlirModule):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "ADMIT",
            f"Admission gate requires an MlirModule, got {type(mod_obj).__name__}",
            location="module",
            expected="MlirModule",
            actual=type(mod_obj).__name__,
        )
    if not isinstance(artifact_scope, str) or artifact_scope not in _ALLOWED_ARTIFACT_SCOPES:
        raise LtcError.create(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            "ADMIT",
            f"Unsupported artifact_scope {artifact_scope!r}",
            location="artifact_scope",
            expected="mlir_only | mlir_and_qir",
            actual=repr(artifact_scope),
        )

    profile_obj: object = module.profile
    if not isinstance(profile_obj, ProfileFingerprint):
        raise _domain_error(
            f"module.profile must be ProfileFingerprint, got {type(profile_obj).__name__}",
            location="module.profile",
            expected="ProfileFingerprint",
            actual=type(profile_obj).__name__,
        )
    validated_profile = _validate_profile_fields(profile_obj, location="module.profile")
    template_lut = _validate_template_entries(
        module.template_lut,
        location="module.template_lut",
    )
    if not _is_valid_lut_sym(module.template_lut_sym):
        raise _domain_error(
            f"Invalid module.template_lut_sym {module.template_lut_sym!r}",
            location="module.template_lut_sym",
            expected="^[A-Za-z_][A-Za-z0-9_.$]*$",
            actual=repr(module.template_lut_sym),
        )
    _validate_required_d_buf_domain(
        validated_profile,
        template_lut,
        location="module.template_lut",
    )
    if not _is_safe_int(module.active_patches, min_value=1):
        raise _domain_error(
            "ltc.active_patches must be a safe integer >= 1",
            location="module.ltc.active_patches",
            expected=f"int in [1, {_MAX_SAFE_INT}]",
            actual=repr(module.active_patches),
            code=ErrorCode.V1_INVALID_ACTIVE_PATCHES,
            invariant="V1",
        )
    _require_gate_int(
        module.resid_tmpl_id,
        field="module.ltc.resid_tmpl_id",
        location="module.ltc.resid_tmpl_id",
    )

    _validate_envelope_domain(module.envelope)
    _validate_budget_domain(module.budget)
    _validate_policy_domain(module.policy)
    _validate_admitted_domain(module.admitted)

    computed_t_prog = compute_t_prog_cyc(module.functions)
    if computed_t_prog < 1 or computed_t_prog > _MAX_SAFE_INT:
        raise _domain_error(
            "Module computed T_prog_cyc must be within [1, 9007199254740991]",
            location="module.functions",
            expected=f"1 <= T_prog_cyc <= {_MAX_SAFE_INT}",
            actual=str(computed_t_prog),
        )

    _validate_stall_domain(module.stall_model)
    stall_validation = validate_stall_model(module.stall_model, registry=registry)
    if not stall_validation.passed:
        raise LtcError(
            stall_validation.diagnostics[0],
            extra_diagnostics=stall_validation.diagnostics[1:],
        )


def run_admission_gate(
    module: MlirModule,
    catalog: ProfileCatalog | Mapping[int, CatalogEntry] | Sequence[CatalogEntry],
    *,
    artifact_scope: Literal["mlir_only", "mlir_and_qir"] = "mlir_and_qir",
    registry: StallPluginRegistry | None = None,
) -> AdmissionGateResult:
    """Run the unified non-monotonic `(d, pool_size)` admission gate and witness builder."""
    validated_catalog = build_profile_catalog(catalog)
    _validate_gate_preconditions(module, artifact_scope, registry)
    scope: ArtifactScope = artifact_scope

    profile_catalog_hash = compute_profile_catalog_hash(validated_catalog)
    selection_rule = f"{module.budget.sweep_objective} over ADMIT_CANDIDATE"

    trace_entries: list[CandidateTraceEntry] = []
    feasible: list[_FeasibleCandidate] = []

    for d, pool_size in module.budget.sweep_candidates:
        entry = validated_catalog.get(d)
        if entry is None:
            trace_entries.append(
                CandidateTraceEntry(
                    d=d,
                    pool=pool_size,
                    stage="catalog",
                    status="REJECT",
                    reason=ErrorCode.ADMIT_PROFILE_CATALOG_MISSING.value,
                )
            )
            continue

        env_res = run_pass_envelope(
            entry.profile,
            module.envelope,
            entry.template_lut,
            resid_tmpl_id=module.resid_tmpl_id,
        )
        trace_d_buf = (
            env_res.required_d_buf_cyc
            if (env_res.required_d_buf_cyc is not None and env_res.required_d_buf_cyc > 0)
            else None
        )
        if not env_res.passed or env_res.required_d_buf_cyc is None or env_res.p_cyc_resid is None:
            reason = (
                env_res.diagnostics[0].code.value
                if env_res.diagnostics
                else ErrorCode.V2_INVALID_RESID_TMPL.value
            )
            trace_entries.append(
                CandidateTraceEntry(
                    d=d,
                    pool=pool_size,
                    stage="envelope",
                    status="REJECT",
                    D_buf_cyc=trace_d_buf,
                    reason=reason,
                )
            )
            continue

        cand_admitted = replace(
            module.admitted,
            profile_hash=entry.profile.profile_hash,
            admitted_d=d,
            admitted_pool=pool_size,
            D_buf_cyc=env_res.required_d_buf_cyc,
            template_lut_sym=entry.template_lut_sym,
        )
        cand_module = replace(
            module,
            profile=entry.profile,
            template_lut=entry.template_lut,
            template_lut_sym=entry.template_lut_sym,
            admitted=cand_admitted,
        )
        cand_pre_ir_hash = compute_verified_ir_hash(cand_module)

        qsink_res = run_pass_qsink(
            cand_module,
            d_buf_cyc=env_res.required_d_buf_cyc,
            barrier_set=entry.profile.barrier_set,
        )
        if not qsink_res.passed or qsink_res.scheduled_module is None:
            reason = (
                qsink_res.diagnostics[0].code.value
                if qsink_res.diagnostics
                else ErrorCode.V6_SCHEDULE_UNVERIFIED.value
            )
            trace_entries.append(
                CandidateTraceEntry(
                    d=d,
                    pool=pool_size,
                    stage="qsink",
                    status="REJECT",
                    D_buf_cyc=trace_d_buf,
                    reason=reason,
                )
            )
            continue
        scheduled_module = qsink_res.scheduled_module
        qsink_dag_hash = compute_verified_ir_hash(scheduled_module)

        haz_res = run_pass_hazard(
            scheduled_module,
            env_res,
            profile=entry.profile,
            budget=module.budget,
            d_buf_cyc=env_res.required_d_buf_cyc,
        )
        trace_eps_wc = _finite_nonneg_float(haz_res.eps_wc)
        trace_eps_slack = _finite_any_float(haz_res.eps_slack)
        safe_hazard_ints = (
            _is_safe_int(haz_res.T_prog_cyc, min_value=1)
            and _is_safe_int(haz_res.H_max_cyc, min_value=0)
            and _is_safe_int(haz_res.spec_cap_cyc, min_value=0)
            and _is_safe_int(haz_res.M_max, min_value=0)
            and _is_safe_int(haz_res.k_merges, min_value=0)
            and _is_safe_int(haz_res.required_pool, min_value=0)
            and _is_safe_int(haz_res.max_merge_end_cyc, min_value=0)
        )
        if (
            not haz_res.passed
            or haz_res.stamped_module is None
            or haz_res.eps_wc is None
            or haz_res.eps_slack is None
            or haz_res.T_prog_cyc is None
            or haz_res.H_max_cyc is None
            or haz_res.spec_cap_cyc is None
            or haz_res.M_max is None
            or haz_res.program_eps_suffix_entry is None
            or haz_res.eps_fault_events is None
            or haz_res.eps_tail_overflow is None
            or haz_res.k_merges is None
            or haz_res.required_pool is None
            or haz_res.max_merge_end_cyc is None
            or not safe_hazard_ints
        ):
            if haz_res.diagnostics:
                reason = haz_res.diagnostics[0].code.value
            elif not safe_hazard_ints:
                reason = ErrorCode.PARSE_MLIR_SYNTAX.value
            else:
                reason = ErrorCode.V5_BUDGET_EXCEEDED.value
            trace_entries.append(
                CandidateTraceEntry(
                    d=d,
                    pool=pool_size,
                    stage="hazard",
                    status="REJECT",
                    D_buf_cyc=trace_d_buf,
                    eps_wc=trace_eps_wc,
                    eps_slack=trace_eps_slack,
                    reason=reason,
                )
            )
            continue

        r_cyc_resid = float(module.active_patches) * env_res.p_cyc_resid
        stall_res = evaluate_stall_model(
            module.stall_model,
            k_merges=haz_res.k_merges,
            required_pool=haz_res.required_pool,
            admitted_pool=pool_size,
            max_merge_end_cyc=haz_res.max_merge_end_cyc,
            r_cyc_resid=r_cyc_resid,
            eps_slack=haz_res.eps_slack,
            policy=module.policy,
            profile=entry.profile,
            registry=registry,
        )
        stall_diags = validate_stall_evaluation_result(
            module.stall_model,
            stall_res,
            k_merges=haz_res.k_merges,
            required_pool=haz_res.required_pool,
            admitted_pool=pool_size,
            max_merge_end_cyc=haz_res.max_merge_end_cyc,
            r_cyc_resid=r_cyc_resid,
            eps_slack=haz_res.eps_slack,
            policy=module.policy,
            profile=entry.profile,
        )
        if (
            not stall_diags
            and module.stall_model.mode == "prefill"
            and not _is_safe_int(stall_res.t_expire_cyc, min_value=0)
        ):
            stall_diags = (
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="ADMIT",
                    message="Computed prefill t_expire_cyc must be a safe non-negative integer",
                    location="stall_model.prefill_ttl",
                    expected=f"int in [0, {_MAX_SAFE_INT}]",
                    actual=repr(stall_res.t_expire_cyc),
                ),
            )
        if not stall_diags and not _is_safe_int(stall_res.k_merges, min_value=0):
            stall_diags = (
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="ADMIT",
                    message="Stall evaluation k_merges must be a safe non-negative integer",
                    location="stall_model.k_merges",
                    expected=f"int in [0, {_MAX_SAFE_INT}]",
                    actual=repr(stall_res.k_merges),
                ),
            )
        trace_wait = _finite_nonneg_float(stall_res.wait_hazard_det)
        trace_pr = _finite_prob_float(stall_res.pr_any_timeout)
        if stall_diags:
            reason = stall_diags[0].code.value
            trace_entries.append(
                CandidateTraceEntry(
                    d=d,
                    pool=pool_size,
                    stage="stall",
                    status="REJECT",
                    D_buf_cyc=trace_d_buf,
                    eps_wc=trace_eps_wc,
                    eps_slack=trace_eps_slack,
                    wait_hazard_det=trace_wait,
                    pr_any_timeout=trace_pr,
                    reason=reason,
                )
            )
            continue

        objective_value = _compute_objective_value(
            module.budget.sweep_objective,
            t_prog_cyc=haz_res.T_prog_cyc,
            eps_wc=haz_res.eps_wc,
        )
        trace_entries.append(
            CandidateTraceEntry(
                d=d,
                pool=pool_size,
                stage="stall",
                status="ADMIT_CANDIDATE",
                D_buf_cyc=trace_d_buf,
                eps_wc=trace_eps_wc,
                eps_slack=trace_eps_slack,
                wait_hazard_det=trace_wait,
                pr_any_timeout=trace_pr,
            )
        )
        lut_hash = sha256_jcs(
            [_template_to_canonical_dict(t) for t in sorted(entry.template_lut, key=lambda t: t.id)]
        )
        feasible.append(
            _FeasibleCandidate(
                d=d,
                pool=pool_size,
                objective_value=objective_value,
                d_buf_cyc=env_res.required_d_buf_cyc,
                entry=entry,
                env_result=env_res,
                qsink_result=qsink_res,
                hazard_result=haz_res,
                stall_result=stall_res,
                candidate_ir_hash=cand_pre_ir_hash,
                qsink_dag_hash=qsink_dag_hash,
                lut_hash=lut_hash,
            )
        )

    candidates_trace_json: list[JsonValue] = [item.to_dict() for item in trace_entries]
    base_inputs: dict[str, JsonValue] = {
        "profile_catalog_hash": profile_catalog_hash,
        "envelope": _envelope_to_dict(module.envelope),
        "budget": _budget_to_dict(module.budget),
        "policy": _policy_to_dict(module.policy),
        "stall_model": _stall_model_to_dict(module.stall_model),
    }

    if not feasible:
        reject_unsigned: dict[str, JsonValue] = {
            "ltc_version": "1.0",
            "verdict": "REJECT",
            "artifact_scope": scope,
            "hash_spec": dict(_FROZEN_HASH_SPEC),
            "verified_ir_hash": None,
            "verified_qir_hash": None,
            "inputs": {
                "profile_hash": None,
                **base_inputs,
            },
            "passes": [],
            "selected": None,
            "candidates_trace": candidates_trace_json,
            "selection_rule": selection_rule,
            "selected_objective_value": None,
        }
        reject_hash = compute_witness_hash(reject_unsigned)
        reject_witness: dict[str, JsonValue] = {
            **reject_unsigned,
            "witness_hash": reject_hash,
        }
        schema_diag = validate_witness_bundle_schema(reject_witness)
        if schema_diag is not None:
            raise LtcError(schema_diag)
        return AdmissionGateResult(
            verdict="REJECT",
            artifact_scope=scope,
            witness=reject_witness,
            stamped_bundle=None,
            selected_d=None,
            selected_pool=None,
            selected_objective_value=None,
            candidates_trace=tuple(trace_entries),
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.ADMIT_NO_FEASIBLE_CANDIDATE,
                    invariant="ADMIT",
                    message=(
                        f"All {len(trace_entries)} candidate(s) rejected during admission sweep"
                    ),
                    location="budget.sweep_candidates",
                    expected=">= 1 ADMIT_CANDIDATE",
                    actual="0 ADMIT_CANDIDATE",
                ),
            ),
        )

    winner = min(feasible, key=lambda c: c.sort_key())
    win_haz = winner.hazard_result
    win_mod = win_haz.stamped_module
    assert win_mod is not None
    assert winner.env_result.p_cyc_resid is not None

    win_r_cyc_resid = float(module.active_patches) * winner.env_result.p_cyc_resid
    win_hazard_dag_hash = compute_verified_ir_hash(win_mod)
    stall_verdict = _build_stall_verdict_dict(
        module,
        r_cyc_resid=win_r_cyc_resid,
        haz_res=win_haz,
        stall_res=winner.stall_result,
    )
    witness_template: dict[str, JsonValue] = {
        "ltc_version": "1.0",
        "verdict": "ADMIT",
        "artifact_scope": scope,
        "hash_spec": dict(_FROZEN_HASH_SPEC),
        "inputs": {
            "profile_hash": winner.entry.profile.profile_hash,
            **base_inputs,
        },
        "passes": [
            {
                "name": "ltc-envelope-synth",
                "dag_hash": winner.candidate_ir_hash,
                "lut_hash": winner.lut_hash,
                "lut_entry_count": len(winner.entry.template_lut),
            },
            {
                "name": "ltc-qsink-schedule",
                "dag_hash": winner.qsink_dag_hash,
            },
            {
                "name": "ltc-hazard-verify",
                "dag_hash": win_hazard_dag_hash,
                "program_eps_suffix_entry": win_haz.program_eps_suffix_entry,
            },
        ],
        "selected": {
            "admitted_d": winner.d,
            "admitted_pool": winner.pool,
            "profile_hash": winner.entry.profile.profile_hash,
            "D_buf_cyc": winner.d_buf_cyc,
            "H_max_cyc": win_haz.H_max_cyc,
            "spec_cap_cyc": win_haz.spec_cap_cyc,
            "T_prog_cyc": win_haz.T_prog_cyc,
            "M_max": win_haz.M_max,
            "arithmetic": {
                "eps_max": module.budget.eps_max,
                "program_eps_suffix_entry": win_haz.program_eps_suffix_entry,
                "eps_fault_events": win_haz.eps_fault_events,
                "eps_tail_overflow": win_haz.eps_tail_overflow,
                "eps_wc": win_haz.eps_wc,
                "eps_slack": win_haz.eps_slack,
            },
            "template_lut_sym": winner.entry.template_lut_sym,
            "template_lut_hash": winner.lut_hash,
            "stall_verdict": stall_verdict,
            "resid_tmpl_id": module.resid_tmpl_id,
        },
        "candidates_trace": candidates_trace_json,
        "selection_rule": selection_rule,
        "selected_objective_value": winner.objective_value,
    }

    stamped_bundle = assemble_and_stamp_artifacts(
        win_mod,
        witness_template,
        artifact_scope=scope,
    )
    return AdmissionGateResult(
        verdict="ADMIT",
        artifact_scope=scope,
        witness=stamped_bundle.stamped_witness,
        stamped_bundle=stamped_bundle,
        selected_d=winner.d,
        selected_pool=winner.pool,
        selected_objective_value=winner.objective_value,
        candidates_trace=tuple(trace_entries),
        diagnostics=(),
    )
