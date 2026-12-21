from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

from qt_ltc.core.constants import compute_t_expire_cyc
from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.jcs_hash import JsonValue, compute_witness_hash, sha256_jcs
from qt_ltc.core.mlir_printer import compute_verified_ir_hash
from qt_ltc.core.model import MlirModule
from qt_ltc.verifier.checks_static import (
    compute_r_cyc_resid_rate,
    extract_merge_scalars,
)

if TYPE_CHECKING:
    from qt_ltc.qir.model import QirModuleBundle

_V10C_FLOAT_TOL = 1e-15


@dataclass(frozen=True, slots=True)
class WitnessCheckOutcome:
    diagnostics: tuple[Diagnostic, ...]
    computed_ir_hash: str
    computed_qir_hash: str | None
    computed_witness_hash: str


def _semantic_field_key(code: ErrorCode, location: str | None) -> str | None:
    if code != ErrorCode.V10C_FIELD_DRIFT or location is None:
        return location
    key = location
    for prefix in ("mlir.admitted.", "qir.admitted.", "mlir.module.", "witness.selected."):
        if key.startswith(prefix):
            key = key[len(prefix) :]
            break
    if key.endswith("]") and "[" in key:
        bracket_idx = key.rfind("[")
        suffix = key[bracket_idx + 1 : -1]
        if suffix.isdigit():
            key = key[:bracket_idx]
    return key


def _dedup_diagnostics(diags: list[Diagnostic]) -> tuple[Diagnostic, ...]:
    merged: dict[tuple[ErrorCode, str | None], Diagnostic] = {}
    order: list[tuple[ErrorCode, str | None]] = []
    for diag in diags:
        sem_key = _semantic_field_key(diag.code, diag.location)
        key = (diag.code, sem_key)
        prev = merged.get(key)
        if prev is None:
            merged[key] = diag
            order.append(key)
            continue
        if prev.location == diag.location:
            continue
        combined_loc = ", ".join(loc for loc in (prev.location, diag.location) if loc is not None)
        combined_actual = prev.actual
        if diag.actual is not None and diag.actual != prev.actual:
            combined_actual = (
                f"{prev.actual}, {diag.actual}" if prev.actual is not None else diag.actual
            )
        merged[key] = Diagnostic(
            code=prev.code,
            invariant=prev.invariant,
            message=f"V10c field drift on {sem_key} ({combined_loc})",
            location=combined_loc,
            expected=prev.expected,
            actual=combined_actual,
        )
    return tuple(merged[k] for k in order)


def _as_float(val: object) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            fval = float(val)
        except (OverflowError, ValueError):
            return None
        return fval if math.isfinite(fval) else None
    return None


def _is_plain_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _float_values_match(auth_val: object, witness_val: object) -> bool:
    if auth_val is None or witness_val is None:
        return auth_val is None and witness_val is None
    auth_f = _as_float(auth_val)
    witness_f = _as_float(witness_val)
    if auth_f is None or witness_f is None:
        return False
    return abs(auth_f - witness_f) <= _V10C_FLOAT_TOL


def _append_stall_verdict_drift(
    field_name: str,
    expected: object,
    actual: object,
    diags: list[Diagnostic],
    *,
    message: str | None = None,
) -> None:
    diags.append(
        Diagnostic(
            code=ErrorCode.V10C_FIELD_DRIFT,
            invariant="V10c",
            message=message or f"V10c drift on witness.selected.stall_verdict.{field_name}",
            location=f"witness.selected.stall_verdict.{field_name}",
            expected=str(expected),
            actual=str(actual),
        )
    )


def _check_parity_exact(
    field_name: str,
    side: str,
    ir_val: object,
    witness_val: object,
    diags: list[Diagnostic],
) -> None:
    if type(ir_val) is not type(witness_val) or ir_val != witness_val:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message=f"V10c field mismatch on {side}.{field_name}",
                location=f"{side}.{field_name}",
                expected=str(witness_val),
                actual=str(ir_val),
            )
        )


def _check_parity_float(
    field_name: str,
    side: str,
    ir_val: JsonValue,
    witness_val: JsonValue,
    diags: list[Diagnostic],
) -> None:
    f_ir = _as_float(ir_val)
    f_wit = _as_float(witness_val)
    if f_ir is None or f_wit is None or abs(f_ir - f_wit) > _V10C_FLOAT_TOL:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message=f"V10c float drift (> 1e-15) on {side}.{field_name}",
                location=f"{side}.{field_name}",
                expected=str(witness_val),
                actual=str(ir_val),
            )
        )


def check_witness_invariants(
    module: MlirModule,
    witness: Mapping[str, JsonValue],
    *,
    qir_bundle: QirModuleBundle | None = None,
) -> WitnessCheckOutcome:
    """Run V10a (witness self-hash), V10b (pre-stamp IR/QIR hashes), and V10c (11-field parity)."""
    diags: list[Diagnostic] = []

    computed_witness_hash = compute_witness_hash(witness)
    computed_ir_hash = compute_verified_ir_hash(module)
    computed_qir_hash: str | None = None

    if qir_bundle is not None:
        from qt_ltc.qir.projector import projection_to_dict

        computed_qir_hash = sha256_jcs(projection_to_dict(qir_bundle.projection))

    # --- V10a: Witness self-binding ---
    wit_self = witness.get("witness_hash")
    if wit_self != computed_witness_hash:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10A_WITNESS_HASH_MISMATCH,
                invariant="V10a",
                message="witness.witness_hash does not match sha256(jcs(witness \\ {'witness_hash'}))",
                location="witness.witness_hash",
                expected=computed_witness_hash,
                actual=str(wit_self),
            )
        )
    if module.admitted.witness_hash != computed_witness_hash:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10A_WITNESS_HASH_MISMATCH,
                invariant="V10a",
                message="#ltc.admitted_contract.witness_hash does not match computed witness_hash",
                location="mlir.admitted.witness_hash",
                expected=computed_witness_hash,
                actual=module.admitted.witness_hash,
            )
        )
    if qir_bundle is not None and qir_bundle.stamped_witness_hash != computed_witness_hash:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10A_WITNESS_HASH_MISMATCH,
                invariant="V10a",
                message="!qir.ltc.admitted[11] does not match computed witness_hash",
                location="qir.admitted[11]",
                expected=computed_witness_hash,
                actual=qir_bundle.stamped_witness_hash,
            )
        )

    # --- V10b: Pre-stamp MLIR and QIR binding ---
    wit_ir_hash = witness.get("verified_ir_hash")
    if wit_ir_hash != computed_ir_hash:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10B_IR_HASH_MISMATCH,
                invariant="V10b",
                message="witness.verified_ir_hash does not match canonical pre-stamp MLIR digest",
                location="witness.verified_ir_hash",
                expected=computed_ir_hash,
                actual=str(wit_ir_hash),
            )
        )

    artifact_scope = witness.get("artifact_scope")
    wit_qir_hash = witness.get("verified_qir_hash")
    if qir_bundle is not None:
        mlir_fns = {f.sym_name for f in module.functions}
        qir_fns = {f.name for f in qir_bundle.projection.functions}
        if mlir_fns != qir_fns:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V10C_FUNCTION_SET_MISMATCH,
                    invariant="V10c",
                    message="Defined function symbol set differs between MLIR module and lowered QIR",
                    location="qir.functions",
                    expected=str(sorted(mlir_fns)),
                    actual=str(sorted(qir_fns)),
                )
            )
        if artifact_scope != "mlir_and_qir" or wit_qir_hash is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V10B_SCOPE_MISMATCH,
                    invariant="V10b",
                    message=(
                        "QIR verification requires artifact_scope='mlir_and_qir' and "
                        "non-null verified_qir_hash"
                    ),
                    location="witness.artifact_scope",
                    expected="mlir_and_qir",
                    actual=str(artifact_scope),
                )
            )
        elif wit_qir_hash != computed_qir_hash:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V10B_QIR_HASH_MISMATCH,
                    invariant="V10b",
                    message="witness.verified_qir_hash does not match qir_ltc_projection_jcs_v1 digest",
                    location="witness.verified_qir_hash",
                    expected=computed_qir_hash,
                    actual=str(wit_qir_hash),
                )
            )

    # --- V10c: 11-field semantic parity map ---
    selected = witness.get("selected")
    if not isinstance(selected, Mapping):
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message="Witness selected record is missing or null for admitted IR",
                location="witness.selected",
            )
        )
        return WitnessCheckOutcome(
            diagnostics=_dedup_diagnostics(diags),
            computed_ir_hash=computed_ir_hash,
            computed_qir_hash=computed_qir_hash,
            computed_witness_hash=computed_witness_hash,
        )

    arith = selected.get("arithmetic")
    if not isinstance(arith, Mapping):
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message="Witness selected.arithmetic record is missing",
                location="witness.selected.arithmetic",
            )
        )
        return WitnessCheckOutcome(
            diagnostics=_dedup_diagnostics(diags),
            computed_ir_hash=computed_ir_hash,
            computed_qir_hash=computed_qir_hash,
            computed_witness_hash=computed_witness_hash,
        )

    adm = module.admitted
    mlir_exact_pairs: list[tuple[str, object, object]] = [
        ("profile_hash", adm.profile_hash, selected.get("profile_hash")),
        ("admitted_d", adm.admitted_d, selected.get("admitted_d")),
        ("admitted_pool", adm.admitted_pool, selected.get("admitted_pool")),
        ("D_buf_cyc", adm.D_buf_cyc, selected.get("D_buf_cyc")),
        ("H_max_cyc", adm.H_max_cyc, selected.get("H_max_cyc")),
        ("spec_cap_cyc", adm.spec_cap_cyc, selected.get("spec_cap_cyc")),
        ("T_prog_cyc", adm.T_prog_cyc, selected.get("T_prog_cyc")),
        ("M_max", adm.M_max, selected.get("M_max")),
        ("template_lut_sym", adm.template_lut_sym, selected.get("template_lut_sym")),
    ]
    for name, ir_val, wit_val in mlir_exact_pairs:
        _check_parity_exact(name, "mlir.admitted", ir_val, wit_val, diags)

    _check_parity_float("eps_wc", "mlir.admitted", adm.eps_wc, arith.get("eps_wc"), diags)
    _check_parity_float("eps_slack", "mlir.admitted", adm.eps_slack, arith.get("eps_slack"), diags)

    if "resid_tmpl_id" in selected:
        _check_parity_exact(
            "resid_tmpl_id",
            "mlir.module",
            module.resid_tmpl_id,
            selected.get("resid_tmpl_id"),
            diags,
        )

    stall_verdict = selected.get("stall_verdict")
    computed_r_cyc = compute_r_cyc_resid_rate(module)
    if not isinstance(stall_verdict, Mapping):
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message="Witness selected.stall_verdict record is missing",
                location="witness.selected.stall_verdict",
            )
        )
    else:
        auth_mode = module.stall_model.mode
        sv_mode = stall_verdict.get("mode")
        if sv_mode != auth_mode:
            _append_stall_verdict_drift("mode", auth_mode, sv_mode, diags)

        # An ADMIT witness must carry a passing stall verdict for every mode.
        if witness.get("verdict") == "ADMIT" and stall_verdict.get("passed") is not True:
            _append_stall_verdict_drift(
                "passed",
                True,
                stall_verdict.get("passed"),
                diags,
                message=("Witness stall_verdict.passed must be True in an ADMIT witness"),
            )

        if computed_r_cyc is not None and (
            auth_mode == "timeout" or "r_cyc_resid_wc" in stall_verdict
        ):
            _check_parity_float(
                "stall_verdict.r_cyc_resid_wc",
                "mlir.admitted",
                computed_r_cyc,
                stall_verdict.get("r_cyc_resid_wc"),
                diags,
            )

        k_merges_ir, required_pool_auth, max_merge_end_auth = extract_merge_scalars(
            module.functions,
            module.admitted.admitted_d,
        )

        if auth_mode == "timeout":
            gamma_auth = module.stall_model.gamma_timeout
            gamma_wit_raw = stall_verdict.get("gamma_timeout")
            if not _float_values_match(gamma_auth, gamma_wit_raw):
                _append_stall_verdict_drift(
                    "gamma_timeout",
                    gamma_auth,
                    gamma_wit_raw,
                    diags,
                )
            w_auth = module.stall_model.W_max_cyc
            w_wit = stall_verdict.get("W_max_cyc")
            if not (
                _is_plain_int(w_auth)
                and _is_plain_int(w_wit)
                and isinstance(w_auth, int)
                and isinstance(w_wit, int)
                and w_wit == w_auth
            ):
                _append_stall_verdict_drift("W_max_cyc", w_auth, w_wit, diags)

            k_wit = stall_verdict.get("K_merges")
            k_wit_valid = _is_plain_int(k_wit) and isinstance(k_wit, int) and k_wit >= 0
            k_auth = max(k_merges_ir, k_wit if k_wit_valid and isinstance(k_wit, int) else 0)
            if not k_wit_valid or not isinstance(k_wit, int) or k_wit != k_auth:
                _append_stall_verdict_drift("K_merges", k_auth, k_wit, diags)

            pr_wit = _as_float(stall_verdict.get("pr_any_timeout"))
            gamma_auth_f = _as_float(gamma_auth)
            if (
                pr_wit is not None
                and gamma_auth_f is not None
                and pr_wit > gamma_auth_f + _V10C_FLOAT_TOL
            ):
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                        invariant="V9",
                        message=(
                            "Witness stall_verdict.pr_any_timeout exceeds authoritative "
                            "gamma_timeout"
                        ),
                        location="witness.selected.stall_verdict.pr_any_timeout",
                        expected=f"<= {gamma_auth_f:.16g}",
                        actual=f"{pr_wit:.16g}",
                    )
                )

            w_auth_float = _as_float(w_auth)
            if computed_r_cyc is not None and w_auth_float is not None:
                expected_wait = float(k_auth) * w_auth_float * computed_r_cyc
                if math.isfinite(expected_wait):
                    wit_wait = _as_float(stall_verdict.get("wait_hazard_det"))
                    if wit_wait is None or abs(wit_wait - expected_wait) > _V10C_FLOAT_TOL:
                        _append_stall_verdict_drift(
                            "wait_hazard_det",
                            f"{expected_wait:.16g}",
                            stall_verdict.get("wait_hazard_det"),
                            diags,
                            message=(
                                "Witness stall_verdict.wait_hazard_det drifts from "
                                "authoritative K_merges * W_max_cyc * r_cyc_resid_wc"
                            ),
                        )
                    auth_slack = _as_float(module.admitted.eps_slack)
                    if auth_slack is not None:
                        if wit_wait is not None and wit_wait > auth_slack + _V10C_FLOAT_TOL:
                            diags.append(
                                Diagnostic(
                                    code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                                    invariant="V9",
                                    message=(
                                        "Witness stall_verdict.wait_hazard_det exceeds "
                                        "authoritative eps_slack"
                                    ),
                                    location="witness.selected.stall_verdict.wait_hazard_det",
                                    expected=f"<= {auth_slack:.16g}",
                                    actual=f"{wit_wait:.16g}",
                                )
                            )
                        elif expected_wait > auth_slack + _V10C_FLOAT_TOL:
                            diags.append(
                                Diagnostic(
                                    code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                                    invariant="V9",
                                    message=("Authoritative timeout wait hazard exceeds eps_slack"),
                                    location="witness.selected.stall_verdict.wait_hazard_det",
                                    expected=f"<= {auth_slack:.16g}",
                                    actual=f"{expected_wait:.16g}",
                                )
                            )
        elif auth_mode == "prefill":
            for field_name, auth_value in (
                ("K_merges", k_merges_ir),
                ("required_pool", required_pool_auth),
                ("last_merge_end_cyc", max_merge_end_auth),
            ):
                wit_value = stall_verdict.get(field_name)
                if not (
                    _is_plain_int(wit_value)
                    and isinstance(wit_value, int)
                    and wit_value == auth_value
                ):
                    _append_stall_verdict_drift(
                        field_name,
                        auth_value,
                        wit_value,
                        diags,
                    )
            expected_ttl = compute_t_expire_cyc(module.policy, module.profile.tau_se_ns)
            wit_ttl = stall_verdict.get("t_expire_cyc")
            if expected_ttl is not None and (
                not _is_plain_int(wit_ttl)
                or not isinstance(wit_ttl, int)
                or wit_ttl != expected_ttl
            ):
                _append_stall_verdict_drift(
                    "t_expire_cyc",
                    expected_ttl,
                    wit_ttl,
                    diags,
                )
        elif auth_mode == "correlated_queue_plugin":
            plugin_auth = module.stall_model.plugin_id
            plugin_wit = stall_verdict.get("plugin_id")
            if plugin_wit != plugin_auth:
                _append_stall_verdict_drift(
                    "plugin_id",
                    plugin_auth,
                    plugin_wit,
                    diags,
                )
            gamma_stall_auth = module.stall_model.gamma_stall
            gamma_stall_wit = stall_verdict.get("gamma_stall")
            if not _float_values_match(gamma_stall_auth, gamma_stall_wit):
                _append_stall_verdict_drift(
                    "gamma_stall",
                    gamma_stall_auth,
                    gamma_stall_wit,
                    diags,
                )
            if stall_verdict.get("soundness_certified") is not True:
                _append_stall_verdict_drift(
                    "soundness_certified",
                    True,
                    stall_verdict.get("soundness_certified"),
                    diags,
                    message=(
                        "Witness stall_verdict.soundness_certified must be True for a "
                        "correlated_queue_plugin admission"
                    ),
                )
            tail_wit = _as_float(stall_verdict.get("tail_prob_upper"))
            gamma_stall_auth_f = _as_float(gamma_stall_auth)
            if tail_wit is None or tail_wit < 0.0 or tail_wit > 1.0:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                        invariant="V9",
                        message=(
                            "Witness stall_verdict.tail_prob_upper must be a finite "
                            "probability in [0, 1]"
                        ),
                        location="witness.selected.stall_verdict.tail_prob_upper",
                        expected="finite probability in [0, 1]",
                        actual=repr(stall_verdict.get("tail_prob_upper")),
                    )
                )
            elif gamma_stall_auth_f is not None and tail_wit > gamma_stall_auth_f + _V10C_FLOAT_TOL:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                        invariant="V9",
                        message=(
                            "Witness stall_verdict.tail_prob_upper exceeds authoritative "
                            "gamma_stall"
                        ),
                        location="witness.selected.stall_verdict.tail_prob_upper",
                        expected=f"<= {gamma_stall_auth_f:.16g}",
                        actual=f"{tail_wit:.16g}",
                    )
                )

    if qir_bundle is not None:
        q = qir_bundle.admitted_tuple
        qir_exact_pairs: list[tuple[str, object, object]] = [
            ("profile_hash[0]", q[0], selected.get("profile_hash")),
            ("admitted_d[1]", q[1], selected.get("admitted_d")),
            ("admitted_pool[2]", q[2], selected.get("admitted_pool")),
            ("D_buf_cyc[3]", q[3], selected.get("D_buf_cyc")),
            ("H_max_cyc[4]", q[4], selected.get("H_max_cyc")),
            ("spec_cap_cyc[5]", q[5], selected.get("spec_cap_cyc")),
            ("T_prog_cyc[6]", q[6], selected.get("T_prog_cyc")),
            ("M_max[7]", q[7], selected.get("M_max")),
            ("template_lut_sym[10]", q[10], selected.get("template_lut_sym")),
        ]
        for name, q_val, wit_val in qir_exact_pairs:
            _check_parity_exact(name, "qir.admitted", q_val, wit_val, diags)

        _check_parity_float("eps_wc[8]", "qir.admitted", q[8], arith.get("eps_wc"), diags)
        _check_parity_float("eps_slack[9]", "qir.admitted", q[9], arith.get("eps_slack"), diags)

    return WitnessCheckOutcome(
        diagnostics=_dedup_diagnostics(diags),
        computed_ir_hash=computed_ir_hash,
        computed_qir_hash=computed_qir_hash,
        computed_witness_hash=computed_witness_hash,
    )
