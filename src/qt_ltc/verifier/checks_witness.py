from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.jcs_hash import JsonValue, compute_witness_hash, sha256_jcs
from qt_ltc.core.mlir_printer import compute_verified_ir_hash
from qt_ltc.core.model import MlirModule
from qt_ltc.qir.model import QirModuleBundle
from qt_ltc.qir.projector import projection_to_dict
from qt_ltc.verifier.checks_static import compute_r_cyc_resid_rate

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


def _as_float(val: JsonValue) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            fval = float(val)
        except (OverflowError, ValueError):
            return None
        return fval if math.isfinite(fval) else None
    return None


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
    if computed_r_cyc is not None:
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
            _check_parity_float(
                "stall_verdict.r_cyc_resid_wc",
                "mlir.admitted",
                computed_r_cyc,
                stall_verdict.get("r_cyc_resid_wc"),
                diags,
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
