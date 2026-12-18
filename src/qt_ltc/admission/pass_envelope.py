from __future__ import annotations

from qt_ltc.admission.pipeline import EnvelopeSynthResult
from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.model import DefectEnvelope, ProfileFingerprint, TemplateEntry
from qt_ltc.verifier.checks_static import validate_resid_template, validate_template_lut

_VALID_FAULT_CLASSES: frozenset[str] = frozenset({"ancilla", "coupler", "data"})


def run_pass_envelope(
    profile: ProfileFingerprint,
    envelope: DefectEnvelope,
    template_lut: tuple[TemplateEntry, ...],
    *,
    resid_tmpl_id: int | None = None,
) -> EnvelopeSynthResult:
    """Execute Pass 1: validate envelope/LUT/residual binding and derive D_buf_cyc."""
    diags: list[Diagnostic] = []

    if envelope.k_resid < 0 or envelope.k_resid > envelope.k_max:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_INVALID_K_RESID,
                invariant="V1",
                message="envelope.k_resid must satisfy 0 <= k_resid <= k_max",
                location="envelope.k_resid",
                expected=f"0 <= k_resid <= {envelope.k_max}",
                actual=str(envelope.k_resid),
            )
        )
    if len(envelope.classes) == 0 or any(
        fault_class not in _VALID_FAULT_CLASSES for fault_class in envelope.classes
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_EMPTY_FAULT_CLASSES,
                invariant="V1",
                message="envelope.classes must be a non-empty subset of {ancilla, coupler, data}",
                location="envelope.classes",
                actual=str(envelope.classes),
            )
        )
    tau_se_valid = (
        isinstance(profile.tau_se_ns, int)
        and not isinstance(profile.tau_se_ns, bool)
        and profile.tau_se_ns > 0
    )
    if tau_se_valid:
        try:
            float(profile.tau_se_ns)
        except (OverflowError, ValueError):
            tau_se_valid = False
    if not tau_se_valid:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
                invariant="V3",
                message="profile.tau_se_ns must be a positive integer for D_buf_cyc calculation",
                location="profile.tau_se_ns",
                expected="> 0",
                actual=repr(profile.tau_se_ns),
            )
        )

    diags.extend(validate_template_lut(template_lut, profile))

    resolved_id: int | None
    if envelope.k_resid == 0:
        resolved_id = 0 if resid_tmpl_id is None else resid_tmpl_id
    elif envelope.k_resid > 0:
        resolved_id = resid_tmpl_id
        if resolved_id is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_RESID_TMPL,
                    invariant="V2",
                    message="resid_tmpl_id is required when k_resid > 0",
                    location="ltc.resid_tmpl_id",
                    expected="explicit resid_tmpl_id",
                    actual="None",
                )
            )
    else:
        resolved_id = resid_tmpl_id

    p_cyc_resid: float | None = None
    if resolved_id is not None:
        p_cyc_resid, resid_diags = validate_resid_template(
            template_lut,
            envelope,
            profile,
            resolved_id,
        )
        diags.extend(resid_diags)

    required_d_buf_cyc: int | None = None
    if template_lut and tau_se_valid:
        required_d_buf_cyc = max(
            (profile.t_io_ns + profile.t_dec0_ns + tmpl.t_dec_ns + profile.tau_se_ns - 1)
            // profile.tau_se_ns
            for tmpl in template_lut
        )
        if required_d_buf_cyc > profile.D_hw_max_cyc:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V3_DBUF_EXCEEDS_HW_MAX,
                    invariant="V3",
                    message="required D_buf_cyc exceeds profile.D_hw_max_cyc",
                    location="profile.D_hw_max_cyc",
                    expected=f"<= {profile.D_hw_max_cyc}",
                    actual=str(required_d_buf_cyc),
                )
            )

    return EnvelopeSynthResult(
        required_d_buf_cyc=required_d_buf_cyc,
        resid_tmpl_id=resolved_id,
        p_cyc_resid=p_cyc_resid,
        diagnostics=tuple(diags),
    )
