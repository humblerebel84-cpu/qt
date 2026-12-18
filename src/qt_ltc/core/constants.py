from __future__ import annotations

import math

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.model import (
    FactorySlotType,
    LqubitType,
    LtcType,
    RendezvousPolicy,
    SeamBatchType,
)

LTC_TYPE_TO_LLVM_KIND: dict[object, str] = {
    LqubitType: "ptr",
    FactorySlotType: "ptr",
    SeamBatchType: "ptr",
    "i1": "i1",
    "i32": "i32",
    "i64": "i64",
    "f64": "f64",
}

_VALID_LTC_SCALARS: frozenset[str] = frozenset({"i1", "i32", "i64", "f64"})
_VALID_LQUBIT_FAMILIES: frozenset[str] = frozenset({"rotated_surface", "q412"})
_VALID_LQUBIT_ORIENTS: frozenset[str] = frozenset({"xz", "zx", "iso"})
_VALID_FACTORY_KINDS: frozenset[str] = frozenset({"magic_t", "magic_ccz"})
_VALID_FACTORY_PHASES: frozenset[str] = frozenset({"isolated", "merge_committed", "entangled"})
_VALID_SEAM_MODES: frozenset[str] = frozenset({"full_batch", "refill"})


def _is_pos_int(v: object) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _is_allowed_str(v: object, allowed: frozenset[str]) -> bool:
    return isinstance(v, str) and v in allowed


def is_valid_ltc_type(ty: object) -> bool:
    """Return whether ``ty`` is a supported and well-formed LTC MLIR type value."""
    if isinstance(ty, str):
        return ty in _VALID_LTC_SCALARS
    if isinstance(ty, LqubitType):
        return (
            _is_allowed_str(ty.family, _VALID_LQUBIT_FAMILIES)
            and _is_allowed_str(ty.orient, _VALID_LQUBIT_ORIENTS)
            and _is_pos_int(ty.d)
        )
    if isinstance(ty, FactorySlotType):
        return _is_allowed_str(ty.kind, _VALID_FACTORY_KINDS) and _is_allowed_str(
            ty.phase, _VALID_FACTORY_PHASES
        )
    if isinstance(ty, SeamBatchType):
        return (
            _is_allowed_str(ty.mode, _VALID_SEAM_MODES)
            and _is_pos_int(ty.d_s)
            and _is_pos_int(ty.batch_size)
        )
    return False


def llvm_type_kind(ty: LtcType) -> str:
    """Map an MLIR LTC type to its lowered LLVM kind string (shared emitter/verifier contract)."""
    if not is_valid_ltc_type(ty):
        raise LtcError.create(
            ErrorCode.LTC_OP_TYPE_MISMATCH,
            "TYPING",
            f"Unsupported or malformed LTC type {ty!r}",
        )
    key: object = ty if isinstance(ty, str) else type(ty)
    kind = LTC_TYPE_TO_LLVM_KIND.get(key)
    if kind is None:
        raise LtcError.create(
            ErrorCode.LTC_OP_TYPE_MISMATCH,
            "TYPING",
            f"Unsupported or malformed LTC type {ty!r}",
        )
    return kind


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def compute_t_expire_cyc(policy: RendezvousPolicy, tau_se_ns: int) -> int | None:
    """Compute SPEC Section 3 comm-buffer TTL floor, returning None for invalid inputs."""
    policy_obj: object = policy
    if not isinstance(policy_obj, RendezvousPolicy):
        return None
    policy = policy_obj
    if isinstance(tau_se_ns, bool) or not isinstance(tau_se_ns, int) or tau_se_ns <= 0:
        return None
    raw_tau_coh = _finite_float(policy.tau_coh_us)
    raw_f0 = _finite_float(policy.f0_nominal)
    raw_f_discard = _finite_float(policy.f_discard)
    if raw_tau_coh is None or raw_f0 is None or raw_f_discard is None:
        return None
    if raw_tau_coh <= 0.0 or raw_f_discard <= 0.25 or raw_f0 <= 0.25:
        return None
    try:
        ratio = (raw_f0 - 0.25) / (raw_f_discard - 0.25)
        if not math.isfinite(ratio):
            return None
        if ratio <= 1.0:
            return 0
        tau_coh_cyc = (raw_tau_coh * 1000.0) / float(tau_se_ns)
        log_ratio = math.log(ratio)
        if not math.isfinite(tau_coh_cyc) or not math.isfinite(log_ratio):
            return None
        raw = tau_coh_cyc * log_ratio
        if not math.isfinite(raw):
            return None
        return math.floor(raw)
    except (OverflowError, ValueError, ZeroDivisionError):
        return None


ALLOWED_CLIFFORD_GATES: frozenset[str] = frozenset(
    {"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg"}
)

ALLOWED_LTC_CALLEES: frozenset[str] = frozenset(
    {
        "__quantum__ltc__code_convert",
        "__quantum__ltc__patch_rotate",
        "__quantum__ltc__remote_seam_merge",
        "__quantum__ltc__t_inject",
        *(f"__quantum__ltc__cond_{gate.lower()}" for gate in ALLOWED_CLIFFORD_GATES),
    }
)

ALLOWED_LTC_OPS: frozenset[str] = frozenset(
    {
        "ltc.code_convert",
        "ltc.patch_rotate",
        "ltc.remote_seam_merge",
        "ltc.t_inject",
        "ltc.cond_clifford",
    }
)

ALLOWED_CFG_TERMINATORS: frozenset[str] = frozenset(
    {
        "func.return",
        "cf.br",
        "cf.cond_br",
        "cf.switch",
    }
)

CFG_BRANCH_OPS: frozenset[str] = frozenset({"cf.br", "cf.cond_br", "cf.switch"})

ALLOWED_MLIR_OPS: frozenset[str] = ALLOWED_LTC_OPS | ALLOWED_CFG_TERMINATORS


def unsupported_mlir_op_message(op_name: str) -> str:
    """Return deterministic diagnostic text for an MLIR op outside the closed allowlist."""
    if op_name.startswith("scf."):
        return (
            f"Structured MLIR op {op_name!r} is unsupported in ltc v1.0; lower structured "
            "control flow with --convert-scf-to-cf before qt-ltc verify"
        )
    return (
        f"MLIR op {op_name!r} is outside the closed ltc v1.0 MLIR op allowlist; "
        "verified modules must be directly lowerable to QIR"
    )


def region_carrying_op_message(op_name: str) -> str:
    """Return deterministic diagnostic text for a region-carrying op outside the allowlist."""
    return (
        f"Region-carrying MLIR op {op_name!r} is outside the closed ltc v1.0 MLIR op "
        "allowlist; verified modules must be directly lowerable to QIR"
    )


def switch_case_bounds(bit_width: int) -> tuple[int, int]:
    """Return inclusive (min_val, max_val) representable losslessly for integer i<bit_width>."""
    if bit_width == 1:
        return (0, 1)
    half = 1 << (bit_width - 1)
    return (-half, half - 1)
