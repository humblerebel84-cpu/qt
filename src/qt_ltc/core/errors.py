from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class ErrorCode(StrEnum):
    """Normative diagnostic error codes defined in docs/ARCHITECTURE.md Section 4."""

    # Parsing, Schema, and Serialization
    PARSE_MLIR_SYNTAX = "PARSE_MLIR_SYNTAX"
    PARSE_MLIR_NON_SYMBOL_TOP_OP = "PARSE_MLIR_NON_SYMBOL_TOP_OP"
    PARSE_LLVM_SYNTAX = "PARSE_LLVM_SYNTAX"
    SCHEMA_VALIDATION_FAILED = "SCHEMA_VALIDATION_FAILED"
    JCS_UNSAFE_INTEGER = "JCS_UNSAFE_INTEGER"
    VERSION_UNSUPPORTED = "VERSION_UNSUPPORTED"
    CLI_IO_ERROR = "CLI_IO_ERROR"

    # LTC Op Structural & Typing Invariants
    LTC_OP_ARITY_MISMATCH = "LTC_OP_ARITY_MISMATCH"
    LTC_OP_TYPE_MISMATCH = "LTC_OP_TYPE_MISMATCH"
    LTC_INVALID_GATE = "LTC_INVALID_GATE"
    LTC_CFG_MALFORMED = "LTC_CFG_MALFORMED"
    LTC_UNDEFINED_SSA = "LTC_UNDEFINED_SSA"
    LTC_UNDEFINED_BLOCK = "LTC_UNDEFINED_BLOCK"
    LTC_DUPLICATE_SSA = "LTC_DUPLICATE_SSA"

    # Verifier Invariants V1-V10c
    V1_PROFILE_HASH_MISMATCH = "V1_PROFILE_HASH_MISMATCH"
    V1_DISTANCE_MISMATCH = "V1_DISTANCE_MISMATCH"
    V1_INVALID_K_RESID = "V1_INVALID_K_RESID"
    V1_EMPTY_FAULT_CLASSES = "V1_EMPTY_FAULT_CLASSES"
    V1_INVALID_ACTIVE_PATCHES = "V1_INVALID_ACTIVE_PATCHES"

    V2_DEFF_BELOW_FLOOR = "V2_DEFF_BELOW_FLOOR"
    V2_INVALID_WCUT = "V2_INVALID_WCUT"
    V2_TDEC_BELOW_BASELINE = "V2_TDEC_BELOW_BASELINE"
    V2_DUPLICATE_TEMPLATE_ID = "V2_DUPLICATE_TEMPLATE_ID"
    V2_UNKNOWN_RESID_TMPL = "V2_UNKNOWN_RESID_TMPL"
    V2_INVALID_RESID_TMPL = "V2_INVALID_RESID_TMPL"
    V2_INVALID_P_CYC = "V2_INVALID_P_CYC"
    V2_INVALID_D_EPS_DROP = "V2_INVALID_D_EPS_DROP"

    V3_DBUF_UNDERPROVISIONED = "V3_DBUF_UNDERPROVISIONED"
    V3_DBUF_EXCEEDS_HW_MAX = "V3_DBUF_EXCEEDS_HW_MAX"

    V4_SPECCAP_MISMATCH = "V4_SPECCAP_MISMATCH"
    V4_SINK_EXCEEDS_SPECCAP = "V4_SINK_EXCEEDS_SPECCAP"

    V5_BUDGET_NOT_CONSERVED = "V5_BUDGET_NOT_CONSERVED"
    V5_NEGATIVE_SLACK = "V5_NEGATIVE_SLACK"

    V6_SCHEDULE_UNVERIFIED = "V6_SCHEDULE_UNVERIFIED"
    V6_SUFFIX_NON_MONOTONE = "V6_SUFFIX_NON_MONOTONE"

    V7_PATCH_TYPE_MISMATCH = "V7_PATCH_TYPE_MISMATCH"
    V7_SEAM_BATCH_TOO_SMALL = "V7_SEAM_BATCH_TOO_SMALL"

    V8_SLOT_LINEARITY_VIOLATION = "V8_SLOT_LINEARITY_VIOLATION"

    V9_PREFILL_POOL_INSUFFICIENT = "V9_PREFILL_POOL_INSUFFICIENT"
    V9_PREFILL_TTL_EXCEEDED = "V9_PREFILL_TTL_EXCEEDED"
    V9_TIMEOUT_GAMMA_MISSING = "V9_TIMEOUT_GAMMA_MISSING"
    V9_TIMEOUT_HAZARD_EXCEEDS_SLACK = "V9_TIMEOUT_HAZARD_EXCEEDS_SLACK"
    V9_PLUGIN_GAMMA_MISSING = "V9_PLUGIN_GAMMA_MISSING"

    V10A_WITNESS_HASH_MISMATCH = "V10A_WITNESS_HASH_MISMATCH"
    V10B_IR_HASH_MISMATCH = "V10B_IR_HASH_MISMATCH"
    V10B_QIR_HASH_MISMATCH = "V10B_QIR_HASH_MISMATCH"
    V10B_SCOPE_MISMATCH = "V10B_SCOPE_MISMATCH"
    V10C_FIELD_DRIFT = "V10C_FIELD_DRIFT"
    V10C_FUNCTION_SET_MISMATCH = "V10C_FUNCTION_SET_MISMATCH"

    # Default-Deny QIR Projection
    QIR_MISSING_METADATA = "QIR_MISSING_METADATA"
    QIR_PROHIBITED_TYPE = "QIR_PROHIBITED_TYPE"
    QIR_VOID_NON_RETURN = "QIR_VOID_NON_RETURN"
    QIR_NONZERO_ADDRSPACE = "QIR_NONZERO_ADDRSPACE"
    QIR_PROHIBITED_CONSTANT = "QIR_PROHIBITED_CONSTANT"
    QIR_PROHIBITED_GLOBAL = "QIR_PROHIBITED_GLOBAL"
    QIR_PROHIBITED_OPCODE = "QIR_PROHIBITED_OPCODE"
    QIR_INDIRECT_CALL = "QIR_INDIRECT_CALL"
    QIR_VOLATILE_OR_ATOMIC_MEM = "QIR_VOLATILE_OR_ATOMIC_MEM"
    QIR_PROHIBITED_ATTR = "QIR_PROHIBITED_ATTR"
    QIR_PROHIBITED_POISON_FLAG = "QIR_PROHIBITED_POISON_FLAG"
    QIR_PROHIBITED_FASTMATH = "QIR_PROHIBITED_FASTMATH"
    QIR_UNLOWERABLE_OP = "QIR_UNLOWERABLE_OP"
    QIR_INVALID_CALLEE = "QIR_INVALID_CALLEE"

    # Admission Gate & Supervisor Simulator
    WITNESS_POSTCONDITION_FAILED = "WITNESS_POSTCONDITION_FAILED"
    UNREGISTERED_STALL_PLUGIN = "UNREGISTERED_STALL_PLUGIN"
    ADMIT_PROFILE_CATALOG_MISSING = "ADMIT_PROFILE_CATALOG_MISSING"
    ADMIT_NO_FEASIBLE_CANDIDATE = "ADMIT_NO_FEASIBLE_CANDIDATE"
    SIM_TIER1_AFTER_COMMIT = "SIM_TIER1_AFTER_COMMIT"
    SIM_EPOCH_FENCE_UNALIGNED = "SIM_EPOCH_FENCE_UNALIGNED"
    SIM_SEAM_STARVATION = "SIM_SEAM_STARVATION"


@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: ErrorCode
    invariant: str
    message: str
    location: str | None = None
    expected: str | None = None
    actual: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationResult:
    passed: bool
    diagnostics: tuple[Diagnostic, ...]
    computed_ir_hash: str | None = None
    computed_qir_hash: str | None = None
    computed_witness_hash: str | None = None


class LtcError(Exception):
    """Structured exception carrying one or more normative Diagnostics."""

    def __init__(
        self,
        diagnostic: Diagnostic,
        *,
        extra_diagnostics: tuple[Diagnostic, ...] = (),
    ) -> None:
        self.diagnostic = diagnostic
        self.diagnostics: tuple[Diagnostic, ...] = (diagnostic, *extra_diagnostics)
        super().__init__(f"[{diagnostic.code.value}] {diagnostic.message}")

    @classmethod
    def create(
        cls,
        code: ErrorCode,
        invariant: str,
        message: str,
        *,
        location: str | None = None,
        expected: str | None = None,
        actual: str | None = None,
    ) -> LtcError:
        return cls(
            Diagnostic(
                code=code,
                invariant=invariant,
                message=message,
                location=location,
                expected=expected,
                actual=actual,
            )
        )
