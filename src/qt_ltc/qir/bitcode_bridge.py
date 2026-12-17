from __future__ import annotations

from llvmlite import binding as llvm_binding

from qt_ltc.core.errors import ErrorCode, LtcError


def verify_llvm_ir(llvm_ir_text: str) -> str:
    """Parse textual LLVM IR with llvmlite.binding, verify it, and return normalized text."""
    try:
        mod_ref = llvm_binding.parse_assembly(llvm_ir_text)
        mod_ref.verify()
    except RuntimeError as exc:
        raise LtcError.create(
            ErrorCode.PARSE_LLVM_SYNTAX,
            "LLVM_VERIFY",
            f"LLVM assembly verification failed: {exc}",
        ) from exc
    return str(mod_ref)


def assemble_to_bitcode(llvm_ir_text: str) -> bytes:
    """Parse and verify textual LLVM IR, then serialize to LLVM bitcode bytes."""
    try:
        mod_ref = llvm_binding.parse_assembly(llvm_ir_text)
        mod_ref.verify()
        raw_bc = mod_ref.as_bitcode()
    except RuntimeError as exc:
        raise LtcError.create(
            ErrorCode.PARSE_LLVM_SYNTAX,
            "LLVM_VERIFY",
            f"LLVM bitcode assembly failed: {exc}",
        ) from exc
    if not isinstance(raw_bc, bytes):
        raise LtcError.create(
            ErrorCode.PARSE_LLVM_SYNTAX,
            "LLVM_VERIFY",
            f"Expected bytes from as_bitcode(), got {type(raw_bc).__name__}",
        )
    return raw_bc


def normalize_bitcode_to_ir(bitcode: bytes) -> str:
    """Parse binary LLVM .bc bitcode, verify it, and emit normalized LLVM textual IR."""
    try:
        mod_ref = llvm_binding.parse_bitcode(bitcode)
        mod_ref.verify()
    except RuntimeError as exc:
        raise LtcError.create(
            ErrorCode.PARSE_LLVM_SYNTAX,
            "LLVM_VERIFY",
            f"LLVM bitcode verification failed: {exc}",
        ) from exc
    return str(mod_ref)
