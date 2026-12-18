from __future__ import annotations

import math
import re
import struct

from qt_ltc.core.errors import ErrorCode, LtcError

_HEX_F64_RE = re.compile(r"^0x([0-9a-fA-F]{16})$")


def format_f64_hex(value: float) -> str:
    """Serialize an IEEE-754 binary64 float as lowercase '0x' + 16 hex digits.

    Matches mlir_generic_canonical_ssa_v1 (SPEC Section 9.1) and normalizes -0.0
    to +0.0 ('0x0000000000000000') in alignment with RFC 8785 JCS.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "CANONICAL_F64",
            f"Expected numeric f64 value, got {type(value).__name__}",
        )
    try:
        fval = float(value)
    except (OverflowError, ValueError) as exc:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "CANONICAL_F64",
            f"f64 value out of finite IEEE-754 range: {type(value).__name__}",
        ) from exc
    if not math.isfinite(fval):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "CANONICAL_F64",
            f"Non-finite f64 values (NaN/Inf) are prohibited: {fval!r}",
        )
    if fval == 0.0:
        fval = 0.0
    (bits,) = struct.unpack(">Q", struct.pack(">d", fval))
    return f"0x{bits:016x}"


def parse_f64_literal(literal: str) -> float:
    """Parse either a 16-hex IEEE-754 binary64 literal or a finite decimal float."""
    stripped = literal.strip()
    match = _HEX_F64_RE.fullmatch(stripped)
    if match is not None:
        raw = bytes.fromhex(match.group(1))
        (fval,) = struct.unpack(">d", raw)
        if not math.isfinite(fval):
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "CANONICAL_F64",
                f"Hex float literal decodes to non-finite IEEE-754 value: {stripped}",
            )
        return 0.0 if fval == 0.0 else float(fval)

    if stripped.lower().startswith("0x"):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "CANONICAL_F64",
            f"Invalid IEEE-754 binary64 hex literal (must be 0x + 16 hex digits): {stripped}",
        )

    try:
        fval = float(stripped)
    except (OverflowError, ValueError) as exc:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "CANONICAL_F64",
            f"Malformed f64 literal: {stripped!r}",
        ) from exc

    if not math.isfinite(fval):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "CANONICAL_F64",
            f"Non-finite f64 literal prohibited: {stripped!r}",
        )
    return 0.0 if fval == 0.0 else fval
