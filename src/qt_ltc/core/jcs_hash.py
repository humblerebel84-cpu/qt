from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence

import jcs

from qt_ltc.core.errors import ErrorCode, LtcError

MAX_SAFE_INT: int = 9_007_199_254_740_991  # 2**53 - 1
MIN_SAFE_INT: int = -9_007_199_254_740_991  # -(2**53) + 1

type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | Sequence[JsonValue] | Mapping[str, JsonValue]


def _validate_ijon_numbers(value: JsonValue, path: str = "$") -> None:
    """Enforce RFC 8785 I-JSON exact IEEE-754 double bounds on all integers."""
    if value is None or isinstance(value, (bool, str)):
        return
    if isinstance(value, int):
        if value < MIN_SAFE_INT or value > MAX_SAFE_INT:
            raise LtcError.create(
                ErrorCode.JCS_UNSAFE_INTEGER,
                "RFC8785_IJSON",
                f"Integer {value} at {path} exceeds I-JSON safe range [{MIN_SAFE_INT}, {MAX_SAFE_INT}]",
                location=path,
                expected=f"[{MIN_SAFE_INT}, {MAX_SAFE_INT}]",
                actual=str(value),
            )
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LtcError.create(
                ErrorCode.JCS_UNSAFE_INTEGER,
                "RFC8785_IJSON",
                f"Non-finite float {value!r} at {path} cannot be canonicalized under JCS",
                location=path,
            )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            if not isinstance(key, str):
                raise LtcError.create(
                    ErrorCode.JCS_UNSAFE_INTEGER,
                    "RFC8785_IJSON",
                    f"Non-string mapping key {key!r} at {path}",
                    location=path,
                )
            _validate_ijon_numbers(item, f"{path}.{key}")
        return
    if isinstance(value, Sequence):
        for idx, item in enumerate(value):
            _validate_ijon_numbers(item, f"{path}[{idx}]")
        return
    raise LtcError.create(
        ErrorCode.JCS_UNSAFE_INTEGER,
        "RFC8785_IJSON",
        f"Unsupported JSON type {type(value).__name__} at {path}",
        location=path,
    )


def canonicalize_jcs(payload: JsonValue) -> bytes:
    """Validate I-JSON numeric safety and return canonical RFC 8785 UTF-8 bytes."""
    _validate_ijon_numbers(payload)
    try:
        raw = jcs.canonicalize(payload)
    except (TypeError, ValueError) as exc:
        raise LtcError.create(
            ErrorCode.JCS_UNSAFE_INTEGER,
            "RFC8785_JCS",
            f"RFC 8785 JCS canonicalization failed: {exc}",
        ) from exc
    if not isinstance(raw, bytes):
        raise LtcError.create(
            ErrorCode.JCS_UNSAFE_INTEGER,
            "RFC8785_JCS",
            f"Expected bytes from jcs.canonicalize, got {type(raw).__name__}",
        )
    return raw


def sha256_bytes(data: bytes) -> str:
    """Return lowercase 'sha256:<64 hex>' digest for raw UTF-8/binary bytes."""
    return f"sha256:{hashlib.sha256(data).hexdigest()}"


def sha256_jcs(payload: JsonValue) -> str:
    """Canonicalize payload per RFC 8785 JCS and return 'sha256:<64 hex>'."""
    return sha256_bytes(canonicalize_jcs(payload))


def compute_witness_hash(witness: Mapping[str, JsonValue]) -> str:
    """Compute V10a witness_hash = sha256(jcs(witness \\ {'witness_hash'}))."""
    unsigned: dict[str, JsonValue] = {
        key: val for key, val in witness.items() if key != "witness_hash"
    }
    return sha256_jcs(unsigned)
