from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.core import (
    LTC_TYPE_TO_LLVM_KIND,
    MAX_SAFE_INT,
    MIN_SAFE_INT,
    ErrorCode,
    LtcError,
    canonicalize_jcs,
    compute_witness_hash,
    format_f64_hex,
    is_valid_ltc_type,
    llvm_type_kind,
    parse_f64_literal,
    sha256_bytes,
    sha256_jcs,
)
from qt_ltc.core.jcs_hash import JsonValue

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "src" / "qt_ltc" / "core"
VALID_WITNESS_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.witness.json"
)

FORBIDDEN_CORE_IMPORTS = frozenset({"stim", "pymatching", "llvmlite", "numpy", "scipy"})


def test_core_has_zero_forbidden_imports() -> None:
    """Enforce docs/ARCHITECTURE.md Section 1 import boundary on core/."""
    py_files = sorted(CORE_DIR.glob("*.py"))
    assert len(py_files) >= 5

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_CORE_IMPORTS, f"{py_file.name} imports {top}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                assert top not in FORBIDDEN_CORE_IMPORTS, f"{py_file.name} imports {top}"


@pytest.mark.parametrize(
    ("decimal_val", "expected_hex"),
    [
        (0.0, "0x0000000000000000"),
        (-0.0, "0x0000000000000000"),
        (1.0e-3, "0x3f50624dd2f1a9fc"),
        (1.0e-2, "0x3f847ae147ae147b"),
        (0.25, "0x3fd0000000000000"),
        (0.85, "0x3feb333333333333"),
        (1.0, "0x3ff0000000000000"),
        (250.0, "0x406f400000000000"),
        (25000.0, "0x40d86a0000000000"),
    ],
)
def test_hexfloat_table_1_6_vectors_and_roundtrip(decimal_val: float, expected_hex: str) -> None:
    encoded = format_f64_hex(decimal_val)
    assert encoded == expected_hex

    decoded = parse_f64_literal(encoded)
    assert decoded == decimal_val
    assert format_f64_hex(decoded) == expected_hex


@pytest.mark.parametrize("bad_val", [math.nan, math.inf, -math.inf])
def test_hexfloat_rejects_non_finite(bad_val: float) -> None:
    with pytest.raises(LtcError) as exc_info:
        format_f64_hex(bad_val)
    assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX


@pytest.mark.parametrize(
    "bad_literal",
    [
        "0x1234",
        "0x7ff8000000000000",  # IEEE-754 quiet NaN
        "0x7ff0000000000000",  # IEEE-754 +Inf
        "0xfff0000000000000",  # IEEE-754 -Inf
        "not_a_float",
        "nan",
        "inf",
    ],
)
def test_parse_f64_literal_rejects_invalid_inputs(bad_literal: str) -> None:
    with pytest.raises(LtcError) as exc_info:
        parse_f64_literal(bad_literal)
    assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX


def test_jcs_canonicalization_sorts_keys_and_matches_key_permutations() -> None:
    doc_a: dict[str, JsonValue] = {"z": 1, "a": [True, False, None, {"b": 0.01, "a": 9}]}
    doc_b: dict[str, JsonValue] = {"a": [True, False, None, {"a": 9, "b": 1.0e-2}], "z": 1}

    bytes_a = canonicalize_jcs(doc_a)
    bytes_b = canonicalize_jcs(doc_b)

    assert bytes_a == b'{"a":[true,false,null,{"a":9,"b":0.01}],"z":1}'
    assert bytes_a == bytes_b
    assert sha256_jcs(doc_a) == sha256_jcs(doc_b)
    assert sha256_bytes(bytes_a) == sha256_jcs(doc_a)


@pytest.mark.parametrize(
    "unsafe_int",
    [
        MAX_SAFE_INT + 1,
        MIN_SAFE_INT - 1,
        10**18,
    ],
)
def test_jcs_rejects_integers_outside_ijon_safe_range(unsafe_int: int) -> None:
    payload: dict[str, JsonValue] = {"T_prog_cyc": unsafe_int}
    with pytest.raises(LtcError) as exc_info:
        canonicalize_jcs(payload)
    assert exc_info.value.diagnostic.code == ErrorCode.JCS_UNSAFE_INTEGER


def test_jcs_accepts_exact_ijon_boundaries() -> None:
    payload: dict[str, JsonValue] = {"min": MIN_SAFE_INT, "max": MAX_SAFE_INT}
    raw = canonicalize_jcs(payload)
    assert raw == b'{"max":9007199254740991,"min":-9007199254740991}'


def test_compute_witness_hash_omits_witness_hash_key() -> None:
    raw_witness = cast(dict[str, Any], json.loads(VALID_WITNESS_PATH.read_text(encoding="utf-8")))
    digest_1 = compute_witness_hash(raw_witness)
    assert digest_1.startswith("sha256:")
    assert len(digest_1) == 71

    modified_stamp = dict(raw_witness)
    modified_stamp["witness_hash"] = "sha256:" + ("0" * 64)
    assert compute_witness_hash(modified_stamp) == digest_1

    no_stamp = {k: v for k, v in raw_witness.items() if k != "witness_hash"}
    assert compute_witness_hash(no_stamp) == digest_1


def test_ltc_type_to_llvm_kind_mapping_is_single_sourced() -> None:
    from qt_ltc.core.model import FactorySlotType, LqubitType, SeamBatchType

    assert {
        LqubitType: "ptr",
        FactorySlotType: "ptr",
        SeamBatchType: "ptr",
        "i1": "i1",
        "i32": "i32",
        "i64": "i64",
        "f64": "f64",
    } == LTC_TYPE_TO_LLVM_KIND
    assert llvm_type_kind(LqubitType(family="rotated_surface", d=9, orient="xz")) == "ptr"
    assert llvm_type_kind(FactorySlotType(kind="magic_t", phase="isolated")) == "ptr"
    assert llvm_type_kind(SeamBatchType(d_s=9, mode="full_batch", batch_size=153)) == "ptr"
    assert llvm_type_kind("i1") == "i1"
    assert llvm_type_kind("i32") == "i32"
    assert llvm_type_kind("i64") == "i64"
    assert llvm_type_kind("f64") == "f64"
    assert is_valid_ltc_type(LqubitType(family="rotated_surface", d=9, orient="xz"))
    assert is_valid_ltc_type(LqubitType(family="q412", d=2, orient="iso"))
    assert is_valid_ltc_type(FactorySlotType(kind="magic_t", phase="isolated"))
    assert is_valid_ltc_type(SeamBatchType(d_s=9, mode="full_batch", batch_size=153))
    for valid_scalar in ("i1", "i32", "i64", "f64"):
        assert is_valid_ltc_type(valid_scalar)
    assert not is_valid_ltc_type("i8")
    assert not is_valid_ltc_type(cast(Any, 3))

    invalid_types: list[Any] = [
        cast(Any, "i8"),
        LqubitType(family=cast(Any, "bogus"), d=-7, orient=cast(Any, "zz")),
        LqubitType(family="rotated_surface", d=0, orient="xz"),
        LqubitType(family="rotated_surface", d=True, orient="xz"),
        FactorySlotType(kind=cast(Any, "bogus"), phase=cast(Any, "bogus")),
        SeamBatchType(d_s=-1, mode=cast(Any, "bogus"), batch_size=0),
    ]
    for invalid_ty in invalid_types:
        assert not is_valid_ltc_type(invalid_ty)
        with pytest.raises(LtcError) as exc_info:
            llvm_type_kind(invalid_ty)
        assert exc_info.value.diagnostic.code == ErrorCode.LTC_OP_TYPE_MISMATCH
        assert exc_info.value.diagnostic.invariant == "TYPING"
        assert "Unsupported or malformed LTC type" in exc_info.value.diagnostic.message
