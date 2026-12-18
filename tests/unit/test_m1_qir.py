from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.core import ErrorCode, LtcError
from qt_ltc.qir import (
    compute_verified_qir_hash,
    extract_qir_bundle,
    projection_to_dict,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
QIR_DIR = REPO_ROOT / "src" / "qt_ltc" / "qir"
SCHEMAS_DIR = REPO_ROOT / "schemas"
VALID_LL_PATH = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.ll"
INVALID_DIR = REPO_ROOT / "tests" / "fixtures" / "invalid"

FORBIDDEN_QIR_PARSER_IMPORTS = frozenset({"re", "stim", "pymatching", "llvmlite", "numpy", "scipy"})


def _load_valid_ll() -> str:
    return VALID_LL_PATH.read_text(encoding="utf-8")


def _load_qir_schema() -> dict[str, Any]:
    loaded: Any = json.loads(
        (SCHEMAS_DIR / "qir_projection.schema.json").read_text(encoding="utf-8")
    )
    assert isinstance(loaded, dict)
    return loaded


def test_qir_parser_and_projector_have_no_regex_or_forbidden_imports() -> None:
    """Enforce AGENTS.md Rule 2 (no regex) and ARCHITECTURE.md import isolation."""
    for filename in ("model.py", "llvm_lexer.py", "llvm_parser.py", "projector.py"):
        path = QIR_DIR / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_QIR_PARSER_IMPORTS, f"{filename} imports {top}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                assert top not in FORBIDDEN_QIR_PARSER_IMPORTS, f"{filename} imports {top}"


def test_golden_ll_projects_and_validates_against_qir_projection_schema() -> None:
    bundle = extract_qir_bundle(_load_valid_ll())
    proj_dict = projection_to_dict(bundle.projection)

    Draft202012Validator(_load_qir_schema()).validate(proj_dict)

    assert (
        bundle.stamped_witness_hash
        == "sha256:b65634f8ebc0e38eb5fe59620b10bc7188ad06a9b30bdee6703d5643b0df2f12"
    )
    assert len(bundle.admitted_tuple) == 12
    admitted = bundle.projection.module_metadata["admitted"]
    assert isinstance(admitted, list)
    assert admitted[11] == ""
    assert len(bundle.projection.functions) == 1
    fn = bundle.projection.functions[0]
    assert fn.name == "distributed_t_gadget_tail"
    assert fn.params == ("ptr", "ptr", "ptr", "ptr")
    assert len(fn.blocks) == 1
    assert len(fn.blocks[0].ops) == 6  # 5 ltc calls + ret


def test_inv_v1_01_ll_projects_cleanly_for_downstream_v1_verifier() -> None:
    inv_v1_ll = (INVALID_DIR / "INV-V1-01.ll").read_text(encoding="utf-8")
    bundle = extract_qir_bundle(inv_v1_ll)
    Draft202012Validator(_load_qir_schema()).validate(projection_to_dict(bundle.projection))
    assert bundle.admitted_tuple[0] != bundle.profile_tuple[0]


@pytest.mark.parametrize(
    ("fixture_name", "expected_code"),
    [
        ("QIR-NEG-01.ll", ErrorCode.QIR_MISSING_METADATA),
        ("QIR-NEG-02.ll", ErrorCode.QIR_PROHIBITED_TYPE),
        ("QIR-NEG-03.ll", ErrorCode.QIR_VOID_NON_RETURN),
        ("QIR-NEG-04.ll", ErrorCode.QIR_NONZERO_ADDRSPACE),
        ("QIR-NEG-05.ll", ErrorCode.QIR_PROHIBITED_CONSTANT),
        ("QIR-NEG-06.ll", ErrorCode.QIR_PROHIBITED_CONSTANT),
        ("QIR-NEG-07.ll", ErrorCode.QIR_PROHIBITED_GLOBAL),
        ("QIR-NEG-08.ll", ErrorCode.QIR_PROHIBITED_OPCODE),
        ("QIR-NEG-09.ll", ErrorCode.QIR_PROHIBITED_OPCODE),
        ("QIR-NEG-10.ll", ErrorCode.QIR_PROHIBITED_OPCODE),
        ("QIR-NEG-11.ll", ErrorCode.QIR_PROHIBITED_OPCODE),
        ("QIR-NEG-12.ll", ErrorCode.QIR_INDIRECT_CALL),
        ("QIR-NEG-13.ll", ErrorCode.QIR_VOLATILE_OR_ATOMIC_MEM),
        ("QIR-NEG-14.ll", ErrorCode.QIR_PROHIBITED_ATTR),
        ("QIR-NEG-15.ll", ErrorCode.QIR_PROHIBITED_ATTR),
        ("QIR-NEG-16.ll", ErrorCode.QIR_PROHIBITED_POISON_FLAG),
        ("QIR-NEG-17.ll", ErrorCode.QIR_PROHIBITED_POISON_FLAG),
        ("QIR-NEG-18.ll", ErrorCode.QIR_PROHIBITED_FASTMATH),
    ],
)
def test_all_18_qir_neg_fixtures_rejected_with_exact_code(
    fixture_name: str,
    expected_code: ErrorCode,
) -> None:
    text = (INVALID_DIR / fixture_name).read_text(encoding="utf-8")
    with pytest.raises(LtcError) as exc_info:
        extract_qir_bundle(text)
    assert exc_info.value.diagnostic.code == expected_code


@pytest.mark.determinism
def test_det_eq_06_debug_records_and_lifetime_hints_are_stripped() -> None:
    base = _load_valid_ll()
    base_hash = compute_verified_qir_hash(base)

    noisy = (
        'source_filename = "different_host_path.mlir"\n'
        'target datalayout = "e-m:w-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"\n'
        'target triple = "x86_64-pc-windows-msvc"\n'
        "declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture)\n"
        "declare void @llvm.assume(i1)\n"
        + base.replace(
            "entry:\n",
            (
                "entry:\n"
                "  #dbg_value(ptr %q_comp, !98, !DIExpression(), !99)\n"
                "  call void @llvm.lifetime.start.p0(i64 8, ptr %q_comp)\n"
                "  call void @llvm.assume(i1 true)\n"
            ),
            1,
        ).replace(
            "!ltc.comp !13\n",
            "!ltc.comp !13, !dbg !99\n",
        )
        + "\n!llvm.ident = !{!97}\n"
        + '!97 = !{!"clang version 19.1.0"}\n'
        + '!98 = !DILocalVariable(name: "q")\n'
        + "!99 = !DILocation(line: 42, column: 3, scope: !98)\n"
    )
    assert compute_verified_qir_hash(noisy) == base_hash


@pytest.mark.determinism
def test_det_eq_07_metadata_renumbering_and_typed_pointers_normalize_identically() -> None:
    base = _load_valid_ll()
    base_hash = compute_verified_qir_hash(base)

    # Shift all !0.. !21 metadata IDs by +40 and rewrite ptr to LLVM 14 typed %Qubit*
    shifted = base
    for old_id in range(21, -1, -1):
        shifted = shifted.replace(f"!{old_id}", f"!{old_id + 40}")
    typed = "%Qubit = type opaque\n" + shifted.replace("ptr ", "%Qubit* ").replace(
        "(ptr,", "(%Qubit*,"
    ).replace(" ptr)", " %Qubit*)")
    assert compute_verified_qir_hash(typed) == base_hash


@pytest.mark.determinism
def test_det_eq_08_allowlisted_hints_and_nsw_nuw_strip_identically() -> None:
    base = _load_valid_ll()
    base_hash = compute_verified_qir_hash(base)

    hinted = (
        base.replace(
            "call void @__quantum__ltc__code_convert(ptr %q_comm, i32 2, i32 9)",
            "tail call void @__quantum__ltc__code_convert(ptr noundef %q_comm, i32 2, i32 9) willreturn",
            1,
        )
        .replace(
            "%m_bit = call i1 @__quantum__ltc__t_inject(ptr %q_comp, ptr %fac)",
            "%m_bit = call signext i1 @__quantum__ltc__t_inject(ptr nonnull %q_comp, ptr nocapture %fac)",
            1,
        )
        .replace(
            "call void @__quantum__ltc__cond_s(ptr %q_comp, i1 %m_bit)",
            "call void @__quantum__ltc__cond_s(ptr %q_comp, i1 signext %m_bit)",
            1,
        )
    )
    assert compute_verified_qir_hash(hinted) == base_hash

    # Verify add vs add nsw nuw produce identical projections
    with_add = base.replace("ret ptr %q_comp", "%s = add i32 1, 2\n  ret ptr %q_comp", 1)
    with_nsw = base.replace("ret ptr %q_comp", "%s = add nsw nuw i32 1, 2\n  ret ptr %q_comp", 1)
    assert compute_verified_qir_hash(with_add) == compute_verified_qir_hash(with_nsw)


@pytest.mark.determinism
def test_det_eq_09_stamped_vs_unstamped_admitted_slot_11_yields_identical_hash() -> None:
    base = _load_valid_ll()
    unstamped = base.replace(
        "sha256:b65634f8ebc0e38eb5fe59620b10bc7188ad06a9b30bdee6703d5643b0df2f12",
        "",
    )
    assert compute_verified_qir_hash(base) == compute_verified_qir_hash(unstamped)


@pytest.mark.determinism
def test_det_neq_02_through_05_semantic_mutations_change_qir_hash() -> None:
    base = _load_valid_ll()

    # DET-NEQ-02: load i32 vs load i64
    load_32 = base.replace(
        "ret ptr %q_comp", "%v = load i32, ptr %q_comp, align 4\n  ret ptr %q_comp", 1
    )
    load_64 = base.replace(
        "ret ptr %q_comp", "%v = load i64, ptr %q_comp, align 4\n  ret ptr %q_comp", 1
    )
    assert compute_verified_qir_hash(load_32) != compute_verified_qir_hash(load_64)

    # DET-NEQ-03: icmp eq vs icmp slt
    cmp_eq = base.replace("ret ptr %q_comp", "%c = icmp eq i32 1, 2\n  ret ptr %q_comp", 1)
    cmp_slt = base.replace("ret ptr %q_comp", "%c = icmp slt i32 1, 2\n  ret ptr %q_comp", 1)
    assert compute_verified_qir_hash(cmp_eq) != compute_verified_qir_hash(cmp_slt)

    # DET-NEQ-04: !ltc.cyc 18 vs 19 on t_inject
    cyc_19 = base.replace("!18 = !{i32 18}", "!18 = !{i32 19}", 1)
    assert compute_verified_qir_hash(base) != compute_verified_qir_hash(cyc_19)

    # DET-NEQ-05: swapped br i1 true/false targets
    cfg_a = base.replace(
        "ret ptr %q_comp\n}",
        (
            "br i1 %m_bit, label %t_bb, label %f_bb\n"
            "t_bb:\n"
            "  %x = add i32 1, 1\n"
            "  br label %exit\n"
            "f_bb:\n"
            "  %y = add i32 2, 2\n"
            "  br label %exit\n"
            "exit:\n"
            "  %z = phi i32 [ %x, %t_bb ], [ %y, %f_bb ]\n"
            "  ret ptr %q_comp\n"
            "}"
        ),
        1,
    )
    cfg_b = cfg_a.replace(
        "br i1 %m_bit, label %t_bb, label %f_bb",
        "br i1 %m_bit, label %f_bb, label %t_bb",
        1,
    )
    assert compute_verified_qir_hash(cfg_a) != compute_verified_qir_hash(cfg_b)

    # Permuting phi incoming order on the same CFG must yield identical hash
    cfg_a_phi_swapped = cfg_a.replace(
        "phi i32 [ %x, %t_bb ], [ %y, %f_bb ]",
        "phi i32 [ %y, %f_bb ], [ %x, %t_bb ]",
        1,
    )
    assert compute_verified_qir_hash(cfg_a) == compute_verified_qir_hash(cfg_a_phi_swapped)
    Draft202012Validator(_load_qir_schema()).validate(
        projection_to_dict(extract_qir_bundle(cfg_a).projection)
    )


def test_qir_duplicate_template_lut_id_rejected() -> None:
    base = _load_valid_ll()
    dup_ll = base.replace(
        "!qir.ltc.lut      = !{!7, !8, !9}", "!qir.ltc.lut      = !{!7, !8, !9, !22}", 1
    )
    dup_ll += '\n!22 = !{i32 1, !"bulk_1_data", i32 8, i32 20, double 1.000000e-12, double 1.100000e-05, i64 7120}\n'
    with pytest.raises(LtcError) as exc_info:
        extract_qir_bundle(dup_ll)
    assert exc_info.value.diagnostic.code == ErrorCode.V2_DUPLICATE_TEMPLATE_ID
