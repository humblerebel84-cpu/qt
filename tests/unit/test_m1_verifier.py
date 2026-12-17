from __future__ import annotations

import ast
import copy
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.cli.main import main as cli_main
from qt_ltc.core import (
    ErrorCode,
    compute_verified_ir_hash,
    compute_witness_hash,
    parse_mlir,
)
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import MlirBlock, MlirFunc, MlirOp, MlirRegion
from qt_ltc.qir import QirProjection, compute_verified_qir_hash, extract_qir_bundle
from qt_ltc.verifier import (
    check_static_invariants,
    check_witness_invariants,
    verify_artifacts,
    verify_files,
    verify_parsed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER_DIR = REPO_ROOT / "src" / "qt_ltc" / "verifier"
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
INVALID_DIR = REPO_ROOT / "tests" / "fixtures" / "invalid"

VALID_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
VALID_LL = VALID_DIR / "distributed_t_gadget_tail.ll"
VALID_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"

FORBIDDEN_VERIFIER_IMPORTS = frozenset({"stim", "pymatching", "llvmlite", "numpy", "scipy"})


def _read_valid_bundle() -> tuple[str, str, dict[str, Any]]:
    mlir_text = VALID_MLIR.read_text(encoding="utf-8")
    ll_text = VALID_LL.read_text(encoding="utf-8")
    witness = cast(dict[str, Any], json.loads(VALID_WITNESS.read_text(encoding="utf-8")))
    return mlir_text, ll_text, witness


def _resign_witness(witness: dict[str, Any]) -> dict[str, Any]:
    signed = copy.deepcopy(witness)
    signed["witness_hash"] = compute_witness_hash(cast(dict[str, JsonValue], signed))
    return signed


def test_verifier_has_zero_forbidden_imports() -> None:
    """Enforce AGENTS.md / ARCHITECTURE.md boundary: verifier/ never imports physics or llvmlite."""
    py_files = sorted(VERIFIER_DIR.glob("*.py"))
    assert len(py_files) >= 4
    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_VERIFIER_IMPORTS, f"{py_file.name} imports {top}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                assert top not in FORBIDDEN_VERIFIER_IMPORTS, f"{py_file.name} imports {top}"


def test_valid_golden_bundle_passes_v1_through_v10c_end_to_end() -> None:
    result = verify_files(VALID_MLIR, witness_path=VALID_WITNESS, qir_path=VALID_LL)
    assert result.passed, f"Unexpected diagnostics: {result.diagnostics}"
    assert result.diagnostics == ()
    assert result.computed_ir_hash is not None
    assert result.computed_qir_hash is not None
    assert result.computed_witness_hash is not None


def test_cli_verify_pass_fail_and_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    rc_pass = cli_main(
        [
            "verify",
            "--ir",
            str(VALID_MLIR),
            "--witness",
            str(VALID_WITNESS),
            "--qir",
            str(VALID_LL),
            "--json",
        ]
    )
    assert rc_pass == 0
    out_pass = json.loads(capsys.readouterr().out)
    assert out_pass["verdict"] == "PASS"
    assert out_pass["diagnostics"] == []

    rc_fail = cli_main(["verify", "--ir", str(INVALID_DIR / "INV-V3-01.mlir"), "--json"])
    assert rc_fail == 1
    out_fail = json.loads(capsys.readouterr().out)
    assert out_fail["verdict"] == "FAIL"
    assert any(d["code"] == "V3_DBUF_UNDERPROVISIONED" for d in out_fail["diagnostics"])


@pytest.mark.parametrize(
    ("fixture_name", "expected_code"),
    [
        ("INV-V1-01.mlir", ErrorCode.V1_PROFILE_HASH_MISMATCH),
        ("INV-V1-02.mlir", ErrorCode.V1_DISTANCE_MISMATCH),
        ("INV-V1-03.mlir", ErrorCode.V1_INVALID_K_RESID),
        ("INV-V1-04.mlir", ErrorCode.V1_EMPTY_FAULT_CLASSES),
        ("INV-V1-05.mlir", ErrorCode.V1_INVALID_ACTIVE_PATCHES),
        ("INV-V2-01.mlir", ErrorCode.V2_DEFF_BELOW_FLOOR),
        ("INV-V2-02.mlir", ErrorCode.V2_INVALID_WCUT),
        ("INV-V2-03.mlir", ErrorCode.V2_TDEC_BELOW_BASELINE),
        ("INV-V2-04.mlir", ErrorCode.V2_DUPLICATE_TEMPLATE_ID),
        ("INV-V2-05.mlir", ErrorCode.V2_UNKNOWN_RESID_TMPL),
        ("INV-V2-06.mlir", ErrorCode.V2_INVALID_RESID_TMPL),
        ("INV-V2-07.mlir", ErrorCode.V2_INVALID_P_CYC),
        ("INV-V2-08.mlir", ErrorCode.V2_INVALID_P_CYC),
        ("INV-V2-09.mlir", ErrorCode.V2_INVALID_D_EPS_DROP),
        ("INV-V3-01.mlir", ErrorCode.V3_DBUF_UNDERPROVISIONED),
        ("INV-V3-02.mlir", ErrorCode.V3_DBUF_EXCEEDS_HW_MAX),
        ("INV-V4-01.mlir", ErrorCode.V4_SPECCAP_MISMATCH),
        ("INV-V4-02.mlir", ErrorCode.V4_SINK_EXCEEDS_SPECCAP),
        ("INV-V5-01.mlir", ErrorCode.V5_BUDGET_NOT_CONSERVED),
        ("INV-V5-02.mlir", ErrorCode.V5_NEGATIVE_SLACK),
        ("INV-V6-01.mlir", ErrorCode.V6_SCHEDULE_UNVERIFIED),
        ("INV-V6-02.mlir", ErrorCode.V6_SUFFIX_NON_MONOTONE),
        ("INV-V7-01.mlir", ErrorCode.V7_PATCH_TYPE_MISMATCH),
        ("INV-V7-02.mlir", ErrorCode.V7_SEAM_BATCH_TOO_SMALL),
        ("INV-V8-01.mlir", ErrorCode.V8_SLOT_LINEARITY_VIOLATION),
        ("INV-V8-02.mlir", ErrorCode.V8_SLOT_LINEARITY_VIOLATION),
        ("INV-V9-01.mlir", ErrorCode.V9_PREFILL_POOL_INSUFFICIENT),
        ("INV-V9-02.mlir", ErrorCode.V9_PREFILL_TTL_EXCEEDED),
        ("INV-V9-03.mlir", ErrorCode.V9_TIMEOUT_GAMMA_MISSING),
        ("INV-V9-04.mlir", ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK),
        ("INV-V9-05.mlir", ErrorCode.V9_PLUGIN_GAMMA_MISSING),
    ],
)
def test_all_31_invalid_v1_through_v9_mlir_fixtures_fail_with_expected_code(
    fixture_name: str,
    expected_code: ErrorCode,
) -> None:
    result = verify_files(INVALID_DIR / fixture_name)
    assert not result.passed
    codes = {d.code for d in result.diagnostics}
    assert expected_code in codes, f"{fixture_name}: expected {expected_code}, got {codes}"


def test_inv_v1_01_qir_slot_0_mismatch_detected() -> None:
    result = verify_files(VALID_MLIR, qir_path=INVALID_DIR / "INV-V1-01.ll")
    assert not result.passed
    assert ErrorCode.V1_PROFILE_HASH_MISMATCH in {d.code for d in result.diagnostics}


def test_v10a_witness_tampering_rejected() -> None:
    mlir_text, ll_text, witness = _read_valid_bundle()
    tampered = copy.deepcopy(witness)
    tampered["selection_rule"] = "tampered_objective_after_signing"

    result = verify_artifacts(
        mlir_text,
        witness_text=json.dumps(tampered),
        qir_text=ll_text,
    )
    assert not result.passed
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH in {d.code for d in result.diagnostics}


def test_v10b_mlir_mutation_without_rehash_rejected() -> None:
    mlir_text, ll_text, witness = _read_valid_bundle()
    mutated_mlir = mlir_text.replace("latency_cyc = 18 : i32", "latency_cyc = 19 : i32", 1)

    result = verify_artifacts(
        mutated_mlir,
        witness_text=json.dumps(witness),
        qir_text=ll_text,
    )
    assert not result.passed
    assert ErrorCode.V10B_IR_HASH_MISMATCH in {d.code for d in result.diagnostics}


def test_v10b_qir_schedule_mutation_rejected() -> None:
    mlir_text, ll_text, witness = _read_valid_bundle()
    mutated_ll = ll_text.replace("!18 = !{i32 18}", "!18 = !{i32 19}", 1)

    result = verify_artifacts(
        mlir_text,
        witness_text=json.dumps(witness),
        qir_text=mutated_ll,
    )
    assert not result.passed
    assert ErrorCode.V10B_QIR_HASH_MISMATCH in {d.code for d in result.diagnostics}


def test_v10b_mlir_only_scope_rejects_qir_verification() -> None:
    mlir_text, ll_text, witness = _read_valid_bundle()
    mlir_only = copy.deepcopy(witness)
    mlir_only["artifact_scope"] = "mlir_only"
    mlir_only["verified_qir_hash"] = None
    mlir_only = _resign_witness(mlir_only)

    old_hash = witness["witness_hash"]
    new_hash = mlir_only["witness_hash"]
    stamped_mlir = mlir_text.replace(old_hash, new_hash)
    stamped_ll = ll_text.replace(old_hash, new_hash)

    # Passes MLIR-only verification
    res_mlir = verify_artifacts(stamped_mlir, witness_text=json.dumps(mlir_only))
    assert res_mlir.passed, f"Unexpected MLIR-only diagnostics: {res_mlir.diagnostics}"

    # Rejected when QIR is supplied against an mlir_only witness (INV-V10B-03)
    res_qir = verify_artifacts(
        stamped_mlir,
        witness_text=json.dumps(mlir_only),
        qir_text=stamped_ll,
    )
    assert not res_qir.passed
    assert ErrorCode.V10B_SCOPE_MISMATCH in {d.code for d in res_qir.diagnostics}


def test_v10c_resigned_witness_field_drift_caught_on_mlir_and_qir() -> None:
    mlir_text, ll_text, witness = _read_valid_bundle()
    drifted = copy.deepcopy(witness)
    drifted["selected"]["arithmetic"]["eps_wc"] = 0.00641
    drifted["selected"]["arithmetic"]["eps_slack"] = 0.00359
    drifted["verified_ir_hash"] = compute_verified_ir_hash(parse_mlir(mlir_text))
    drifted["verified_qir_hash"] = compute_verified_qir_hash(ll_text)
    drifted = _resign_witness(drifted)

    old_hash = witness["witness_hash"]
    new_hash = drifted["witness_hash"]
    stamped_mlir = mlir_text.replace(old_hash, new_hash)
    stamped_ll = ll_text.replace(old_hash, new_hash)

    result = verify_artifacts(
        stamped_mlir,
        witness_text=json.dumps(drifted),
        qir_text=stamped_ll,
    )
    assert not result.passed
    codes = {d.code for d in result.diagnostics}
    assert ErrorCode.V10C_FIELD_DRIFT in codes
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes
    assert ErrorCode.V10B_IR_HASH_MISMATCH not in codes
    assert ErrorCode.V10B_QIR_HASH_MISMATCH not in codes


def test_v10c_profile_hash_drift_caught_on_qir_slot_0() -> None:
    mlir_text, ll_text, witness = _read_valid_bundle()
    alt_profile_hash = "sha256:" + ("a" * 64)
    drifted_ll = ll_text.replace(witness["selected"]["profile_hash"], alt_profile_hash, 2)

    drifted_wit = copy.deepcopy(witness)
    drifted_wit["verified_qir_hash"] = compute_verified_qir_hash(drifted_ll)
    drifted_wit = _resign_witness(drifted_wit)

    old_hash = witness["witness_hash"]
    new_hash = drifted_wit["witness_hash"]
    stamped_mlir = mlir_text.replace(old_hash, new_hash)
    stamped_ll = drifted_ll.replace(old_hash, new_hash)

    result = verify_artifacts(
        stamped_mlir,
        witness_text=json.dumps(drifted_wit),
        qir_text=stamped_ll,
    )
    assert not result.passed
    assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in result.diagnostics}


def test_invalid_v10_fixtures_on_disk_fail_with_expected_codes() -> None:
    # INV-V10A-01: tampered witness without re-signing
    res_10a = verify_files(
        VALID_MLIR,
        witness_path=INVALID_DIR / "INV-V10A-01.witness.json",
        qir_path=VALID_LL,
    )
    assert not res_10a.passed
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH in {d.code for d in res_10a.diagnostics}

    # INV-V10B-01: mutated MLIR against valid witness
    res_10b1 = verify_files(
        INVALID_DIR / "INV-V10B-01.mlir",
        witness_path=VALID_WITNESS,
        qir_path=VALID_LL,
    )
    assert not res_10b1.passed
    assert ErrorCode.V10B_IR_HASH_MISMATCH in {d.code for d in res_10b1.diagnostics}

    # INV-V10B-02: mutated QIR against valid witness
    res_10b2 = verify_files(
        VALID_MLIR,
        witness_path=VALID_WITNESS,
        qir_path=INVALID_DIR / "INV-V10B-02.ll",
    )
    assert not res_10b2.passed
    assert ErrorCode.V10B_QIR_HASH_MISMATCH in {d.code for d in res_10b2.diagnostics}

    # INV-V10B-03: mlir_only witness paired with QIR
    res_10b3 = verify_files(
        VALID_MLIR,
        witness_path=INVALID_DIR / "INV-V10B-03.witness.json",
        qir_path=VALID_LL,
    )
    assert not res_10b3.passed
    assert ErrorCode.V10B_SCOPE_MISMATCH in {d.code for d in res_10b3.diagnostics}

    # INV-V10C-01: re-signed witness with drifted eps_wc (true single-fault triple)
    res_10c1 = verify_files(
        INVALID_DIR / "INV-V10C-01.mlir",
        witness_path=INVALID_DIR / "INV-V10C-01.witness.json",
        qir_path=INVALID_DIR / "INV-V10C-01.ll",
    )
    assert not res_10c1.passed
    codes_10c1 = {d.code for d in res_10c1.diagnostics}
    assert codes_10c1 == {ErrorCode.V10C_FIELD_DRIFT}
    assert len(res_10c1.diagnostics) == 2  # Merged MLIR+QIR entries for eps_wc and eps_slack
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes_10c1

    # INV-V10C-02: re-signed witness with drifted QIR !qir.ltc.admitted[0] (single-fault triple)
    res_10c2 = verify_files(
        INVALID_DIR / "INV-V10C-02.mlir",
        witness_path=INVALID_DIR / "INV-V10C-02.witness.json",
        qir_path=INVALID_DIR / "INV-V10C-02.ll",
    )
    assert not res_10c2.passed
    codes_10c2 = {d.code for d in res_10c2.diagnostics}
    assert codes_10c2 == {ErrorCode.V10C_FIELD_DRIFT}
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes_10c2
    assert ErrorCode.V10B_QIR_HASH_MISMATCH not in codes_10c2


def test_a1_a2_a3_op_arity_type_gate_and_return_validation() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]

    # A1: Arity mismatch on ltc.t_inject (1 operand instead of 2)
    bad_t_inject = replace(blk.ops[3], operands=(blk.ops[3].operands[0],))
    mod_a1_op = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:3], bad_t_inject, *blk.ops[4:])),)
                ),
            ),
        ),
    )
    res_a1_op = verify_parsed(mod_a1_op)
    assert not res_a1_op.passed
    assert ErrorCode.LTC_OP_ARITY_MISMATCH in {d.code for d in res_a1_op.diagnostics}

    # A1: Arity mismatch on func.return (0 operands for 1 result type)
    bad_ret = MlirOp(op_name="func.return", results=(), operands=(), attrs=())
    mod_a1_ret = replace(
        base_mod,
        functions=(
            replace(fn, body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops[:5], bad_ret)),))),
        ),
    )
    res_a1_ret = verify_parsed(mod_a1_ret)
    assert not res_a1_ret.passed
    assert ErrorCode.LTC_OP_ARITY_MISMATCH in {d.code for d in res_a1_ret.diagnostics}

    # A2: Type mismatch on ltc.cond_clifford (passing lqubit instead of i1 condition)
    bad_cond = replace(blk.ops[4], operands=(blk.ops[4].operands[0], blk.ops[4].operands[0]))
    mod_a2_op = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops[:4], bad_cond, blk.ops[5])),)),
            ),
        ),
    )
    res_a2_op = verify_parsed(mod_a2_op)
    assert not res_a2_op.passed
    assert ErrorCode.LTC_OP_TYPE_MISMATCH in {d.code for d in res_a2_op.diagnostics}

    # A2: Type mismatch on func.return (returning i1 %m_bit instead of lqubit)
    bad_ret_ty = MlirOp(
        op_name="func.return",
        results=(),
        operands=(blk.ops[3].results[1][0],),
        attrs=(),
    )
    mod_a2_ret = replace(
        base_mod,
        functions=(
            replace(fn, body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops[:5], bad_ret_ty)),))),
        ),
    )
    res_a2_ret = verify_parsed(mod_a2_ret)
    assert not res_a2_ret.passed
    assert ErrorCode.LTC_OP_TYPE_MISMATCH in {d.code for d in res_a2_ret.diagnostics}

    # A3: Disallowed gate on ltc.cond_clifford
    bad_gate_mlir = VALID_MLIR.read_text(encoding="utf-8").replace(
        'ltc.cond_clifford "S"', 'ltc.cond_clifford "T"', 1
    )
    res_a3 = verify_artifacts(bad_gate_mlir)
    assert not res_a3.passed
    assert ErrorCode.LTC_INVALID_GATE in {d.code for d in res_a3.diagnostics}


def test_v6_checks_diamond_cf_cond_br_branches_and_rejects_ast_scf_if() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]

    # Build cf.cond_br diamond between t_inject and cond_clifford; cond_clifford has eps_suffix = 1.71e-6.
    # patch_rotate op_hazard = 27 * 1.9e-7 + 2.1e-7 = 5.34e-6 -> branch needs >= 7.05e-6.
    q_t_name, q_t_ty = blk.ops[3].results[0]
    m_bit_name = blk.ops[3].results[1][0]

    def _make_diamond_cfg_module(then_suffix: float, else_suffix: float) -> Any:
        then_op = MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_then", q_t_ty),),
            operands=(q_t_name,),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("eps_suffix", then_suffix),
                ("error_cost", 2.1e-7),
                ("latency_cyc", 27),
            ),
        )
        then_br = MlirOp(
            op_name="cf.br",
            results=(),
            operands=("%q_then",),
            attrs=(),
            successors=("^merge",),
        )

        else_op = MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_else", q_t_ty),),
            operands=(q_t_name,),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("eps_suffix", else_suffix),
                ("error_cost", 2.1e-7),
                ("latency_cyc", 27),
            ),
        )
        else_br = MlirOp(
            op_name="cf.br",
            results=(),
            operands=("%q_else",),
            attrs=(),
            successors=("^merge",),
        )

        cond_br = MlirOp(
            op_name="cf.cond_br",
            results=(),
            operands=(m_bit_name,),
            attrs=(),
            successors=("^then", "^else"),
        )

        # Update t_inject eps_suffix so t_inject >= 1.342e-5 + max(then_suffix, else_suffix)
        new_t_inject = replace(
            blk.ops[3],
            attrs=tuple(
                ("eps_suffix", 1.342e-5 + max(then_suffix, else_suffix))
                if k == "eps_suffix"
                else (k, v)
                for k, v in blk.ops[3].attrs
            ),
        )
        new_cond = replace(blk.ops[4], operands=("%q_sel", m_bit_name))
        # Also bump ops[0..2] so upstream chain holds
        new_merge = replace(
            blk.ops[2],
            attrs=tuple(
                ("eps_suffix", 5.171e-5 + 1.342e-5 + max(then_suffix, else_suffix))
                if k == "eps_suffix"
                else (k, v)
                for k, v in blk.ops[2].attrs
            ),
        )
        new_rot = replace(
            blk.ops[1],
            attrs=tuple(
                ("eps_suffix", 5.34e-6 + 5.171e-5 + 1.342e-5 + max(then_suffix, else_suffix))
                if k == "eps_suffix"
                else (k, v)
                for k, v in blk.ops[1].attrs
            ),
        )
        new_conv = replace(
            blk.ops[0],
            attrs=tuple(
                (
                    "eps_suffix",
                    3.11e-6 + 5.34e-6 + 5.171e-5 + 1.342e-5 + max(then_suffix, else_suffix),
                )
                if k == "eps_suffix"
                else (k, v)
                for k, v in blk.ops[0].attrs
            ),
        )
        entry_blk = MlirBlock(
            label="^entry",
            args=blk.args,
            ops=(new_conv, new_rot, new_merge, new_t_inject, cond_br),
        )
        then_blk = MlirBlock(label="^then", args=(), ops=(then_op, then_br))
        else_blk = MlirBlock(label="^else", args=(), ops=(else_op, else_br))
        merge_blk = MlirBlock(
            label="^merge",
            args=(("%q_sel", q_t_ty),),
            ops=(new_cond, blk.ops[5]),
        )
        return replace(
            base_mod,
            functions=(
                replace(fn, body=MlirRegion(blocks=(entry_blk, then_blk, else_blk, merge_blk))),
            ),
        )

    # Valid when both branches >= 5.34e-6 + 1.71e-6 = 7.05e-6
    res_ok = verify_parsed(_make_diamond_cfg_module(7.05e-6, 7.05e-6))
    assert res_ok.passed, f"Unexpected diagnostics: {res_ok.diagnostics}"

    # Underprovisioned then branch
    res_bad_then = verify_parsed(_make_diamond_cfg_module(6.90e-6, 7.05e-6))
    assert not res_bad_then.passed
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE in {d.code for d in res_bad_then.diagnostics}

    # Underprovisioned else branch
    res_bad_else = verify_parsed(_make_diamond_cfg_module(7.05e-6, 6.90e-6))
    assert not res_bad_else.passed
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE in {d.code for d in res_bad_else.diagnostics}

    # Track B1 symmetry: AST-constructed scf.if fails verify_parsed() with QIR_UNLOWERABLE_OP
    ast_scf_if = MlirOp(
        op_name="scf.if",
        results=(("%q_ast", q_t_ty),),
        operands=(m_bit_name,),
        attrs=(),
        regions=(
            MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^then",
                        args=(),
                        ops=(
                            MlirOp(op_name="scf.yield", results=(), operands=(q_t_name,), attrs=()),
                        ),
                    ),
                )
            ),
            MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^else",
                        args=(),
                        ops=(
                            MlirOp(op_name="scf.yield", results=(), operands=(q_t_name,), attrs=()),
                        ),
                    ),
                )
            ),
        ),
    )
    ast_scf_blk = replace(
        blk,
        ops=(
            blk.ops[0],
            blk.ops[1],
            blk.ops[2],
            blk.ops[3],
            ast_scf_if,
            replace(blk.ops[4], operands=("%q_ast", m_bit_name)),
            blk.ops[5],
        ),
    )
    res_ast_scf = verify_parsed(
        replace(base_mod, functions=(replace(fn, body=MlirRegion(blocks=(ast_scf_blk,))),))
    )
    assert not res_ast_scf.passed
    assert any(
        d.code == ErrorCode.QIR_UNLOWERABLE_OP and "--convert-scf-to-cf" in d.message
        for d in res_ast_scf.diagnostics
    )


def test_b1_b2_cfg_well_formedness_and_function_set_parity() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]

    # B1a: Two func.return ops in one block -> LTC_CFG_MALFORMED
    two_ret_blk = replace(blk, ops=(*blk.ops, blk.ops[-1]))
    res_two_ret = verify_parsed(
        replace(base_mod, functions=(replace(fn, body=MlirRegion(blocks=(two_ret_blk,))),))
    )
    assert not res_two_ret.passed
    assert ErrorCode.LTC_CFG_MALFORMED in {d.code for d in res_two_ret.diagnostics}

    # B1b: Dead op after cf.br -> LTC_CFG_MALFORMED
    header = VALID_MLIR.read_text(encoding="utf-8").split("  func.func @distributed_t_gadget_tail")[
        0
    ]
    dead_after_br_mlir = (
        header
        + """  func.func @dead_after_br(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.br ^exit
    %q2 = ltc.patch_rotate %q {
      latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 5.34e-6 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    return %q2 : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^exit:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    res_dead = verify_artifacts(dead_after_br_mlir)
    assert not res_dead.passed
    assert ErrorCode.LTC_CFG_MALFORMED in {d.code for d in res_dead.diagnostics}

    # B1c: Duplicate block labels ^a in MLIR text -> PARSE_MLIR_SYNTAX; in AST -> LTC_CFG_MALFORMED
    dup_lbl_mlir = (
        header
        + """  func.func @dup_lbl(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
  ^a:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^a:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    res_dup_parse = verify_artifacts(dup_lbl_mlir)
    assert not res_dup_parse.passed
    assert ErrorCode.PARSE_MLIR_SYNTAX in {d.code for d in res_dup_parse.diagnostics}

    dup_blk = MlirBlock(
        label="^a",
        args=fn.params,
        ops=(blk.ops[-1],),
    )
    res_dup_ast = verify_parsed(
        replace(base_mod, functions=(replace(fn, body=MlirRegion(blocks=(dup_blk, dup_blk))),))
    )
    assert not res_dup_ast.passed
    assert ErrorCode.LTC_CFG_MALFORMED in {d.code for d in res_dup_ast.diagnostics}

    # B1d: Unresolved successor label in cf.br -> LTC_UNDEFINED_BLOCK
    bad_succ = MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^missing",))
    res_succ = verify_parsed(
        replace(
            base_mod,
            functions=(
                replace(
                    fn,
                    body=MlirRegion(
                        blocks=(MlirBlock(label="^e", args=fn.params, ops=(bad_succ,)),)
                    ),
                ),
            ),
        )
    )
    assert not res_succ.passed
    assert ErrorCode.LTC_UNDEFINED_BLOCK in {d.code for d in res_succ.diagnostics}

    # B2: Empty func.func @helper() {} -> LTC_CFG_MALFORMED & V10C_FUNCTION_SET_MISMATCH
    empty_helper = MlirFunc(
        sym_name="helper", params=(), result_types=(), body=MlirRegion(blocks=())
    )
    mod_with_helper = replace(base_mod, functions=(*base_mod.functions, empty_helper))
    _, ll_text, witness = _read_valid_bundle()
    qir_bundle = extract_qir_bundle(ll_text)
    res_helper = verify_parsed(mod_with_helper, witness=witness, qir_bundle=qir_bundle)
    assert not res_helper.passed
    helper_codes = {d.code for d in res_helper.diagnostics}
    assert ErrorCode.LTC_CFG_MALFORMED in helper_codes
    assert ErrorCode.V10C_FUNCTION_SET_MISMATCH in helper_codes


def test_b3_non_circular_r_cyc_resid_and_witness_k_merges_v9() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]

    # B3: cf.cond_br diamond branches inherit exact 1.9e-7 r_cyc_resid (50 * 3.8e-9).
    # For patch_rotate (lat=27, error_cost=2.1e-7) exiting to 0.0:
    # - 5.34e-6 (using 1.9e-7) passes
    # - 3.126e-7 (old circular/single-patch rate 27*3.8e-9 + 2.1e-7) fails V6_SUFFIX_NON_MONOTONE!
    def _diamond_tail_mod(branch_suffix: float) -> Any:
        q_in_name, q_in_ty = fn.params[0]
        then_op = MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_then", q_in_ty),),
            operands=(q_in_name,),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("eps_suffix", branch_suffix),
                ("error_cost", 2.1e-7),
                ("latency_cyc", 27),
            ),
        )
        else_op = MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_else", q_in_ty),),
            operands=(q_in_name,),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("eps_suffix", 5.34e-6),
                ("error_cost", 2.1e-7),
                ("latency_cyc", 27),
            ),
        )
        diamond_fn = MlirFunc(
            sym_name="b3_diamond",
            params=(fn.params[0], ("%cond", "i1")),
            result_types=(q_in_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(fn.params[0], ("%cond", "i1")),
                        ops=(
                            MlirOp(
                                op_name="cf.cond_br",
                                results=(),
                                operands=("%cond",),
                                attrs=(),
                                successors=("^then", "^else"),
                            ),
                        ),
                    ),
                    MlirBlock(
                        label="^then",
                        args=(),
                        ops=(
                            then_op,
                            MlirOp(
                                op_name="cf.br",
                                results=(),
                                operands=("%q_then",),
                                attrs=(),
                                successors=("^merge",),
                            ),
                        ),
                    ),
                    MlirBlock(
                        label="^else",
                        args=(),
                        ops=(
                            else_op,
                            MlirOp(
                                op_name="cf.br",
                                results=(),
                                operands=("%q_else",),
                                attrs=(),
                                successors=("^merge",),
                            ),
                        ),
                    ),
                    MlirBlock(
                        label="^merge",
                        args=(("%q_sel", q_in_ty),),
                        ops=(
                            MlirOp(
                                op_name="func.return", results=(), operands=("%q_sel",), attrs=()
                            ),
                        ),
                    ),
                )
            ),
        )
        return replace(base_mod, functions=(diamond_fn,))

    assert verify_parsed(_diamond_tail_mod(5.34e-6)).passed
    res_stale_rate = verify_parsed(_diamond_tail_mod(3.126e-7))
    assert not res_stale_rate.passed
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE in {d.code for d in res_stale_rate.diagnostics}

    # Explicit assertion that top-level and diamond-branch ops share identical r_cyc_resid rate:
    top_fn_ok = MlirFunc(
        sym_name="b3_top",
        params=(fn.params[0],),
        result_types=(fn.params[0][1],),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%q_top", fn.params[0][1]),),
                            operands=(fn.params[0][0],),
                            attrs=(
                                ("branch_class", "pauli_deferred"),
                                ("component_id", 0),
                                ("eps_suffix", 5.34e-6),
                                ("error_cost", 2.1e-7),
                                ("latency_cyc", 27),
                            ),
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%q_top",), attrs=()),
                    ),
                ),
            )
        ),
    )
    assert verify_parsed(replace(base_mod, functions=(top_fn_ok,))).passed
    top_fn_bad = replace(
        top_fn_ok,
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        replace(
                            top_fn_ok.body.blocks[0].ops[0],
                            attrs=tuple(
                                ("eps_suffix", 3.126e-7) if k == "eps_suffix" else (k, v)
                                for k, v in top_fn_ok.body.blocks[0].ops[0].attrs
                            ),
                        ),
                        top_fn_ok.body.blocks[0].ops[1],
                    ),
                ),
            )
        ),
    )
    res_top_bad = verify_parsed(replace(base_mod, functions=(top_fn_bad,)))
    assert not res_top_bad.passed
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE in {d.code for d in res_top_bad.diagnostics}

    # active_patches <= 0 -> V1_INVALID_ACTIVE_PATCHES
    res_bad_patches = verify_parsed(replace(base_mod, active_patches=0))
    assert not res_bad_patches.passed
    assert ErrorCode.V1_INVALID_ACTIVE_PATCHES in {d.code for d in res_bad_patches.diagnostics}

    # unknown resid_tmpl_id -> V2_UNKNOWN_RESID_TMPL
    res_bad_tmpl = verify_parsed(replace(base_mod, resid_tmpl_id=99))
    assert not res_bad_tmpl.passed
    assert ErrorCode.V2_UNKNOWN_RESID_TMPL in {d.code for d in res_bad_tmpl.diagnostics}

    # k_resid == 0 with non-zero resid_tmpl_id -> V2_INVALID_RESID_TMPL
    res_k0_mismatch = verify_parsed(
        replace(base_mod, envelope=replace(base_mod.envelope, k_resid=0), resid_tmpl_id=1)
    )
    assert not res_k0_mismatch.passed
    assert ErrorCode.V2_INVALID_RESID_TMPL in {d.code for d in res_k0_mismatch.diagnostics}

    # k_resid == 1 with resid_tmpl_id == 0 (clean) -> V2_INVALID_RESID_TMPL
    res_k1_clean = verify_parsed(replace(base_mod, resid_tmpl_id=0))
    assert not res_k1_clean.passed
    assert ErrorCode.V2_INVALID_RESID_TMPL in {d.code for d in res_k1_clean.diagnostics}

    # Triple duplicate template_lut id -> at most ONE V2_DUPLICATE_TEMPLATE_ID per id + fail-safe max(p_cyc)
    dup_entry = replace(base_mod.template_lut[1], p_cyc=1.0e-12)
    dup_mod = replace(base_mod, template_lut=(*base_mod.template_lut, dup_entry, dup_entry))
    res_dup_id = verify_parsed(dup_mod)
    assert not res_dup_id.passed
    dup_diags = [d for d in res_dup_id.diagnostics if d.code == ErrorCode.V2_DUPLICATE_TEMPLATE_ID]
    assert len(dup_diags) == 1
    assert {d.code for d in res_dup_id.diagnostics} == {ErrorCode.V2_DUPLICATE_TEMPLATE_ID}

    # N1 + R2: d_eps_drop < 0 / > 1.0 -> V2_INVALID_D_EPS_DROP; p_cyc > 1.0 -> V2_INVALID_P_CYC
    for bad_d_eps in (-1.0e-5, 1.5):
        bad_eps_tmpl = replace(base_mod.template_lut[1], d_eps_drop=bad_d_eps)
        res_bad_deps = verify_parsed(
            replace(
                base_mod,
                template_lut=(base_mod.template_lut[0], bad_eps_tmpl, base_mod.template_lut[2]),
            )
        )
        assert not res_bad_deps.passed
        assert ErrorCode.V2_INVALID_D_EPS_DROP in {d.code for d in res_bad_deps.diagnostics}

    bad_pcyc_tmpl = replace(base_mod.template_lut[1], p_cyc=1.5)
    res_bad_pcyc = verify_parsed(
        replace(
            base_mod,
            template_lut=(base_mod.template_lut[0], bad_pcyc_tmpl, base_mod.template_lut[2]),
        )
    )
    assert not res_bad_pcyc.passed
    assert ErrorCode.V2_INVALID_P_CYC in {d.code for d in res_bad_pcyc.diagnostics}

    bad_tdec_tmpl = replace(base_mod.template_lut[1], d_eff=2, t_dec_ns=-1)
    res_neg_tdec = verify_parsed(
        replace(
            base_mod,
            template_lut=(base_mod.template_lut[0], bad_tdec_tmpl, base_mod.template_lut[2]),
        )
    )
    assert not res_neg_tdec.passed
    assert ErrorCode.V2_TDEC_BELOW_BASELINE in {d.code for d in res_neg_tdec.diagnostics}

    # N2: AST-level cf.switch out-of-range case (2^32 on i32) & duplicate cases -> LTC_CFG_MALFORMED
    sw_d = MlirBlock(label="^d", args=(), ops=(MlirOp("func.return", (), (fn.params[0][0],), ()),))
    bad_sw_range = MlirOp(
        op_name="cf.switch",
        results=(),
        operands=("%k",),
        attrs=(("case_values", (1 << 32,)),),
        successors=("^d", "^d"),
    )
    bad_sw_dup = replace(
        bad_sw_range, attrs=(("case_values", (0, 0)),), successors=("^d", "^d", "^d")
    )
    for sw_op in (bad_sw_range, bad_sw_dup):
        sw_fn = MlirFunc(
            sym_name="sw_check",
            params=(fn.params[0], ("%k", "i32")),
            result_types=(fn.params[0][1],),
            body=MlirRegion(
                blocks=(
                    MlirBlock(label="^e", args=(fn.params[0], ("%k", "i32")), ops=(sw_op,)),
                    sw_d,
                )
            ),
        )
        res_sw = verify_parsed(replace(base_mod, functions=(sw_fn,)))
        assert not res_sw.passed
        assert ErrorCode.LTC_CFG_MALFORMED in {d.code for d in res_sw.diagnostics}

    # N4: witness selected.resid_tmpl_id drift -> V10C_FIELD_DRIFT
    _, _, witness_valid = _read_valid_bundle()
    drifted_resid_wit = copy.deepcopy(witness_valid)
    drifted_resid_wit["selected"]["resid_tmpl_id"] = 2
    res_resid_drift = verify_parsed(base_mod, witness=drifted_resid_wit)
    assert not res_resid_drift.passed
    assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in res_resid_drift.diagnostics}

    # r_cyc_resid_wc drift in witness -> V10C_FIELD_DRIFT
    mlir_text, ll_text, witness = _read_valid_bundle()
    drifted_rate_wit = copy.deepcopy(witness)
    drifted_rate_wit["selected"]["stall_verdict"]["r_cyc_resid_wc"] = 2.5e-7
    drifted_rate_wit = _resign_witness(drifted_rate_wit)
    res_rate_drift = verify_artifacts(
        mlir_text.replace(witness["witness_hash"], drifted_rate_wit["witness_hash"]),
        witness_text=json.dumps(drifted_rate_wit),
        qir_text=ll_text.replace(witness["witness_hash"], drifted_rate_wit["witness_hash"]),
    )
    assert not res_rate_drift.passed
    assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in res_rate_drift.diagnostics}

    # K_merges=4 enforcement under V9:
    # With W_max_cyc=5000 and eps_slack=0.0036: 1*5000*1.9e-7 = 0.00095 <= 0.0036,
    # whereas K=4 from witness gives 4*5000*1.9e-7 = 0.0038 > 0.0036 -> V9_TIMEOUT_HAZARD_EXCEEDS_SLACK.
    tight_mod = replace(base_mod, stall_model=replace(base_mod.stall_model, W_max_cyc=5000))
    res_k4 = verify_parsed(tight_mod, witness=witness)
    assert not res_k4.passed
    assert ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK in {d.code for d in res_k4.diagnostics}

    # Witness claiming K_merges=0 when IR has 1 seam merge -> V10C_FIELD_DRIFT
    under_wit = copy.deepcopy(witness)
    under_wit["selected"]["stall_verdict"]["K_merges"] = 0
    res_k_under = verify_parsed(base_mod, witness=under_wit)
    assert not res_k_under.passed
    assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in res_k_under.diagnostics}


def test_runtime_qir_projection_schema_validation_in_verify_parsed() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    _, ll_text, _ = _read_valid_bundle()
    qir_bundle = extract_qir_bundle(ll_text)
    bad_bundle = replace(
        qir_bundle,
        projection=QirProjection(
            projection_version=cast(Any, "invalid_proj_v99"),
            module_metadata=qir_bundle.projection.module_metadata,
            functions=qir_bundle.projection.functions,
        ),
    )
    res = verify_parsed(base_mod, qir_bundle=bad_bundle)
    assert not res.passed
    assert ErrorCode.SCHEMA_VALIDATION_FAILED in {d.code for d in res.diagnostics}


def test_checks_witness_deduplicates_diagnostics_by_code_and_location() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    _, ll_text, witness = _read_valid_bundle()
    # Forge a QIR bundle whose admitted[0] and mlir.admitted both drift against witness
    # (normally distinct locations), and test deduplication directly on identical locations
    drifted_wit = copy.deepcopy(witness)
    drifted_wit["selected"]["admitted_d"] = 11
    qir_bundle = extract_qir_bundle(ll_text)
    outcome = check_witness_invariants(
        base_mod,
        cast(dict[str, JsonValue], drifted_wit),
        qir_bundle=qir_bundle,
    )
    keys = [(d.code, d.location) for d in outcome.diagnostics]
    assert len(keys) == len(set(keys))
    # Verify eps_wc / eps_slack drift merges MLIR + QIR into 2 semantic diagnostics (N3)
    drifted_both = copy.deepcopy(witness)
    drifted_both["selected"]["arithmetic"]["eps_wc"] = 0.00641
    drifted_both["selected"]["arithmetic"]["eps_slack"] = 0.00359
    merged_outcome = check_witness_invariants(
        base_mod,
        cast(dict[str, JsonValue], drifted_both),
        qir_bundle=qir_bundle,
    )
    v10c_diags = [d for d in merged_outcome.diagnostics if d.code == ErrorCode.V10C_FIELD_DRIFT]
    assert len(v10c_diags) == 2
    assert all(
        "mlir.admitted" in (d.location or "") and "qir.admitted" in (d.location or "")
        for d in v10c_diags
    )


def test_verify_files_handles_io_and_non_utf8_without_exception() -> None:
    def _run_io_check(tmp_dir: Path) -> None:
        missing_res = verify_files(tmp_dir / "nonexistent.mlir")
        assert not missing_res.passed
        assert [d.code for d in missing_res.diagnostics] == [ErrorCode.CLI_IO_ERROR]

        bin_file = tmp_dir / "binary.mlir"
        bin_file.write_bytes(b"\xff\xfe\x00\x01")
        bin_res = verify_files(bin_file)
        assert not bin_res.passed
        assert [d.code for d in bin_res.diagnostics] == [ErrorCode.CLI_IO_ERROR]

    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_io_") as tmp:
            _run_io_check(Path(tmp))
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as tmp:
            _run_io_check(Path(tmp))


def test_spec_section_6_mlir_example_matches_parser_and_verifier() -> None:
    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    fence_start = "```mlir\n#profile = #ltc.profile_fingerprint<"
    assert fence_start in spec_text
    after = spec_text.split(fence_start, 1)[1]
    body = "#profile = #ltc.profile_fingerprint<" + after.split("\n```", 1)[0] + "\n"
    spec_mod = parse_mlir(body)
    diags = check_static_invariants(spec_mod)
    assert diags == (), f"SPEC Section 6 MLIR snippet failed static checks: {diags}"


def test_r6_dominance_check_and_cycle_v6_propagation() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    q_ty = fn.params[0][1]

    # Non-dominating SSA use: %q_then defined in ^then, used directly in ^merge -> LTC_UNDEFINED_SSA
    entry_blk = MlirBlock(
        label="^entry",
        args=(fn.params[0], ("%c", "i1")),
        ops=(
            MlirOp(
                op_name="cf.cond_br",
                results=(),
                operands=("%c",),
                attrs=(),
                successors=("^then", "^else"),
            ),
        ),
    )
    then_blk = MlirBlock(
        label="^then",
        args=(),
        ops=(
            MlirOp(
                op_name="ltc.patch_rotate",
                results=(("%q_then", q_ty),),
                operands=(fn.params[0][0],),
                attrs=(
                    ("branch_class", "pauli_deferred"),
                    ("component_id", 0),
                    ("eps_suffix", 5.34e-6),
                    ("error_cost", 2.1e-7),
                    ("latency_cyc", 27),
                ),
            ),
            MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^merge",)),
        ),
    )
    else_blk = MlirBlock(
        label="^else",
        args=(),
        ops=(MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^merge",)),),
    )
    merge_blk = MlirBlock(
        label="^merge",
        args=(),
        ops=(MlirOp(op_name="func.return", results=(), operands=("%q_then",), attrs=()),),
    )
    non_dom_fn = MlirFunc(
        sym_name="non_dom",
        params=(fn.params[0], ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(entry_blk, then_blk, else_blk, merge_blk)),
    )
    res_dom = verify_parsed(replace(base_mod, functions=(non_dom_fn,)))
    assert not res_dom.passed
    assert ErrorCode.LTC_UNDEFINED_SSA in {d.code for d in res_dom.diagnostics}

    # Loop cycle ^b1 -> ^b2 -> ^b1 with positive op_hazard at ^b1 -> caught by V6_SUFFIX_NON_MONOTONE
    b1 = MlirBlock(
        label="^b1",
        args=(fn.params[0],),
        ops=(
            MlirOp(
                op_name="ltc.patch_rotate",
                results=(("%q1", q_ty),),
                operands=(fn.params[0][0],),
                attrs=(
                    ("branch_class", "pauli_deferred"),
                    ("component_id", 0),
                    ("eps_suffix", 5.34e-6),
                    ("error_cost", 2.1e-7),
                    ("latency_cyc", 27),
                ),
            ),
            MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^b2",)),
        ),
    )
    b2 = MlirBlock(
        label="^b2",
        args=(),
        ops=(MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^b1",)),),
    )
    cyc_fn = MlirFunc(
        sym_name="cyc_v6",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(b1, b2)),
    )
    res_cyc = verify_parsed(replace(base_mod, functions=(cyc_fn,)))
    assert not res_cyc.passed
    assert ErrorCode.V6_SUFFIX_NON_MONOTONE in {d.code for d in res_cyc.diagnostics}


def test_r1_missing_schema_returns_structured_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    _, _, witness = _read_valid_bundle()

    def _check(tmp_dir: Path) -> None:
        # U3: Missing schema file -> CLI_IO_ERROR (packaging/IO error, not artifact schema failure)
        res = verify_parsed(
            base_mod,
            witness=cast(dict[str, JsonValue], witness),
            schema_path=tmp_dir / "nonexistent.schema.json",
        )
        assert not res.passed
        assert [d.code for d in res.diagnostics] == [ErrorCode.CLI_IO_ERROR]

        # U4: Malformed schema definition triggers SchemaError -> caught as SCHEMA_VALIDATION_FAILED
        bad_schema = tmp_dir / "bad.schema.json"
        bad_schema.write_text(
            '{"$schema": "https://json-schema.org/draft/2020-12/schema", "type": "bogus_type"}',
            encoding="utf-8",
        )
        res_bad_schema = verify_parsed(
            base_mod,
            witness=cast(dict[str, JsonValue], witness),
            schema_path=bad_schema,
        )
        assert not res_bad_schema.passed
        assert [d.code for d in res_bad_schema.diagnostics] == [ErrorCode.SCHEMA_VALIDATION_FAILED]

        # U5: Updating schema on disk at the same path immediately invalidates compiled validator
        mutable_schema = tmp_dir / "mutable.schema.json"
        mutable_schema.write_text('{"type": "object"}', encoding="utf-8")
        res_open = verify_parsed(
            base_mod,
            witness=cast(dict[str, JsonValue], witness),
            schema_path=mutable_schema,
        )
        assert res_open.passed, f"Unexpected failure on open schema: {res_open.diagnostics}"

        mutable_schema.write_text(
            '{"type": "object", "required": ["nonexistent_required_key"]}',
            encoding="utf-8",
        )
        res_strict = verify_parsed(
            base_mod,
            witness=cast(dict[str, JsonValue], witness),
            schema_path=mutable_schema,
        )
        assert not res_strict.passed
        assert [d.code for d in res_strict.diagnostics] == [ErrorCode.SCHEMA_VALIDATION_FAILED]

    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_sch_") as tmp:
            _check(Path(tmp))
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as tmp:
            _check(Path(tmp))

    # U3 CLI exit code 2 when schema read raises ModuleNotFoundError / OSError
    import importlib.resources

    orig_is_file = Path.is_file

    def _hide_repo_schemas(self: Path) -> bool:
        if self.name.endswith(".schema.json") and self.parent.name == "schemas":
            return False
        return orig_is_file(self)

    def _missing_pkg(pkg: str) -> Any:
        raise ModuleNotFoundError(f"Simulated missing {pkg}")

    monkeypatch.setattr(Path, "is_file", _hide_repo_schemas)
    monkeypatch.setattr(importlib.resources, "files", _missing_pkg)
    rc_io = cli_main(["verify", "--ir", str(VALID_MLIR), "--witness", str(VALID_WITNESS), "--json"])
    assert rc_io == 2


def test_r1_packaged_wheel_resources_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.resources

    # Verify schemas/__init__.py + pyproject.toml + CI wheel smoke workflow exist
    assert (REPO_ROOT / "schemas" / "__init__.py").is_file()
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_text = ci_path.read_text(encoding="utf-8")
    assert "ruff check src tests schemas" in ci_text
    assert "wheel-smoke:" in ci_text
    assert "--no-index" not in ci_text
    pyproject_text = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert '"qt_ltc._schemas" = "schemas"' in pyproject_text
    assert '"qt_ltc._schemas" = ["*.schema.json"]' in pyproject_text

    # Force engine to use importlib.resources.files("qt_ltc._schemas") fallback without clearing caches
    orig_is_file = Path.is_file

    def _hide_repo_schemas(self: Path) -> bool:
        if self.name.endswith(".schema.json") and self.parent.name == "schemas":
            return False
        return orig_is_file(self)

    monkeypatch.setattr(Path, "is_file", _hide_repo_schemas)
    monkeypatch.setattr(
        importlib.resources,
        "files",
        lambda pkg: (REPO_ROOT / "schemas") if pkg == "qt_ltc._schemas" else REPO_ROOT,
    )
    res = verify_files(VALID_MLIR, witness_path=VALID_WITNESS, qir_path=VALID_LL)
    assert res.passed, f"Packaged schema fallback failed: {res.diagnostics}"


def test_u1_u2_u6_unreachable_dead_block_duplicate_ssa_and_diamond_v6() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    q_ty = fn.params[0][1]

    # U1: Unreachable ^dead block referencing %nope -> rejected by verifier with LTC_UNDEFINED_SSA
    live_entry = MlirBlock(
        label="^entry",
        args=(fn.params[0],),
        ops=(MlirOp(op_name="func.return", results=(), operands=(fn.params[0][0],), attrs=()),),
    )
    dead_blk = MlirBlock(
        label="^dead",
        args=(),
        ops=(MlirOp(op_name="func.return", results=(), operands=("%nope",), attrs=()),),
    )
    dead_fn = MlirFunc(
        sym_name="dead_ssa",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(live_entry, dead_blk)),
    )
    res_dead = verify_parsed(replace(base_mod, functions=(dead_fn,)))
    assert not res_dead.passed
    assert ErrorCode.LTC_UNDEFINED_SSA in {d.code for d in res_dead.diagnostics}

    # U2: Duplicate SSA definition (%q_dup defined twice in same function) -> LTC_DUPLICATE_SSA
    rot_attrs = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 1.1e-5),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )
    op_a = MlirOp(
        op_name="ltc.patch_rotate",
        results=(("%q_dup", q_ty),),
        operands=(fn.params[0][0],),
        attrs=rot_attrs,
    )
    op_b = MlirOp(
        op_name="ltc.patch_rotate",
        results=(("%q_dup", q_ty),),
        operands=("%q_dup",),
        attrs=(
            ("branch_class", "pauli_deferred"),
            ("component_id", 0),
            ("eps_suffix", 5.34e-6),
            ("error_cost", 2.1e-7),
            ("latency_cyc", 27),
        ),
    )
    dup_ssa_fn = MlirFunc(
        sym_name="dup_ssa",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        op_a,
                        op_b,
                        MlirOp(op_name="func.return", results=(), operands=("%q_dup",), attrs=()),
                    ),
                ),
            )
        ),
    )
    res_dup = verify_parsed(replace(base_mod, functions=(dup_ssa_fn,)))
    assert not res_dup.passed
    assert ErrorCode.LTC_DUPLICATE_SSA in {d.code for d in res_dup.diagnostics}

    # U6: Diamond CFG sharing exit block -> memoized V6 walk passes cleanly
    e_blk = MlirBlock(
        label="^entry",
        args=(fn.params[0], ("%c", "i1")),
        ops=(
            MlirOp(
                op_name="cf.cond_br",
                results=(),
                operands=("%c",),
                attrs=(),
                successors=("^b1", "^b2"),
            ),
        ),
    )
    b1_blk = MlirBlock(
        label="^b1",
        args=(),
        ops=(MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^tail",)),),
    )
    b2_blk = MlirBlock(
        label="^b2",
        args=(),
        ops=(MlirOp(op_name="cf.br", results=(), operands=(), attrs=(), successors=("^tail",)),),
    )
    tail_blk = MlirBlock(
        label="^tail",
        args=(),
        ops=(
            MlirOp(
                op_name="ltc.patch_rotate",
                results=(("%qt", q_ty),),
                operands=(fn.params[0][0],),
                attrs=(
                    ("branch_class", "pauli_deferred"),
                    ("component_id", 0),
                    ("eps_suffix", 5.34e-6),
                    ("error_cost", 2.1e-7),
                    ("latency_cyc", 27),
                ),
            ),
            MlirOp(op_name="func.return", results=(), operands=("%qt",), attrs=()),
        ),
    )
    diamond_fn = MlirFunc(
        sym_name="diamond_v6",
        params=(fn.params[0], ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(blocks=(e_blk, b1_blk, b2_blk, tail_blk)),
    )
    res_diamond = verify_parsed(replace(base_mod, functions=(diamond_fn,)))
    assert res_diamond.passed, f"Unexpected diamond CFG diagnostics: {res_diamond.diagnostics}"


def test_f3_f4_f5_f6_dead_non_dom_nested_shadow_digest_cache_and_typeerror(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import importlib.resources

    from qt_ltc.verifier.engine import _VALIDATOR_CACHE

    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    q_ty = fn.params[0][1]
    rot_attrs = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 1.1e-5),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )

    # F3: Dead block referencing value defined in live ^entry -> LTC_UNDEFINED_SSA in verifier
    dead_non_dom_fn = MlirFunc(
        sym_name="dead_non_dom",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%live_r", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%live_r",), attrs=()),
                    ),
                ),
                MlirBlock(
                    label="^dead",
                    args=(),
                    ops=(
                        MlirOp(op_name="func.return", results=(), operands=("%live_r",), attrs=()),
                    ),
                ),
            )
        ),
    )
    res_f3 = verify_parsed(replace(base_mod, functions=(dead_non_dom_fn,)))
    assert not res_f3.passed
    assert ErrorCode.LTC_UNDEFINED_SSA in {d.code for d in res_f3.diagnostics}

    # F4: Nested scf.if block argument shadowing function parameter -> LTC_DUPLICATE_SSA
    shadow_if_op = MlirOp(
        op_name="scf.if",
        results=(("%q_if", q_ty),),
        operands=("%c",),
        attrs=(),
        regions=(
            MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^then",
                        args=(fn.params[0],),
                        ops=(
                            MlirOp(
                                op_name="scf.yield",
                                results=(),
                                operands=(fn.params[0][0],),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
            MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^else",
                        args=(),
                        ops=(
                            MlirOp(
                                op_name="scf.yield",
                                results=(),
                                operands=(fn.params[0][0],),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        ),
    )
    shadow_fn = MlirFunc(
        sym_name="nested_shadow",
        params=(fn.params[0], ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0], ("%c", "i1")),
                    ops=(
                        shadow_if_op,
                        MlirOp(op_name="func.return", results=(), operands=("%q_if",), attrs=()),
                    ),
                ),
            )
        ),
    )
    res_f4 = verify_parsed(replace(base_mod, functions=(shadow_fn,)))
    assert not res_f4.passed
    assert ErrorCode.LTC_DUPLICATE_SSA in {d.code for d in res_f4.diagnostics}

    # F5: Validator cache keys are strictly sha256 digest strings (no raw text keys)
    res_valid = verify_files(VALID_MLIR, witness_path=VALID_WITNESS, qir_path=VALID_LL)
    assert res_valid.passed
    assert _VALIDATOR_CACHE
    assert all(
        isinstance(k, str) and k.startswith("sha256:") and len(k) == 71 for k in _VALIDATOR_CACHE
    )

    # F6: importlib.resources.files raising TypeError -> CLI_IO_ERROR and CLI exit 2
    orig_is_file = Path.is_file

    def _hide_repo_schemas(self: Path) -> bool:
        if self.name.endswith(".schema.json") and self.parent.name == "schemas":
            return False
        return orig_is_file(self)

    def _type_error_pkg(pkg: str) -> Any:
        raise TypeError(f"Simulated MultiplexedPath error for {pkg}")

    monkeypatch.setattr(Path, "is_file", _hide_repo_schemas)
    monkeypatch.setattr(importlib.resources, "files", _type_error_pkg)
    res_f6 = verify_files(VALID_MLIR, witness_path=VALID_WITNESS, qir_path=VALID_LL)
    assert not res_f6.passed
    assert [d.code for d in res_f6.diagnostics] == [ErrorCode.CLI_IO_ERROR]
    rc_f6 = cli_main(["verify", "--ir", str(VALID_MLIR), "--witness", str(VALID_WITNESS), "--json"])
    assert rc_f6 == 2


def test_n2_n3_n4_structural_suppression_and_closed_allowlist_enforcement() -> None:
    from qt_ltc.core import LtcError

    base_text = VALID_MLIR.read_text(encoding="utf-8")
    base_mod = parse_mlir(base_text)
    fn = base_mod.functions[0]
    q_ty = fn.params[0][1]
    rot_attrs = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 1.0e-9),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )

    # N3 + N2: Duplicate SSA across two dead blocks whose ops would fail V6 must suppress V6/V9
    cross_dead_fn = MlirFunc(
        sym_name="cross_dead_dup",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=(fn.params[0][0],),
                            attrs=(),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^dead1",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%d_dup", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%d_dup",), attrs=()),
                    ),
                ),
                MlirBlock(
                    label="^dead2",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%d_dup", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%d_dup",), attrs=()),
                    ),
                ),
            )
        ),
    )
    res_n3 = verify_parsed(replace(base_mod, functions=(cross_dead_fn,)))
    assert not res_n3.passed
    assert {d.code for d in res_n3.diagnostics} == {ErrorCode.LTC_DUPLICATE_SSA}

    # Track B1 (parser): textual scf.if is rejected at parse time with QIR_UNLOWERABLE_OP
    bad_scf_mlir = (
        base_text.split("  func.func @distributed_t_gadget_tail")[0]
        + """  func.func @bad_scf_ret(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">, %c : i1) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    %out = scf.if %c -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
      func.return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    } else {
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }
    func.return %out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_scf_parse:
        parse_mlir(bad_scf_mlir)
    assert exc_scf_parse.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "--convert-scf-to-cf" in exc_scf_parse.value.diagnostic.message

    # N4 (AST closed allowlist): unsupported scf.for carrying nested region -> QIR_UNLOWERABLE_OP
    bad_scf_ast_op = MlirOp(
        op_name="scf.for",
        results=(),
        operands=(),
        attrs=(),
        regions=(
            MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^body",
                        args=(),
                        ops=(
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=(fn.params[0][0],),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        ),
    )
    bad_scf_ast_fn = MlirFunc(
        sym_name="bad_scf_ast",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        bad_scf_ast_op,
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=(fn.params[0][0],),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_n4_ast = verify_parsed(replace(base_mod, functions=(bad_scf_ast_fn,)))
    assert not res_n4_ast.passed
    assert {d.code for d in res_n4_ast.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}
    assert any(
        "ltc v1.0" in d.message
        and "--convert-scf-to-cf" in d.message
        and "qt-ltc verify" in d.message
        for d in res_n4_ast.diagnostics
    )


def test_f1_scoped_suppression_preserves_independent_v6_and_v9_checks() -> None:
    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    dec_text = (REPO_ROOT / "docs" / "DECISIONS.md").read_text(encoding="utf-8")
    assert "### Structural-Defect Suppression Rule" in spec_text
    assert "## ADR-014:" in dec_text

    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    q_ty = fn.params[0][1]
    batch_ty = fn.params[3][1]
    rot_attrs = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 1.0e-9),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )
    dup_fn = MlirFunc(
        sym_name="dup_with_cfg_bypass",
        params=(fn.params[0],),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0],),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=(fn.params[0][0],),
                            attrs=(),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^dead1",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%dup",), attrs=()),
                    ),
                ),
                MlirBlock(
                    label="^dead2",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%dup",), attrs=()),
                    ),
                ),
            )
        ),
    )

    # Duplicate SSA + schedule_verified=False -> keeps V6_SCHEDULE_UNVERIFIED while suppressing V6_SUFFIX_NON_MONOTONE
    res_v6_cfg = verify_parsed(replace(base_mod, schedule_verified=False, functions=(dup_fn,)))
    codes_v6 = {d.code for d in res_v6_cfg.diagnostics}
    assert codes_v6 == {ErrorCode.LTC_DUPLICATE_SSA, ErrorCode.V6_SCHEDULE_UNVERIFIED}

    # Duplicate SSA + gamma_timeout=None -> keeps V9_TIMEOUT_GAMMA_MISSING while suppressing V9_TIMEOUT_HAZARD_EXCEEDS_SLACK
    res_v9_gamma = verify_parsed(
        replace(
            base_mod,
            stall_model=replace(base_mod.stall_model, gamma_timeout=None, W_max_cyc=999999999),
            functions=(dup_fn,),
        )
    )
    codes_v9_gamma = {d.code for d in res_v9_gamma.diagnostics}
    assert codes_v9_gamma == {ErrorCode.LTC_DUPLICATE_SSA, ErrorCode.V9_TIMEOUT_GAMMA_MISSING}

    # Duplicate SSA + prefill undersized pool (and huge TTL latency) -> keeps V9_PREFILL_POOL_INSUFFICIENT, suppresses V9_PREFILL_TTL_EXCEEDED
    peer_param = ("%q_peer", q_ty)
    prefill_dup_fn = MlirFunc(
        sym_name="dup_prefill",
        params=(fn.params[0], peer_param, fn.params[3]),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(fn.params[0], peer_param, fn.params[3]),
                    ops=(
                        MlirOp(
                            op_name="ltc.remote_seam_merge",
                            results=(("%qm", q_ty),),
                            operands=(fn.params[0][0], peer_param[0], fn.params[3][0]),
                            attrs=(
                                ("branch_class", "hard_barrier"),
                                ("component_id", 0),
                                ("eps_suffix", 5.0e-5),
                                ("error_cost", 5.0e-5),
                                ("latency_cyc", 9),
                                ("seam_d", 9),
                                ("start_cyc", 9999999),
                            ),
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%qm",), attrs=()),
                    ),
                ),
                MlirBlock(
                    label="^dead1",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup_p", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%dup_p",), attrs=()),
                    ),
                ),
                MlirBlock(
                    label="^dead2",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup_p", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%dup_p",), attrs=()),
                    ),
                ),
            )
        ),
    )
    assert isinstance(batch_ty, type(fn.params[3][1]))
    res_prefill = verify_parsed(
        replace(
            base_mod,
            admitted=replace(base_mod.admitted, admitted_pool=1),
            stall_model=replace(base_mod.stall_model, mode="prefill"),
            functions=(prefill_dup_fn,),
        )
    )
    codes_prefill = {d.code for d in res_prefill.diagnostics}
    assert codes_prefill == {
        ErrorCode.LTC_DUPLICATE_SSA,
        ErrorCode.V9_PREFILL_POOL_INSUFFICIENT,
    }


def test_closed_allowlist_rejects_scf_siblings_custom_ops_and_regions() -> None:
    from qt_ltc.core import LtcError

    base_text = VALID_MLIR.read_text(encoding="utf-8")
    base_mod = parse_mlir(base_text)
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]
    q_ty = fn.params[0][1]

    def _scf_if_fn(
        results: tuple[tuple[str, Any], ...],
        yield_operands: tuple[str, ...],
        ret_operand: str,
    ) -> MlirFunc:
        return MlirFunc(
            sym_name="scf_if_test",
            params=(fn.params[0], ("%c", "i1")),
            result_types=(q_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(fn.params[0], ("%c", "i1")),
                        ops=(
                            MlirOp(
                                op_name="scf.if",
                                results=results,
                                operands=("%c",),
                                attrs=(),
                                regions=(
                                    MlirRegion(
                                        blocks=(
                                            MlirBlock(
                                                label="^then",
                                                args=(),
                                                ops=(
                                                    MlirOp(
                                                        op_name="scf.yield",
                                                        results=(),
                                                        operands=yield_operands,
                                                        attrs=(),
                                                    ),
                                                ),
                                            ),
                                        )
                                    ),
                                    MlirRegion(
                                        blocks=(
                                            MlirBlock(
                                                label="^else",
                                                args=(),
                                                ops=(
                                                    MlirOp(
                                                        op_name="scf.yield",
                                                        results=(),
                                                        operands=(fn.params[0][0],)
                                                        if results
                                                        else (),
                                                        attrs=(),
                                                    ),
                                                ),
                                            ),
                                        )
                                    ),
                                ),
                            ),
                            MlirOp(
                                op_name="func.return", results=(), operands=(ret_operand,), attrs=()
                            ),
                        ),
                    ),
                )
            ),
        )

    # AST scf.if rejected solely by closed allowlist with deterministic ltc v1.0 CLI guidance
    res_ok = verify_parsed(
        replace(
            base_mod,
            functions=(_scf_if_fn((("%out", q_ty),), (fn.params[0][0],), "%out"),),
        )
    )
    assert not res_ok.passed
    assert {d.code for d in res_ok.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}
    assert len(res_ok.diagnostics) == 1
    scf_msg = res_ok.diagnostics[0].message
    assert "ltc v1.0" in scf_msg
    assert "--convert-scf-to-cf" in scf_msg
    assert "qt-ltc verify" in scf_msg
    assert "v0.1" not in scf_msg
    assert "ltc-verify" not in scf_msg

    # AST unsupported siblings and arbitrary custom op all fail with QIR_UNLOWERABLE_OP
    nested_return_op = MlirOp(
        op_name="scf.for",
        results=(),
        operands=(),
        attrs=(),
        regions=(
            MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^body",
                        args=(),
                        ops=(
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=(fn.params[0][0],),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        ),
    )
    ast_bad_ops = [
        ("scf.for", nested_return_op, True),
        ("scf.while", MlirOp(op_name="scf.while", results=(), operands=(), attrs=()), True),
        (
            "scf.yield",
            MlirOp(
                op_name="scf.yield",
                results=(),
                operands=(fn.params[0][0],),
                attrs=(),
            ),
            True,
        ),
        ("foo.bar", MlirOp(op_name="foo.bar", results=(), operands=(), attrs=()), False),
    ]
    for op_name, bad_op, expects_scf_guidance in ast_bad_ops:
        bad_fn = replace(
            fn,
            body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops[:-1], bad_op, blk.ops[-1])),)),
        )
        res_bad = verify_parsed(replace(base_mod, functions=(bad_fn,)))
        assert not res_bad.passed, op_name
        assert {d.code for d in res_bad.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}
        msg = res_bad.diagnostics[0].message
        assert "ltc v1.0" in msg
        if expects_scf_guidance:
            assert "--convert-scf-to-cf" in msg
            assert "qt-ltc verify" in msg
        else:
            assert "closed ltc v1.0 MLIR op allowlist" in msg
            assert "directly lowerable to QIR" in msg
        assert "v0.1" not in msg
        assert "ltc-verify" not in msg

    # Region-carrying allowlisted op rejected instead of silently skipping nested-region checks
    nested_empty = MlirRegion(blocks=(MlirBlock(label="^nested", args=(), ops=()),))
    region_op = replace(blk.ops[1], regions=(nested_empty,))
    region_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(blocks=(replace(blk, ops=(blk.ops[0], region_op, *blk.ops[2:])),)),
            ),
        ),
    )
    res_region = verify_parsed(region_mod)
    assert not res_region.passed
    assert {d.code for d in res_region.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}
    assert len(res_region.diagnostics) == 1
    region_msg = res_region.diagnostics[0].message
    assert "Region-carrying MLIR op 'ltc.patch_rotate'" in region_msg
    assert "ltc v1.0" in region_msg

    # Parser negatives: empty pretty scf.if rejected at parse time with QIR_UNLOWERABLE_OP
    header = base_text.split("  func.func @distributed_t_gadget_tail")[0]
    empty_scf_mlir = (
        header
        + """  func.func @empty_scf(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">, %c : i1) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    %out = scf.if %c -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    } else {
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }
    func.return %out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_empty_scf:
        parse_mlir(empty_scf_mlir)
    assert exc_empty_scf.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "--convert-scf-to-cf" in exc_empty_scf.value.diagnostic.message
    assert "qt-ltc verify" in exc_empty_scf.value.diagnostic.message
    assert "ltc-verify" not in exc_empty_scf.value.diagnostic.message

    # Parser negatives: generic-form "scf.if" rejected at parse time with QIR_UNLOWERABLE_OP
    generic_bad_scf = (
        header
        + """  func.func @generic_bad_scf(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">, %c : i1) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    %out = "scf.if"(%c) ({
      func.return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }, {
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }) : (i1) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    func.return %out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_gen_scf:
        parse_mlir(generic_bad_scf)
    assert exc_gen_scf.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "--convert-scf-to-cf" in exc_gen_scf.value.diagnostic.message
    assert "qt-ltc verify" in exc_gen_scf.value.diagnostic.message

    # Parser negative: standalone scf.yield rejected upfront with QIR_UNLOWERABLE_OP
    standalone_yield = (
        header
        + """  func.func @standalone_yield(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_yield:
        parse_mlir(standalone_yield)
    assert exc_yield.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "--convert-scf-to-cf" in exc_yield.value.diagnostic.message
    assert "qt-ltc verify" in exc_yield.value.diagnostic.message


def test_c1_lowerability_multi_result_and_branch_arg_parity() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]
    q_ty = fn.params[0][1]
    q412_ty = fn.params[1][1]

    def _mod_with(func: MlirFunc) -> Any:
        return replace(base_mod, functions=(func,))

    fac_ty = fn.params[2][1]
    batch_ty = fn.params[3][1]

    def _branch_arg_fn(sym_name: str, arg_name: str, arg_ty: Any) -> MlirFunc:
        return MlirFunc(
            sym_name=sym_name,
            params=((arg_name, arg_ty),),
            result_types=(q_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=((arg_name, arg_ty),),
                        ops=(
                            MlirOp(
                                op_name="cf.br",
                                results=(),
                                operands=(arg_name,),
                                attrs=(),
                                successors=("^next",),
                            ),
                        ),
                    ),
                    MlirBlock(
                        label="^next",
                        args=(("%q_arg", q_ty),),
                        ops=(
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=("%q_arg",),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        )

    # Positive boundary: exact MLIR type match (rotated_surface lqubit -> rotated_surface lqubit).
    res_same_ty_ok = verify_parsed(_mod_with(_branch_arg_fn("branch_same_ty_ok", "%q", q_ty)))
    assert res_same_ty_ok.passed, f"Unexpected diagnostics: {res_same_ty_ok.diagnostics}"

    # Exact MLIR type equality: factory_slot / seam_batch / cross-family lqubit -> lqubit rejected.
    for bad_name, bad_ty in (
        ("factory_slot", fac_ty),
        ("seam_batch", batch_ty),
        ("q412", q412_ty),
    ):
        res_bad = verify_parsed(
            _mod_with(_branch_arg_fn(f"branch_{bad_name}_bad", f"%{bad_name}", bad_ty))
        )
        assert not res_bad.passed, bad_name
        assert {d.code for d in res_bad.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}, bad_name

    # Multi-result function (>1) -> QIR_PROHIBITED_TYPE
    multi_return = MlirOp(
        op_name="func.return",
        results=(),
        operands=(blk.ops[4].results[0][0], blk.ops[3].results[1][0]),
        attrs=(),
    )
    multi_fn = replace(
        fn,
        result_types=(q_ty, "i1"),
        body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops[:-1], multi_return)),)),
    )
    res_multi = verify_parsed(_mod_with(multi_fn))
    assert not res_multi.passed
    assert {d.code for d in res_multi.diagnostics} == {ErrorCode.QIR_PROHIBITED_TYPE}

    # cf.br branch arg count mismatch -> LTC_OP_ARITY_MISMATCH
    target_blk = MlirBlock(
        label="^next",
        args=(("%q_arg", q_ty),),
        ops=(
            MlirOp(
                op_name="func.return",
                results=(),
                operands=("%q_arg",),
                attrs=(),
            ),
        ),
    )
    branch_arity_bad = MlirFunc(
        sym_name="branch_arity_bad",
        params=(),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^next",),
                        ),
                    ),
                ),
                target_blk,
            )
        ),
    )
    res_br_arity = verify_parsed(_mod_with(branch_arity_bad))
    assert not res_br_arity.passed
    assert {d.code for d in res_br_arity.diagnostics} == {ErrorCode.LTC_OP_ARITY_MISMATCH}

    # cf.br branch arg exact-MLIR-type mismatch -> LTC_OP_TYPE_MISMATCH
    branch_type_bad = MlirFunc(
        sym_name="branch_type_bad",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty), ("%c", "i1")),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=("%c",),
                            attrs=(),
                            successors=("^next",),
                        ),
                    ),
                ),
                target_blk,
            )
        ),
    )
    res_br_type = verify_parsed(_mod_with(branch_type_bad))
    assert not res_br_type.passed
    assert {d.code for d in res_br_type.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}

    # cf.cond_br to same destination with differing branch args -> QIR_UNLOWERABLE_OP
    def _same_dest_mod(sym_name: str, operands: tuple[str, ...]) -> Any:
        same_dest_fn = MlirFunc(
            sym_name=sym_name,
            params=(("%q1", q_ty), ("%q2", q_ty), ("%c", "i1")),
            result_types=(q_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(("%q1", q_ty), ("%q2", q_ty), ("%c", "i1")),
                        ops=(
                            MlirOp(
                                op_name="cf.cond_br",
                                results=(),
                                operands=operands,
                                attrs=(("operand_segment_sizes", (1, 1, 1)),),
                                successors=("^m", "^m"),
                            ),
                        ),
                    ),
                    MlirBlock(
                        label="^m",
                        args=(("%q_sel", q_ty),),
                        ops=(
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=("%q_sel",),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        )
        return _mod_with(same_dest_fn)

    res_same_dest_bad = verify_parsed(_same_dest_mod("same_dest_bad", ("%c", "%q1", "%q2")))
    assert not res_same_dest_bad.passed
    assert {d.code for d in res_same_dest_bad.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}

    # Positive boundary: same destination with identical branch args is lowerable
    res_same_dest_ok = verify_parsed(_same_dest_mod("same_dest_ok", ("%c", "%q1", "%q1")))
    assert res_same_dest_ok.passed, f"Unexpected diagnostics: {res_same_dest_ok.diagnostics}"


def test_c1_branch_cond_segment_entry_block_and_shape_parity() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    q_ty = fn.params[0][1]

    def _mod_with(func: MlirFunc) -> Any:
        return replace(base_mod, functions=(func,))

    def _void_ret_block(label: str) -> MlirBlock:
        return MlirBlock(
            label=label,
            args=(),
            ops=(MlirOp(op_name="func.return", results=(), operands=(), attrs=()),),
        )

    # cf.cond_br condition must be i1 -> LTC_OP_TYPE_MISMATCH
    cond_i32_fn = MlirFunc(
        sym_name="cond_i32",
        params=(("%c", "i32"),),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%c", "i32"),),
                    ops=(
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c",),
                            attrs=(),
                            successors=("^t", "^f"),
                        ),
                    ),
                ),
                _void_ret_block("^t"),
                _void_ret_block("^f"),
            )
        ),
    )
    res_cond_ty = verify_parsed(_mod_with(cond_i32_fn))
    assert not res_cond_ty.passed
    assert {d.code for d in res_cond_ty.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}

    # cf.cond_br with branch operands requires operand_segment_sizes -> LTC_OP_ARITY_MISMATCH
    cond_missing_seg_fn = MlirFunc(
        sym_name="cond_missing_seg",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty), ("%c", "i1")),
                    ops=(
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c", "%q"),
                            attrs=(),
                            successors=("^m", "^f"),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^m",
                    args=(("%qm", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%qm",),
                            attrs=(),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^f",
                    args=(("%qf", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%qf",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_missing_seg = verify_parsed(_mod_with(cond_missing_seg_fn))
    assert not res_missing_seg.passed
    assert {d.code for d in res_missing_seg.diagnostics} == {ErrorCode.LTC_OP_ARITY_MISMATCH}

    # Malformed operand_segment_sizes tuple shape -> PARSE_MLIR_SYNTAX
    cond_bad_seg_shape_fn = MlirFunc(
        sym_name="cond_bad_seg_shape",
        params=(("%c", "i1"),),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%c", "i1"),),
                    ops=(
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c",),
                            attrs=(("operand_segment_sizes", (1, 0)),),
                            successors=("^t", "^f"),
                        ),
                    ),
                ),
                _void_ret_block("^t"),
                _void_ret_block("^f"),
            )
        ),
    )
    res_seg_shape = verify_parsed(_mod_with(cond_bad_seg_shape_fn))
    assert not res_seg_shape.passed
    assert {d.code for d in res_seg_shape.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    # operand_segment_sizes count mismatch -> LTC_OP_ARITY_MISMATCH
    cond_seg_mismatch_fn = MlirFunc(
        sym_name="cond_seg_mismatch",
        params=(("%q", q_ty), ("%c", "i1")),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty), ("%c", "i1")),
                    ops=(
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c", "%q"),
                            attrs=(("operand_segment_sizes", (1, 0, 0)),),
                            successors=("^t", "^f"),
                        ),
                    ),
                ),
                _void_ret_block("^t"),
                _void_ret_block("^f"),
            )
        ),
    )
    res_seg_count = verify_parsed(_mod_with(cond_seg_mismatch_fn))
    assert not res_seg_count.passed
    assert {d.code for d in res_seg_count.diagnostics} == {ErrorCode.LTC_OP_ARITY_MISMATCH}

    # cf.br must have exactly 1 successor -> PARSE_MLIR_SYNTAX
    br_no_succ_fn = MlirFunc(
        sym_name="br_no_succ",
        params=(),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_br_shape = verify_parsed(_mod_with(br_no_succ_fn))
    assert not res_br_shape.passed
    assert {d.code for d in res_br_shape.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    # cf.cond_br must have exactly 2 successors -> PARSE_MLIR_SYNTAX
    cond_one_succ_fn = MlirFunc(
        sym_name="cond_one_succ",
        params=(("%c", "i1"),),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%c", "i1"),),
                    ops=(
                        MlirOp(
                            op_name="cf.cond_br",
                            results=(),
                            operands=("%c",),
                            attrs=(),
                            successors=("^t",),
                        ),
                    ),
                ),
                _void_ret_block("^t"),
            )
        ),
    )
    res_cond_shape = verify_parsed(_mod_with(cond_one_succ_fn))
    assert not res_cond_shape.passed
    assert {d.code for d in res_cond_shape.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    # Branch to entry block produces invalid LLVM IR -> QIR_UNLOWERABLE_OP
    branch_to_entry_fn = MlirFunc(
        sym_name="branch_to_entry",
        params=(),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^entry",),
                        ),
                    ),
                ),
            )
        ),
    )
    res_to_entry = verify_parsed(_mod_with(branch_to_entry_fn))
    assert not res_to_entry.passed
    assert {d.code for d in res_to_entry.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}

    # Entry block arg count mismatch -> LTC_OP_ARITY_MISMATCH
    entry_arg_count_fn = MlirFunc(
        sym_name="entry_arg_count",
        params=(),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%qx", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%qx",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_entry_count = verify_parsed(_mod_with(entry_arg_count_fn))
    assert not res_entry_count.passed
    assert {d.code for d in res_entry_count.diagnostics} == {ErrorCode.LTC_OP_ARITY_MISMATCH}

    # Entry block arg type mismatch -> LTC_OP_TYPE_MISMATCH
    q412_ty = fn.params[1][1]
    entry_arg_type_fn = MlirFunc(
        sym_name="entry_arg_type",
        params=(("%q", q412_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_entry_type = verify_parsed(_mod_with(entry_arg_type_fn))
    assert not res_entry_type.passed
    assert {d.code for d in res_entry_type.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}

    # Positive boundary: entry block with no explicit args falls back to function params
    entry_fallback_fn = MlirFunc(
        sym_name="entry_fallback",
        params=(("%q", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res_entry_fallback = verify_parsed(_mod_with(entry_fallback_fn))
    assert res_entry_fallback.passed, f"Unexpected diagnostics: {res_entry_fallback.diagnostics}"

    # Duplicate function symbol names cannot lower to LLVM -> QIR_UNLOWERABLE_OP
    dup_void_fn = MlirFunc(
        sym_name="dup_symbol",
        params=(),
        result_types=(),
        body=MlirRegion(blocks=(_void_ret_block("^entry"),)),
    )
    res_dup_sym = verify_parsed(replace(base_mod, functions=(dup_void_fn, dup_void_fn)))
    assert not res_dup_sym.passed
    assert {d.code for d in res_dup_sym.diagnostics} == {ErrorCode.QIR_UNLOWERABLE_OP}


def test_c1_required_attrs_and_switch_destination_parity() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]
    q_ty = fn.params[0][1]

    patch_attrs: tuple[tuple[str, Any], ...] = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 5.34e-6),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )

    def _patch_mod(attrs: tuple[tuple[str, Any], ...]) -> Any:
        patch_fn = MlirFunc(
            sym_name="patch_attr_test",
            params=(("%q", q_ty),),
            result_types=(q_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(("%q", q_ty),),
                        ops=(
                            MlirOp(
                                op_name="ltc.patch_rotate",
                                results=(("%q1", q_ty),),
                                operands=("%q",),
                                attrs=attrs,
                            ),
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=("%q1",),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        )
        return replace(base_mod, functions=(patch_fn,))

    res_patch_ok = verify_parsed(_patch_mod(patch_attrs))
    assert res_patch_ok.passed, f"Unexpected diagnostics: {res_patch_ok.diagnostics}"

    # Missing/invalid required ltc.* attributes -> PARSE_MLIR_SYNTAX
    for key in ("branch_class", "component_id", "eps_suffix", "error_cost", "latency_cyc"):
        reduced_attrs = tuple(pair for pair in patch_attrs if pair[0] != key)
        res_missing = verify_parsed(_patch_mod(reduced_attrs))
        assert not res_missing.passed, key
        assert ErrorCode.PARSE_MLIR_SYNTAX in {d.code for d in res_missing.diagnostics}, key

    bool_latency_attrs = tuple(
        (key, True) if key == "latency_cyc" else (key, val) for key, val in patch_attrs
    )
    res_bool = verify_parsed(_patch_mod(bool_latency_attrs))
    assert not res_bool.passed
    assert ErrorCode.PARSE_MLIR_SYNTAX in {d.code for d in res_bool.diagnostics}

    # cond_clifford with clifford_sinkable requires max_sink_cyc
    cond_op = blk.ops[4]
    cond_no_sink = replace(
        cond_op,
        attrs=tuple((k, v) for k, v in cond_op.attrs if k != "max_sink_cyc"),
    )
    mod_cond_no_sink = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:4], cond_no_sink, blk.ops[5])),)
                ),
            ),
        ),
    )
    res_cond_no_sink = verify_parsed(mod_cond_no_sink)
    assert not res_cond_no_sink.passed
    assert {d.code for d in res_cond_no_sink.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    # code_convert requires src_d/dst_d; remote_seam_merge requires seam_d
    code_op = blk.ops[0]
    for key in ("src_d", "dst_d"):
        code_missing = replace(code_op, attrs=tuple((k, v) for k, v in code_op.attrs if k != key))
        mod_code_missing = replace(
            base_mod,
            functions=(
                replace(
                    fn,
                    body=MlirRegion(blocks=(replace(blk, ops=(code_missing, *blk.ops[1:])),)),
                ),
            ),
        )
        res_code_missing = verify_parsed(mod_code_missing)
        assert not res_code_missing.passed, key
        assert {d.code for d in res_code_missing.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    merge_op = blk.ops[2]
    merge_no_seam = replace(
        merge_op, attrs=tuple((k, v) for k, v in merge_op.attrs if k != "seam_d")
    )
    mod_merge_no_seam = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:2], merge_no_seam, *blk.ops[3:])),)
                ),
            ),
        ),
    )
    res_merge_no_seam = verify_parsed(mod_merge_no_seam)
    assert not res_merge_no_seam.passed
    merge_codes = {d.code for d in res_merge_no_seam.diagnostics}
    assert ErrorCode.PARSE_MLIR_SYNTAX in merge_codes
    assert ErrorCode.V7_SEAM_BATCH_TOO_SMALL in merge_codes

    # cf.switch destination block arguments are unsupported -> LTC_OP_ARITY_MISMATCH
    def _void_ret_block(label: str, args: tuple[tuple[str, Any], ...] = ()) -> MlirBlock:
        return MlirBlock(
            label=label,
            args=args,
            ops=(MlirOp(op_name="func.return", results=(), operands=(), attrs=()),),
        )

    def _switch_mod(
        selector_ty: Any,
        attrs: tuple[tuple[str, Any], ...],
        successors: tuple[str, ...],
        dest_blocks: tuple[MlirBlock, ...],
    ) -> Any:
        sw_fn = MlirFunc(
            sym_name="switch_check",
            params=(("%k", selector_ty),),
            result_types=(),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(("%k", selector_ty),),
                        ops=(
                            MlirOp(
                                op_name="cf.switch",
                                results=(),
                                operands=("%k",),
                                attrs=attrs,
                                successors=successors,
                            ),
                        ),
                    ),
                    *dest_blocks,
                )
            ),
        )
        return replace(base_mod, functions=(sw_fn,))

    res_sw_dest = verify_parsed(
        _switch_mod(
            "i32",
            (("case_values", (0,)),),
            ("^d", "^c"),
            (_void_ret_block("^d", (("%qd", q_ty),)), _void_ret_block("^c")),
        )
    )
    assert not res_sw_dest.passed
    assert {d.code for d in res_sw_dest.diagnostics} == {ErrorCode.LTC_OP_ARITY_MISMATCH}

    # cf.switch successor count mismatch -> LTC_OP_ARITY_MISMATCH
    res_sw_count = verify_parsed(
        _switch_mod(
            "i32",
            (("case_values", (0, 1)),),
            ("^d", "^c"),
            (_void_ret_block("^d"), _void_ret_block("^c")),
        )
    )
    assert not res_sw_count.passed
    assert {d.code for d in res_sw_count.diagnostics} == {ErrorCode.LTC_OP_ARITY_MISMATCH}

    # Selector types that lower to non-LLVM-int (e.g. AST i8 -> f64) are rejected
    res_sw_i8 = verify_parsed(
        _switch_mod(
            cast(Any, "i8"),
            (("case_values", ()),),
            ("^d",),
            (_void_ret_block("^d"),),
        )
    )
    assert not res_sw_i8.passed
    assert {d.code for d in res_sw_i8.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}

    # Positive boundaries: default-only switch and i1 switch with cases {0, 1}
    res_sw_default_ok = verify_parsed(_switch_mod("i32", (), ("^d",), (_void_ret_block("^d"),)))
    assert res_sw_default_ok.passed, f"Unexpected diagnostics: {res_sw_default_ok.diagnostics}"
    res_sw_i1_ok = verify_parsed(
        _switch_mod(
            "i1",
            (("case_values", (0, 1)),),
            ("^d", "^c0", "^c1"),
            (_void_ret_block("^d"), _void_ret_block("^c0"), _void_ret_block("^c1")),
        )
    )
    assert res_sw_i1_ok.passed, f"Unexpected diagnostics: {res_sw_i1_ok.diagnostics}"


def test_f1_prime_unsupported_ast_types_fail_closed_in_verifier() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    bad_fn = MlirFunc(
        sym_name="unsupported_i8_ast",
        params=(("%q", cast(Any, "i8")),),
        result_types=(cast(Any, "i8"),),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q", cast(Any, "i8")),),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    res = verify_parsed(replace(base_mod, functions=(bad_fn,)))
    assert not res.passed
    codes = [d.code for d in res.diagnostics]
    assert codes
    assert set(codes) == {ErrorCode.LTC_OP_TYPE_MISMATCH}
    assert len(codes) == 3


def test_f1_triple_quad_malformed_ast_type_fields_fail_closed() -> None:
    from qt_ltc.core import LtcError
    from qt_ltc.core.model import FactorySlotType, LqubitType, SeamBatchType
    from qt_ltc.qir.emitter import emit_qir_from_mlir

    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    malformed_types: tuple[tuple[str, Any], ...] = (
        (
            "bad_qubit",
            LqubitType(family=cast(Any, "bogus"), d=-7, orient=cast(Any, "zz")),
        ),
        (
            "bad_qubit_zero_d",
            LqubitType(family="rotated_surface", d=0, orient="xz"),
        ),
        (
            "bad_qubit_bool_d",
            LqubitType(family="rotated_surface", d=True, orient="xz"),
        ),
        (
            "bad_factory",
            FactorySlotType(kind=cast(Any, "bogus"), phase=cast(Any, "bogus")),
        ),
        (
            "bad_seam",
            SeamBatchType(d_s=-1, mode=cast(Any, "bogus"), batch_size=0),
        ),
    )
    for label, bad_ty in malformed_types:
        bad_fn = MlirFunc(
            sym_name=label,
            params=(("%x", bad_ty),),
            result_types=(bad_ty,),
            body=MlirRegion(
                blocks=(
                    MlirBlock(
                        label="^entry",
                        args=(("%x", bad_ty),),
                        ops=(
                            MlirOp(
                                op_name="func.return",
                                results=(),
                                operands=("%x",),
                                attrs=(),
                            ),
                        ),
                    ),
                )
            ),
        )
        mod = replace(base_mod, functions=(bad_fn,))
        res = verify_parsed(mod)
        assert not res.passed, label
        assert {d.code for d in res.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}, label
        with pytest.raises(LtcError) as exc_info:
            emit_qir_from_mlir(mod)
        assert exc_info.value.diagnostic.code == ErrorCode.LTC_OP_TYPE_MISMATCH, label
        assert exc_info.value.diagnostic.invariant == "TYPING", label
