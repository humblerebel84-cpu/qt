from __future__ import annotations

import copy
import json
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.admission import assemble_and_stamp_artifacts
from qt_ltc.cli.main import main as cli_main
from qt_ltc.core import (
    ErrorCode,
    LtcError,
    canonicalize_mlir,
    compute_verified_ir_hash,
    parse_mlir,
)
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import MlirBlock, MlirFunc, MlirOp, MlirRegion
from qt_ltc.qir.bitcode_bridge import (
    assemble_to_bitcode,
    normalize_bitcode_to_ir,
    verify_llvm_ir,
)
from qt_ltc.qir.emitter import emit_qir_from_mlir
from qt_ltc.qir.projector import compute_verified_qir_hash, extract_qir_bundle, projection_to_dict
from qt_ltc.verifier import verify_artifacts, verify_parsed

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "schemas"
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
VALID_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
VALID_LL = VALID_DIR / "distributed_t_gadget_tail.ll"
VALID_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"


@contextmanager
def _hermetic_temp_dir() -> Iterator[Path]:
    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_test_") as tmp_dir:
            yield Path(tmp_dir)
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as tmp_dir:
            yield Path(tmp_dir)


def _load_golden_witness() -> dict[str, JsonValue]:
    loaded: Any = json.loads(VALID_WITNESS.read_text(encoding="utf-8"))
    assert isinstance(loaded, dict)
    return cast(dict[str, JsonValue], loaded)


def _load_qir_schema() -> dict[str, Any]:
    loaded: Any = json.loads(
        (SCHEMAS_DIR / "qir_projection.schema.json").read_text(encoding="utf-8")
    )
    assert isinstance(loaded, dict)
    return loaded


def test_emitted_qir_verifies_under_llvmlite_and_matches_golden_qir_hash() -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    emitted_ll = emit_qir_from_mlir(module, blank_witness_hash=False)

    verified_ll = verify_llvm_ir(emitted_ll)

    golden_qir_hash = compute_verified_qir_hash(VALID_LL.read_text(encoding="utf-8"))
    emitted_qir_hash = compute_verified_qir_hash(verified_ll)
    assert emitted_qir_hash == golden_qir_hash

    bundle = extract_qir_bundle(verified_ll)
    stall_meta = bundle.projection.module_metadata["stall"]
    assert isinstance(stall_meta, list)
    assert stall_meta[0] == "timeout"
    assert stall_meta[3] is None


@pytest.mark.determinism
def test_bitcode_roundtrip_preserves_verified_qir_hash_and_passes_v10() -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    emitted_ll = emit_qir_from_mlir(module, blank_witness_hash=False)

    bitcode = assemble_to_bitcode(emitted_ll)
    assert len(bitcode) > 0
    roundtripped_ll = normalize_bitcode_to_ir(bitcode)

    expected_qir_hash = compute_verified_qir_hash(VALID_LL.read_text(encoding="utf-8"))
    assert compute_verified_qir_hash(roundtripped_ll) == expected_qir_hash

    result = verify_artifacts(
        VALID_MLIR.read_text(encoding="utf-8"),
        witness_text=VALID_WITNESS.read_text(encoding="utf-8"),
        qir_text=roundtripped_ll,
    )
    assert result.passed, f"Unexpected diagnostics: {result.diagnostics}"
    assert result.computed_qir_hash == expected_qir_hash


@pytest.mark.determinism
def test_lowering_stamped_vs_unstamped_mlir_yields_identical_qir_hash() -> None:
    stamped_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    unstamped_mod = replace(
        stamped_mod,
        admitted=replace(stamped_mod.admitted, witness_hash=""),
    )

    qir_from_stamped = verify_llvm_ir(emit_qir_from_mlir(stamped_mod, blank_witness_hash=False))
    qir_from_unstamped = verify_llvm_ir(emit_qir_from_mlir(unstamped_mod, blank_witness_hash=True))

    assert compute_verified_qir_hash(qir_from_stamped) == compute_verified_qir_hash(
        qir_from_unstamped
    )


@pytest.mark.determinism
def test_canonical_generic_mlir_roundtrips_idempotently() -> None:
    original = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    canon_1 = canonicalize_mlir(original, blank_witness_hash=False)
    reparsed = parse_mlir(canon_1)
    canon_2 = canonicalize_mlir(reparsed, blank_witness_hash=False)

    assert canon_1 == canon_2
    assert compute_verified_ir_hash(original) == compute_verified_ir_hash(reparsed)


@pytest.mark.determinism
def test_canonical_mlir_assigns_block_args_in_lexical_preorder() -> None:
    header = VALID_MLIR.read_text(encoding="utf-8").split("  func.func @distributed_t_gadget_tail")[
        0
    ]
    cfg_mlir = (
        header
        + """  func.func @preorder_cfg(
      %c : i1,
      %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    %q_entry = ltc.patch_rotate %q {
      latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 1.5e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    cf.cond_br %c, ^then_bb(%q_entry : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">), ^else_bb(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
  ^then_bb(%qt : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    return %qt : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^else_bb(%qe : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    return %qe : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    canon = canonicalize_mlir(parse_mlir(cfg_mlir), blank_witness_hash=True)
    # Entry args are %0 (%c), %1 (%q); entry op result must be %2 BEFORE ^bb1(%3) and ^bb2(%4).
    assert '%2 = "ltc.patch_rotate"(%1)' in canon
    assert "^bb1(%3:" in canon
    assert "^bb2(%4:" in canon


def test_generic_func_type_mismatch_is_rejected() -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    canon = canonicalize_mlir(module, blank_witness_hash=True)
    mismatched = canon.replace(
        "function_type = (!ltc.lqubit",
        "function_type = (i1, !ltc.lqubit",
        1,
    )
    with pytest.raises(LtcError) as exc_info:
        parse_mlir(mismatched)
    assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX


def test_multi_block_cfg_phi_lowering_and_roundtrip_projection() -> None:
    header = VALID_MLIR.read_text(encoding="utf-8").split("  func.func @distributed_t_gadget_tail")[
        0
    ]
    cfg_mlir = (
        header
        + """  func.func @cfg_phi_fn(
      %c : i1,
      %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.cond_br %c, ^then_bb(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">), ^else_bb(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
  ^then_bb(%q_t : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    %q_rot = ltc.patch_rotate %q_t {
      latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 1.0e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    cf.br ^merge(%q_rot : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
  ^else_bb(%q_e : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    cf.br ^merge(%q_e : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
  ^merge(%q_merged : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    return %q_merged : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    mod = parse_mlir(cfg_mlir)
    emitted_ll = emit_qir_from_mlir(mod, blank_witness_hash=False)
    verified_ll = verify_llvm_ir(emitted_ll)
    bundle = extract_qir_bundle(verified_ll)

    Draft202012Validator(_load_qir_schema()).validate(projection_to_dict(bundle.projection))
    all_ops = [op.op for blk in bundle.projection.functions[0].blocks for op in blk.ops]
    assert "phi" in all_ops


def test_emitter_rejects_branch_arity_type_unlowerable_and_bad_gate() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]
    q_ty = fn.params[0][1]

    # Branch arg arity mismatch (cf.br passes 0 args to block expecting 1 arg)
    br_bad_arity = MlirOp(
        op_name="cf.br",
        results=(),
        operands=(),
        attrs=(),
        successors=("^next",),
    )
    next_blk = MlirBlock(
        label="^next",
        args=(("%q_arg", q_ty),),
        ops=(MlirOp(op_name="func.return", results=(), operands=("%q_arg",), attrs=()),),
    )
    mod_br_arity = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        MlirBlock(label="^entry", args=fn.params, ops=(br_bad_arity,)),
                        next_blk,
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_br:
        emit_qir_from_mlir(mod_br_arity)
    assert exc_br.value.diagnostic.code == ErrorCode.LTC_OP_ARITY_MISMATCH

    # Branch arg type mismatch (passing i1 %m_bit into !ltc.lqubit block arg)
    br_bad_type = MlirOp(
        op_name="cf.br",
        results=(),
        operands=(blk.ops[3].results[1][0],),
        attrs=(),
        successors=("^next",),
    )
    mod_br_type = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops[:4], br_bad_type)), next_blk)),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_ty:
        emit_qir_from_mlir(mod_br_type)
    assert exc_ty.value.diagnostic.code == ErrorCode.LTC_OP_TYPE_MISMATCH

    # cf.cond_br missing operand_segment_sizes when branch operands are present
    cond_br_missing_seg = MlirOp(
        op_name="cf.cond_br",
        results=(),
        operands=(blk.ops[3].results[1][0], blk.ops[3].results[0][0]),
        attrs=(),
        successors=("^next", "^next"),
    )
    mod_cond_seg = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:4], cond_br_missing_seg)), next_blk)
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_seg:
        emit_qir_from_mlir(mod_cond_seg)
    assert exc_seg.value.diagnostic.code == ErrorCode.LTC_OP_ARITY_MISMATCH

    # Ops outside closed regionless allowlist raise QIR_UNLOWERABLE_OP at emitter gate
    for high_op_name in ("scf.if", "scf.yield", "scf.for", "scf.while", "foo.bar"):
        high_op = MlirOp(op_name=high_op_name, results=(), operands=(), attrs=())
        mod_high = replace(
            base_mod,
            functions=(
                replace(
                    fn,
                    body=MlirRegion(
                        blocks=(MlirBlock(label="^entry", args=fn.params, ops=(high_op,)),)
                    ),
                ),
            ),
        )
        with pytest.raises(LtcError) as exc_high:
            emit_qir_from_mlir(mod_high)
        assert exc_high.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
        msg = exc_high.value.diagnostic.message
        assert "ltc v1.0" in msg
        if high_op_name.startswith("scf."):
            assert "--convert-scf-to-cf" in msg
            assert "qt-ltc verify" in msg
        else:
            assert "closed ltc v1.0 MLIR op allowlist" in msg
        assert "v0.1" not in msg
        assert "ltc-verify" not in msg

    # Region-carrying allowlisted op rejected rather than silently ignored
    region_op = replace(
        fn.body.blocks[0].ops[1],
        regions=(
            MlirRegion(
                blocks=(MlirBlock(label="^nested", args=(), ops=()),),
            ),
        ),
    )
    region_blk = replace(
        fn.body.blocks[0], ops=(fn.body.blocks[0].ops[0], region_op, *fn.body.blocks[0].ops[2:])
    )
    region_mod = replace(
        base_mod,
        functions=(replace(fn, body=MlirRegion(blocks=(region_blk,))),),
    )
    with pytest.raises(LtcError) as exc_region:
        emit_qir_from_mlir(region_mod)
    assert exc_region.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "Region-carrying MLIR op 'ltc.patch_rotate'" in exc_region.value.diagnostic.message
    assert "ltc v1.0" in exc_region.value.diagnostic.message

    # Disallowed Clifford gate in emitter
    bad_gate_mod = parse_mlir(
        VALID_MLIR.read_text(encoding="utf-8").replace(
            'ltc.cond_clifford "S"', 'ltc.cond_clifford "T"', 1
        )
    )
    with pytest.raises(LtcError) as exc_gate:
        emit_qir_from_mlir(bad_gate_mod)
    assert exc_gate.value.diagnostic.code == ErrorCode.LTC_INVALID_GATE

    # B4: cf.cond_br with identical true/false destination and differing branch args -> QIR_UNLOWERABLE_OP
    cond_same_dest = MlirOp(
        op_name="cf.cond_br",
        results=(),
        operands=(blk.ops[3].results[1][0], blk.ops[3].results[0][0], fn.params[0][0]),
        attrs=(("operand_segment_sizes", (1, 1, 1)),),
        successors=("^next", "^next"),
    )
    mod_b4 = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:4], cond_same_dest)), next_blk)
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_b4:
        emit_qir_from_mlir(mod_b4)
    assert exc_b4.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP

    # B1/B2 in emitter: two returns in one block, dead op after cf.br, zero-block helper -> QIR_UNLOWERABLE_OP
    mod_two_ret = replace(
        base_mod,
        functions=(
            replace(fn, body=MlirRegion(blocks=(replace(blk, ops=(*blk.ops, blk.ops[-1])),))),
        ),
    )
    with pytest.raises(LtcError) as exc_two_ret:
        emit_qir_from_mlir(mod_two_ret)
    assert exc_two_ret.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP

    dead_after_br = MlirBlock(
        label="^entry",
        args=fn.params,
        ops=(
            MlirOp(
                op_name="cf.br",
                results=(),
                operands=(fn.params[0][0],),
                attrs=(),
                successors=("^next",),
            ),
            blk.ops[-1],
        ),
    )
    mod_dead_br = replace(
        base_mod,
        functions=(replace(fn, body=MlirRegion(blocks=(dead_after_br, next_blk))),),
    )
    with pytest.raises(LtcError) as exc_dead_br:
        emit_qir_from_mlir(mod_dead_br)
    assert exc_dead_br.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP

    empty_helper_mod = replace(
        base_mod,
        functions=(
            replace(fn, sym_name="helper", params=(), result_types=(), body=MlirRegion(blocks=())),
        ),
    )
    with pytest.raises(LtcError) as exc_empty_fn:
        emit_qir_from_mlir(empty_helper_mod)
    assert exc_empty_fn.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP


def test_llvm_parser_rejects_unlisted_quantum_ltc_and_whitespace_callees() -> None:
    base_ll = VALID_LL.read_text(encoding="utf-8")

    bad_ltc_callee = base_ll.replace(
        "call void @__quantum__ltc__patch_rotate(ptr %q_comm)",
        "call void @__quantum__ltc__unknown_op(ptr %q_comm)",
        1,
    )
    with pytest.raises(LtcError) as exc_ltc:
        extract_qir_bundle(bad_ltc_callee)
    assert exc_ltc.value.diagnostic.code == ErrorCode.QIR_INVALID_CALLEE

    bad_ws_callee = base_ll.replace(
        "call void @__quantum__ltc__patch_rotate(ptr %q_comm)",
        'call void @"bad callee"(ptr %q_comm)',
        1,
    )
    with pytest.raises(LtcError) as exc_ws:
        extract_qir_bundle(bad_ws_callee)
    assert exc_ws.value.diagnostic.code == ErrorCode.QIR_INVALID_CALLEE


def test_five_step_witness_assembly_and_stamping_end_to_end() -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    unstamped_mod = replace(module, admitted=replace(module.admitted, witness_hash=""))
    template_witness = _load_golden_witness()
    snapshot_before = copy.deepcopy(template_witness)

    bundle = assemble_and_stamp_artifacts(
        unstamped_mod,
        template_witness,
        artifact_scope="mlir_and_qir",
    )

    # Caller template dictionary must never be mutated/aliased
    assert template_witness == snapshot_before
    cast(dict[str, Any], template_witness["selected"])["admitted_d"] = 999
    assert cast(dict[str, Any], bundle.stamped_witness["selected"])["admitted_d"] == 9

    assert bundle.stamped_qir_text is not None
    assert bundle.stamped_qir_bitcode is not None
    assert bundle.verified_qir_hash is not None

    res_ll = verify_artifacts(
        bundle.stamped_mlir_text,
        witness_text=bundle.stamped_witness_json,
        qir_text=bundle.stamped_qir_text,
    )
    assert res_ll.passed, f"Unexpected diagnostics: {res_ll.diagnostics}"
    assert res_ll.computed_ir_hash == bundle.verified_ir_hash
    assert res_ll.computed_qir_hash == bundle.verified_qir_hash
    assert res_ll.computed_witness_hash == bundle.witness_hash

    res_bc = verify_artifacts(
        bundle.stamped_mlir_text,
        witness_text=bundle.stamped_witness_json,
        qir_text=normalize_bitcode_to_ir(bundle.stamped_qir_bitcode),
    )
    assert res_bc.passed, f"Unexpected .bc diagnostics: {res_bc.diagnostics}"


def test_witness_builder_rejects_non_admit_and_failed_postcondition() -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    golden = _load_golden_witness()

    # Empty template rejected
    with pytest.raises(LtcError) as exc_empty:
        assemble_and_stamp_artifacts(module, {})
    assert exc_empty.value.diagnostic.code == ErrorCode.WITNESS_POSTCONDITION_FAILED

    # REJECT verdict rejected
    reject_tpl = copy.deepcopy(golden)
    reject_tpl["verdict"] = "REJECT"
    with pytest.raises(LtcError) as exc_rej:
        assemble_and_stamp_artifacts(module, reject_tpl)
    assert exc_rej.value.diagnostic.code == ErrorCode.WITNESS_POSTCONDITION_FAILED

    # Stamping invalid MLIR (D_buf_cyc = 13) fails post-condition verification
    bad_mod = replace(module, admitted=replace(module.admitted, D_buf_cyc=13))
    with pytest.raises(LtcError) as exc_post:
        assemble_and_stamp_artifacts(bad_mod, golden)
    assert exc_post.value.diagnostic.code == ErrorCode.WITNESS_POSTCONDITION_FAILED


def test_five_step_assembly_mlir_only_scope_behaves_correctly() -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    template_witness = _load_golden_witness()

    bundle = assemble_and_stamp_artifacts(
        module,
        template_witness,
        artifact_scope="mlir_only",
    )
    assert bundle.verified_qir_hash is None
    assert bundle.stamped_qir_text is None
    assert bundle.stamped_qir_bitcode is None

    res = verify_artifacts(
        bundle.stamped_mlir_text,
        witness_text=bundle.stamped_witness_json,
    )
    assert res.passed, f"Unexpected diagnostics: {res.diagnostics}"


def test_cli_verify_accepts_binary_bc_and_magic_sniffing_and_io_errors(
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    bundle = assemble_and_stamp_artifacts(
        module,
        _load_golden_witness(),
        artifact_scope="mlir_and_qir",
    )
    assert bundle.stamped_qir_bitcode is not None

    with _hermetic_temp_dir() as tmp_dir:
        mlir_file = tmp_dir / "stamped.mlir"
        wit_file = tmp_dir / "stamped.witness.json"
        bc_file = tmp_dir / "stamped.bc"
        bc_named_ll = tmp_dir / "disguised_bitcode.ll"

        mlir_file.write_text(bundle.stamped_mlir_text, encoding="utf-8")
        wit_file.write_text(bundle.stamped_witness_json, encoding="utf-8")
        bc_file.write_bytes(bundle.stamped_qir_bitcode)
        bc_named_ll.write_bytes(bundle.stamped_qir_bitcode)

        # Standard .bc path
        rc = cli_main(
            [
                "verify",
                "--ir",
                str(mlir_file),
                "--witness",
                str(wit_file),
                "--qir",
                str(bc_file),
                "--json",
            ]
        )
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["verdict"] == "PASS"
        assert out["computed_qir_hash"] == bundle.verified_qir_hash

        # Bitcode disguised with .ll suffix must still sniff magic header and PASS
        rc_sniff = cli_main(
            [
                "verify",
                "--ir",
                str(mlir_file),
                "--witness",
                str(wit_file),
                "--qir",
                str(bc_named_ll),
                "--json",
            ]
        )
        assert rc_sniff == 0
        out_sniff = json.loads(capsys.readouterr().out)
        assert out_sniff["verdict"] == "PASS"

        # Corrupted .bc file must fail cleanly with PARSE_LLVM_SYNTAX and exit code 1
        bad_bc = tmp_dir / "corrupt.bc"
        bad_bc.write_bytes(b"not-valid-llvm-bitcode")
        rc_bad = cli_main(["verify", "--ir", str(mlir_file), "--qir", str(bad_bc), "--json"])
        assert rc_bad == 1
        out_bad = json.loads(capsys.readouterr().out)
        assert out_bad["verdict"] == "FAIL"
        assert out_bad["diagnostics"][0]["code"] == ErrorCode.PARSE_LLVM_SYNTAX.value

        # Binary non-UTF8 file passed to --ir -> CLI_IO_ERROR and exit code 2
        bin_ir = tmp_dir / "binary.mlir"
        bin_ir.write_bytes(b"\xff\xfe\x00\x01")
        rc_bin_ir = cli_main(["verify", "--ir", str(bin_ir), "--json"])
        assert rc_bin_ir == 2
        out_bin_ir = json.loads(capsys.readouterr().out)
        assert out_bin_ir["verdict"] == "FAIL"
        assert out_bin_ir["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

        # Binary non-UTF8 garbage (non-bitcode) passed to --qir (.ll) -> CLI_IO_ERROR and exit code 2
        bin_qir = tmp_dir / "garbage.ll"
        bin_qir.write_bytes(b"\xff\xfe\x00\x01not_bc")
        rc_bin_qir = cli_main(["verify", "--ir", str(mlir_file), "--qir", str(bin_qir), "--json"])
        assert rc_bin_qir == 2
        out_bin_qir = json.loads(capsys.readouterr().out)
        assert out_bin_qir["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

        # Missing file with --json -> CLI_IO_ERROR and exit code 2
        rc_missing = cli_main(["verify", "--ir", str(tmp_dir / "missing.mlir"), "--json"])
        assert rc_missing == 2
        out_missing = json.loads(capsys.readouterr().out)
        assert out_missing["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value


def test_bitcode_bridge_rejects_invalid_assembly() -> None:
    with pytest.raises(LtcError) as exc_info:
        verify_llvm_ir("define void @broken( {")
    assert exc_info.value.diagnostic.code == ErrorCode.PARSE_LLVM_SYNTAX


def test_cf_switch_lowers_to_qir_and_roundtrips_through_bitcode() -> None:
    header = VALID_MLIR.read_text(encoding="utf-8").split("  func.func @distributed_t_gadget_tail")[
        0
    ]
    sw_mlir = (
        header
        + """  func.func @switch_dispatch(
      %k : i32,
      %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.switch %k : i32, [default: ^d, 0: ^c0, 2: ^c2]
  ^d:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^c0:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^c2:
    %q1 = ltc.patch_rotate %q {
      latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 5.34e-6 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    return %q1 : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    res_static = verify_artifacts(sw_mlir)
    assert res_static.passed, f"Unexpected diagnostics: {res_static.diagnostics}"

    mod = parse_mlir(sw_mlir)
    emitted_ll = emit_qir_from_mlir(mod, blank_witness_hash=False)
    verified_ll = verify_llvm_ir(emitted_ll)
    bundle = extract_qir_bundle(verified_ll)
    Draft202012Validator(_load_qir_schema()).validate(projection_to_dict(bundle.projection))

    entry_ops = bundle.projection.functions[0].blocks[0].ops
    assert len(entry_ops) == 1
    sw_op = entry_ops[0]
    assert sw_op.op == "switch"
    assert sw_op.attrs is not None
    assert sw_op.attrs["ty"] == "i32"
    cases = sw_op.attrs["cases"]
    assert isinstance(cases, list)
    assert len(cases) == 2
    assert cases[0][0] == 0
    assert cases[1][0] == 2

    # Round-trip through .bc bitcode and verify identical verified_qir_hash
    bc = assemble_to_bitcode(verified_ll)
    rt_ll = normalize_bitcode_to_ir(bc)
    assert compute_verified_qir_hash(rt_ll) == compute_verified_qir_hash(verified_ll)

    # Reject out-of-range (2^32 on i32, 2 on i1) and duplicate case values directly in emitter
    bad_range_mod = replace(
        mod,
        functions=(
            replace(
                mod.functions[0],
                body=MlirRegion(
                    blocks=(
                        replace(
                            mod.functions[0].body.blocks[0],
                            ops=(
                                replace(
                                    mod.functions[0].body.blocks[0].ops[0],
                                    attrs=(("case_values", (1 << 32, 2)),),
                                ),
                            ),
                        ),
                        *mod.functions[0].body.blocks[1:],
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_sw_rng:
        emit_qir_from_mlir(bad_range_mod)
    assert exc_sw_rng.value.diagnostic.code == ErrorCode.LTC_CFG_MALFORMED

    bad_dup_mod = replace(
        mod,
        functions=(
            replace(
                mod.functions[0],
                body=MlirRegion(
                    blocks=(
                        replace(
                            mod.functions[0].body.blocks[0],
                            ops=(
                                replace(
                                    mod.functions[0].body.blocks[0].ops[0],
                                    attrs=(("case_values", (2, 2)),),
                                ),
                            ),
                        ),
                        *mod.functions[0].body.blocks[1:],
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_sw_dup:
        emit_qir_from_mlir(bad_dup_mod)
    assert exc_sw_dup.value.diagnostic.code == ErrorCode.LTC_CFG_MALFORMED

    # Full end-to-end stamped bundle with cf.switch (.mlir + .ll + .bc + witness.json)
    tpl_wit = _load_golden_witness()
    sw_stall = cast(dict[str, Any], cast(dict[str, Any], tpl_wit["selected"])["stall_verdict"])
    sw_stall["K_merges"] = 0
    sw_stall["wait_hazard_det"] = 0.0
    stamped_sw = assemble_and_stamp_artifacts(mod, tpl_wit, artifact_scope="mlir_and_qir")
    assert stamped_sw.stamped_qir_text is not None
    assert stamped_sw.stamped_qir_bitcode is not None
    res_sw_ll = verify_artifacts(
        stamped_sw.stamped_mlir_text,
        witness_text=stamped_sw.stamped_witness_json,
        qir_text=stamped_sw.stamped_qir_text,
    )
    assert res_sw_ll.passed, f"Stamped switch bundle (.ll) failed: {res_sw_ll.diagnostics}"
    res_sw_bc = verify_artifacts(
        stamped_sw.stamped_mlir_text,
        witness_text=stamped_sw.stamped_witness_json,
        qir_text=normalize_bitcode_to_ir(stamped_sw.stamped_qir_bitcode),
    )
    assert res_sw_bc.passed, f"Stamped switch bundle (.bc) failed: {res_sw_bc.diagnostics}"


def test_r4_emitter_undefined_ssa_and_block_match_verifier_codes() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]

    bad_ssa_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        replace(
                            blk,
                            ops=(replace(blk.ops[0], operands=("%missing_ssa",)), *blk.ops[1:]),
                        ),
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_ssa:
        emit_qir_from_mlir(bad_ssa_mod)
    assert exc_ssa.value.diagnostic.code == ErrorCode.LTC_UNDEFINED_SSA

    bad_blk_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        MlirBlock(
                            label="^entry",
                            args=fn.params,
                            ops=(
                                MlirOp(
                                    op_name="cf.br",
                                    results=(),
                                    operands=(),
                                    attrs=(),
                                    successors=("^missing_blk",),
                                ),
                            ),
                        ),
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_blk:
        emit_qir_from_mlir(bad_blk_mod)
    assert exc_blk.value.diagnostic.code == ErrorCode.LTC_UNDEFINED_BLOCK

    # U1 & U2 in emitter: unreachable block with undefined SSA -> LTC_UNDEFINED_SSA; duplicate SSA -> LTC_DUPLICATE_SSA
    dead_blk_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        MlirBlock(
                            label="^entry",
                            args=fn.params,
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
                            label="^dead",
                            args=(),
                            ops=(
                                MlirOp(
                                    op_name="func.return",
                                    results=(),
                                    operands=("%nope",),
                                    attrs=(),
                                ),
                            ),
                        ),
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_dead:
        emit_qir_from_mlir(dead_blk_mod)
    assert exc_dead.value.diagnostic.code == ErrorCode.LTC_UNDEFINED_SSA

    dup_ssa_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        replace(
                            blk,
                            ops=(
                                blk.ops[0],
                                replace(blk.ops[1], results=blk.ops[0].results),
                                *blk.ops[2:],
                            ),
                        ),
                    )
                ),
            ),
        ),
    )
    with pytest.raises(LtcError) as exc_dup_ssa:
        emit_qir_from_mlir(dup_ssa_mod)
    assert exc_dup_ssa.value.diagnostic.code == ErrorCode.LTC_DUPLICATE_SSA


def test_f3_emitter_rejects_non_dominating_live_def_in_dead_block() -> None:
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

    dead_non_dom_fn = replace(
        fn,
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
    with pytest.raises(LtcError) as exc_dead:
        emit_qir_from_mlir(replace(base_mod, functions=(dead_non_dom_fn,)))
    assert exc_dead.value.diagnostic.code == ErrorCode.LTC_UNDEFINED_SSA


def test_n1_emitter_preserves_all_ssa_diagnostics() -> None:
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

    multi_ssa_err_fn = replace(
        fn,
        sym_name="multi_ssa_err",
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
                            results=(("%dup_x", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup_x", q_ty),),
                            operands=("%dup_x",),
                            attrs=rot_attrs,
                        ),
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup_y", q_ty),),
                            operands=("%dup_x",),
                            attrs=rot_attrs,
                        ),
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup_y", q_ty),),
                            operands=("%dup_y",),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%dup_y",), attrs=()),
                    ),
                ),
            )
        ),
    )
    bad_mod = replace(base_mod, functions=(multi_ssa_err_fn,))
    with pytest.raises(LtcError) as exc_emit:
        emit_qir_from_mlir(bad_mod)

    assert len(exc_emit.value.diagnostics) == 2
    assert all(d.code == ErrorCode.LTC_DUPLICATE_SSA for d in exc_emit.value.diagnostics)
    assert exc_emit.value.diagnostic == exc_emit.value.diagnostics[0]

    # Single-diagnostic factory retains backward-compatible 1-tuple diagnostics
    single = LtcError.create(ErrorCode.PARSE_MLIR_SYNTAX, "PARSE", "single")
    assert single.diagnostics == (single.diagnostic,)


def test_f4_emitter_collects_both_cfg_and_ssa_diagnostics() -> None:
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

    combined_fn = replace(
        fn,
        sym_name="cfg_and_ssa_err",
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
                            results=(("%dup_z", q_ty),),
                            operands=(fn.params[0][0],),
                            attrs=rot_attrs,
                        ),
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%dup_z", q_ty),),
                            operands=("%dup_z",),
                            attrs=rot_attrs,
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%dup_z",), attrs=()),
                    ),
                ),
                MlirBlock(label="^empty_dead", args=(), ops=()),
            )
        ),
    )
    with pytest.raises(LtcError) as exc_both:
        emit_qir_from_mlir(replace(base_mod, functions=(combined_fn,)))

    codes = [d.code for d in exc_both.value.diagnostics]
    assert exc_both.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert ErrorCode.QIR_UNLOWERABLE_OP in codes
    assert ErrorCode.LTC_DUPLICATE_SSA in codes
    assert len(codes) == 2


def test_c1_verifier_and_emitter_reject_audited_mutations_with_matching_codes() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]
    q_ty = fn.params[0][1]
    q412_ty = fn.params[1][1]

    def _assert_both_reject(mod: Any, expected_code: ErrorCode) -> None:
        res = verify_parsed(mod)
        assert not res.passed
        assert {d.code for d in res.diagnostics} == {expected_code}
        with pytest.raises(LtcError) as exc:
            emit_qir_from_mlir(mod)
        assert exc.value.diagnostic.code == expected_code

    # 1. Multi-result function -> QIR_PROHIBITED_TYPE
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
    _assert_both_reject(
        replace(base_mod, functions=(multi_fn,)),
        ErrorCode.QIR_PROHIBITED_TYPE,
    )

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

    # 2. Branch arg count mismatch -> LTC_OP_ARITY_MISMATCH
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
    _assert_both_reject(
        replace(base_mod, functions=(branch_arity_bad,)),
        ErrorCode.LTC_OP_ARITY_MISMATCH,
    )

    # 3. Branch arg type mismatch -> LTC_OP_TYPE_MISMATCH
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
    _assert_both_reject(
        replace(base_mod, functions=(branch_type_bad,)),
        ErrorCode.LTC_OP_TYPE_MISMATCH,
    )

    # 4. Same-destination cf.cond_br differing args -> QIR_UNLOWERABLE_OP
    def _same_dest_fn(sym_name: str, operands: tuple[str, ...]) -> MlirFunc:
        return MlirFunc(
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

    _assert_both_reject(
        replace(
            base_mod,
            functions=(_same_dest_fn("same_dest_bad", ("%c", "%q1", "%q2")),),
        ),
        ErrorCode.QIR_UNLOWERABLE_OP,
    )

    # Exact MLIR type equality: cross-family lqubit (same lowered ptr kind) is rejected
    branch_cross_family_bad = MlirFunc(
        sym_name="branch_cross_family_bad",
        params=(("%q412", q412_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q412", q412_ty),),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=("%q412",),
                            attrs=(),
                            successors=("^next",),
                        ),
                    ),
                ),
                target_blk,
            )
        ),
    )
    _assert_both_reject(
        replace(base_mod, functions=(branch_cross_family_bad,)),
        ErrorCode.LTC_OP_TYPE_MISMATCH,
    )

    same_dest_ok_mod = replace(
        base_mod,
        functions=(_same_dest_fn("same_dest_ok", ("%c", "%q1", "%q1")),),
    )
    assert verify_parsed(same_dest_ok_mod).passed
    same_dest_ll = emit_qir_from_mlir(same_dest_ok_mod)
    verify_llvm_ir(same_dest_ll)
    bundle = extract_qir_bundle(same_dest_ll)
    assert bundle.projection.functions[0].name == "same_dest_ok"

    # Missing required LTC attrs and malformed cond_br segments also match verifier/emitter codes
    bad_attrs_op = replace(
        blk.ops[1],
        attrs=tuple((k, v) for k, v in blk.ops[1].attrs if k != "latency_cyc"),
    )
    bad_attrs_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:1], bad_attrs_op, *blk.ops[2:])),)
                ),
            ),
        ),
    )
    _assert_both_reject(bad_attrs_mod, ErrorCode.PARSE_MLIR_SYNTAX)

    missing_error_cost_op = replace(
        blk.ops[1],
        attrs=tuple((k, v) for k, v in blk.ops[1].attrs if k != "error_cost"),
    )
    missing_error_cost_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:1], missing_error_cost_op, *blk.ops[2:])),)
                ),
            ),
        ),
    )
    _assert_both_reject(missing_error_cost_mod, ErrorCode.PARSE_MLIR_SYNTAX)

    missing_seg_fn = MlirFunc(
        sym_name="missing_seg",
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
    _assert_both_reject(
        replace(base_mod, functions=(missing_seg_fn,)),
        ErrorCode.LTC_OP_ARITY_MISMATCH,
    )

    # Duplicate function symbol names are rejected by both verifier and emitter
    dup_void_fn = MlirFunc(
        sym_name="dup_symbol",
        params=(),
        result_types=(),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(MlirOp(op_name="func.return", results=(), operands=(), attrs=()),),
                ),
            )
        ),
    )
    _assert_both_reject(
        replace(base_mod, functions=(dup_void_fn, dup_void_fn)),
        ErrorCode.QIR_UNLOWERABLE_OP,
    )

    # Positive boundary: non-RPO block order with a dominating definition lowering before use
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
    _assert_both_reject(
        replace(base_mod, functions=(branch_to_entry_fn,)),
        ErrorCode.QIR_UNLOWERABLE_OP,
    )

    cond_op = blk.ops[4]
    cond_no_gate = replace(
        cond_op,
        attrs=tuple((k, v) for k, v in cond_op.attrs if k != "gate"),
    )
    cond_no_gate_mod = replace(
        base_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(replace(blk, ops=(*blk.ops[:4], cond_no_gate, blk.ops[5])),)
                ),
            ),
        ),
    )
    _assert_both_reject(cond_no_gate_mod, ErrorCode.LTC_INVALID_GATE)

    q_in = ("%q", q_ty)
    rot_attrs: tuple[tuple[str, Any], ...] = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 5.34e-6),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )
    block_order_fn = MlirFunc(
        sym_name="block_order",
        params=(q_in,),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(q_in,),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^def",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^use",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=("%x",),
                            attrs=(),
                            successors=("^exit",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^def",
                    args=(),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%x", q_ty),),
                            operands=("%q",),
                            attrs=rot_attrs,
                        ),
                        MlirOp(
                            op_name="cf.br",
                            results=(),
                            operands=(),
                            attrs=(),
                            successors=("^use",),
                        ),
                    ),
                ),
                MlirBlock(
                    label="^exit",
                    args=(("%v", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%v",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    block_order_mod = replace(base_mod, functions=(block_order_fn,))
    assert verify_parsed(block_order_mod).passed
    verify_llvm_ir(emit_qir_from_mlir(block_order_mod))


def test_f1_prime_unsupported_ast_types_fail_closed_in_emitter() -> None:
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
    mod = replace(base_mod, functions=(bad_fn,))
    res = verify_parsed(mod)
    assert not res.passed
    assert {d.code for d in res.diagnostics} == {ErrorCode.LTC_OP_TYPE_MISMATCH}
    with pytest.raises(LtcError) as exc_info:
        emit_qir_from_mlir(mod)
    assert exc_info.value.diagnostic.code == ErrorCode.LTC_OP_TYPE_MISMATCH


def test_m4a_r_b_emitter_rejects_overflow_nonfinite_and_invalid_attrs() -> None:
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    fn = base_mod.functions[0]
    blk = fn.body.blocks[0]
    target_op = blk.ops[1]

    def emit_with_attr(key: str, value: object) -> LtcError:
        new_attrs = tuple(
            (attr_key, cast(Any, value) if attr_key == key else attr_val)
            for attr_key, attr_val in target_op.attrs
        )
        ops = list(blk.ops)
        ops[1] = replace(target_op, attrs=cast(Any, new_attrs))
        new_block = replace(blk, ops=tuple(ops))
        new_fn = replace(fn, body=MlirRegion(blocks=(new_block, *fn.body.blocks[1:])))
        mod = replace(base_mod, functions=(new_fn, *base_mod.functions[1:]))
        with pytest.raises(LtcError) as exc_info:
            emit_qir_from_mlir(mod)
        return exc_info.value

    overflow_error = emit_with_attr("error_cost", 10**400)
    assert overflow_error.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX
    assert overflow_error.diagnostic.invariant == "QIR_LOWER"

    for bad_float in (float("nan"), float("inf"), float("-inf"), True, "1.0"):
        exc = emit_with_attr("error_cost", bad_float)
        assert exc.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX, repr(bad_float)
        assert exc.diagnostic.invariant == "QIR_LOWER"

    for bad_suffix in (10**400, float("nan"), float("inf")):
        exc_suffix = emit_with_attr("eps_suffix", bad_suffix)
        assert exc_suffix.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX, repr(bad_suffix)
        assert exc_suffix.diagnostic.invariant == "QIR_LOWER"

    for bad_int in (10**400, 2**31, -(2**31) - 1, True, 27.0, "27"):
        exc_int = emit_with_attr("latency_cyc", bad_int)
        assert exc_int.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX, repr(bad_int)
        assert exc_int.diagnostic.invariant == "QIR_LOWER"
