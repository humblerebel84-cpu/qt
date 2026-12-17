from __future__ import annotations

import ast
from pathlib import Path

import pytest

from qt_ltc.core import (
    ErrorCode,
    LtcError,
    canonicalize_mlir,
    compute_verified_ir_hash,
    parse_mlir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = REPO_ROOT / "src" / "qt_ltc" / "core"
VALID_MLIR_PATH = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"
INVALID_DIR = REPO_ROOT / "tests" / "fixtures" / "invalid"


def _load_valid_mlir_text() -> str:
    return VALID_MLIR_PATH.read_text(encoding="utf-8")


def test_mlir_lexer_and_parser_do_not_import_re() -> None:
    """Enforce AGENTS.md Rule 2: no regex parsers for MLIR IR."""
    for filename in ("mlir_lexer.py", "mlir_parser.py", "mlir_printer.py"):
        path = CORE_DIR / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "re" for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "re"


def test_parse_valid_golden_mlir_matches_spec_values() -> None:
    module = parse_mlir(_load_valid_mlir_text())

    assert module.ltc_version == "1.0"
    assert module.schedule_verified is True
    assert module.active_patches == 50
    assert module.resid_tmpl_id == 1
    assert module.profile.d == 9
    assert module.profile.tau_se_ns == 1000
    assert module.profile.t_io_ns == 1220
    assert module.profile.t_dec0_ns == 4100
    assert module.admitted.D_buf_cyc == 14
    assert module.admitted.H_max_cyc == 9
    assert module.admitted.spec_cap_cyc == 9
    assert module.admitted.template_lut_sym == "lut_sc_grid_2d_d9"
    assert module.template_lut_sym == "lut_sc_grid_2d_d9"
    assert len(module.template_lut) == 3
    assert len(module.functions) == 1

    fn = module.functions[0]
    assert fn.sym_name == "distributed_t_gadget_tail"
    assert len(fn.params) == 4
    assert len(fn.body.blocks) == 1
    assert len(fn.body.blocks[0].ops) == 6  # 5 ltc ops + func.return

    expected_suffixes = [7.529e-5, 7.218e-5, 6.684e-5, 1.513e-5, 1.71e-6]
    actual_suffixes = [dict(op.attrs)["eps_suffix"] for op in fn.body.blocks[0].ops[:5]]
    assert actual_suffixes == expected_suffixes


def test_all_invalid_v1_through_v9_mlir_fixtures_parse_cleanly() -> None:
    invalid_mlir_files = sorted(INVALID_DIR.glob("INV-V[1-9]-*.mlir"))
    assert len(invalid_mlir_files) == 31
    for path in invalid_mlir_files:
        parsed = parse_mlir(path.read_text(encoding="utf-8"))
        assert parsed.ltc_version == "1.0"


def test_canonical_mlir_encoding_blank_witness_hash_and_hex_floats() -> None:
    module = parse_mlir(_load_valid_mlir_text())
    canon = canonicalize_mlir(module, blank_witness_hash=True)

    assert "\r" not in canon
    assert "//" not in canon
    assert canon.endswith("\n")
    assert not canon.endswith("\n\n")
    assert 'witness_hash = ""' in canon
    assert "eps_max = 0x3f847ae147ae147b : f64" in canon
    assert '"builtin.module"() ({' in canon

    # Changing witness_hash value must not alter verified_ir_hash.
    unstamped_text = _load_valid_mlir_text().replace(
        module.admitted.witness_hash,
        "",
    )
    assert compute_verified_ir_hash(parse_mlir(unstamped_text)) == compute_verified_ir_hash(module)


@pytest.mark.determinism
def test_det_eq_01_reordered_dict_keys_yield_identical_hash() -> None:
    base_text = _load_valid_mlir_text()
    base_hash = compute_verified_ir_hash(parse_mlir(base_text))

    permuted = base_text.replace(
        '  ltc.version = "1.0",\n  ltc.schedule_verified = true,',
        '  ltc.schedule_verified = true,\n  ltc.version = "1.0",',
    ).replace(
        '  machine = "sc_grid_2d",\n  d = 9 : i32,',
        '  d = 9 : i32,\n  machine = "sc_grid_2d",',
    )
    assert permuted != base_text
    assert compute_verified_ir_hash(parse_mlir(permuted)) == base_hash


@pytest.mark.determinism
def test_det_eq_02_locations_and_root_sym_name_are_stripped() -> None:
    base_text = _load_valid_mlir_text()
    base_hash = compute_verified_ir_hash(parse_mlir(base_text))

    annotated = (
        base_text.replace("module attributes {", "module @renamed_module attributes {", 1)
        .replace(
            '-> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {',
            '-> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> loc("foo.mlir":12:4) {',
            1,
        )
        .replace(
            'return %q_out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">',
            'return %q_out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> loc("foo.mlir":99:2)',
            1,
        )
    )
    assert compute_verified_ir_hash(parse_mlir(annotated)) == base_hash


@pytest.mark.determinism
def test_det_eq_03_ssa_renaming_yields_identical_hash() -> None:
    base_text = _load_valid_mlir_text()
    base_hash = compute_verified_ir_hash(parse_mlir(base_text))

    renamed = (
        base_text.replace("%q_comp", "%alpha_0")
        .replace("%q_comm", "%beta_1")
        .replace("%fac", "%gamma_2")
        .replace("%batch", "%delta_3")
        .replace("%q_link", "%tmp_a")
        .replace("%q_aligned", "%tmp_b")
        .replace("%q_merged", "%tmp_c")
        .replace("%q_t", "%tmp_d")
        .replace("%m_bit", "%flag_x")
        .replace("%q_out", "%final_q")
    )
    assert compute_verified_ir_hash(parse_mlir(renamed)) == base_hash


@pytest.mark.determinism
def test_det_eq_04_swapped_top_level_symbol_order_yields_identical_hash() -> None:
    base_text = _load_valid_mlir_text()
    base_hash = compute_verified_ir_hash(parse_mlir(base_text))

    lut_marker = "  ltc.template_lut @lut_sc_grid_2d_d9 ["
    func_marker = "  func.func @distributed_t_gadget_tail("
    lut_idx = base_text.index(lut_marker)
    func_idx = base_text.index(func_marker)
    end_idx = base_text.rindex("}")

    lut_block = base_text[lut_idx:func_idx]
    func_block = base_text[func_idx:end_idx]
    swapped = base_text[:lut_idx] + func_block + "\n" + lut_block + base_text[end_idx:]

    assert compute_verified_ir_hash(parse_mlir(swapped)) == base_hash


@pytest.mark.determinism
def test_det_eq_05_decimal_float_variants_canonicalize_to_same_hex_hash() -> None:
    base_text = _load_valid_mlir_text()
    base_hash = compute_verified_ir_hash(parse_mlir(base_text))

    for variant in ("0.01", "10.0e-3", "0x3f847ae147ae147b"):
        mutated = base_text.replace("eps_max = 1.0e-2 : f64", f"eps_max = {variant} : f64", 1)
        assert compute_verified_ir_hash(parse_mlir(mutated)) == base_hash


@pytest.mark.determinism
def test_det_neq_01_cf_cond_br_order_changes_digest_and_scf_if_rejected() -> None:
    header = _load_valid_mlir_text().split("  func.func @distributed_t_gadget_tail")[0]

    scf_pretty = (
        header
        + """  func.func @branch_test(%c : i1, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    %r = scf.if %c -> (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">) {
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    } else {
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }
    return %r : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    scf_generic = (
        header
        + """  func.func @branch_test(%c : i1, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    %r = "scf.if"(%c) ({
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }, {
      scf.yield %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    }) : (i1) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    return %r : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    for bad_scf in (scf_pretty, scf_generic):
        with pytest.raises(LtcError) as exc_scf:
            parse_mlir(bad_scf)
        assert exc_scf.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
        assert "--convert-scf-to-cf" in exc_scf.value.diagnostic.message
        assert "ltc v1.0" in exc_scf.value.diagnostic.message
        assert "qt-ltc verify" in exc_scf.value.diagnostic.message
        assert "v0.1" not in exc_scf.value.diagnostic.message
        assert "ltc-verify" not in exc_scf.value.diagnostic.message

    cfg_a = (
        header
        + """  func.func @cfg_test(%c : i1, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.cond_br %c, ^t, ^f
  ^t:
    %q1 = ltc.patch_rotate %q {latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64, branch_class = #ltc.branch<"pauli_deferred">, component_id = 0 : i32, eps_suffix = 1.0e-5 : f64} : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    return %q1 : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^f:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    cfg_b = cfg_a.replace("cf.cond_br %c, ^t, ^f", "cf.cond_br %c, ^f, ^t", 1)
    assert compute_verified_ir_hash(parse_mlir(cfg_a)) != compute_verified_ir_hash(
        parse_mlir(cfg_b)
    )


@pytest.mark.determinism
def test_closed_op_allowlist_rejects_scf_siblings_custom_ops_and_regions() -> None:
    header = _load_valid_mlir_text().split("  func.func @distributed_t_gadget_tail")[0]
    lq = '!ltc.lqubit<family="rotated_surface", d=9, orient="xz">'

    def _bad_module(body_line: str) -> str:
        return (
            header
            + "  func.func @bad_op(%q : "
            + lq
            + ", %c : i1) -> "
            + lq
            + " {\n"
            + body_line
            + "    func.return %q : "
            + lq
            + "\n  }\n}\n"
        )

    scf_bodies = [
        "    %r = scf.yield %q : " + lq + "\n",
        "    %r = scf.for %c { }\n",
        "    %r = scf.while %c { }\n",
        '    %r = "scf.yield"(%q) : (' + lq + ") -> " + lq + "\n",
        '    %r = "scf.for"() : () -> ()\n',
        '    %r = "scf.while"() : () -> ()\n',
    ]
    for body_line in scf_bodies:
        with pytest.raises(LtcError) as exc_scf:
            parse_mlir(_bad_module(body_line))
        assert exc_scf.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
        msg = exc_scf.value.diagnostic.message
        assert "ltc v1.0" in msg
        assert "--convert-scf-to-cf" in msg
        assert "qt-ltc verify" in msg
        assert "v0.1" not in msg
        assert "ltc-verify" not in msg

    custom_bodies = [
        "    %r = foo.bar\n",
        '    %r = "foo.bar"(%q) : (' + lq + ") -> " + lq + "\n",
    ]
    for body_line in custom_bodies:
        with pytest.raises(LtcError) as exc_custom:
            parse_mlir(_bad_module(body_line))
        assert exc_custom.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
        msg = exc_custom.value.diagnostic.message
        assert "closed ltc v1.0 MLIR op allowlist" in msg
        assert "directly lowerable to QIR" in msg
        assert "v0.1" not in msg
        assert "ltc-verify" not in msg

    region_op = (
        '    %r = "ltc.patch_rotate"(%q) ({ return %q : '
        + lq
        + " }) : ("
        + lq
        + ") -> "
        + lq
        + "\n"
    )
    with pytest.raises(LtcError) as exc_region:
        parse_mlir(_bad_module(region_op))
    assert exc_region.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "Region-carrying MLIR op 'ltc.patch_rotate'" in exc_region.value.diagnostic.message
    assert "ltc v1.0" in exc_region.value.diagnostic.message

    generic_region_ret = '    "func.return"(%q) ({ return %q : ' + lq + " }) : (" + lq + ") -> ()\n"
    with pytest.raises(LtcError) as exc_region_ret:
        parse_mlir(_bad_module(generic_region_ret))
    assert exc_region_ret.value.diagnostic.code == ErrorCode.QIR_UNLOWERABLE_OP
    assert "Region-carrying MLIR op 'func.return'" in exc_region_ret.value.diagnostic.message


@pytest.mark.determinism
def test_cf_switch_case_order_canonicalizes_deterministically() -> None:
    header = _load_valid_mlir_text().split("  func.func @distributed_t_gadget_tail")[0]

    sw_a = (
        header
        + """  func.func @sw_test(%k : i32, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.switch %k : i32, [default: ^d, 0: ^c0, 2: ^c2]
  ^d:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^c0:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^c2:
    %q1 = ltc.patch_rotate %q {latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64, branch_class = #ltc.branch<"pauli_deferred">, component_id = 0 : i32, eps_suffix = 1.0e-5 : f64} : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
    return %q1 : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    sw_b = sw_a.replace(
        "[default: ^d, 0: ^c0, 2: ^c2]",
        "[2: ^c2, default: ^d, 0: ^c0]",
        1,
    )
    assert compute_verified_ir_hash(parse_mlir(sw_a)) == compute_verified_ir_hash(parse_mlir(sw_b))


def test_top_level_non_symbol_op_is_rejected() -> None:
    bad_mlir = _load_valid_mlir_text().replace(
        "  func.func @distributed_t_gadget_tail(",
        "  ltc.stray_op\n  func.func @distributed_t_gadget_tail(",
        1,
    )
    with pytest.raises(LtcError) as exc_info:
        parse_mlir(bad_mlir)
    assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_NON_SYMBOL_TOP_OP


def test_cf_switch_with_branch_args_is_rejected() -> None:
    header = _load_valid_mlir_text().split("  func.func @distributed_t_gadget_tail")[0]
    bad_sw_default = (
        header
        + """  func.func @sw_bad(%k : i32, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.switch %k : i32, [default: ^d(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">), 0: ^c0]
  ^d(%qd : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">):
    return %qd : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  ^c0:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_def:
        parse_mlir(bad_sw_default)
    assert exc_def.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    bad_sw_case = bad_sw_default.replace(
        'default: ^d(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">), 0: ^c0',
        'default: ^d, 0: ^c0(%q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)',
        1,
    )
    with pytest.raises(LtcError) as exc_case:
        parse_mlir(bad_sw_case)
    assert exc_case.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    # Out-of-range i32 case value (2^32) -> LTC_CFG_MALFORMED
    bad_range_i32 = (
        header
        + """  func.func @sw_range(%k : i32, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.switch %k : i32, [default: ^d, 4294967296: ^d]
  ^d:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_rng32:
        parse_mlir(bad_range_i32)
    assert exc_rng32.value.diagnostic.code == ErrorCode.LTC_CFG_MALFORMED
    assert exc_rng32.value.diagnostic.location is not None
    assert exc_rng32.value.diagnostic.location.startswith("line ")

    # Out-of-range i1 case value (2) -> LTC_CFG_MALFORMED with line/col location
    bad_range_i1 = (
        header
        + """  func.func @sw_i1(%k : i1, %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">) -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {
    cf.switch %k : i1, [default: ^d, 2: ^d]
  ^d:
    return %q : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
"""
    )
    with pytest.raises(LtcError) as exc_rng1:
        parse_mlir(bad_range_i1)
    assert exc_rng1.value.diagnostic.code == ErrorCode.LTC_CFG_MALFORMED
    assert exc_rng1.value.diagnostic.location is not None
    assert exc_rng1.value.diagnostic.location.startswith("line ")

    # Duplicate case value -> LTC_CFG_MALFORMED with line/col location
    bad_dup = bad_range_i32.replace("4294967296: ^d", "0: ^d, 0: ^d", 1)
    with pytest.raises(LtcError) as exc_dup:
        parse_mlir(bad_dup)
    assert exc_dup.value.diagnostic.code == ErrorCode.LTC_CFG_MALFORMED
    assert exc_dup.value.diagnostic.location is not None
    assert exc_dup.value.diagnostic.location.startswith("line ")

    # Non-integer selector type (f64) -> LTC_CFG_MALFORMED with line/col location
    bad_sel = bad_range_i32.replace(
        "%k : i32, [default: ^d, 4294967296: ^d]", "%k : f64, [default: ^d]", 1
    )
    bad_sel = bad_sel.replace("(%k : i32,", "(%k : f64,", 1)
    with pytest.raises(LtcError) as exc_sel:
        parse_mlir(bad_sel)
    assert exc_sel.value.diagnostic.code == ErrorCode.LTC_CFG_MALFORMED
    assert exc_sel.value.diagnostic.location is not None
    assert exc_sel.value.diagnostic.location.startswith("line ")
