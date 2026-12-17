from __future__ import annotations

from pathlib import Path

import pytest
from llvmlite import binding as llvm_binding

REPO_ROOT = Path(__file__).resolve().parents[2]
INVALID_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "invalid"

EXPECTED_INV_MLIR: tuple[tuple[str, str], ...] = (
    ("INV-V1-01.mlir", "c2e2"),
    ("INV-V1-02.mlir", "admitted_d = 11 : i32"),
    ("INV-V1-03.mlir", "k_resid = 4 : i32"),
    ("INV-V1-04.mlir", "classes = []"),
    ("INV-V2-01.mlir", "d_eff = 2"),
    ("INV-V2-02.mlir", "w_cut = 0"),
    ("INV-V2-03.mlir", "t_dec_ns = 4000"),
    ("INV-V3-01.mlir", "D_buf_cyc = 13 : i32"),
    ("INV-V3-02.mlir", "D_buf_cyc = 33 : i32"),
    ("INV-V4-01.mlir", "spec_cap_cyc = 10 : i32"),
    ("INV-V4-02.mlir", "max_sink_cyc = 10 : i32"),
    ("INV-V5-01.mlir", "eps_slack = 3.61e-3 : f64"),
    ("INV-V5-02.mlir", "eps_slack = -1.0e-4 : f64"),
    ("INV-V6-01.mlir", "ltc.schedule_verified = false"),
    ("INV-V6-02.mlir", "eps_suffix = 1.500e-5 : f64"),
    ("INV-V7-01.mlir", 'orient="zx"'),
    ("INV-V7-02.mlir", "batch_size=17"),
    ("INV-V8-01.mlir", "%q_t0, %m_bit0 = ltc.t_inject"),
    ("INV-V8-02.mlir", "%q_merged0 = ltc.remote_seam_merge"),
    ("INV-V9-01.mlir", 'mode = "prefill"'),
    ("INV-V9-02.mlir", "latency_cyc = 3477 : i32"),
    ("INV-V9-03.mlir", "gamma_timeout = #ltc.none"),
    ("INV-V9-04.mlir", "W_max_cyc = 5000 : i32"),
    ("INV-V9-05.mlir", 'mode = "correlated_queue_plugin"'),
)

EXPECTED_QIR_NEG_VALID_LLVM: tuple[tuple[str, str], ...] = (
    ("QIR-NEG-01.ll", "!2 = !{i32 9,"),
    ("QIR-NEG-02.ll", "<4 x i32>"),
    ("QIR-NEG-04.ll", "addrspace(1)"),
    ("QIR-NEG-05.ll", "br i1 undef"),
    ("QIR-NEG-06.ll", "i1 poison"),
    ("QIR-NEG-07.ll", "@g = internal constant i32 0"),
    ("QIR-NEG-08.ll", "getelementptr i8"),
    ("QIR-NEG-09.ll", "frem double"),
    ("QIR-NEG-10.ll", "atomicrmw add"),
    ("QIR-NEG-11.ll", "freeze i1"),
    ("QIR-NEG-12.ll", "call void %fptr"),
    ("QIR-NEG-13.ll", "load volatile i64"),
    ("QIR-NEG-14.ll", "musttail call void"),
    ("QIR-NEG-15.ll", "byval(i64)"),
    ("QIR-NEG-16.ll", "udiv exact"),
    ("QIR-NEG-17.ll", "zext nneg"),
    ("QIR-NEG-18.ll", "fadd fast double"),
)


@pytest.mark.parametrize(("filename", "marker"), EXPECTED_INV_MLIR)
def test_invalid_mlir_fixture_present_lf_and_mutated(filename: str, marker: str) -> None:
    path = INVALID_FIXTURES_DIR / filename
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert marker in text


def test_invalid_v1_01_qir_companion_parses_and_verifies() -> None:
    path = INVALID_FIXTURES_DIR / "INV-V1-01.ll"
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert "c2e2" in text
    module_ref = llvm_binding.parse_assembly(text)
    module_ref.verify()


@pytest.mark.parametrize(("filename", "marker"), EXPECTED_QIR_NEG_VALID_LLVM)
def test_qir_negative_fixture_parses_as_valid_llvm_and_contains_prohibited_ir(
    filename: str, marker: str
) -> None:
    path = INVALID_FIXTURES_DIR / filename
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert marker in text
    module_ref = llvm_binding.parse_assembly(text)
    module_ref.verify()


def test_qir_neg_03_void_param_fixture_present_and_lf() -> None:
    path = INVALID_FIXTURES_DIR / "QIR-NEG-03.ll"
    raw = path.read_bytes()
    assert b"\r\n" not in raw
    text = raw.decode("utf-8")
    assert "(void %x)" in text
