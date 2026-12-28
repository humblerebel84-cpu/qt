"""Unit and CLI tests for ADR-022 (Track 2B constrained OpenQASM 3.0 frontend)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.cli import main as cli_main_mod
from qt_ltc.cli.main import main as qt_ltc_main
from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import MAX_SAFE_INT
from qt_ltc.frontend import (
    MAX_QASM3_BLOCK_DEPTH,
    MAX_QASM3_BYTES,
    MAX_QASM3_INT_DIGITS,
    MAX_QASM3_REGISTER_SIZE,
    MAX_QASM3_STATEMENTS,
    MAX_QASM3_TOKENS,
    MAX_QASM3_TOTAL_CBITS,
    MAX_QASM3_TOTAL_QUBITS,
    EpochBarrier,
    FrontendError,
    Qasm3BitRef,
    Qasm3GateStmt,
    Qasm3IfStmt,
    Qasm3Program,
    Qasm3QubitRef,
    Qasm3RegDecl,
    compile_pbc_to_ltc,
    compile_qasm2_to_ltc,
    compile_qasm3_to_ltc,
    load_hardware_map_file,
    load_pbc_circuit_file,
    load_qasm3_file,
    lower_qasm2_to_pbc,
    lower_qasm3_to_pbc,
    parse_qasm2,
    parse_qasm3,
)
from qt_ltc.frontend.qasm3 import _tokenize
from qt_ltc.verifier import validate_pbc_circuit_schema, validate_sim_audit_log_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"

_QFT_3Q_QASM3 = """OPENQASM 3.0;
include "stdgates.inc";
/* Unrolled 3-qubit Clifford+T QFT (QASM 3 port) */
qubit[3] q;
bit c0;

h q[0];
t q[1];
cx q[1], q[0];
tdg q[0];
cx q[1], q[0];
t q[0];
s q[1];

h q[1];
t q[2];
cx q[2], q[1];
tdg q[1];
cx q[2], q[1];
t q[1];

h q[2];
// Swap q[0] and q[2]
cx q[0], q[2];
cx q[2], q[0];
cx q[0], q[2];

if (c0 == 1) z q[2];
"""

_ADDER_4Q_QASM3 = """OPENQASM 3;
include "stdgates.inc";
qubit[4] q;
bit c0;

cx q[2], q[1];
cx q[2], q[0];
h q[2];
cx q[1], q[2];
tdg q[2];
cx q[0], q[2];
t q[2];
cx q[1], q[2];
tdg q[2];
cx q[0], q[2];
t q[1];
t q[2];
h q[2];
cx q[0], q[1];
t q[0];
tdg q[1];
cx q[0], q[1];

cx q[2], q[3];
t q[3];
s q[3];
if (c0 == true) x q[3];
"""

_ISING_3Q_QASM3 = """OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
bit c0;

cx q[0], q[1];
t q[1];
cx q[0], q[1];

cx q[1], q[2];
tdg q[2];
cx q[1], q[2];

h q[0];
t q[0];
h q[0];

h q[1];
t q[1];
h q[1];

h q[2];
tdg q[2];
h q[2];

if (c0 == 1) x q[0];
"""


@pytest.mark.parametrize(
    ("stem", "qasm3_text"),
    [
        ("qft_3q", _QFT_3Q_QASM3),
        ("adder_4q", _ADDER_4Q_QASM3),
        ("ising_3q", _ISING_3Q_QASM3),
    ],
)
def test_adr022_qasm2_qasm3_benchmark_parity(stem: str, qasm3_text: str) -> None:
    hw_map = load_hardware_map_file(HW_MAP_PATH)
    qasm2_text = (BENCH_DIR / f"{stem}.qasm").read_text(encoding="utf-8")

    pbc2, _ = lower_qasm2_to_pbc(parse_qasm2(qasm2_text), circuit_name=stem, num_components=2)
    pbc3, pbc3_dict = lower_qasm3_to_pbc(
        parse_qasm3(qasm3_text), circuit_name=stem, num_components=2
    )

    assert pbc3.ops == pbc2.ops
    assert pbc3.qubit_components == pbc2.qubit_components
    assert pbc3.epoch_barriers == pbc2.epoch_barriers
    assert "source_provenance" not in pbc3_dict
    assert validate_pbc_circuit_schema(cast(dict[str, object], pbc3_dict)) == ()

    art2 = compile_qasm2_to_ltc(qasm2_text, hw_map, circuit_name=stem)
    art3 = compile_qasm3_to_ltc(qasm3_text, hw_map, circuit_name=stem)
    assert art3.raw_mlir_text == art2.raw_mlir_text
    assert art3.manifest_dict["raw_mlir_sha256"] == art2.manifest_dict["raw_mlir_sha256"]
    assert art3.manifest_dict["source_provenance"] == "qasm3_lowered"
    assert art2.manifest_dict["source_provenance"] == "qasm2_lowered"
    assert "source_provenance" not in art3.pbc_dict
    assert "source_provenance" not in json.loads(art3.pbc_json_text)


def test_adr022_grammar_blocks_comments_sxdg_and_epoch_barriers() -> None:
    # Single-component multi-statement block -> 1 barrier vs separate QASM 2 ifs -> 2 barriers.
    qasm3_single_comp = """OPENQASM 3;
/* header comment */
qubit[2] q;
bit[2] c;
sxdg q[0]; // PBC Clifford alias
if (c[1] == true) {
    h q[0];
    x q[0];
}
"""
    prog = parse_qasm3(qasm3_single_comp)
    assert prog.version == "3"
    assert prog.include is None
    pbc_sc, pbc_sc_dict = lower_qasm3_to_pbc(prog, circuit_name="single_blk", num_components=2)
    assert validate_pbc_circuit_schema(cast(dict[str, object], pbc_sc_dict)) == ()
    assert pbc_sc.epoch_barriers == (EpochBarrier(op_index=1, component_id=0, epoch_id=1),)
    assert len(pbc_sc.ops) == 3

    qasm2_equiv = """OPENQASM 2.0;
qreg q[2];
creg c0[1];
sxdg q[0];
if (c0 == 1) h q[0];
if (c0 == 1) x q[0];
"""
    pbc2_equiv, _ = lower_qasm2_to_pbc(
        parse_qasm2(qasm2_equiv), circuit_name="single_blk", num_components=2
    )
    assert len(pbc2_equiv.epoch_barriers) == 2

    # Multi-component if block: 1 barrier per distinct component in first-appearance order.
    qasm3_multi_comp = """OPENQASM 3.0;
qubit qa;
qubit[3] qb;
bit flag;
if (flag == 1) {
    x qb[2];
    y qa;
    z qb[1];
    h qb[2];
}
"""
    pbc_mc, _ = lower_qasm3_to_pbc(
        parse_qasm3(qasm3_multi_comp), circuit_name="multi_blk", num_components=2
    )
    # Contiguous partition of 4 qubits across 2 comps: q0,q1 -> comp 0; q2,q3 -> comp 1.
    # qb[2] is flat q3 (comp 1), qa is flat q0 (comp 0), qb[1] is flat q2 (comp 1).
    assert pbc_mc.qubit_components == (0, 0, 1, 1)
    assert pbc_mc.epoch_barriers == (
        EpochBarrier(op_index=0, component_id=1, epoch_id=1),
        EpochBarrier(op_index=1, component_id=0, epoch_id=2),
    )

    # Scalar + array declarations and all 11 single-qubit + cx gates with /* ... */ terminating
    # at the first */.
    src_all = """OPENQASM 3.0;
include "stdgates.inc";
/* comment /* not nested */
qubit qs;
qubit[2] qa;
bit bs;
bit[2] ba;
id qs;
x qs;
y qs;
z qs;
h qa[0];
s qa[0];
sdg qa[0];
t qa[0];
tdg qa[1];
sx qa[1];
sxdg qa[1];
cx qa[0], qs;
if (bs == 1) id qs;
if (ba[0] == true) sxdg qa[1];
"""
    pbc_all, pbc_all_dict = lower_qasm3_to_pbc(
        parse_qasm3(src_all), circuit_name="all_gates", num_components=2
    )
    assert validate_pbc_circuit_schema(cast(dict[str, object], pbc_all_dict)) == ()
    assert pbc_all.num_qubits == 3
    assert pbc_all.num_cbits == 3
    assert len(pbc_all.epoch_barriers) == 2


def test_adr022_option_1a_provenance_and_reload_semantics(tmp_path: Path) -> None:
    hw_map = load_hardware_map_file(HW_MAP_PATH)
    qasm3_src = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit q;\nh q;\n'
    prog = parse_qasm3(qasm3_src)
    qasm3_pbc, qasm3_pbc_dict = lower_qasm3_to_pbc(prog, circuit_name="prov_test", num_components=1)
    assert qasm3_pbc.source_provenance == "pbc_direct"
    assert "source_provenance" not in qasm3_pbc_dict

    # Direct compile_pbc_to_ltc without manifest_source_provenance defaults to pbc_direct.
    direct_default = compile_pbc_to_ltc(qasm3_pbc, hw_map)
    assert direct_default.manifest_dict["source_provenance"] == "pbc_direct"
    assert direct_default.pbc_dict["source_provenance"] == "pbc_direct"

    # Invalid manifest_source_provenance rejected with FRONTEND_VALIDATION_ERROR.
    for bad_prov in ("qasm2_lowered", "pbc_direct", "other"):
        with pytest.raises(FrontendError) as exc_info:
            compile_pbc_to_ltc(
                qasm3_pbc,
                hw_map,
                manifest_source_provenance=cast(Any, bad_prov),
            )
        assert exc_info.value.code == "FRONTEND_VALIDATION_ERROR"
        assert exc_info.value.location == "manifest_source_provenance"

    # compile_qasm3_to_ltc omits source_provenance in .pbc.json, records qasm3_lowered in manifest.
    art3 = compile_qasm3_to_ltc(qasm3_src, hw_map, circuit_name="prov_test")
    assert "source_provenance" not in art3.pbc_dict
    assert '"source_provenance"' not in art3.pbc_json_text
    assert art3.manifest_dict["source_provenance"] == "qasm3_lowered"

    # Reloading QASM 3 .pbc.json via --pbc defaults source_provenance to pbc_direct.
    reloaded_path = tmp_path / "prov_test.pbc.json"
    reloaded_path.write_text(art3.pbc_json_text, encoding="utf-8", newline="\n")
    reloaded = load_pbc_circuit_file(reloaded_path)
    assert reloaded.source_provenance == "pbc_direct"
    reloaded_art = compile_pbc_to_ltc(reloaded, hw_map)
    assert reloaded_art.manifest_dict["source_provenance"] == "pbc_direct"

    # Existing --qasm provenance unchanged.
    art2 = compile_qasm2_to_ltc("OPENQASM 2.0;\nqreg q[1];\nh q[0];\n", hw_map, circuit_name="q2")
    assert art2.pbc_dict["source_provenance"] == "qasm2_lowered"
    assert art2.manifest_dict["source_provenance"] == "qasm2_lowered"


def test_adr022_cli_bounded_read_end_to_end_and_error_codes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    qasm3_file = tmp_path / "qft_3q.qasm3"
    qasm3_file.write_text(_QFT_3Q_QASM3, encoding="utf-8", newline="\n")
    compile_dir = tmp_path / "compiled"

    def _forbid_read_text_safe(*_args: object, **_kwargs: object) -> str:
        raise AssertionError("CLI --qasm3 must use load_qasm3_file(), not _read_text_safe()")

    with monkeypatch.context() as mp:
        mp.setattr(cli_main_mod, "_read_text_safe", _forbid_read_text_safe)
        rc_compile = qt_ltc_main(
            [
                "compile",
                "--qasm3",
                str(qasm3_file),
                "--hw-map",
                str(HW_MAP_PATH),
                "--out-dir",
                str(compile_dir),
                "--json",
            ]
        )
    assert rc_compile == 0
    compile_out = json.loads(capsys.readouterr().out)
    assert compile_out["status"] == "COMPILE_OK"
    assert compile_out["source_provenance"] == "qasm3_lowered"

    pbc_on_disk = json.loads((compile_dir / "qft_3q.pbc.json").read_text(encoding="utf-8"))
    assert "source_provenance" not in pbc_on_disk
    assert validate_pbc_circuit_schema(pbc_on_disk) == ()

    manifest_on_disk = json.loads(
        (compile_dir / "qft_3q_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest_on_disk["source_provenance"] == "qasm3_lowered"

    # End-to-end: admit -> verify -> sim (with ADR-021 --cultivation-model).
    admit_dir = tmp_path / "admitted"
    rc_admit = qt_ltc_main(
        [
            "admit",
            "--circuit",
            str(compile_dir / "qft_3q_raw.mlir"),
            "--catalog",
            str(compile_dir / "qft_3q_catalog.json"),
            "--budget",
            str(compile_dir / "qft_3q_budget.json"),
            "--policy",
            str(compile_dir / "qft_3q_policy.json"),
            "--stall",
            str(compile_dir / "qft_3q_stall.json"),
            "--out-dir",
            str(admit_dir),
            "--json",
        ]
    )
    assert rc_admit == 0
    _ = capsys.readouterr()

    admitted_mlir = admit_dir / "qft_3q_raw.admitted.mlir"
    admitted_witness = admit_dir / "qft_3q_raw.witness.json"
    if not admitted_mlir.is_file():
        admitted_mlir = next(admit_dir.glob("*.mlir"))
        admitted_witness = next(admit_dir.glob("*.witness.json"))

    rc_verify = qt_ltc_main(
        [
            "verify",
            "--ir",
            str(admitted_mlir),
            "--witness",
            str(admitted_witness),
            "--json",
        ]
    )
    assert rc_verify == 0
    _ = capsys.readouterr()

    cult_file = tmp_path / "cult.json"
    cult_file.write_text(
        json.dumps({"p_accept": 0.5, "attempt_cyc": 2, "parallel_factories": 2}),
        encoding="utf-8",
        newline="\n",
    )
    rc_sim = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(admitted_mlir),
            "--witness",
            str(admitted_witness),
            "--cultivation-model",
            str(cult_file),
            "--json",
        ]
    )
    assert rc_sim == 0
    sim_out = json.loads(capsys.readouterr().out)
    assert sim_out["verdict"] in ("PASS", "ABORTED")
    assert validate_sim_audit_log_schema(sim_out) is None

    # --qasm still rejects OPENQASM 3.0; --qasm3 rejects OPENQASM 2.0.
    qasm3_simple = tmp_path / "simple_v3.qasm3"
    qasm3_simple.write_text("OPENQASM 3.0;\nqubit q;\nx q;\n", encoding="utf-8", newline="\n")
    rc_q2_rej = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(qasm3_simple),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(tmp_path / "bad_q2"),
            "--json",
        ]
    )
    assert rc_q2_rej == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_UNSUPPORTED_QASM"
    )

    qasm2_file = BENCH_DIR / "qft_3q.qasm"
    rc_q3_rej = qt_ltc_main(
        [
            "compile",
            "--qasm3",
            str(qasm2_file),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(tmp_path / "bad_q3"),
            "--json",
        ]
    )
    assert rc_q3_rej == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_UNSUPPORTED_QASM"
    )

    # Mutually exclusive flags rejected by argparse (SystemExit 2).
    with pytest.raises(SystemExit) as exc_mutex:
        qt_ltc_main(
            [
                "compile",
                "--qasm",
                str(qasm2_file),
                "--qasm3",
                str(qasm3_file),
                "--hw-map",
                str(HW_MAP_PATH),
                "--out-dir",
                str(tmp_path / "mutex"),
            ]
        )
    assert exc_mutex.value.code == 2

    # Missing file -> CLI_IO_ERROR exit 2.
    rc_missing = qt_ltc_main(
        [
            "compile",
            "--qasm3",
            str(tmp_path / "does_not_exist.qasm3"),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(tmp_path / "miss"),
            "--json",
        ]
    )
    assert rc_missing == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        ErrorCode.CLI_IO_ERROR.value
    )

    # Valid-size invalid UTF-8 -> CLI_IO_ERROR exit 2.
    bad_utf8 = tmp_path / "bad_utf8.qasm3"
    bad_utf8.write_bytes(b"OPENQASM 3.0;\nqubit q;\n\xff\xfe")
    rc_utf8 = qt_ltc_main(
        [
            "compile",
            "--qasm3",
            str(bad_utf8),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(tmp_path / "utf8"),
            "--json",
        ]
    )
    assert rc_utf8 == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        ErrorCode.CLI_IO_ERROR.value
    )

    # Oversized file WITH invalid UTF-8 past byte 1_048_576 -> FRONTEND_PARSE_ERROR exit 2
    # (cap-before-decode precedence).
    oversized = tmp_path / "oversized.qasm3"
    prefix = b"OPENQASM 3.0;\nqubit q;\nx q;\n"
    oversized.write_bytes(prefix + b" " * (MAX_QASM3_BYTES - len(prefix)) + b"\xff\xfe")
    rc_over = qt_ltc_main(
        [
            "compile",
            "--qasm3",
            str(oversized),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(tmp_path / "over"),
            "--json",
        ]
    )
    assert rc_over == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == ("FRONTEND_PARSE_ERROR")


@pytest.mark.parametrize(
    ("bad_src", "expected_code", "expected_loc"),
    [
        # Header / include / comments
        ("qubit q;\nx q;\n", "FRONTEND_PARSE_ERROR", "line 1, col 1"),
        ("OPENQASM 2.0;\nqubit q;\nx q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 1, col 10"),
        ("OPENQASM 3.1;\nqubit q;\nx q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 1, col 10"),
        (
            'OPENQASM 3.0;\ninclude "qelib1.inc";\nqubit q;\nx q;\n',
            "FRONTEND_UNSUPPORTED_QASM",
            "line 2, col 9",
        ),
        (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\ninclude "bad.inc";\nqubit q;\nx q;\n',
            "FRONTEND_PARSE_ERROR",
            "line 3, col 1",
        ),
        (
            'OPENQASM 3.0;\nqubit q;\ninclude "bad.inc";\nx q;\n',
            "FRONTEND_PARSE_ERROR",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\n/* unterminated\n", "FRONTEND_PARSE_ERROR", "line 2, col 1"),
        # Measurement forms & unsupported statements
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nc = measure q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nbit[2] c;\nc[0] = measure q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c = measure q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit[2] c = measure q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\nmeasure q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nreset q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nbarrier q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqreg q[1];\n", "FRONTEND_UNSUPPORTED_QASM", "line 2, col 1"),
        ("OPENQASM 3.0;\ncreg c[1];\n", "FRONTEND_UNSUPPORTED_QASM", "line 2, col 1"),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) x q; else y q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 18",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) { if (c == 1) x q; }\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 15",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) { qubit r; }\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 15",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nfor int i in [0:1] {}\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\nint[32] k;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        # Modifiers, parametric gates, stdgates.inc non-allowlisted gates
        (
            "OPENQASM 3.0;\nqubit[2] q;\nctrl @ x q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\ninv @ s q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nrx(0.5) q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncz q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nswap q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[3] q;\nccx q[0], q[1], q[2];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\ngphase(0.1);\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nmygate q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        # Unsupported if predicates / bodies
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) t q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 13",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nbit c;\nif (c == 1) cx q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 13",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 0) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == false) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c != 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 7",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c < 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 7",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c <= 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 7",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c > 0) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 7",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c >= 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 7",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1 && c == 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 12",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1 || c == 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 12",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (!c) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 5",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 5",
        ),
        ("OPENQASM 3.0;\nqubit[2] q;\nh q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 3"),
        (
            "OPENQASM 3.0;\nqubit q;\nbit[2] c;\nif (c == 1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 5",
        ),
        # Validation errors
        ("OPENQASM 3.0;\nqubit q;\nqubit q;\nx q;\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 7"),
        ("OPENQASM 3.0;\nqubit q;\nbit q;\nx q;\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 5"),
        ("OPENQASM 3.0;\nqubit q;\nx r;\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 3"),
        ("OPENQASM 3.0;\nx q;\nqubit q;\n", "FRONTEND_VALIDATION_ERROR", "line 2, col 3"),
        ("OPENQASM 3.0;\nqubit q;\nbit c;\nx c;\n", "FRONTEND_VALIDATION_ERROR", "line 4, col 3"),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (q == 1) x q;\n",
            "FRONTEND_VALIDATION_ERROR",
            "line 4, col 5",
        ),
        ("OPENQASM 3.0;\nqubit q;\nx q[0];\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 3"),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c[0] == 1) x q;\n",
            "FRONTEND_VALIDATION_ERROR",
            "line 4, col 5",
        ),
        ("OPENQASM 3.0;\nqubit[2] q;\nx q[2];\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 3"),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncx q[0], q[0];\n",
            "FRONTEND_VALIDATION_ERROR",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) {}\n",
            "FRONTEND_VALIDATION_ERROR",
            "line 4, col 13",
        ),
        # Parse / arity / stray-token / reserved-word errors
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) { { x q; } }\n",
            "FRONTEND_PARSE_ERROR",
            "line 4, col 15",
        ),
        ("OPENQASM 3.0;\nqubit[2] q;\nx q[0], q[1];\n", "FRONTEND_PARSE_ERROR", "line 3, col 7"),
        ("OPENQASM 3.0;\nqubit[2] q;\ncx q[0];\n", "FRONTEND_PARSE_ERROR", "line 3, col 8"),
        ("OPENQASM 3.0;\nqubit h;\nh h;\n", "FRONTEND_PARSE_ERROR", "line 2, col 7"),
        ("OPENQASM 3.0;\nqubit if;\n", "FRONTEND_PARSE_ERROR", "line 2, col 7"),
        ("OPENQASM 3.0;\nqubit q;\n@ q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n= q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nc = h q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 3"),
        ("OPENQASM 3.0;\nqubit q;\n! q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n&& q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        # Remaining Section 5 statements / keywords
        (
            "OPENQASM 3.0;\nqubit q;\nwhile (true) {}\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\nswitch (0) {}\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nbreak;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\ncontinue;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\ndef f() {}\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        (
            "OPENQASM 3.0;\nqubit q;\ngate g a { h a; }\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\ndefcal g q {}\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\ncal {}\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nextern f();\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\ndelay[1ns] q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nstretch s;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nduration d;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nbox { x q; }\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\ninput bit c;\nqubit q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 2, col 1"),
        ("OPENQASM 3.0;\noutput bit c;\nqubit q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 2, col 1"),
        (
            "OPENQASM 3.0;\nconst int k = 1;\nqubit q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 2, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\nlet r = q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        # Remaining classical types
        ("OPENQASM 3.0;\nqubit q;\nuint[8] k;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nfloat[32] k;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nangle[32] k;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nbool k;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\ncomplex k;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        # Remaining gate modifiers, parametric calls, and stdgates.inc non-allowlisted gates
        (
            "OPENQASM 3.0;\nqubit[2] q;\nnegctrl @ x q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\npow(2) @ s q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nry(0.5) q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nrz(0.5) q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        (
            "OPENQASM 3.0;\nqubit q;\nu(0.1, 0.2, 0.3) q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\np(0.5) q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncy q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nch q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[3] q;\ncswap q[0], q[1], q[2];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\necr q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncp(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncrx(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncry(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncrz(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncsx q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\ncu(0,0,0,0) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nrxx(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nryy(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit[2] q;\nrzz(0.5) q[0], q[1];\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\nu1(0.5) q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 3, col 1"),
        (
            "OPENQASM 3.0;\nqubit q;\nu2(0.5, 0.5) q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nu3(0.5, 0.5, 0.5) q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 3, col 1",
        ),
        # Remaining measurement, stray tokens, arity, include, header, negative index, decimal pred
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nmeasure q -> c;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 1",
        ),
        ("OPENQASM 3.0;\nqubit q;\n< q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n<= q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n> q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n>= q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n|| q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n: q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\n- q;\n", "FRONTEND_PARSE_ERROR", "line 3, col 1"),
        ("OPENQASM 3.0;\nqubit q;\nx ;\n", "FRONTEND_PARSE_ERROR", "line 3, col 3"),
        ("OPENQASM 3.0;\nqubit[2] q;\ncx q[0], ;\n", "FRONTEND_PARSE_ERROR", "line 3, col 10"),
        ('OPENQASM 3.0;\ninclude "stdgates.inc\n', "FRONTEND_PARSE_ERROR", "line 2, col 9"),
        (
            'OPENQASM 3.0;\ninclude "stdgates.inc";\ninclude "stdgates.inc";\nqubit q;\nx q;\n',
            "FRONTEND_PARSE_ERROR",
            "line 3, col 1",
        ),
        ("OPENQASM 3.0\nqubit q;\nx q;\n", "FRONTEND_PARSE_ERROR", "line 2, col 1"),
        ("OPENQASM 1.0;\nqubit q;\nx q;\n", "FRONTEND_UNSUPPORTED_QASM", "line 1, col 10"),
        ("OPENQASM 3.0;\nqubit[2] q;\nx q[-1];\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 3"),
        ("OPENQASM 3.0;\nqubit[2] q;\nx q[-0];\n", "FRONTEND_VALIDATION_ERROR", "line 3, col 5"),
        (
            "OPENQASM 3.0;\nqubit q;\nbit[2] c;\nif (c[-1] == 1) x q;\n",
            "FRONTEND_VALIDATION_ERROR",
            "line 4, col 5",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1.0) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 2) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == -1) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == -0) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == -1.0) x q;\n",
            "FRONTEND_UNSUPPORTED_QASM",
            "line 4, col 10",
        ),
        (
            "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == -) x q;\n",
            "FRONTEND_PARSE_ERROR",
            "line 4, col 10",
        ),
        ("OPENQASM 3.0;\nqubit[2] q;\nx q[0:1];\n", "FRONTEND_PARSE_ERROR", "line 3, col 6"),
    ],
)
def test_adr022_rejections_and_exact_locations(
    bad_src: str,
    expected_code: str,
    expected_loc: str,
) -> None:
    with pytest.raises(FrontendError) as exc_info:
        parse_qasm3(bad_src)
    assert exc_info.value.code == expected_code
    assert exc_info.value.location == expected_loc


def test_adr022_program_level_errors_and_lone_surrogates() -> None:
    # Zero-gate program -> FRONTEND_VALIDATION_ERROR with location=None.
    with pytest.raises(FrontendError) as exc_zero:
        lower_qasm3_to_pbc(parse_qasm3("OPENQASM 3.0;\nqubit q;\n"), circuit_name="empty")
    assert exc_zero.value.code == "FRONTEND_VALIDATION_ERROR"
    assert exc_zero.value.location is None

    # No qubit declared -> FRONTEND_VALIDATION_ERROR with location=None.
    with pytest.raises(FrontendError) as exc_noq:
        parse_qasm3("OPENQASM 3.0;\nbit c;\n")
    assert exc_noq.value.code == "FRONTEND_VALIDATION_ERROR"
    assert exc_noq.value.location is None

    # Direct-API lone surrogate -> FRONTEND_PARSE_ERROR with location=None.
    with pytest.raises(FrontendError) as exc_sur:
        parse_qasm3("OPENQASM 3.0;\nqubit q;\n// \ud800\nx q;\n")
    assert exc_sur.value.code == "FRONTEND_PARSE_ERROR"
    assert exc_sur.value.location is None

    # Direct-API non-str input -> FRONTEND_PARSE_ERROR (never raw AttributeError).
    bad_inputs: tuple[object, ...] = (None, 1, [], b"OPENQASM 3.0;\n")
    for bad_input in bad_inputs:
        with pytest.raises(FrontendError) as exc_ty:
            parse_qasm3(cast(Any, bad_input))
        assert exc_ty.value.code == "FRONTEND_PARSE_ERROR"
        assert exc_ty.value.location is None

    # Direct-API invalid circuit_name / num_components / default_max_sink_cyc.
    valid_prog = parse_qasm3("OPENQASM 3.0;\nqubit q;\nx q;\n")
    for bad_kwargs in (
        {"circuit_name": "1bad"},
        {"circuit_name": "ok", "num_components": 0},
        {"circuit_name": "ok", "default_max_sink_cyc": -1},
    ):
        kwargs: dict[str, Any] = {"circuit_name": "ok", **bad_kwargs}
        with pytest.raises(FrontendError) as exc_kw:
            lower_qasm3_to_pbc(valid_prog, **kwargs)
        assert exc_kw.value.code == "FRONTEND_VALIDATION_ERROR"
        assert exc_kw.value.location is None


def test_adr022_direct_api_forged_ast_validation() -> None:
    q_decl = Qasm3RegDecl("qubit", "q", False, 1, 2, 1)
    q_ref = Qasm3QubitRef("q", None, 4, 3)
    b_decl = Qasm3RegDecl("bit", "c", False, 1, 3, 1)
    b_ref = Qasm3BitRef("c", None, 4, 5)
    x_stmt = Qasm3GateStmt("x", (q_ref,), 4, 1)

    forged_cases: list[tuple[Qasm3Program, str]] = [
        # Non-bool is_array
        (
            Qasm3Program("3.0", None, {"q": (cast(Any, 0), 1)}, {}, (q_decl, x_stmt)),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Scalar size != 1
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 2)},
                {},
                (Qasm3RegDecl("qubit", "q", False, 2, 2, 1), x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Non-bool is_block
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (q_decl, b_decl, Qasm3IfStmt(b_ref, "1", (x_stmt,), cast(Any, 1), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Single-statement is_block=False with len(body) != 1
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (q_decl, b_decl, Qasm3IfStmt(b_ref, "1", (x_stmt, x_stmt), False, 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Reordered program.qubits vs Qasm3RegDecl entries
        (
            Qasm3Program(
                "3.0",
                None,
                {"r": (False, 1), "q": (False, 1)},
                {},
                (q_decl, Qasm3RegDecl("qubit", "r", False, 1, 3, 1), x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Extra key in program.qubits not declared in statements
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1), "extra": (False, 1)},
                {},
                (q_decl, x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Forged single-qubit gate with wrong operand arity -> FRONTEND_VALIDATION_ERROR
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("x", (q_ref, q_ref), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Forged cx with wrong operand arity -> FRONTEND_VALIDATION_ERROR
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("cx", (q_ref,), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Forged nested if inside if.body -> FRONTEND_UNSUPPORTED_QASM
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(
                        b_ref,
                        "1",
                        (cast(Any, Qasm3IfStmt(b_ref, "1", (x_stmt,), False, 4, 15)),),
                        True,
                        4,
                        1,
                    ),
                ),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        # Unhashable gate / non-sized qubits (must return FrontendError, never raw TypeError)
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("cx", cast(Any, None), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("cx", cast(Any, 1), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("x", cast(Any, None), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0", None, {"q": (False, 1)}, {}, (q_decl, Qasm3GateStmt("x", cast(Any, 1), 4, 1))
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt(cast(Any, []), (q_ref,), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt(cast(Any, {}), (q_ref,), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(
                        b_ref, "1", (Qasm3GateStmt(cast(Any, []), (q_ref,), 4, 15),), True, 4, 1
                    ),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(
                        b_ref, "1", (Qasm3GateStmt(cast(Any, {}), (q_ref,), 4, 15),), True, 4, 1
                    ),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(
                        b_ref, "1", (Qasm3GateStmt("x", cast(Any, None), 4, 15),), True, 4, 1
                    ),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(b_ref, "1", (Qasm3GateStmt("x", cast(Any, 1), 4, 15),), True, 4, 1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Forged line/col metadata
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (Qasm3RegDecl("qubit", "q", False, 1, cast(Any, None), cast(Any, "x")), x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("x", (Qasm3QubitRef("q", None, 0, cast(Any, [])),), 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Additional forged-AST contract cases
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (Qasm3RegDecl(cast(Any, "qreg"), "q", False, 1, 2, 1), x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"if": (False, 1)},
                {},
                (Qasm3RegDecl("qubit", "if", False, 1, 2, 1), x_stmt),
            ),
            "FRONTEND_PARSE_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"q": (False, 1)},
                (q_decl, Qasm3RegDecl("bit", "q", False, 1, 3, 1), x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(Qasm3BitRef("c", 0, 4, 5), "1", (x_stmt,), False, 4, 1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (True, 2)},
                (
                    q_decl,
                    Qasm3RegDecl("bit", "c", True, 2, 3, 1),
                    Qasm3IfStmt(Qasm3BitRef("c", None, 4, 5), "1", (x_stmt,), False, 4, 1),
                ),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (True, 2)},
                {},
                (
                    Qasm3RegDecl("qubit", "q", True, 2, 2, 1),
                    Qasm3GateStmt("x", (Qasm3QubitRef("q", -1, 3, 3),), 3, 1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (q_decl, b_decl, Qasm3IfStmt(b_ref, cast(Any, "0"), (x_stmt,), False, 4, 1)),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (q_decl, b_decl, Qasm3IfStmt(b_ref, "1", cast(Any, [x_stmt]), True, 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (q_decl, b_decl, Qasm3IfStmt(b_ref, "1", (), True, 4, 1)),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (
                    q_decl,
                    b_decl,
                    Qasm3IfStmt(b_ref, "1", (Qasm3GateStmt("t", (q_ref,), 4, 15),), True, 4, 1),
                ),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (False, 1)},
                (q_decl, b_decl, Qasm3IfStmt(b_ref, "1", (cast(Any, q_decl),), True, 4, 1)),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, Qasm3GateStmt("cz", (q_ref,), 3, 1)),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        # Reordered program.bits vs Qasm3RegDecl entries
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"b2": (False, 1), "b1": (False, 1)},
                (
                    q_decl,
                    Qasm3RegDecl("bit", "b1", False, 1, 3, 1),
                    Qasm3RegDecl("bit", "b2", False, 1, 4, 1),
                    x_stmt,
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Direct-API MAX_QASM3_STATEMENTS overflow
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {},
                (q_decl, *([x_stmt] * MAX_QASM3_STATEMENTS)),
            ),
            "FRONTEND_PARSE_ERROR",
        ),
        # Direct-API MAX_QASM3_REGISTER_SIZE / TOTAL_QUBITS / TOTAL_CBITS overflow
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (True, MAX_QASM3_REGISTER_SIZE + 1)},
                {},
                (Qasm3RegDecl("qubit", "q", True, MAX_QASM3_REGISTER_SIZE + 1, 2, 1), x_stmt),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (True, MAX_QASM3_TOTAL_QUBITS), "r": (False, 1)},
                {},
                (
                    Qasm3RegDecl("qubit", "q", True, MAX_QASM3_TOTAL_QUBITS, 2, 1),
                    Qasm3RegDecl("qubit", "r", False, 1, 3, 1),
                    x_stmt,
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            Qasm3Program(
                "3.0",
                None,
                {"q": (False, 1)},
                {"c": (True, MAX_QASM3_TOTAL_CBITS), "d": (False, 1)},
                (
                    q_decl,
                    Qasm3RegDecl("bit", "c", True, MAX_QASM3_TOTAL_CBITS, 3, 1),
                    Qasm3RegDecl("bit", "d", False, 1, 4, 1),
                    x_stmt,
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
    ]
    for forged, expected_code in forged_cases:
        with pytest.raises(FrontendError) as exc_info:
            lower_qasm3_to_pbc(forged, circuit_name="forged")
        assert exc_info.value.code == expected_code
        assert exc_info.value.location is None


def test_adr022_resource_cap_exact_boundaries(tmp_path: Path) -> None:
    assert MAX_QASM3_BLOCK_DEPTH == 1
    assert MAX_QASM3_INT_DIGITS == 16

    # 1. MAX_QASM3_BYTES (equality accepted, +1 rejected in both parse_qasm3 and load_qasm3_file)
    base = "OPENQASM 3.0;\nqubit q;\nx q;\n// "
    exact_bytes_src = base + "a" * (MAX_QASM3_BYTES - len(base.encode("utf-8")))
    assert len(exact_bytes_src.encode("utf-8")) == MAX_QASM3_BYTES
    assert parse_qasm3(exact_bytes_src).version == "3.0"
    exact_file = tmp_path / "exact_bytes.qasm3"
    exact_file.write_bytes(exact_bytes_src.encode("utf-8"))
    assert load_qasm3_file(exact_file).version == "3.0"

    over_bytes_src = exact_bytes_src + "b"
    with pytest.raises(FrontendError) as exc_b:
        parse_qasm3(over_bytes_src)
    assert exc_b.value.code == "FRONTEND_PARSE_ERROR"
    over_file = tmp_path / "over_bytes.qasm3"
    over_file.write_bytes(over_bytes_src.encode("utf-8"))
    with pytest.raises(FrontendError) as exc_bf:
        load_qasm3_file(over_file)
    assert exc_bf.value.code == "FRONTEND_PARSE_ERROR"

    # 2. MAX_QASM3_TOKENS (comments and EOF excluded; equality accepted, +1 rejected)
    tok_src = "/* ignored comment */ // line comment\n" + ("x " * MAX_QASM3_TOKENS)
    toks = _tokenize(tok_src)
    assert len(toks) == MAX_QASM3_TOKENS + 1  # +1 for EOF sentinel
    with pytest.raises(FrontendError) as exc_t:
        _tokenize(tok_src + "x")
    assert exc_t.value.code == "FRONTEND_PARSE_ERROR"

    # 3. MAX_QASM3_STATEMENTS (includes decls, if headers, and body ops)
    eq_stmts = (
        "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) {\n"
        + ("x q;\n" * (MAX_QASM3_STATEMENTS - 3))
        + "}\n"
    )
    assert parse_qasm3(eq_stmts).version == "3.0"
    over_stmts = (
        "OPENQASM 3.0;\nqubit q;\nbit c;\nif (c == 1) {\n"
        + ("x q;\n" * (MAX_QASM3_STATEMENTS - 2))
        + "}\n"
    )
    with pytest.raises(FrontendError) as exc_s:
        parse_qasm3(over_stmts)
    assert exc_s.value.code == "FRONTEND_PARSE_ERROR"

    # 4. MAX_QASM3_REGISTER_SIZE & MAX_QASM3_TOTAL_QUBITS
    eq_q = f"OPENQASM 3.0;\nqubit[{MAX_QASM3_REGISTER_SIZE}] q;\nx q[0];\n"
    assert parse_qasm3(eq_q).qubits == {"q": (True, MAX_QASM3_REGISTER_SIZE)}
    with pytest.raises(FrontendError) as exc_rs:
        parse_qasm3(f"OPENQASM 3.0;\nqubit[{MAX_QASM3_REGISTER_SIZE + 1}] q;\nx q[0];\n")
    assert exc_rs.value.code == "FRONTEND_VALIDATION_ERROR"
    with pytest.raises(FrontendError) as exc_tq:
        parse_qasm3(f"OPENQASM 3.0;\nqubit[{MAX_QASM3_TOTAL_QUBITS}] q;\nqubit r;\nx q[0];\n")
    assert exc_tq.value.code == "FRONTEND_VALIDATION_ERROR"

    # 5. MAX_QASM3_TOTAL_CBITS
    eq_c = f"OPENQASM 3.0;\nqubit q;\nbit[{MAX_QASM3_TOTAL_CBITS}] c;\nx q;\n"
    assert parse_qasm3(eq_c).bits == {"c": (True, MAX_QASM3_TOTAL_CBITS)}
    with pytest.raises(FrontendError) as exc_tc:
        parse_qasm3(f"OPENQASM 3.0;\nqubit q;\nbit[{MAX_QASM3_TOTAL_CBITS}] c;\nbit d;\nx q;\n")
    assert exc_tc.value.code == "FRONTEND_VALIDATION_ERROR"

    # 6. MAX_QASM3_INT_DIGITS (16 accepted, 17 rejected) & MAX_SAFE_INT (equality accepted by lexer)
    assert any(t.kind == "INT" for t in _tokenize(f"{MAX_SAFE_INT}"))
    assert any(t.kind == "INT" for t in _tokenize("0" * 15 + "1"))
    with pytest.raises(FrontendError) as exc_dig:
        _tokenize("0" * 16 + "1")
    assert exc_dig.value.code == "FRONTEND_PARSE_ERROR"
    with pytest.raises(FrontendError) as exc_safe:
        _tokenize(f"{MAX_SAFE_INT + 1}")
    assert exc_safe.value.code == "FRONTEND_PARSE_ERROR"


def test_adr022_cross_pythonhashseed_determinism() -> None:
    code = (
        "from pathlib import Path; "
        "from qt_ltc.frontend import compile_qasm3_to_ltc, load_hardware_map_file; "
        f"hw = load_hardware_map_file(Path({str(HW_MAP_PATH)!r})); "
        f"src = {_QFT_3Q_QASM3!r}; "
        "art = compile_qasm3_to_ltc(src, hw, circuit_name='qft_3q'); "
        "print(art.manifest_dict['raw_mlir_sha256'], "
        "art.manifest_dict['pbc_json_sha256'], "
        "art.manifest_dict['stress_trace_sha256'])"
    )
    outputs: list[str] = []
    for hash_seed in ("1", "42", "99991"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        proc = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        )
        outputs.append(proc.stdout.strip())
    assert len(set(outputs)) == 1
