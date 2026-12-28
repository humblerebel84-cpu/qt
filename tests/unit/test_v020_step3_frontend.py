from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.cli import main as cli_main_mod
from qt_ltc.cli.main import main as qt_ltc_main
from qt_ltc.cli.stress_trace import load_stress_trace_file
from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.frontend import (
    EpochBarrier,
    FrontendError,
    PbcCircuit,
    PbcCodeConvertOp,
    PbcCondCliffordOp,
    PbcPatchRotateOp,
    PbcRemoteSeamMergeOp,
    PbcTInjectOp,
    QasmGateStmt,
    QasmIfStmt,
    QasmProgram,
    QasmRegDecl,
    compile_pbc_to_ltc,
    load_hardware_map_file,
    load_pbc_circuit_file,
    lower_qasm2_to_pbc,
    parse_qasm2,
)
from qt_ltc.sim.simulator import simulate
from qt_ltc.sim.types import ScheduledStressEvent
from qt_ltc.verifier import (
    validate_hardware_map_schema,
    validate_pbc_circuit_schema,
    validate_sim_audit_log_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
FRONTEND_DIR = REPO_ROOT / "src" / "qt_ltc" / "frontend"
SCHEMAS_DIR = REPO_ROOT / "schemas"
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"
GOLDEN_PATH = BENCH_DIR / "golden_expected.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def test_frontend_architecture_pure_stdlib_and_zero_regex_in_qasm2() -> None:
    expected_files = {
        "__init__.py",
        "loaders.py",
        "lowering.py",
        "qasm2.py",
        "qasm3.py",
        "types.py",
    }
    py_files = sorted(FRONTEND_DIR.glob("*.py"))
    assert {p.name for p in py_files} == expected_files

    forbidden_external = {"re", "stim", "pymatching", "numpy", "scipy", "llvmlite"}
    for py_file in py_files:
        source = py_file.read_text(encoding="utf-8")
        assert "\r" not in source, f"CRLF in {py_file.name}"
        assert "TODO" not in source, f"TODO in {py_file.name}"
        assert "FIXME" not in source, f"FIXME in {py_file.name}"
        tree = ast.parse(source, filename=str(py_file))
        for node in ast.walk(tree):
            assert not isinstance(node, ast.Pass), f"pass stub in {py_file.name}"
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and node.value.value is Ellipsis
            ):
                raise AssertionError(f"ellipsis stub in {py_file.name}")
            if isinstance(node, ast.Name):
                assert node.id != "NotImplementedError", f"NotImplementedError in {py_file.name}"
            if isinstance(node, ast.Attribute):
                assert node.attr != "NotImplementedError", (
                    f"NotImplementedError attribute in {py_file.name}"
                )
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if py_file.name in ("qasm2.py", "qasm3.py"):
                        assert top != "re", f"{py_file.name} must not import regex module 're'"
                    assert top not in forbidden_external, f"{py_file.name} imports {alias.name}"
                    if top == "qt_ltc":
                        assert not alias.name.startswith("qt_ltc.sim"), (
                            f"{py_file.name} must not import qt_ltc.sim"
                        )
                    else:
                        assert top == "__future__" or top in sys.stdlib_module_names, (
                            f"{py_file.name} imports non-stdlib module {alias.name}"
                        )
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                if py_file.name in ("qasm2.py", "qasm3.py"):
                    assert top != "re", f"{py_file.name} must not import from regex module 're'"
                assert top not in forbidden_external, f"{py_file.name} imports {node.module}"
                if top == "qt_ltc":
                    assert not node.module.startswith("qt_ltc.sim"), (
                        f"{py_file.name} must not import from qt_ltc.sim"
                    )
                else:
                    assert top == "__future__" or top in sys.stdlib_module_names, (
                        f"{py_file.name} imports non-stdlib module {node.module}"
                    )


@pytest.mark.parametrize(
    "schema_name",
    ["pbc_circuit.schema.json", "hardware_map.schema.json"],
)
def test_step3_schemas_are_valid_draft_2020_12(schema_name: str) -> None:
    schema = _load_json(SCHEMAS_DIR / schema_name)
    Draft202012Validator.check_schema(schema)


def test_pbc_and_hw_map_valid_fixtures_validate_and_load() -> None:
    pbc_raw = cast(dict[str, object], _load_json(BENCH_DIR / "pbc_five_op.json"))
    hw_raw = cast(dict[str, object], _load_json(HW_MAP_PATH))
    assert validate_pbc_circuit_schema(pbc_raw) == ()
    assert validate_hardware_map_schema(hw_raw) == ()

    pbc = load_pbc_circuit_file(BENCH_DIR / "pbc_five_op.json")
    hw = load_hardware_map_file(HW_MAP_PATH)
    assert pbc.circuit_name == "pbc_five_op"
    assert pbc.num_qubits == 2
    assert pbc.qubit_components == (0, 1)
    assert hw.provenance == "synthetic"
    assert hw.target_distance == 7
    assert hw.resid_tmpl_id == 1


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_step3_schema_validators_reject_python_nonfinite_floats_iteratively(
    bad_val: float,
) -> None:
    hw_payload = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    hw_payload["op_costs"]["t_inject"]["error_cost"] = bad_val
    diags_hw = validate_hardware_map_schema(hw_payload)
    assert len(diags_hw) == 1
    assert diags_hw[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED
    assert diags_hw[0].location == "hardware_map.op_costs.t_inject.error_cost"

    nested: Any = bad_val
    for _ in range(3000):
        nested = [nested]
    deep_pbc: dict[str, object] = {
        "schema_version": "pbc_circuit_v1",
        "circuit_name": "deep",
        "num_qubits": 1,
        "num_cbits": 0,
        "qubit_components": [0],
        "ops": nested,
    }
    diags_pbc = validate_pbc_circuit_schema(deep_pbc)
    assert len(diags_pbc) == 1
    assert diags_pbc[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED
    assert diags_pbc[0].location == "pbc_circuit.ops" + ("[0]" * 3000)


def test_pbc_and_hw_map_loader_negative_mutations(tmp_path: Path) -> None:
    base_pbc = cast(dict[str, Any], _load_json(BENCH_DIR / "pbc_five_op.json"))
    base_hw = cast(dict[str, Any], _load_json(HW_MAP_PATH))

    def _write_and_load_pbc(obj: object) -> None:
        p = tmp_path / "mut_pbc.json"
        p.write_text(json.dumps(obj), encoding="utf-8", newline="\n")
        load_pbc_circuit_file(p)

    def _write_and_load_hw(obj: object) -> None:
        p = tmp_path / "mut_hw.json"
        p.write_text(json.dumps(obj), encoding="utf-8", newline="\n")
        load_hardware_map_file(p)

    # Wrong schema_version / extra key / invalid provenance
    bad_sv = copy.deepcopy(base_pbc)
    bad_sv["schema_version"] = "wrong_v0"
    with pytest.raises(FrontendError) as exc_sv:
        _write_and_load_pbc(bad_sv)
    assert exc_sv.value.code == "FRONTEND_SCHEMA_ERROR"

    bad_extra = copy.deepcopy(base_hw)
    bad_extra["unknown_key"] = 1
    with pytest.raises(FrontendError) as exc_ex:
        _write_and_load_hw(bad_extra)
    assert exc_ex.value.code == "FRONTEND_SCHEMA_ERROR"

    bad_prov = copy.deepcopy(base_hw)
    bad_prov["provenance"] = "unverified"
    with pytest.raises(FrontendError) as exc_pr:
        _write_and_load_hw(bad_prov)
    assert exc_pr.value.code == "FRONTEND_SCHEMA_ERROR"

    # Booleans and floats on int fields (both 1.0 and 1.5)
    for bad_num in (True, 1.0, 1.5):
        m_pbc = copy.deepcopy(base_pbc)
        m_pbc["num_qubits"] = bad_num
        with pytest.raises(FrontendError):
            _write_and_load_pbc(m_pbc)
        m_hw = copy.deepcopy(base_hw)
        m_hw["active_patches"] = bad_num
        with pytest.raises(FrontendError):
            _write_and_load_hw(m_hw)

    # Cross-field semantic checks on pbc_circuit_v1
    bad_len = copy.deepcopy(base_pbc)
    bad_len["qubit_components"] = [0]
    with pytest.raises(FrontendError) as exc_len:
        _write_and_load_pbc(bad_len)
    assert exc_len.value.code == "FRONTEND_VALIDATION_ERROR"

    bad_self = copy.deepcopy(base_pbc)
    bad_self["ops"][4]["target_qubit"] = 0
    with pytest.raises(FrontendError) as exc_self:
        _write_and_load_pbc(bad_self)
    assert exc_self.value.code == "FRONTEND_VALIDATION_ERROR"

    bad_oob = copy.deepcopy(base_pbc)
    bad_oob["ops"][1]["qubit"] = 5
    with pytest.raises(FrontendError) as exc_oob:
        _write_and_load_pbc(bad_oob)
    assert exc_oob.value.code == "FRONTEND_VALIDATION_ERROR"

    bad_gate = copy.deepcopy(base_pbc)
    bad_gate["ops"][6]["gate"] = "T"
    with pytest.raises(FrontendError) as exc_gate:
        _write_and_load_pbc(bad_gate)
    assert exc_gate.value.code == "FRONTEND_SCHEMA_ERROR"

    bad_sink = copy.deepcopy(base_pbc)
    del bad_sink["ops"][3]["max_sink_cyc"]
    with pytest.raises(FrontendError) as exc_sink:
        _write_and_load_pbc(bad_sink)
    assert exc_sink.value.code == "FRONTEND_SCHEMA_ERROR"

    bad_no_t = copy.deepcopy(base_pbc)
    bad_no_t["ops"][6]["qubit"] = 0
    with pytest.raises(FrontendError) as exc_not:
        _write_and_load_pbc(bad_no_t)
    assert exc_not.value.code == "FRONTEND_VALIDATION_ERROR"

    # Cross-field checks on hardware_map_v1
    bad_dist = copy.deepcopy(base_hw)
    bad_dist["target_distance"] = 9
    bad_dist["seam_d"] = 9
    with pytest.raises(FrontendError) as exc_dist:
        _write_and_load_hw(bad_dist)
    assert exc_dist.value.code == "FRONTEND_VALIDATION_ERROR"

    # Non-finite JSON constants & deeply nested JSON text
    for bad_lit in ("NaN", "Infinity", "-Infinity"):
        p_nf = tmp_path / "nf.json"
        p_nf.write_text(
            f'{{"schema_version": "pbc_circuit_v1", "val": {bad_lit}}}\n',
            encoding="utf-8",
            newline="\n",
        )
        with pytest.raises(FrontendError) as exc_nf:
            load_pbc_circuit_file(p_nf)
        assert exc_nf.value.code == "FRONTEND_PARSE_ERROR"

    p_deep = tmp_path / "deep.json"
    p_deep.write_text(
        '{"schema_version": "pbc_circuit_v1", "events": ' + ("[" * 3000) + ("]" * 3000) + "}",
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(FrontendError):
        load_pbc_circuit_file(p_deep)


def test_qasm2_benchmarks_parse_and_lower_with_expected_counts() -> None:
    golden = cast(dict[str, Any], _load_json(GOLDEN_PATH))
    for stem in ("qft_3q", "adder_4q", "ising_3q"):
        qasm_text = (BENCH_DIR / f"{stem}.qasm").read_text(encoding="utf-8")
        prog = parse_qasm2(qasm_text)
        pbc, pbc_dict = lower_qasm2_to_pbc(prog, circuit_name=stem, num_components=2)
        assert validate_pbc_circuit_schema(cast(dict[str, object], pbc_dict)) == ()
        assert sorted(set(pbc.qubit_components)) == golden[stem]["declared_components"]
        assert len(pbc.epoch_barriers) == 1
        assert pbc.source_provenance == "qasm2_lowered"


@pytest.mark.parametrize(
    ("bad_qasm", "expected_code"),
    [
        ("OPENQASM 3.0;\nqreg q[1];\nh q[0];\n", "FRONTEND_UNSUPPORTED_QASM"),
        (
            'OPENQASM 2.0;\ninclude "custom.inc";\nqreg q[1];\nh q[0];\n',
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        ("OPENQASM 2.0;\nqreg q[1];\nrx(0.5) q[0];\n", "FRONTEND_UNSUPPORTED_QASM"),
        ("OPENQASM 2.0;\nqreg q[1];\nu3(0,0,0) q[0];\n", "FRONTEND_UNSUPPORTED_QASM"),
        ("OPENQASM 2.0;\ngate foo a { h a; }\nqreg q[1];\nh q[0];\n", "FRONTEND_UNSUPPORTED_QASM"),
        ("OPENQASM 2.0;\nopaque foo a;\nqreg q[1];\nh q[0];\n", "FRONTEND_UNSUPPORTED_QASM"),
        ("OPENQASM 2.0;\nqreg q[1];\nreset q[0];\n", "FRONTEND_UNSUPPORTED_QASM"),
        (
            "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 1) t q[0];\n",
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        ("OPENQASM 2.0;\nqreg q[2];\ncx q[0], q[0];\n", "FRONTEND_VALIDATION_ERROR"),
        ("OPENQASM 2.0;\nqreg q[2];\nh q[9];\n", "FRONTEND_VALIDATION_ERROR"),
        ("OPENQASM 2.0;\nqreg q[2];\nqreg q[3];\nh q[0];\n", "FRONTEND_VALIDATION_ERROR"),
        ("OPENQASM 2.0;\nqreg q[2];\ncreg q[1];\nh q[0];\n", "FRONTEND_VALIDATION_ERROR"),
        ("OPENQASM 2.0;\nqreg q[1];\nh q[0]\n", "FRONTEND_PARSE_ERROR"),
        ("OPENQASM 2.0;\nqreg q[1];\n@ q[0];\n", "FRONTEND_PARSE_ERROR"),
    ],
)
def test_qasm2_parser_fails_closed_with_line_col_locations(
    bad_qasm: str,
    expected_code: str,
) -> None:
    with pytest.raises(FrontendError) as exc_info:
        parse_qasm2(bad_qasm)
    assert exc_info.value.code == expected_code
    assert exc_info.value.location is not None
    assert "line " in exc_info.value.location
    assert "col " in exc_info.value.location


@pytest.mark.parametrize("stem", ["qft_3q", "adder_4q", "ising_3q", "pbc_five_op"])
def test_step3_benchmarks_full_cli_pipeline_matches_frozen_golden(
    tmp_path: Path,
    stem: str,
) -> None:
    golden = cast(dict[str, Any], _load_json(GOLDEN_PATH))[stem]
    cdir = tmp_path / "compile"
    adir = tmp_path / "admit"

    if stem == "pbc_five_op":
        src_flag, src_path = "--pbc", BENCH_DIR / f"{stem}.json"
    else:
        src_flag, src_path = "--qasm", BENCH_DIR / f"{stem}.qasm"

    rc_c = qt_ltc_main(
        [
            "compile",
            src_flag,
            str(src_path),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(cdir),
        ]
    )
    assert rc_c == 0

    raw_mlir_p = cdir / f"{stem}_raw.mlir"
    pbc_p = cdir / f"{stem}.pbc.json"
    trace_p = cdir / f"{stem}_stress_trace.json"
    cat_p = cdir / f"{stem}_catalog.json"
    bud_p = cdir / f"{stem}_budget.json"
    pol_p = cdir / f"{stem}_policy.json"
    stl_p = cdir / f"{stem}_stall.json"
    manifest = cast(dict[str, Any], _load_json(cdir / f"{stem}_manifest.json"))

    assert manifest["provenance"] == golden["provenance"]
    assert manifest["source_provenance"] == golden["source_provenance"]
    assert manifest["default_seam_d"] == golden["default_seam_d"]
    assert manifest["effective_seam_ds"] == golden["effective_seam_ds"]
    assert manifest["declared_components"] == golden["declared_components"]
    assert manifest["op_counts"] == golden["op_counts"]
    assert manifest["required_pool"] == golden["required_pool"]
    assert manifest["planned_total_latency_cyc"] == golden["planned_total_latency_cyc"]
    assert validate_pbc_circuit_schema(cast(dict[str, object], _load_json(pbc_p))) == ()
    assert sha256_bytes(raw_mlir_p.read_bytes()) == golden["raw_mlir_sha256"]
    assert sha256_bytes(pbc_p.read_bytes()) == golden["pbc_json_sha256"]
    assert sha256_bytes(trace_p.read_bytes()) == golden["stress_trace_sha256"]

    rc_a = qt_ltc_main(
        [
            "admit",
            "--circuit",
            str(raw_mlir_p),
            "--catalog",
            str(cat_p),
            "--budget",
            str(bud_p),
            "--policy",
            str(pol_p),
            "--stall",
            str(stl_p),
            "--out-dir",
            str(adir),
            "--artifact-scope",
            "mlir_and_qir",
        ]
    )
    assert rc_a == 0

    admitted_mlir = adir / f"{stem}_raw.mlir"
    witness_p = adir / f"{stem}_raw.witness.json"
    ll_p = adir / f"{stem}_raw.ll"
    bc_p = adir / f"{stem}_raw.bc"

    assert sha256_bytes(admitted_mlir.read_bytes()) == golden["admitted_mlir_sha256"]
    assert sha256_bytes(witness_p.read_bytes()) == golden["witness_file_sha256"]
    assert sha256_bytes(ll_p.read_bytes()) == golden["qir_ll_sha256"]
    assert sha256_bytes(bc_p.read_bytes()) == golden["qir_bc_sha256"]

    wit_data = cast(dict[str, Any], _load_json(witness_p))
    assert wit_data["witness_hash"] == golden["witness_hash"]
    assert wit_data["verified_ir_hash"] == golden["verified_ir_hash"]
    assert wit_data["verified_qir_hash"] == golden["verified_qir_hash"]
    assert wit_data["selected"]["T_prog_cyc"] == golden["T_prog_cyc"]
    arith = wit_data["selected"]["arithmetic"]
    assert math.isclose(
        arith["program_eps_suffix_entry"],
        golden["program_eps_suffix_entry"],
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert math.isclose(arith["eps_wc"], golden["eps_wc"], rel_tol=0.0, abs_tol=1e-15)
    assert math.isclose(arith["eps_slack"], golden["eps_slack"], rel_tol=0.0, abs_tol=1e-15)

    for qir_art in (ll_p, bc_p):
        assert (
            qt_ltc_main(
                [
                    "verify",
                    "--ir",
                    str(admitted_mlir),
                    "--witness",
                    str(witness_p),
                    "--qir",
                    str(qir_art),
                ]
            )
            == 0
        )

    qll = subprocess.run(
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.qir_canonical",
            "--in",
            str(ll_p),
            "--strip-witness-hash",
            "--hash-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    qbc = subprocess.run(
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.qir_canonical",
            "--in",
            str(bc_p),
            "--strip-witness-hash",
            "--hash-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert qll.stdout.strip() == golden["qir_canonical_hash"]
    assert qbc.stdout.strip() == golden["qir_canonical_hash"]
    assert golden["qir_canonical_hash"] == golden["verified_qir_hash"]

    audit_p = tmp_path / "sim.audit.json"
    rc_s = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(admitted_mlir),
            "--witness",
            str(witness_p),
            "--stress-events",
            str(trace_p),
            "--out",
            str(audit_p),
        ]
    )
    assert rc_s == 0
    audit = cast(dict[str, JsonValue], _load_json(audit_p))
    assert validate_sim_audit_log_schema(audit) is None
    assert audit["verdict"] == golden["sim_verdict"]
    assert audit["total_cycles"] == golden["sim_total_cycles"]
    assert math.isclose(
        cast(float, audit["eps_remaining_final"]),
        golden["sim_eps_remaining_final"],
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    summary = cast(dict[str, Any], audit["summary"])
    assert math.isclose(
        summary["accumulated_hazards"],
        golden["sim_accumulated_hazards"],
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert summary["epochs_committed"] == golden["epochs_committed"]
    assert audit["guard_violations"] == golden["guard_violations"]

    evs = tuple(ScheduledStressEvent(e.cycle, e) for e in load_stress_trace_file(trace_p))
    sres = simulate(
        admitted_mlir.read_text(encoding="utf-8"),
        witness_p.read_text(encoding="utf-8"),
        stress_events=evs,
    )
    sim_by_id = {c.component_id: c for c in sres.final_component_states}
    got_states = cast(list[dict[str, Any]], audit["final_component_states"])
    exp_states = cast(list[dict[str, Any]], golden["final_component_states"])
    assert len(got_states) == len(exp_states)
    for got_st, exp_st in zip(got_states, exp_states, strict=True):
        assert got_st["component_id"] == exp_st["component_id"]
        assert got_st["state"] == exp_st["state"]
        assert got_st["active_template_id"] == exp_st["active_template_id"]
        assert got_st["p_cyc"] == exp_st["p_cyc"]
        assert math.isclose(
            got_st["eps_remaining"],
            exp_st["eps_remaining"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        assert math.isclose(
            sim_by_id[got_st["component_id"]].eps_suffix,
            exp_st["eps_suffix"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )


def test_step3_end_to_end_pipeline_determinism(tmp_path: Path) -> None:
    for stem in ("qft_3q", "adder_4q", "ising_3q", "pbc_five_op"):
        src_flag, src_path = (
            ("--pbc", BENCH_DIR / f"{stem}.json")
            if stem == "pbc_five_op"
            else ("--qasm", BENCH_DIR / f"{stem}.qasm")
        )
        run_a = tmp_path / stem / "a"
        run_b = tmp_path / stem / "b"
        for run_dir in (run_a, run_b):
            cdir = run_dir / "compile"
            adir = run_dir / "admit"
            assert (
                qt_ltc_main(
                    [
                        "compile",
                        src_flag,
                        str(src_path),
                        "--hw-map",
                        str(HW_MAP_PATH),
                        "--out-dir",
                        str(cdir),
                    ]
                )
                == 0
            )
            assert (
                qt_ltc_main(
                    [
                        "admit",
                        "--circuit",
                        str(cdir / f"{stem}_raw.mlir"),
                        "--catalog",
                        str(cdir / f"{stem}_catalog.json"),
                        "--budget",
                        str(cdir / f"{stem}_budget.json"),
                        "--policy",
                        str(cdir / f"{stem}_policy.json"),
                        "--stall",
                        str(cdir / f"{stem}_stall.json"),
                        "--out-dir",
                        str(adir),
                        "--artifact-scope",
                        "mlir_and_qir",
                    ]
                )
                == 0
            )
            assert (
                qt_ltc_main(
                    [
                        "sim",
                        "--ir",
                        str(adir / f"{stem}_raw.mlir"),
                        "--witness",
                        str(adir / f"{stem}_raw.witness.json"),
                        "--stress-events",
                        str(cdir / f"{stem}_stress_trace.json"),
                        "--out",
                        str(run_dir / "sim.audit.json"),
                    ]
                )
                == 0
            )

        for rel in (
            f"compile/{stem}_raw.mlir",
            f"compile/{stem}.pbc.json",
            f"compile/{stem}_stress_trace.json",
            f"admit/{stem}_raw.mlir",
            f"admit/{stem}_raw.witness.json",
            f"admit/{stem}_raw.ll",
            f"admit/{stem}_raw.bc",
            "sim.audit.json",
        ):
            assert (run_a / rel).read_bytes() == (run_b / rel).read_bytes()


def test_cli_compile_fail_closed_negative_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Mutually exclusive --pbc and --qasm rejected by argparse
    with pytest.raises(SystemExit) as exc_mutex:
        qt_ltc_main(
            [
                "compile",
                "--pbc",
                str(BENCH_DIR / "pbc_five_op.json"),
                "--qasm",
                str(BENCH_DIR / "qft_3q.qasm"),
                "--hw-map",
                str(HW_MAP_PATH),
                "--out-dir",
                str(tmp_path / "out_mutex"),
            ]
        )
    assert exc_mutex.value.code == 2
    assert not (tmp_path / "out_mutex").exists()

    # 2. Missing --hw-map file
    out_missing_hw = tmp_path / "out_missing_hw"
    _ = capsys.readouterr()
    rc_mhw = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(BENCH_DIR / "qft_3q.qasm"),
            "--hw-map",
            str(tmp_path / "missing_hw.json"),
            "--out-dir",
            str(out_missing_hw),
            "--json",
        ]
    )
    assert rc_mhw == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )
    assert not out_missing_hw.exists()

    # 3. Missing --qasm file
    out_missing_q = tmp_path / "out_missing_q"
    rc_mq = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(tmp_path / "missing.qasm"),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_missing_q),
            "--json",
        ]
    )
    assert rc_mq == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )
    assert not out_missing_q.exists()

    # 4. Invalid OpenQASM 2 input leaves zero partial files
    bad_qasm = tmp_path / "bad_param.qasm"
    bad_qasm.write_text(
        "OPENQASM 2.0;\nqreg q[1];\nrx(0.5) q[0];\n", encoding="utf-8", newline="\n"
    )
    out_bad_q = tmp_path / "out_bad_q"
    rc_bq = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(bad_qasm),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_bad_q),
            "--json",
        ]
    )
    assert rc_bq == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_UNSUPPORTED_QASM"
    )
    assert not out_bad_q.exists()

    # 5. Schema-invalid PBC JSON fails closed with FRONTEND_SCHEMA_ERROR and zero output
    bad_pbc = tmp_path / "bad_pbc.json"
    bad_pbc.write_text(
        '{"schema_version": "pbc_circuit_v1", "ops": []}\n', encoding="utf-8", newline="\n"
    )
    out_bad_p = tmp_path / "out_bad_p"
    rc_bp = qt_ltc_main(
        [
            "compile",
            "--pbc",
            str(bad_pbc),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_bad_p),
            "--json",
        ]
    )
    assert rc_bp == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_SCHEMA_ERROR"
    )
    assert not out_bad_p.exists()

    # 6. Deeply nested JSON fails closed with exit 2 and FRONTEND_PARSE_ERROR/FRONTEND_SCHEMA_ERROR
    deep_pbc = tmp_path / "deep_pbc.json"
    deep_pbc.write_text(
        '{"schema_version": "pbc_circuit_v1", "events": ' + ("[" * 3000) + ("]" * 3000) + "}",
        encoding="utf-8",
        newline="\n",
    )
    out_deep = tmp_path / "out_deep"
    rc_deep = qt_ltc_main(
        [
            "compile",
            "--pbc",
            str(deep_pbc),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_deep),
            "--json",
        ]
    )
    assert rc_deep == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] in {
        "FRONTEND_PARSE_ERROR",
        "FRONTEND_SCHEMA_ERROR",
    }
    assert not out_deep.exists()


@pytest.mark.parametrize(
    "bad_if_qasm",
    [
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif (c == 1) z q[0];\n",
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 0) z q[0];\n",
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif (c == 2) z q[0];\n",
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[2];\nif (c == 3) z q[0];\n",
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nif (c == 2) z q[0];\n",
    ],
)
def test_finding1_if_predicate_fails_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_if_qasm: str,
) -> None:
    with pytest.raises(FrontendError) as exc_info:
        parse_qasm2(bad_if_qasm)
    assert exc_info.value.code == "FRONTEND_UNSUPPORTED_QASM"
    assert exc_info.value.location is not None
    assert "line " in exc_info.value.location
    assert "col " in exc_info.value.location

    qpath = tmp_path / "bad_if.qasm"
    qpath.write_text(bad_if_qasm, encoding="utf-8", newline="\n")
    out_dir = tmp_path / "out_bad_if"
    rc = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(qpath),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_UNSUPPORTED_QASM"
    )
    assert not out_dir.exists()


def test_finding1_positive_single_bit_if_and_direct_defense_in_depth() -> None:
    prog = parse_qasm2("OPENQASM 2.0;\nqreg q[1];\ncreg c0[1];\nif (c0 == 1) z q[0];\n")
    pbc, pbc_dict = lower_qasm2_to_pbc(prog, circuit_name="single_bit_if", num_components=1)
    assert validate_pbc_circuit_schema(cast(dict[str, object], pbc_dict)) == ()
    assert len(pbc.ops) == 1
    assert isinstance(pbc.ops[0], PbcCondCliffordOp)
    assert pbc.ops[0].cond_source == "cbit"
    assert pbc.ops[0].cbit == 0
    assert len(pbc.epoch_barriers) == 1

    # Direct QasmProgram construction bypassing parse_qasm2 also fails closed.
    bad_prog = QasmProgram(
        version="2.0",
        includes=(),
        qregs={"q": 1},
        cregs={"c": 2},
        statements=(QasmIfStmt(creg="c", value=1, gate="z", qreg="q", qidx=0, line=4, col=1),),
    )
    with pytest.raises(FrontendError) as exc_multi:
        lower_qasm2_to_pbc(bad_prog, circuit_name="bad_multi", num_components=1)
    assert exc_multi.value.code == "FRONTEND_UNSUPPORTED_QASM"

    bad_pol = QasmProgram(
        version="2.0",
        includes=(),
        qregs={"q": 1},
        cregs={"c": 1},
        statements=(QasmIfStmt(creg="c", value=0, gate="z", qreg="q", qidx=0, line=4, col=1),),
    )
    with pytest.raises(FrontendError) as exc_pol:
        lower_qasm2_to_pbc(bad_pol, circuit_name="bad_pol", num_components=1)
    assert exc_pol.value.code == "FRONTEND_UNSUPPORTED_QASM"


@pytest.mark.parametrize(
    "bad_stmt_qasm",
    [
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nmeasure q[0] -> c[0];\n",
        "OPENQASM 2.0;\nqreg q[2];\nbarrier q[0], q[1];\n",
        "OPENQASM 2.0;\nqreg q[1];\ncreg c[1];\nh q[0];\nmeasure q[0] -> c[0];\n",
        "OPENQASM 2.0;\nqreg q[2];\nh q[0];\nbarrier q;\ncx q[0], q[1];\n",
    ],
)
def test_finding2_measure_and_barrier_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    bad_stmt_qasm: str,
) -> None:
    with pytest.raises(FrontendError) as exc_info:
        parse_qasm2(bad_stmt_qasm)
    assert exc_info.value.code == "FRONTEND_UNSUPPORTED_QASM"
    assert exc_info.value.location is not None
    assert "line " in exc_info.value.location
    assert "col " in exc_info.value.location

    qpath = tmp_path / "unsupported_stmt.qasm"
    qpath.write_text(bad_stmt_qasm, encoding="utf-8", newline="\n")
    out_dir = tmp_path / "out_unsupported_stmt"
    rc = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(qpath),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_UNSUPPORTED_QASM"
    )
    assert not out_dir.exists()


def test_finding3_code_convert_src_d_chain_validation() -> None:
    hw = load_hardware_map_file(HW_MAP_PATH)

    bad_initial = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name="bad_src_d",
        num_qubits=1,
        num_cbits=0,
        qubit_components=(0,),
        ops=(
            PbcCodeConvertOp(
                op="code_convert",
                qubit=0,
                src_d=5,
                dst_d=9,
                dst_orient="zx",
                branch_class="pauli_deferred",
            ),
        ),
    )
    with pytest.raises(FrontendError) as exc_init:
        compile_pbc_to_ltc(bad_initial, hw)
    assert exc_init.value.code == "FRONTEND_VALIDATION_ERROR"
    assert "src_d=5" in exc_init.value.reason
    assert "d=7" in exc_init.value.reason

    bad_chained = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name="bad_chain",
        num_qubits=1,
        num_cbits=0,
        qubit_components=(0,),
        ops=(
            PbcCodeConvertOp(
                op="code_convert",
                qubit=0,
                src_d=7,
                dst_d=9,
                dst_orient="zx",
                branch_class="pauli_deferred",
            ),
            PbcCodeConvertOp(
                op="code_convert",
                qubit=0,
                src_d=7,
                dst_d=7,
                dst_orient="xz",
                branch_class="pauli_deferred",
            ),
        ),
    )
    with pytest.raises(FrontendError) as exc_chain:
        compile_pbc_to_ltc(bad_chained, hw)
    assert exc_chain.value.code == "FRONTEND_VALIDATION_ERROR"
    assert "src_d=7" in exc_chain.value.reason
    assert "d=9" in exc_chain.value.reason

    # Valid round-trip conversion chain succeeds.
    good_chain = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name="good_chain",
        num_qubits=2,
        num_cbits=0,
        qubit_components=(0, 1),
        ops=(
            PbcCodeConvertOp(
                op="code_convert",
                qubit=0,
                src_d=7,
                dst_d=9,
                dst_orient="zx",
                branch_class="pauli_deferred",
            ),
            PbcCodeConvertOp(
                op="code_convert",
                qubit=0,
                src_d=9,
                dst_d=7,
                dst_orient="xz",
                branch_class="pauli_deferred",
            ),
            PbcRemoteSeamMergeOp(
                op="remote_seam_merge",
                control_qubit=0,
                target_qubit=1,
                seam_d=7,
                branch_class="hard_barrier",
            ),
        ),
    )
    artifacts = compile_pbc_to_ltc(good_chain, hw)
    assert "ltc.code_convert" in artifacts.raw_mlir_text


def test_finding4_t_inject_result_cbit_ssa_linkage_and_stray_cbit_rejected(
    tmp_path: Path,
) -> None:
    hw = load_hardware_map_file(HW_MAP_PATH)

    # cbit=0 is written by t_inject before being read -> NO %c_0 external param;
    # cbit=1 is never written -> allocates external %c_1 : i1 param.
    # Also exercise reading the same last_t_inject i1 SSA value twice.
    circuit = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name="t_cbit_link",
        num_qubits=1,
        num_cbits=2,
        qubit_components=(0,),
        ops=(
            PbcTInjectOp(op="t_inject", qubit=0, result_cbit=0, branch_class="hard_barrier"),
            PbcCondCliffordOp(
                op="cond_clifford",
                qubit=0,
                gate="S",
                cond_source="last_t_inject",
                branch_class="hard_barrier",
            ),
            PbcCondCliffordOp(
                op="cond_clifford",
                qubit=0,
                gate="Y",
                cond_source="last_t_inject",
                branch_class="hard_barrier",
            ),
            PbcCondCliffordOp(
                op="cond_clifford",
                qubit=0,
                gate="Z",
                cond_source="cbit",
                cbit=0,
                branch_class="hard_barrier",
            ),
            PbcCondCliffordOp(
                op="cond_clifford",
                qubit=0,
                gate="X",
                cond_source="cbit",
                cbit=1,
                branch_class="hard_barrier",
            ),
        ),
    )
    artifacts = compile_pbc_to_ltc(circuit, hw)
    raw_lines = artifacts.raw_mlir_text.splitlines()
    bb0_line = next(line.strip() for line in raw_lines if line.strip().startswith("^bb0("))
    # Exactly one external i1 param (for unwritten cbit=1); no external param for cbit=0.
    assert bb0_line.count(": i1") == 1
    ext_param_ssa = bb0_line.split(": i1")[0].rsplit("%", 1)[1].strip()
    ext_param_tok = f"%{ext_param_ssa}"
    t_inj_raw = next(line.strip() for line in raw_lines if '"ltc.t_inject"' in line)
    t_bit_tok = t_inj_raw.split(" = ")[0].split(",")[1].strip()
    cond_raw = [line.strip() for line in raw_lines if '"ltc.cond_clifford"' in line]
    assert len(cond_raw) == 4
    assert f", {t_bit_tok})" in cond_raw[0]
    assert f", {t_bit_tok})" in cond_raw[1]
    assert f", {t_bit_tok})" in cond_raw[2]
    assert f", {ext_param_tok})" in cond_raw[3]

    # Admit through the real pipeline and inspect emitted QIR .ll.
    cdir = tmp_path / "compile"
    adir = tmp_path / "admit"
    cdir.mkdir()
    raw_mlir = cdir / "t_cbit_link_raw.mlir"
    raw_mlir.write_text(artifacts.raw_mlir_text, encoding="utf-8", newline="\n")
    (cdir / "cat.json").write_text(artifacts.catalog_json_text, encoding="utf-8", newline="\n")
    (cdir / "bud.json").write_text(artifacts.budget_json_text, encoding="utf-8", newline="\n")
    (cdir / "pol.json").write_text(artifacts.policy_json_text, encoding="utf-8", newline="\n")
    (cdir / "stl.json").write_text(artifacts.stall_json_text, encoding="utf-8", newline="\n")
    assert (
        qt_ltc_main(
            [
                "admit",
                "--circuit",
                str(raw_mlir),
                "--catalog",
                str(cdir / "cat.json"),
                "--budget",
                str(cdir / "bud.json"),
                "--policy",
                str(cdir / "pol.json"),
                "--stall",
                str(cdir / "stl.json"),
                "--out-dir",
                str(adir),
                "--artifact-scope",
                "mlir_and_qir",
            ]
        )
        == 0
    )
    ll_lines = (adir / "t_cbit_link_raw.ll").read_text(encoding="utf-8").splitlines()
    def_line = next(line for line in ll_lines if line.startswith("define void @t_cbit_link("))
    # Exactly one i1 parameter (for unwritten cbit=1); no external param for cbit=0.
    assert def_line.count("i1 ") == 1
    ext_cbit_ssa = def_line.split("i1 ")[1].split(",")[0].split(")")[0].strip()
    t_inj_line = next(line for line in ll_lines if "@__quantum__ltc__t_inject(" in line)
    t_bit_ssa = t_inj_line.split(" = ")[0].strip()
    cond_z_line = next(line for line in ll_lines if "@__quantum__ltc__cond_z(" in line)
    cond_x_line = next(line for line in ll_lines if "@__quantum__ltc__cond_x(" in line)
    assert f"i1 {t_bit_ssa})" in cond_z_line
    assert f"i1 {ext_cbit_ssa})" in cond_x_line

    # Read-before-write-then-read binds external %c_0 first, then %tbit_* after t_inject.
    rbw_circuit = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name="t_cbit_rbw",
        num_qubits=1,
        num_cbits=1,
        qubit_components=(0,),
        ops=(
            PbcCondCliffordOp(
                op="cond_clifford",
                qubit=0,
                gate="X",
                cond_source="cbit",
                cbit=0,
                branch_class="hard_barrier",
            ),
            PbcTInjectOp(op="t_inject", qubit=0, result_cbit=0, branch_class="hard_barrier"),
            PbcCondCliffordOp(
                op="cond_clifford",
                qubit=0,
                gate="Z",
                cond_source="cbit",
                cbit=0,
                branch_class="hard_barrier",
            ),
        ),
    )
    rbw_lines = compile_pbc_to_ltc(rbw_circuit, hw).raw_mlir_text.splitlines()
    rbw_bb0 = next(line.strip() for line in rbw_lines if line.strip().startswith("^bb0("))
    assert rbw_bb0.count(": i1") == 1
    rbw_ext_tok = "%" + rbw_bb0.split(": i1")[0].rsplit("%", 1)[1].strip()
    rbw_t_inj = next(line.strip() for line in rbw_lines if '"ltc.t_inject"' in line)
    rbw_t_bit_tok = rbw_t_inj.split(" = ")[0].split(",")[1].strip()
    cond_lines = [line.strip() for line in rbw_lines if '"ltc.cond_clifford"' in line]
    assert len(cond_lines) == 2
    assert f", {rbw_ext_tok})" in cond_lines[0]
    assert f", {rbw_t_bit_tok})" in cond_lines[1]

    # Stray cbit supplied alongside cond_source='last_t_inject' is rejected.
    base_pbc = cast(dict[str, Any], copy.deepcopy(_load_json(BENCH_DIR / "pbc_five_op.json")))
    base_pbc["ops"][6]["cbit"] = 0
    bad_p = tmp_path / "stray_cbit.json"
    bad_p.write_text(json.dumps(base_pbc), encoding="utf-8", newline="\n")
    with pytest.raises(FrontendError) as exc_stray:
        load_pbc_circuit_file(bad_p)
    assert exc_stray.value.code == "FRONTEND_VALIDATION_ERROR"


def test_finding5_ascii_identifiers_and_emitted_pbc_schema_validation(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    prog = parse_qasm2("OPENQASM 2.0;\nqreg q[1];\nh q[0];\n")
    for bad_name in ("é", "qft\n", "9bad"):
        with pytest.raises(FrontendError) as exc_name:
            lower_qasm2_to_pbc(prog, circuit_name=bad_name, num_components=1)
        assert exc_name.value.code == "FRONTEND_VALIDATION_ERROR"

    for bad_qasm in (
        "OPENQASM 2.0;\nqreg é[2];\nh é[0];\n",
        "OPENQASM 2.0;\nqreg q[٣];\nh q[0];\n",
    ):
        with pytest.raises(FrontendError) as exc_lex:
            parse_qasm2(bad_qasm)
        assert exc_lex.value.code == "FRONTEND_PARSE_ERROR"

    uni_file = tmp_path / "é.qasm"
    uni_file.write_text("OPENQASM 2.0;\nqreg q[1];\nh q[0];\n", encoding="utf-8", newline="\n")
    out_uni = tmp_path / "out_uni"
    rc_uni = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(uni_file),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_uni),
            "--json",
        ]
    )
    assert rc_uni == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_VALIDATION_ERROR"
    )
    assert not out_uni.exists()

    # Direct compile_pbc_to_ltc rejects schema-invalid emitted PBC (e.g., trailing newline).
    hw = load_hardware_map_file(HW_MAP_PATH)
    bad_circuit = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name="abc\n",
        num_qubits=1,
        num_cbits=0,
        qubit_components=(0,),
        ops=(PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="pauli_deferred"),),
    )
    with pytest.raises(FrontendError) as exc_emitted:
        compile_pbc_to_ltc(bad_circuit, hw)
    assert exc_emitted.value.code == "FRONTEND_SCHEMA_ERROR"


def test_finding6_trailing_newline_rejected_by_step3_schemas() -> None:
    base_pbc = cast(dict[str, Any], copy.deepcopy(_load_json(BENCH_DIR / "pbc_five_op.json")))
    for suffix in ("\n", "\r"):
        mut_pbc = copy.deepcopy(base_pbc)
        mut_pbc["circuit_name"] = f"abc{suffix}"
        diags = validate_pbc_circuit_schema(mut_pbc)
        assert len(diags) >= 1
        assert diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    base_hw = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    for suffix in ("\n", "\r"):
        mut_hash = copy.deepcopy(base_hw)
        mut_hash["catalog"]["7"]["profile"]["profile_hash"] = f"sha256:{'a' * 64}{suffix}"
        diags_h = validate_hardware_map_schema(mut_hash)
        assert len(diags_h) >= 1
        assert diags_h[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

        mut_sym = copy.deepcopy(base_hw)
        mut_sym["catalog"]["7"]["template_lut_sym"] = f"lut_ok{suffix}"
        diags_s = validate_hardware_map_schema(mut_sym)
        assert len(diags_s) >= 1
        assert diags_s[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    mut_at_sym = copy.deepcopy(base_hw)
    mut_at_sym["catalog"]["7"]["template_lut_sym"] = "@lut\n"
    diags_at = validate_hardware_map_schema(mut_at_sym)
    assert len(diags_at) >= 1
    assert diags_at[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED


def test_finding7_bounded_literals_register_sizes_and_huge_json_ints(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for huge_lit in ("9" * 5000, "12345678901234567", "9007199254740992"):
        with pytest.raises(FrontendError) as exc_lit:
            parse_qasm2(f"OPENQASM 2.0;\nqreg q[{huge_lit}];\nh q[0];\n")
        assert exc_lit.value.code == "FRONTEND_PARSE_ERROR"
        assert exc_lit.value.location is not None
        assert "line " in exc_lit.value.location
        assert "col " in exc_lit.value.location

    for oversized_reg in ("qreg q[10000];", "creg c[4097];"):
        with pytest.raises(FrontendError) as exc_reg:
            parse_qasm2(f"OPENQASM 2.0;\nqreg ok[1];\n{oversized_reg}\nh ok[0];\n")
        assert exc_reg.value.code == "FRONTEND_VALIDATION_ERROR"
        assert exc_reg.value.location is not None

    huge_pbc = tmp_path / "huge_int_pbc.json"
    huge_pbc.write_text(
        f'{{"schema_version": "pbc_circuit_v1", "num_qubits": {"9" * 5000}}}\n',
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(FrontendError) as exc_hpbc:
        load_pbc_circuit_file(huge_pbc)
    assert exc_hpbc.value.code == "FRONTEND_SCHEMA_ERROR"

    huge_hw = tmp_path / "huge_int_hw.json"
    huge_hw.write_text(
        f'{{"schema_version": "hardware_map_v1", "target_distance": {"9" * 5000}}}\n',
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(FrontendError) as exc_hhw:
        load_hardware_map_file(huge_hw)
    assert exc_hhw.value.code == "FRONTEND_SCHEMA_ERROR"

    out_huge = tmp_path / "out_huge"
    rc_huge = qt_ltc_main(
        [
            "compile",
            "--pbc",
            str(huge_pbc),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_huge),
            "--json",
        ]
    )
    assert rc_huge == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_SCHEMA_ERROR"
    )
    assert not out_huge.exists()


def test_finding8_seam_d_matches_target_distance_and_manifest_reports_effective_seams(
    tmp_path: Path,
) -> None:
    bad_hw_dict = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    bad_hw_dict["seam_d"] = 5
    bad_hw_path = tmp_path / "bad_seam_hw.json"
    bad_hw_path.write_text(json.dumps(bad_hw_dict), encoding="utf-8", newline="\n")
    with pytest.raises(FrontendError) as exc_hw:
        load_hardware_map_file(bad_hw_path)
    assert exc_hw.value.code == "FRONTEND_SCHEMA_ERROR"

    hw = load_hardware_map_file(HW_MAP_PATH)
    with pytest.raises(FrontendError) as exc_low:
        compile_pbc_to_ltc(
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="seam_mismatch",
                num_qubits=1,
                num_cbits=0,
                qubit_components=(0,),
                ops=(PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="pauli_deferred"),),
            ),
            replace(hw, seam_d=5),
        )
    assert exc_low.value.code == "FRONTEND_VALIDATION_ERROR"

    # Circuit with no remote_seam_merge reports effective_seam_ds == [].
    no_seam = compile_pbc_to_ltc(
        PbcCircuit(
            schema_version="pbc_circuit_v1",
            circuit_name="no_seam",
            num_qubits=1,
            num_cbits=0,
            qubit_components=(0,),
            ops=(PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="pauli_deferred"),),
        ),
        hw,
    )
    assert no_seam.manifest_dict["default_seam_d"] == 7
    assert no_seam.manifest_dict["effective_seam_ds"] == []

    # Circuit converting both qubits 7->9 and merging at seam_d=9 reports effective_seam_ds == [9].
    seam9 = compile_pbc_to_ltc(
        PbcCircuit(
            schema_version="pbc_circuit_v1",
            circuit_name="seam9",
            num_qubits=2,
            num_cbits=0,
            qubit_components=(0, 1),
            ops=(
                PbcCodeConvertOp(
                    op="code_convert",
                    qubit=0,
                    src_d=7,
                    dst_d=9,
                    dst_orient="xz",
                    branch_class="pauli_deferred",
                ),
                PbcCodeConvertOp(
                    op="code_convert",
                    qubit=1,
                    src_d=7,
                    dst_d=9,
                    dst_orient="xz",
                    branch_class="pauli_deferred",
                ),
                PbcRemoteSeamMergeOp(
                    op="remote_seam_merge",
                    control_qubit=0,
                    target_qubit=1,
                    seam_d=9,
                    branch_class="hard_barrier",
                ),
            ),
        ),
        hw,
    )
    assert seam9.manifest_dict["default_seam_d"] == 7
    assert seam9.manifest_dict["effective_seam_ds"] == [9]


def test_finding9_cli_error_codes_and_compile_write_error_message(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _ = capsys.readouterr()

    # FRONTEND_PARSE_ERROR
    parse_q = tmp_path / "missing_semi.qasm"
    parse_q.write_text("OPENQASM 2.0;\nqreg q[1];\nh q[0]\n", encoding="utf-8", newline="\n")
    assert (
        qt_ltc_main(
            [
                "compile",
                "--qasm",
                str(parse_q),
                "--hw-map",
                str(HW_MAP_PATH),
                "--out-dir",
                str(tmp_path / "o1"),
                "--json",
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == ("FRONTEND_PARSE_ERROR")

    # FRONTEND_VALIDATION_ERROR
    val_q = tmp_path / "big_qreg.qasm"
    val_q.write_text("OPENQASM 2.0;\nqreg q[10000];\nh q[0];\n", encoding="utf-8", newline="\n")
    assert (
        qt_ltc_main(
            [
                "compile",
                "--qasm",
                str(val_q),
                "--hw-map",
                str(HW_MAP_PATH),
                "--out-dir",
                str(tmp_path / "o2"),
                "--json",
            ]
        )
        == 2
    )
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_VALIDATION_ERROR"
    )

    # Genuine JSON decode error -> CLI_IO_ERROR
    bad_json = tmp_path / "malformed.json"
    bad_json.write_text("{bad json", encoding="utf-8", newline="\n")
    assert (
        qt_ltc_main(
            [
                "compile",
                "--pbc",
                str(bad_json),
                "--hw-map",
                str(HW_MAP_PATH),
                "--out-dir",
                str(tmp_path / "o3"),
                "--json",
            ]
        )
        == 2
    )
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )

    # Compile write failure reports "compile output" and rolls back cleanly.
    def _fail_write(path: Path, payload: bytes) -> None:
        raise OSError("simulated disk full")

    monkeypatch.setattr(cli_main_mod, "_atomic_write_bytes", _fail_write)
    out_fail = tmp_path / "out_write_fail"
    rc_w = qt_ltc_main(
        [
            "compile",
            "--pbc",
            str(BENCH_DIR / "pbc_five_op.json"),
            "--hw-map",
            str(HW_MAP_PATH),
            "--out-dir",
            str(out_fail),
            "--json",
        ]
    )
    assert rc_w == 2
    diag = json.loads(capsys.readouterr().out)["diagnostics"][0]
    assert diag["code"] == ErrorCode.CLI_IO_ERROR.value
    assert "Failed to write compile output" in diag["message"]
    assert not out_fail.exists()


def test_gap_a_direct_lower_qasm2_to_pbc_validation() -> None:
    cases: list[tuple[QasmProgram, str]] = [
        # Undeclared qreg
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 1},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("missing", 0),), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Out-of-range qubit index
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 2},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 2),), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Self-targeted cx
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 2},
                cregs={},
                statements=(QasmGateStmt(gate="cx", qubits=(("q", 0), ("q", 0)), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Unsupported gate in QasmIfStmt
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 1},
                cregs={"c": 1},
                statements=(
                    QasmIfStmt(creg="c", value=1, gate="t", qreg="q", qidx=0, line=1, col=1),
                ),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        # qreg size > MAX_QASM_REGISTER_SIZE (boundary + huge)
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 4097},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 0),), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 10_000_000},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 0),), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Duplicate register name across qregs and cregs
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"r": 1},
                cregs={"r": 1},
                statements=(QasmGateStmt(gate="h", qubits=(("r", 0),), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Bool register size rejected
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": True},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 0),), line=1, col=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
    ]
    for prog, expected_code in cases:
        with pytest.raises(FrontendError) as exc_info:
            lower_qasm2_to_pbc(prog, circuit_name="direct_api_neg", num_components=1)
        assert exc_info.value.code == expected_code


def test_gap_a_direct_compile_pbc_to_ltc_validation() -> None:
    hw = load_hardware_map_file(HW_MAP_PATH)
    cases: list[tuple[PbcCircuit, str]] = [
        # len(qubit_components) != num_qubits
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="comp_len_bad",
                num_qubits=2,
                num_cbits=0,
                qubit_components=(0,),
                ops=(PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="pauli_deferred"),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Out-of-range op.qubit
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="oob_qubit",
                num_qubits=1,
                num_cbits=0,
                qubit_components=(0,),
                ops=(PbcPatchRotateOp(op="patch_rotate", qubit=1, branch_class="pauli_deferred"),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Out-of-range EpochBarrier.op_index
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="oob_barrier",
                num_qubits=1,
                num_cbits=0,
                qubit_components=(0,),
                ops=(PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="pauli_deferred"),),
                epoch_barriers=(EpochBarrier(op_index=5, component_id=0, epoch_id=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Undeclared EpochBarrier.component_id
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="bad_barrier_comp",
                num_qubits=1,
                num_cbits=0,
                qubit_components=(0,),
                ops=(PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="pauli_deferred"),),
                epoch_barriers=(EpochBarrier(op_index=0, component_id=9, epoch_id=1),),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # cond_source="cbit" with cbit >= num_cbits
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="oob_cbit",
                num_qubits=1,
                num_cbits=1,
                qubit_components=(0,),
                ops=(
                    PbcCondCliffordOp(
                        op="cond_clifford",
                        qubit=0,
                        gate="Z",
                        cond_source="cbit",
                        cbit=1,
                        branch_class="hard_barrier",
                    ),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # cond_source="last_t_inject" with stray cbit
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="stray_cbit_direct",
                num_qubits=1,
                num_cbits=1,
                qubit_components=(0,),
                ops=(
                    PbcTInjectOp(op="t_inject", qubit=0, branch_class="hard_barrier"),
                    PbcCondCliffordOp(
                        op="cond_clifford",
                        qubit=0,
                        gate="S",
                        cond_source="last_t_inject",
                        cbit=0,
                        branch_class="hard_barrier",
                    ),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # remote_seam_merge with control_qubit == target_qubit
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="self_seam",
                num_qubits=2,
                num_cbits=0,
                qubit_components=(0, 1),
                ops=(
                    PbcRemoteSeamMergeOp(
                        op="remote_seam_merge",
                        control_qubit=0,
                        target_qubit=0,
                        branch_class="hard_barrier",
                    ),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # clifford_sinkable missing max_sink_cyc
        (
            PbcCircuit(
                schema_version="pbc_circuit_v1",
                circuit_name="missing_sink",
                num_qubits=1,
                num_cbits=0,
                qubit_components=(0,),
                ops=(
                    PbcPatchRotateOp(op="patch_rotate", qubit=0, branch_class="clifford_sinkable"),
                ),
            ),
            "FRONTEND_SCHEMA_ERROR",
        ),
    ]
    for circuit, expected_code in cases:
        with pytest.raises(FrontendError) as exc_info:
            compile_pbc_to_ltc(circuit, hw)
        assert exc_info.value.code == expected_code


def test_gap_b_validate_hardware_map_schema_rejects_seam_d_mismatch() -> None:
    bad_hw = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    bad_hw["seam_d"] = 5
    diags = validate_hardware_map_schema(bad_hw)
    assert len(diags) == 1
    assert diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED
    assert diags[0].location == "hardware_map.seam_d"
    assert "must equal target_distance" in diags[0].message


@pytest.mark.parametrize(
    ("target_d", "seam_d", "expect_locs", "expect_mismatch"),
    [
        (7.0, 5, {"hardware_map.target_distance", "hardware_map.seam_d"}, True),
        (7, 7.0, {"hardware_map.seam_d"}, False),
        (7, 5.0, {"hardware_map.seam_d"}, True),
        (7.0, 7, {"hardware_map.target_distance"}, False),
        (7.0, 7.0, {"hardware_map.target_distance", "hardware_map.seam_d"}, False),
    ],
)
def test_residual_risk1_validate_hardware_map_schema_rejects_integral_floats(
    target_d: int | float,
    seam_d: int | float,
    expect_locs: set[str],
    expect_mismatch: bool,
) -> None:
    bad_hw = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    bad_hw["target_distance"] = target_d
    bad_hw["seam_d"] = seam_d
    diags = validate_hardware_map_schema(bad_hw)
    assert diags
    assert all(d.code == ErrorCode.SCHEMA_VALIDATION_FAILED for d in diags)
    assert {d.location for d in diags} == expect_locs
    assert any("must be an integer, not float" in d.message for d in diags)
    has_mismatch = any("must equal target_distance" in d.message for d in diags)
    assert has_mismatch is expect_mismatch


def test_residual_risk2_direct_qasm_program_version_includes_and_reg_decl_consistency() -> None:
    cases: list[tuple[QasmProgram, str]] = [
        # Unsupported version
        (
            QasmProgram(
                version="3.0",
                includes=(),
                qregs={"q": 1},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 0),), line=1, col=1),),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        # Unsupported include
        (
            QasmProgram(
                version="2.0",
                includes=("custom.inc",),
                qregs={"q": 1},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 0),), line=1, col=1),),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        # Valid include alongside unsupported include
        (
            QasmProgram(
                version="2.0",
                includes=("qelib1.inc", "extra.inc"),
                qregs={"q": 1},
                cregs={},
                statements=(QasmGateStmt(gate="h", qubits=(("q", 0),), line=1, col=1),),
            ),
            "FRONTEND_UNSUPPORTED_QASM",
        ),
        # QasmRegDecl size mismatch with program.qregs
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 1},
                cregs={},
                statements=(
                    QasmRegDecl(kind="qreg", name="q", size=2, line=1, col=1),
                    QasmGateStmt(gate="h", qubits=(("q", 0),), line=2, col=1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # QasmRegDecl absent from program.qregs
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 1},
                cregs={},
                statements=(
                    QasmRegDecl(kind="qreg", name="ghost", size=1, line=1, col=1),
                    QasmGateStmt(gate="h", qubits=(("q", 0),), line=2, col=1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # QasmRegDecl kind mismatch (creg decl for qreg name)
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 1},
                cregs={},
                statements=(
                    QasmRegDecl(kind="creg", name="q", size=1, line=1, col=1),
                    QasmGateStmt(gate="h", qubits=(("q", 0),), line=2, col=1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
        # Duplicate QasmRegDecl statement
        (
            QasmProgram(
                version="2.0",
                includes=(),
                qregs={"q": 1},
                cregs={},
                statements=(
                    QasmRegDecl(kind="qreg", name="q", size=1, line=1, col=1),
                    QasmRegDecl(kind="qreg", name="q", size=1, line=2, col=1),
                    QasmGateStmt(gate="h", qubits=(("q", 0),), line=3, col=1),
                ),
            ),
            "FRONTEND_VALIDATION_ERROR",
        ),
    ]
    for prog, expected_code in cases:
        with pytest.raises(FrontendError) as exc_info:
            lower_qasm2_to_pbc(prog, circuit_name="direct_risk2_neg", num_components=1)
        assert exc_info.value.code == expected_code

    # Consistent QasmRegDecl + version="2.0" + includes=("qelib1.inc",) succeeds.
    valid_prog = QasmProgram(
        version="2.0",
        includes=("qelib1.inc",),
        qregs={"q": 1},
        cregs={"c": 1},
        statements=(
            QasmRegDecl(kind="qreg", name="q", size=1, line=1, col=1),
            QasmRegDecl(kind="creg", name="c", size=1, line=2, col=1),
            QasmGateStmt(gate="h", qubits=(("q", 0),), line=3, col=1),
        ),
    )
    pbc, pbc_dict = lower_qasm2_to_pbc(valid_prog, circuit_name="direct_risk2_ok", num_components=1)
    assert validate_pbc_circuit_schema(cast(dict[str, object], pbc_dict)) == ()
    assert pbc.circuit_name == "direct_risk2_ok"


@pytest.mark.parametrize(
    ("target_d", "seam_d"),
    [
        (10**400, 7),
        (7, 10**400),
        (10**400, 10**400),
        (-(10**400), 7),
        (10**400, 7.0),
    ],
)
def test_huge_int_distances_do_not_overflow_schema_validator(
    target_d: int | float,
    seam_d: int | float,
) -> None:
    bad_hw = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    bad_hw["target_distance"] = target_d
    bad_hw["seam_d"] = seam_d
    diags = validate_hardware_map_schema(bad_hw)
    assert diags
    assert all(d.code == ErrorCode.SCHEMA_VALIDATION_FAILED for d in diags)


@pytest.mark.parametrize("field_name", ["target_distance", "seam_d"])
def test_huge_401_digit_int_distances_fail_closed_in_loader_and_cli(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    field_name: str,
) -> None:
    bad_hw = cast(dict[str, Any], copy.deepcopy(_load_json(HW_MAP_PATH)))
    bad_hw[field_name] = 10**400  # 401-digit integer, valid JSON under Python's 4300-digit limit
    hw_path = tmp_path / f"huge_{field_name}.json"
    hw_path.write_text(json.dumps(bad_hw), encoding="utf-8", newline="\n")

    with pytest.raises(FrontendError) as exc_info:
        load_hardware_map_file(hw_path)
    assert exc_info.value.code == "FRONTEND_SCHEMA_ERROR"

    out_dir = tmp_path / f"out_{field_name}"
    _ = capsys.readouterr()
    rc = qt_ltc_main(
        [
            "compile",
            "--qasm",
            str(BENCH_DIR / "qft_3q.qasm"),
            "--hw-map",
            str(hw_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 2
    assert json.loads(capsys.readouterr().out)["diagnostics"][0]["code"] == (
        "FRONTEND_SCHEMA_ERROR"
    )
    assert not out_dir.exists()
