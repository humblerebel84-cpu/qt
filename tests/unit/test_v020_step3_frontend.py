from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.cli.main import main as qt_ltc_main
from qt_ltc.cli.stress_trace import load_stress_trace_file
from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.frontend import (
    FrontendError,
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
    expected_files = {"__init__.py", "loaders.py", "lowering.py", "qasm2.py", "types.py"}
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
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if py_file.name == "qasm2.py":
                        assert top != "re", "qasm2.py must not import regex module 're'"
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
                if py_file.name == "qasm2.py":
                    assert top != "re", "qasm2.py must not import from regex module 're'"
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
    assert manifest["declared_components"] == golden["declared_components"]
    assert manifest["op_counts"] == golden["op_counts"]
    assert manifest["required_pool"] == golden["required_pool"]
    assert manifest["planned_total_latency_cyc"] == golden["planned_total_latency_cyc"]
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
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )
    assert not out_bad_q.exists()

    # 5. Schema-invalid PBC JSON fails closed with SCHEMA_VALIDATION_FAILED and zero output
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
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.SCHEMA_VALIDATION_FAILED.value
    )
    assert not out_bad_p.exists()

    # 6. Deeply nested JSON fails closed with exit 2 and zero output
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
    assert not out_deep.exists()
