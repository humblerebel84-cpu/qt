from __future__ import annotations

import json
import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.cli.main import main as qt_ltc_main
from qt_ltc.cli.qir_canonical import main as qir_canonical_main
from qt_ltc.cli.stress_trace import load_stress_trace_file, parse_stress_trace_mapping
from qt_ltc.core.errors import ErrorCode
from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.mlir_printer import canonicalize_mlir
from qt_ltc.sim.types import (
    BufferTickEvent,
    CommitSeamEvent,
    DefectEvent,
    EpochCommitEvent,
    EpochRequestEvent,
    HeadroomExhaustedEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    ResetCompleteEvent,
    Tier1DiscardEvent,
    VerdictLateEvent,
    VerdictOntimeEvent,
    WaitTimeoutEvent,
)
from qt_ltc.verifier import (
    validate_sim_audit_log_schema,
    validate_stress_trace_schema,
    verify_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "schemas"
FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "step2_multicomp"
SIM_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "sim"

RAW_MLIR_PATH = FIXTURE_DIR / "multicomp_five_op_prefill_raw.mlir"
CATALOG_PATH = FIXTURE_DIR / "admission_catalog.json"
BUDGET_PATH = FIXTURE_DIR / "admission_budget.json"
POLICY_PATH = FIXTURE_DIR / "admission_policy.json"
STALL_PATH = FIXTURE_DIR / "admission_stall_prefill.json"
GOLDEN_PATH = FIXTURE_DIR / "golden_expected.json"


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _admit_step2_bundle(out_dir: Path) -> tuple[Path, Path, Path, Path]:
    raw_mod = parse_mlir(RAW_MLIR_PATH.read_text(encoding="utf-8"))
    canon_mlir = canonicalize_mlir(raw_mod, blank_witness_hash=True)
    circuit_path = out_dir.parent / "input_canon.mlir"
    circuit_path.write_text(canon_mlir, encoding="utf-8", newline="\n")
    rc = qt_ltc_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(CATALOG_PATH),
            "--budget",
            str(BUDGET_PATH),
            "--policy",
            str(POLICY_PATH),
            "--stall",
            str(STALL_PATH),
            "--out-dir",
            str(out_dir),
            "--artifact-scope",
            "mlir_and_qir",
        ]
    )
    assert rc == 0
    return (
        out_dir / "input_canon.mlir",
        out_dir / "input_canon.witness.json",
        out_dir / "input_canon.ll",
        out_dir / "input_canon.bc",
    )


def test_stress_trace_schema_is_valid_draft_2020_12() -> None:
    schema = _load_json(SCHEMAS_DIR / "sim_stress_trace.schema.json")
    Draft202012Validator.check_schema(schema)


def test_stress_trace_roundtrips_all_14_sim_events_and_defaults() -> None:
    payload = cast(dict[str, object], _load_json(FIXTURE_DIR / "trace_all_14_schema_sample.json"))
    assert validate_stress_trace_schema(payload) == ()

    events = load_stress_trace_file(FIXTURE_DIR / "trace_all_14_schema_sample.json")
    assert events == (
        VerdictOntimeEvent(cycle=1, component_id=0, delta=(1, 0), w=2),
        VerdictLateEvent(cycle=2, component_id=1, delta=(2, 1), w=4),
        DefectEvent(
            cycle=3,
            component_id=0,
            delta_new=(1,),
            fault_class="ancilla",
            cluster_size=1,
            slot_phase="ISOLATED",
            slot_id=7,
            confined_to_ancilla=True,
            separable=True,
        ),
        HeadroomExhaustedEvent(cycle=4, component_id=1),
        EpochRequestEvent(
            cycle=5,
            component_id=0,
            epoch_id=10,
            open_windows=(
                OpenWindow(window_id=1, issued_depth=2, delta=(1,), w=3, d_eps_drop=1e-05),
            ),
        ),
        EpochCommitEvent(
            cycle=9,
            component_id=0,
            epoch_id=10,
            tier2_debit=2e-05,
            timed_out_windows=(
                OpenWindow(window_id=1, issued_depth=2, delta=(1,), w=3, d_eps_drop=1e-05),
            ),
        ),
        ProfileMismatchEvent(
            cycle=10,
            component_id=1,
            faster=False,
            new_profile_hash="sha256:0000000000000000000000000000000000000000000000000000000000000001",
            new_D_buf_cyc=16,
            oldest_open_window_depth=2,
            latency_regressed=False,
        ),
        WaitTimeoutEvent(cycle=11, component_id=1, reason="link_stall", confined=True),
        RerouteCompleteEvent(cycle=12, component_id=0),
        ResetCompleteEvent(cycle=13, component_id=1),
        Tier1DiscardEvent(cycle=14, component_id=0, slot_id=7, phase="MERGE_COMMITTED"),
        CommitSeamEvent(cycle=15, seam_d=9, component_id=1),
        HeraldEvent(cycle=16, f0=0.94, slot_id=7),
        BufferTickEvent(cycle=17),
    )

    omitted_defaults_payload: dict[str, object] = {
        "schema_version": "ltc_stress_trace_v1",
        "events": [
            {
                "event_type": "DefectEvent",
                "cycle": 0,
                "component_id": 0,
                "delta_new": [1],
                "fault_class": "data",
            },
            {
                "event_type": "DefectEvent",
                "cycle": 1,
                "component_id": 0,
                "delta_new": [],
                "fault_class": "coupler",
                "slot_phase": None,
                "slot_id": None,
            },
            {
                "event_type": "EpochRequestEvent",
                "cycle": 2,
                "component_id": 0,
                "open_windows": [],
            },
            {
                "event_type": "EpochCommitEvent",
                "cycle": 3,
                "component_id": 0,
                "tier2_debit": 0.0,
                "timed_out_windows": [],
            },
            {
                "event_type": "ProfileMismatchEvent",
                "cycle": 4,
                "component_id": 0,
                "faster": True,
                "new_profile_hash": "sha256:" + "a" * 64,
                "new_D_buf_cyc": 10,
            },
            {"event_type": "CommitSeamEvent", "cycle": 5, "seam_d": 3},
            {"event_type": "HeraldEvent", "cycle": 6, "f0": 0.9},
        ],
    }
    assert validate_stress_trace_schema(omitted_defaults_payload) == ()
    default_events = parse_stress_trace_mapping(omitted_defaults_payload)
    assert default_events == (
        DefectEvent(cycle=0, component_id=0, delta_new=(1,), fault_class="data"),
        DefectEvent(
            cycle=1,
            component_id=0,
            delta_new=(),
            fault_class="coupler",
            slot_phase=None,
            slot_id=None,
        ),
        EpochRequestEvent(cycle=2, component_id=0, epoch_id=0, open_windows=()),
        EpochCommitEvent(
            cycle=3, component_id=0, epoch_id=0, tier2_debit=0.0, timed_out_windows=()
        ),
        ProfileMismatchEvent(
            cycle=4,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:" + "a" * 64,
            new_D_buf_cyc=10,
            oldest_open_window_depth=0,
            latency_regressed=False,
        ),
        CommitSeamEvent(cycle=5, seam_d=3, component_id=0),
        HeraldEvent(cycle=6, f0=0.9, slot_id=None),
    )


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"schema_version": "ltc_stress_trace_v1", "events": [], "extra": 1},
        {"schema_version": "wrong_v0", "events": []},
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [{"event_type": "BogusEvent", "cycle": 0}],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [{"event_type": "HeadroomExhaustedEvent", "cycle": True, "component_id": 0}],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [{"event_type": "HeadroomExhaustedEvent", "cycle": 0, "component_id": False}],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "EpochRequestEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "open_windows": [
                        {
                            "window_id": True,
                            "issued_depth": 0,
                            "delta": [],
                            "w": 0,
                            "d_eps_drop": 0.0,
                        }
                    ],
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "VerdictOntimeEvent",
                    "cycle": -1,
                    "component_id": 0,
                    "delta": [],
                    "w": 0,
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "VerdictLateEvent",
                    "cycle": 0,
                    "component_id": -1,
                    "delta": [],
                    "w": 0,
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {"event_type": "CommitSeamEvent", "cycle": 0, "seam_d": 0, "component_id": 0}
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "ProfileMismatchEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "faster": False,
                    "new_profile_hash": "h",
                    "new_D_buf_cyc": 0,
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "DefectEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "delta_new": [],
                    "fault_class": "data",
                    "cluster_size": 0,
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [{"event_type": "HeraldEvent", "cycle": 0, "f0": 0.9, "component_id": 0}],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [{"event_type": "BufferTickEvent", "cycle": 0, "component_id": 0}],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "DefectEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "delta_new": [],
                    "fault_class": "leak",
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "Tier1DiscardEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "slot_id": 0,
                    "phase": "UNKNOWN",
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "DefectEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "delta_new": [],
                    "fault_class": "data",
                    "slot_phase": "BAD",
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "EpochCommitEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "tier2_debit": -1e-6,
                    "timed_out_windows": [],
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "EpochRequestEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "open_windows": [
                        {"window_id": 0, "issued_depth": 0, "delta": [], "w": 0, "d_eps_drop": -0.1}
                    ],
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [{"event_type": "HeraldEvent", "cycle": 0, "f0": -0.5}],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "WaitTimeoutEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "reason": "",
                    "confined": True,
                }
            ],
        },
        {
            "schema_version": "ltc_stress_trace_v1",
            "events": [
                {
                    "event_type": "ProfileMismatchEvent",
                    "cycle": 0,
                    "component_id": 0,
                    "faster": True,
                    "new_profile_hash": "",
                    "new_D_buf_cyc": 1,
                }
            ],
        },
    ],
)
def test_stress_trace_negative_mutations_fail_schema_and_parser(
    bad_payload: dict[str, object],
) -> None:
    diags = validate_stress_trace_schema(bad_payload)
    assert len(diags) == 1
    assert diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED
    with pytest.raises(ValueError):
        parse_stress_trace_mapping(bad_payload)


@pytest.mark.parametrize("bad_literal", ["NaN", "Infinity", "-Infinity"])
def test_stress_trace_loader_rejects_nonfinite_json_constants(
    tmp_path: Path,
    bad_literal: str,
) -> None:
    trace_path = tmp_path / "nonfinite.json"
    trace_path.write_text(
        '{"schema_version": "ltc_stress_trace_v1", "events": '
        f'[{{"event_type": "HeraldEvent", "cycle": 0, "f0": {bad_literal}}}]}}\n',
        encoding="utf-8",
        newline="\n",
    )
    with pytest.raises(ValueError, match="Non-finite JSON constant"):
        load_stress_trace_file(trace_path)


def test_end_to_end_raw_admit_verify_qir_canonical_and_sim_matches_frozen_golden(
    tmp_path: Path,
) -> None:
    golden = cast(dict[str, Any], _load_json(GOLDEN_PATH))
    mlir_path, wit_path, ll_path, bc_path = _admit_step2_bundle(tmp_path / "admit_out")

    assert sha256_bytes(mlir_path.read_bytes()) == golden["admitted_mlir_sha256"]
    assert sha256_bytes(wit_path.read_bytes()) == golden["admitted_witness_file_sha256"]

    wit_data = cast(dict[str, Any], _load_json(wit_path))
    assert wit_data["witness_hash"] == golden["witness_hash"]
    assert wit_data["verified_ir_hash"] == golden["verified_ir_hash"]
    assert wit_data["verified_qir_hash"] == golden["verified_qir_hash"]
    assert wit_data["selected"]["admitted_d"] == golden["selected_d"]
    assert wit_data["selected"]["admitted_pool"] == golden["selected_pool"]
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

    for qir_artifact in (ll_path, bc_path):
        assert (
            qt_ltc_main(
                [
                    "verify",
                    "--ir",
                    str(mlir_path),
                    "--witness",
                    str(wit_path),
                    "--qir",
                    str(qir_artifact),
                ]
            )
            == 0
        )

    ll_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.qir_canonical",
            "--in",
            str(ll_path),
            "--strip-witness-hash",
            "--hash-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    bc_res = subprocess.run(
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.qir_canonical",
            "--in",
            str(bc_path),
            "--strip-witness-hash",
            "--hash-only",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ll_res.stdout.strip() == golden["qir_canonical_ll_hash"]
    assert bc_res.stdout.strip() == golden["qir_canonical_bc_hash"]
    assert golden["qir_canonical_ll_hash"] == golden["verified_qir_hash"]
    assert qir_canonical_main(["--in", str(ll_path), "--strip-witness-hash", "--hash-only"]) == 0

    trace_cases: list[tuple[str, str, list[str]]] = [
        ("trace_nominal_empty", "trace_nominal_empty.json", []),
        ("trace_epoch_fenced_drain", "trace_epoch_fenced_drain.json", []),
        ("trace_module_fatal_headroom", "trace_module_fatal_headroom.json", []),
        ("trace_module_fatal_defect", "trace_module_fatal_defect.json", []),
        ("trace_truncated_max_cycles", "trace_nominal_empty.json", ["--max-cycles", "20"]),
    ]
    for case_name, trace_file, extra_args in trace_cases:
        audit_out = tmp_path / f"{case_name}.audit.json"
        rc = qt_ltc_main(
            [
                "sim",
                "--ir",
                str(mlir_path),
                "--witness",
                str(wit_path),
                "--stress-events",
                str(FIXTURE_DIR / trace_file),
                "--out",
                str(audit_out),
                *extra_args,
            ]
        )
        expected = golden["traces"][case_name]
        assert rc == expected["exit_code"]
        audit = cast(dict[str, JsonValue], _load_json(audit_out))
        assert validate_sim_audit_log_schema(audit) is None
        assert audit["verdict"] == expected["verdict"]
        assert audit["total_cycles"] == expected["total_cycles"]
        assert math.isclose(
            cast(float, audit["eps_remaining_final"]),
            expected["eps_remaining_final"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        summary = cast(dict[str, Any], audit["summary"])
        assert math.isclose(
            summary["accumulated_hazards"],
            expected["accumulated_hazards"],
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        assert summary["epochs_committed"] == expected["epochs_committed"]
        got_states = [
            {
                "component_id": s["component_id"],
                "state": s["state"],
                "active_template_id": s["active_template_id"],
                "p_cyc": s["p_cyc"],
            }
            for s in cast(list[dict[str, Any]], audit["final_component_states"])
        ]
        assert got_states == expected["final_component_states"]
        if "truncated" in expected:
            assert audit["truncated"] is expected["truncated"]
            assert audit["horizon_cap_exceeded"] == expected["horizon_cap_exceeded"]
        else:
            assert "truncated" not in audit
            assert "horizon_cap_exceeded" not in audit


def test_step2_end_to_end_pipeline_determinism(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"
    dir_a.mkdir()
    dir_b.mkdir()
    mlir_a, wit_a, ll_a, bc_a = _admit_step2_bundle(dir_a / "admit")
    mlir_b, wit_b, ll_b, bc_b = _admit_step2_bundle(dir_b / "admit")

    assert mlir_a.read_bytes() == mlir_b.read_bytes()
    assert wit_a.read_bytes() == wit_b.read_bytes()
    assert ll_a.read_bytes() == ll_b.read_bytes()
    assert bc_a.read_bytes() == bc_b.read_bytes()

    audit_a = dir_a / "fenced.audit.json"
    audit_b = dir_b / "fenced.audit.json"
    for mlir_p, wit_p, audit_p in ((mlir_a, wit_a, audit_a), (mlir_b, wit_b, audit_b)):
        rc = qt_ltc_main(
            [
                "sim",
                "--ir",
                str(mlir_p),
                "--witness",
                str(wit_p),
                "--stress-events",
                str(FIXTURE_DIR / "trace_epoch_fenced_drain.json"),
                "--out",
                str(audit_p),
            ]
        )
        assert rc == 0
    assert audit_a.read_bytes() == audit_b.read_bytes()


def test_cli_sim_replay_forwards_stress_events_as_base_stress_events(tmp_path: Path) -> None:
    work = tmp_path / "work"
    work.mkdir()
    mlir_path, wit_path, _, _ = _admit_step2_bundle(work / "admit")

    replay_only_out = work / "replay_only.json"
    replay_plus_out = work / "replay_plus_stress.json"

    assert (
        qt_ltc_main(
            [
                "sim",
                "--ir",
                str(mlir_path),
                "--witness",
                str(wit_path),
                "--replay",
                str(SIM_FIXTURE_DIR / "syndrome_weights_sample.jsonl"),
                "--shots",
                "1",
                "--out",
                str(replay_only_out),
            ]
        )
        == 0
    )
    assert (
        qt_ltc_main(
            [
                "sim",
                "--ir",
                str(mlir_path),
                "--witness",
                str(wit_path),
                "--replay",
                str(SIM_FIXTURE_DIR / "syndrome_weights_sample.jsonl"),
                "--shots",
                "1",
                "--stress-events",
                str(FIXTURE_DIR / "trace_module_fatal_defect.json"),
                "--out",
                str(replay_plus_out),
            ]
        )
        == 0
    )
    only_summary = cast(dict[str, Any], _load_json(replay_only_out))
    plus_summary = cast(dict[str, Any], _load_json(replay_plus_out))
    assert only_summary["shots_passed"] == 1
    assert only_summary["shots_aborted"] == 0
    assert plus_summary["shots_passed"] == 0
    assert plus_summary["shots_aborted"] == 1


def test_cli_sim_stress_events_fail_closed_negative_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work = tmp_path / "neg"
    work.mkdir()
    mlir_path, wit_path, _, _ = _admit_step2_bundle(work / "admit")
    _ = capsys.readouterr()

    # 1. Missing --stress-events file
    rc_missing = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(mlir_path),
            "--witness",
            str(wit_path),
            "--stress-events",
            str(work / "does_not_exist.json"),
            "--json",
        ]
    )
    assert rc_missing == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )

    # 2. Malformed JSON
    malformed = work / "malformed.json"
    malformed.write_text("{not valid json", encoding="utf-8", newline="\n")
    rc_bad_json = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(mlir_path),
            "--witness",
            str(wit_path),
            "--stress-events",
            str(malformed),
            "--json",
        ]
    )
    assert rc_bad_json == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )

    # 3. Schema-invalid trace
    schema_bad = work / "schema_bad.json"
    schema_bad.write_text(
        json.dumps(
            {
                "schema_version": "ltc_stress_trace_v1",
                "events": [{"event_type": "UnknownEvent", "cycle": 0}],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rc_schema = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(mlir_path),
            "--witness",
            str(wit_path),
            "--stress-events",
            str(schema_bad),
            "--json",
        ]
    )
    assert rc_schema == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )

    # 4. Undeclared component_id (ADR-018) in both standalone and --replay modes
    undeclared = work / "undeclared_comp.json"
    undeclared.write_text(
        json.dumps(
            {
                "schema_version": "ltc_stress_trace_v1",
                "events": [
                    {"event_type": "HeadroomExhaustedEvent", "cycle": 1, "component_id": 99}
                ],
            }
        ),
        encoding="utf-8",
        newline="\n",
    )
    rc_standalone_undecl = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(mlir_path),
            "--witness",
            str(wit_path),
            "--stress-events",
            str(undeclared),
            "--json",
        ]
    )
    assert rc_standalone_undecl == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )

    rc_replay_undecl = qt_ltc_main(
        [
            "sim",
            "--ir",
            str(mlir_path),
            "--witness",
            str(wit_path),
            "--replay",
            str(SIM_FIXTURE_DIR / "syndrome_weights_sample.jsonl"),
            "--shots",
            "1",
            "--stress-events",
            str(undeclared),
            "--json",
        ]
    )
    assert rc_replay_undecl == 2
    assert (
        json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
        == ErrorCode.CLI_IO_ERROR.value
    )

    # 5. Preserved rejection of replay-only flags without --replay
    for extra in (
        ["--shots", "2"],
        ["--shot-offset", "1"],
        ["--replay-meta", str(SIM_FIXTURE_DIR / "willow_schema_sample.meta.json")],
    ):
        rc_flag = qt_ltc_main(
            [
                "sim",
                "--ir",
                str(mlir_path),
                "--witness",
                str(wit_path),
                "--stress-events",
                str(FIXTURE_DIR / "trace_nominal_empty.json"),
                "--json",
                *extra,
            ]
        )
        assert rc_flag == 2
        assert (
            json.loads(capsys.readouterr().out)["diagnostics"][0]["code"]
            == ErrorCode.CLI_IO_ERROR.value
        )


def test_multicomp_fixture_verifier_and_admission_negative_mutations(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    work = tmp_path / "mut"
    work.mkdir()
    mlir_path, _, _, _ = _admit_step2_bundle(work / "admit")
    admitted_text = mlir_path.read_text(encoding="utf-8")
    admitted_mod = parse_mlir(admitted_text)

    # 1. prefill admitted_pool < K * B(d_s) -> V9_PREFILL_POOL_INSUFFICIENT
    pool_bad = canonicalize_mlir(
        replace(admitted_mod, admitted=replace(admitted_mod.admitted, admitted_pool=300)),
        blank_witness_hash=False,
    )
    assert ErrorCode.V9_PREFILL_POOL_INSUFFICIENT in {
        d.code for d in verify_artifacts(pool_bad).diagnostics
    }

    # 2. T_expire_cyc < last_merge_cyc + seam_d -> V9_PREFILL_TTL_EXCEEDED
    ttl_bad = canonicalize_mlir(
        replace(admitted_mod, policy=replace(admitted_mod.policy, tau_coh_us=100.0)),
        blank_witness_hash=False,
    )
    assert ErrorCode.V9_PREFILL_TTL_EXCEEDED in {
        d.code for d in verify_artifacts(ttl_bad).diagnostics
    }

    # 3. seam batch_size < seam_d * (2 * seam_d - 1) -> V7_SEAM_BATCH_TOO_SMALL
    batch_bad = admitted_text.replace(
        '!ltc.seam_batch<batch_size = 153, d_s = 9, mode = "full_batch">',
        '!ltc.seam_batch<batch_size = 152, d_s = 9, mode = "full_batch">',
    )
    assert batch_bad != admitted_text
    assert ErrorCode.V7_SEAM_BATCH_TOO_SMALL in {
        d.code for d in verify_artifacts(batch_bad).diagnostics
    }

    # 4. k_resid / resid_tmpl_id mismatch -> V2_INVALID_RESID_TMPL
    resid_bad = canonicalize_mlir(
        replace(admitted_mod, resid_tmpl_id=0),
        blank_witness_hash=False,
    )
    assert ErrorCode.V2_INVALID_RESID_TMPL in {
        d.code for d in verify_artifacts(resid_bad).diagnostics
    }

    # 5. invalid cond_clifford gate -> LTC_INVALID_GATE
    gate_bad = admitted_text.replace('gate = "S"', 'gate = "T"', 1)
    assert gate_bad != admitted_text
    assert ErrorCode.LTC_INVALID_GATE in {d.code for d in verify_artifacts(gate_bad).diagnostics}

    # 6. cyclic CFG -> ADMIT_UNBOUNDED_CFG_CYCLE via admission CLI
    raw_text = RAW_MLIR_PATH.read_text(encoding="utf-8")
    cyc_text = raw_text.replace(
        'cf.br ^bb_exit(%q1_tail : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)',
        'cf.br ^bb_then(%q1_tail : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">)',
        1,
    )
    assert cyc_text != raw_text
    cyc_path = work / "cyclic.mlir"
    cyc_path.write_text(cyc_text, encoding="utf-8", newline="\n")
    _ = capsys.readouterr()
    rc_cyc = qt_ltc_main(
        [
            "admit",
            "--circuit",
            str(cyc_path),
            "--catalog",
            str(CATALOG_PATH),
            "--budget",
            str(BUDGET_PATH),
            "--policy",
            str(POLICY_PATH),
            "--stall",
            str(STALL_PATH),
            "--out-dir",
            str(work / "cyc_out"),
            "--json",
        ]
    )
    assert rc_cyc == 1
    cyc_payload = json.loads(capsys.readouterr().out)
    assert ErrorCode.ADMIT_NO_FEASIBLE_CANDIDATE.value in {
        d["code"] for d in cyc_payload["diagnostics"]
    }
    cyc_wit = cast(dict[str, Any], _load_json(Path(cyc_payload["witness"])))
    assert any(
        entry.get("reason") == ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE.value
        for entry in cast(list[dict[str, Any]], cyc_wit["candidates_trace"])
    )

    # 7. eps_max too low -> V5_NEGATIVE_SLACK in verify and V5_BUDGET_EXCEEDED in admit
    budget_bad_mlir = canonicalize_mlir(
        replace(
            admitted_mod,
            budget=replace(admitted_mod.budget, eps_max=1.0e-5),
            admitted=replace(
                admitted_mod.admitted,
                eps_slack=1.0e-5 - admitted_mod.admitted.eps_wc,
            ),
        ),
        blank_witness_hash=False,
    )
    assert ErrorCode.V5_NEGATIVE_SLACK in {
        d.code for d in verify_artifacts(budget_bad_mlir).diagnostics
    }
    bad_budget_json = work / "bad_budget.json"
    bad_budget_data = cast(dict[str, Any], _load_json(BUDGET_PATH))
    bad_budget_data["eps_max"] = 1.0e-5
    bad_budget_json.write_text(json.dumps(bad_budget_data), encoding="utf-8", newline="\n")
    _ = capsys.readouterr()
    rc_v5 = qt_ltc_main(
        [
            "admit",
            "--circuit",
            str(RAW_MLIR_PATH),
            "--catalog",
            str(CATALOG_PATH),
            "--budget",
            str(bad_budget_json),
            "--policy",
            str(POLICY_PATH),
            "--stall",
            str(STALL_PATH),
            "--out-dir",
            str(work / "v5_out"),
            "--json",
        ]
    )
    assert rc_v5 == 1
    v5_payload = json.loads(capsys.readouterr().out)
    v5_wit = cast(dict[str, Any], _load_json(Path(v5_payload["witness"])))
    assert all(
        entry.get("reason") == ErrorCode.V5_BUDGET_EXCEEDED.value
        for entry in cast(list[dict[str, Any]], v5_wit["candidates_trace"])
    )
