from __future__ import annotations

import copy
import json
import math
from pathlib import Path
from typing import Any

import jcs
import pytest
from jsonschema import Draft202012Validator, ValidationError
from llvmlite import binding as llvm_binding

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "schemas"
VALID_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"

GOLDEN_PROFILE_HASH = "sha256:9f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e19f84c2e1"
GOLDEN_WITNESS_HASH = "sha256:b65634f8ebc0e38eb5fe59620b10bc7188ad06a9b30bdee6703d5643b0df2f12"


def _load_json(path: Path) -> dict[str, Any]:
    loaded: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise TypeError(f"Expected top-level JSON object in {path}")
    return loaded


def _golden_qir_projection() -> dict[str, Any]:
    return {
        "projection_version": "qir_ltc_projection_jcs_v1",
        "module_metadata": {
            "version": "1.0",
            "profile": [GOLDEN_PROFILE_HASH, 9, 1000, 1220, 4100, 32],
            "admitted": [
                GOLDEN_PROFILE_HASH,
                9,
                400,
                14,
                9,
                9,
                100000000,
                2,
                0.0064,
                0.0036,
                "lut_sc_grid_2d_d9",
                "",
            ],
            "policy": [
                "oldest_direct",
                "full_seam_batch",
                "async_below_watermark",
                200,
                0.94,
                0.962,
                0.85,
                25000.0,
                "depolarizing_0.25",
                250.0,
            ],
            "stall": ["timeout", 900, 0.001, None, "builtin.timeout_v1", "link_0"],
            "envelope": [
                3,
                1,
                2,
                ["ancilla", "coupler", "data"],
                "relocate_clean",
                "bulk_edge_corner",
            ],
            "template_lut": [
                {
                    "id": 0,
                    "kind": "clean",
                    "d_eff": 9,
                    "w_cut": 18,
                    "p_cyc": 1.2e-09,
                    "d_eps_drop": 4.0e-06,
                    "t_dec_ns": 6566,
                },
                {
                    "id": 1,
                    "kind": "bulk_1_data",
                    "d_eff": 8,
                    "w_cut": 20,
                    "p_cyc": 3.8e-09,
                    "d_eps_drop": 1.1e-05,
                    "t_dec_ns": 7120,
                },
                {
                    "id": 2,
                    "kind": "edge_1_coupl",
                    "d_eff": 7,
                    "w_cut": 22,
                    "p_cyc": 1.2e-08,
                    "d_eps_drop": 3.4e-05,
                    "t_dec_ns": 7890,
                },
            ],
        },
        "functions": [
            {
                "name": "distributed_t_gadget_tail",
                "params": ["ptr", "ptr", "ptr", "ptr"],
                "blocks": [
                    {
                        "id": 0,
                        "ops": [
                            {
                                "op": "call",
                                "args": ["%1", "const:i32:2", "const:i32:9"],
                                "attrs": {
                                    "callee": "__quantum__ltc__code_convert",
                                    "ret_ty": "void",
                                },
                                "res": None,
                                "ltc": {
                                    "branch": ["pauli_deferred"],
                                    "cyc": 9,
                                    "suffix": 7.529e-05,
                                    "comp": 0,
                                },
                            },
                            {
                                "op": "call",
                                "args": ["%1"],
                                "attrs": {
                                    "callee": "__quantum__ltc__patch_rotate",
                                    "ret_ty": "void",
                                },
                                "res": None,
                                "ltc": {
                                    "branch": ["pauli_deferred"],
                                    "cyc": 27,
                                    "suffix": 7.218e-05,
                                    "comp": 0,
                                },
                            },
                            {
                                "op": "call",
                                "args": ["%0", "%1", "%3", "const:i32:9"],
                                "attrs": {
                                    "callee": "__quantum__ltc__remote_seam_merge",
                                    "ret_ty": "void",
                                },
                                "res": None,
                                "ltc": {
                                    "branch": ["hard_barrier"],
                                    "cyc": 9,
                                    "suffix": 6.684e-05,
                                    "comp": 0,
                                },
                            },
                            {
                                "op": "call",
                                "args": ["%0", "%2"],
                                "attrs": {
                                    "callee": "__quantum__ltc__t_inject",
                                    "ret_ty": "i1",
                                },
                                "res": "%4",
                                "ltc": {
                                    "branch": ["hard_barrier"],
                                    "cyc": 18,
                                    "suffix": 1.513e-05,
                                    "comp": 0,
                                },
                            },
                            {
                                "op": "call",
                                "args": ["%0", "%4"],
                                "attrs": {
                                    "callee": "__quantum__ltc__cond_s",
                                    "ret_ty": "void",
                                },
                                "res": None,
                                "ltc": {
                                    "branch": ["clifford_sinkable", 9],
                                    "cyc": 9,
                                    "suffix": 1.71e-06,
                                    "comp": 0,
                                },
                            },
                            {
                                "op": "ret",
                                "args": ["%0"],
                                "attrs": None,
                                "res": None,
                                "ltc": None,
                            },
                        ],
                    }
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    "schema_name",
    [
        "profile_fingerprint.schema.json",
        "witness_bundle.schema.json",
        "qir_projection.schema.json",
        "template_lut.schema.json",
    ],
)
def test_schemas_are_valid_draft_2020_12(schema_name: str) -> None:
    schema = _load_json(SCHEMAS_DIR / schema_name)
    Draft202012Validator.check_schema(schema)


def test_profile_fixture_matches_schema_and_skytale_vectors() -> None:
    schema = _load_json(SCHEMAS_DIR / "profile_fingerprint.schema.json")
    profile = _load_json(VALID_FIXTURES_DIR / "profile_sc_grid_2d_d9.json")

    Draft202012Validator(schema).validate(profile)

    assert profile["profile_hash"] == GOLDEN_PROFILE_HASH
    assert profile["d"] == 9
    assert profile["tau_se_ns"] == 1000
    assert profile["t_io_ns"] == 1220
    assert profile["t_dec0_ns"] == 4100
    assert profile["D_hw_max_cyc"] == 32
    assert profile["t_dec_table"] == [
        [3, 6, 1672],
        [5, 10, 2602],
        [7, 14, 4652],
        [9, 18, 6566],
    ]


def test_witness_fixture_matches_schema_and_golden_arithmetic() -> None:
    schema = _load_json(SCHEMAS_DIR / "witness_bundle.schema.json")
    witness = _load_json(VALID_FIXTURES_DIR / "distributed_t_gadget_tail.witness.json")

    Draft202012Validator(schema).validate(witness)

    # RFC 8785 JCS canonicalization must succeed (verifies all integers are I-JSON safe).
    canonical_bytes: bytes = jcs.canonicalize(witness)
    assert len(canonical_bytes) > 0

    selected = witness["selected"]
    arith = selected["arithmetic"]
    stall = selected["stall_verdict"]

    assert witness["witness_hash"] == GOLDEN_WITNESS_HASH
    assert selected["resid_tmpl_id"] == 1
    assert selected["profile_hash"] == GOLDEN_PROFILE_HASH
    assert selected["admitted_d"] == 9
    assert selected["admitted_pool"] == 400
    assert selected["D_buf_cyc"] == 14
    assert selected["H_max_cyc"] == 9
    assert selected["spec_cap_cyc"] == min(selected["D_buf_cyc"], selected["H_max_cyc"])
    assert selected["T_prog_cyc"] == 100_000_000
    assert selected["M_max"] == 2

    # V5 budget conservation against literal golden numbers (Table 1.4).
    assert arith["eps_max"] == 0.01
    assert arith["eps_wc"] == 0.0064
    assert arith["eps_slack"] == 0.0036
    assert abs((arith["eps_wc"] + arith["eps_slack"]) - arith["eps_max"]) <= 1e-12
    assert (
        abs(
            (
                arith["program_eps_suffix_entry"]
                + arith["eps_fault_events"]
                + arith["eps_tail_overflow"]
            )
            - arith["eps_wc"]
        )
        <= 1e-15
    )

    # V9 deterministic timeout wait-hazard check (Table 1.4).
    assert stall["K_merges"] == 4
    assert stall["W_max_cyc"] == 900
    assert stall["r_cyc_resid_wc"] == 1.9e-07
    assert math.isclose(stall["wait_hazard_det"], 0.000684, rel_tol=0.0, abs_tol=1e-15)
    assert stall["wait_hazard_det"] <= arith["eps_slack"]
    assert stall["pr_any_timeout"] <= stall["gamma_timeout"]


def test_qir_projection_schema_accepts_golden_and_rejects_prohibited() -> None:
    schema = _load_json(SCHEMAS_DIR / "qir_projection.schema.json")
    validator = Draft202012Validator(schema)
    projection = _golden_qir_projection()

    validator.validate(projection)
    canonical_bytes: bytes = jcs.canonicalize(projection)
    assert len(canonical_bytes) > 0

    # Slot [11] must be blank "" prior to hashing.
    bad_stamped = copy.deepcopy(projection)
    bad_stamped["module_metadata"]["admitted"][11] = GOLDEN_WITNESS_HASH
    with pytest.raises(ValidationError):
        validator.validate(bad_stamped)

    # frem is excluded from the float ALU allowlist.
    bad_frem = copy.deepcopy(projection)
    bad_frem["functions"][0]["blocks"][0]["ops"].insert(
        0,
        {
            "op": "frem",
            "args": ["const:f64:0x3ff0000000000000", "const:f64:0x3ff0000000000000"],
            "attrs": {"ty": "f64"},
            "res": "%99",
            "ltc": None,
        },
    )
    with pytest.raises(ValidationError):
        validator.validate(bad_frem)

    # undef constants are prohibited.
    bad_undef = copy.deepcopy(projection)
    bad_undef["functions"][0]["blocks"][0]["ops"][0]["args"][1] = "const:i32:undef"
    with pytest.raises(ValidationError):
        validator.validate(bad_undef)

    # Zero p_cyc violates exclusiveMinimum > 0.0 (N1).
    bad_zero_pcyc = copy.deepcopy(projection)
    bad_zero_pcyc["module_metadata"]["template_lut"][1]["p_cyc"] = 0.0
    with pytest.raises(ValidationError):
        validator.validate(bad_zero_pcyc)


def test_golden_ll_fixture_parses_and_verifies_under_llvmlite() -> None:
    ll_path = VALID_FIXTURES_DIR / "distributed_t_gadget_tail.ll"
    ll_text = ll_path.read_text(encoding="utf-8")

    module_ref = llvm_binding.parse_assembly(ll_text)
    module_ref.verify()

    assert GOLDEN_PROFILE_HASH in ll_text
    assert GOLDEN_WITNESS_HASH in ll_text


def test_golden_mlir_fixture_contains_consistent_hashes_and_suffix_chain() -> None:
    mlir_path = VALID_FIXTURES_DIR / "distributed_t_gadget_tail.mlir"
    mlir_text = mlir_path.read_text(encoding="utf-8")

    assert GOLDEN_PROFILE_HASH in mlir_text
    assert GOLDEN_WITNESS_HASH in mlir_text
    for expected_suffix in (
        "eps_suffix = 7.529e-5",
        "eps_suffix = 7.218e-5",
        "eps_suffix = 6.684e-5",
        "eps_suffix = 1.513e-5",
        "eps_suffix = 1.71e-6",
    ):
        assert expected_suffix in mlir_text


def test_template_lut_schema_rejects_at_sigil_and_invalid_symbols() -> None:
    schema = _load_json(SCHEMAS_DIR / "template_lut.schema.json")
    validator = Draft202012Validator(schema)

    valid_payload = {
        "template_lut_sym": "lut_sc_grid_2d_d5",
        "template_lut": [
            {
                "id": 0,
                "kind": "clean",
                "d_eff": 5,
                "w_cut": 10,
                "p_cyc": 1.0e-5,
                "d_eps_drop": 1.0e-4,
                "t_dec_ns": 2602,
            }
        ],
    }
    validator.validate(valid_payload)

    for bad_sym in ("@lut_x_d5", "9bad_start", "bad space", "bad-dash"):
        bad_payload = copy.deepcopy(valid_payload)
        bad_payload["template_lut_sym"] = bad_sym
        with pytest.raises(ValidationError):
            validator.validate(bad_payload)
