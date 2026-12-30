from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.core import (
    CONTRACT_VERSIONS,
    DEFAULT_CONTRACT_VERSION,
    MAX_SAFE_INT,
    V1_CULTIVATION_RNG_PREFIX,
    V2_BRANCH_RNG_PREFIX,
    V2_CULTIVATION_RNG_PREFIX,
    V2_IR_HASH_DOMAIN,
    V2_QIR_HASH_DOMAIN,
    V2_REPLAY_LATENCY_RNG_PREFIX,
    V2_WITNESS_HASH_DOMAIN,
    ErrorCode,
    LtcError,
    check_contract_version_markers,
    compute_v2_verified_ir_hash,
    compute_v2_verified_qir_hash,
    compute_v2_witness_hash,
    compute_witness_hash,
    derive_v2_branch_seed,
    derive_v2_cultivation_seed,
    derive_v2_replay_latency_seed,
    detect_json_version_markers,
    detect_mlir_version_markers,
    detect_qir_version_markers,
    digest_to_u64_be,
    sha256_bytes,
    sha256_jcs,
)
from qt_ltc.core.jcs_hash import JsonValue, canonicalize_jcs
from qt_ltc.sim.simulator import simulate
from qt_ltc.sim.types import SimConfig
from qt_ltc.verifier import (
    validate_hardware_map_v2_schema,
    validate_qir_projection_v2_schema,
    validate_witness_bundle_v2_schema,
    verify_artifacts,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SCHEMAS_DIR = REPO_ROOT / "schemas"
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
SIM_FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures" / "sim"
BENCHMARKS_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
GOLDEN_LL = VALID_DIR / "distributed_t_gadget_tail.ll"

# Pre-Slice 1A baseline SHA-256 digests captured directly from main commit c718ec2 (via git archive).
BASE_C718EC2_VERIFY_LEN = 342
BASE_C718EC2_VERIFY_SHA256 = (
    "sha256:1c0074bbe4bf0851df694250f300cd5bd2836c9d893b96c2029deeee7062566b"
)
BASE_C718EC2_QIR_CANON_LEN = 2058
BASE_C718EC2_QIR_CANON_SHA256 = (
    "sha256:74ec37d3b1cfe393252dc1f55150935278fe4ba1c52b390520b1745e94d568bc"
)
BASE_C718EC2_SIM_LEN = 1414
BASE_C718EC2_SIM_SHA256 = "sha256:553d5faecaf31105f5c2c4b4b9b3a60c6934dfdfc73b99bf89929c05d227565f"
BASE_C718EC2_ADMIT_FILES: dict[str, tuple[int, str]] = {
    "distributed_t_gadget_tail.mlir": (
        5669,
        "sha256:378445c41dee1f1a4fbefeecaa891756c0f4562e0a5592c9e9448048340ba81f",
    ),
    "distributed_t_gadget_tail.witness.json": (
        5681,
        "sha256:8303f677411572eeecea6999ea46a3891dab1f100ad3669a3d103e32eb2805fa",
    ),
}
BASE_C718EC2_COMPILE_FILES: dict[str, tuple[int, str]] = {
    "pbc_five_op.pbc.json": (
        1469,
        "sha256:10d5eaafb093e2269618eed4fa13f541ae57817c64eba70e8f15d2b2602f0704",
    ),
    "pbc_five_op_budget.json": (
        164,
        "sha256:42b1a9ae19c8a7353243a92afec2e15ff94673d13b59d89a95bd9f0a22bd0a2f",
    ),
    "pbc_five_op_catalog.json": (
        1467,
        "sha256:b098bd68f11bf5b5dfe6a68ff2c54de90da83e0f944886c9ea7e880138d9f1a9",
    ),
    "pbc_five_op_manifest.json": (
        761,
        "sha256:da632907a0681dd037f9d0fcdc703cc583a7d0426f733b9b9f3539c1d306da59",
    ),
    "pbc_five_op_policy.json": (
        292,
        "sha256:5b3486dae345d879c41ad00cf8b356cb3981c5854a8d90b4e95b0420dc015b1a",
    ),
    "pbc_five_op_raw.mlir": (
        6507,
        "sha256:36ee350b7e985141cccf7fdb0af745ee1caed0d3bc3667d1de9895637fd17cc8",
    ),
    "pbc_five_op_stall.json": (
        162,
        "sha256:95fffd80daf89ce798f9319c430d36533c809a623fff64bbe92632b2adf19073",
    ),
    "pbc_five_op_stress_trace.json": (
        386,
        "sha256:3c225061c47eb75aefb035dda1386680acd5a4cf4be37a0c7e01652f73825e9d",
    ),
}

V1_SCHEMAS = frozenset(
    {
        "hardware_map.schema.json",
        "pbc_circuit.schema.json",
        "profile_fingerprint.schema.json",
        "qir_projection.schema.json",
        "sim_audit_log.schema.json",
        "sim_stress_trace.schema.json",
        "template_lut.schema.json",
        "witness_bundle.schema.json",
    }
)
V2_SLICE1A_SCHEMAS = frozenset(
    {
        "hardware_map_v2.schema.json",
        "witness_bundle_v2.schema.json",
        "qir_projection_v2.schema.json",
    }
)
DEFERRED_SCHEMAS = frozenset(
    {
        "pbc_circuit_v2.schema.json",
        "sim_stress_trace_v2.schema.json",
        "sim_audit_log_v2.schema.json",
        "study_report_v2.schema.json",
    }
)

ZERO_HASH = "sha256:" + ("0" * 64)
ALT_HASH = "sha256:" + ("a" * 64)
V021_GOLDEN_AUDIT_SHA256 = "sha256:29921aa9177c19f3cb962f8854a0b88069f1c15d8be98a4094c2e50627a99456"
V021_GOLDEN_AUDIT_LEN = 1103


def _valid_hardware_map_v2() -> dict[str, Any]:
    return {
        "schema_version": "hardware_map_v2",
        "provenance": "synthetic",
        "target_distance": 5,
        "seam_d": 5,
        "lqubit_family": "rotated_surface",
        "lqubit_orient": "xz",
        "factory_kind": "magic_t",
        "resid_tmpl_id": 0,
        "num_components": 2,
        "envelope": {
            "k_max": 2,
            "k_resid": 1,
            "c_max": 2,
            "classes": ["data", "ancilla"],
            "reroute_mode": "relocate_clean",
            "template_scope": "bulk_edge_corner",
        },
        "op_costs": {
            "code_convert": {"latency_cyc": 5, "error_cost": 1e-6},
            "patch_rotate": {"latency_cyc": 5, "error_cost": 1e-6},
            "remote_seam_merge": {"latency_cyc": 10, "error_cost": 2e-6},
            "t_inject": {"latency_cyc": 10, "error_cost": 2e-6},
            "cond_clifford": {"latency_cyc": 1, "error_cost": 1e-7},
        },
        "epoch_defaults": {
            "open_window_delta": [0, 1],
            "open_window_w": 3,
            "open_window_d_eps_drop": 1e-4,
            "open_window_depth_cyc": 5,
        },
        "catalog": {
            "5": {
                "profile": {
                    "profile_hash": ZERO_HASH,
                    "machine": "sim_v2",
                    "d": 5,
                    "ctrl_fw": "fw-1.0",
                    "dec_fw": "dec-1.0",
                    "p_phys": 1e-3,
                    "tau_se_ns": 1000,
                    "t_io_ns": 500,
                    "t_dec0_ns": 1000,
                    "D_hw_max_cyc": 32,
                    "lambda_fault_per_cyc": 1e-6,
                    "n_detect_cyc": 3,
                    "t_solve_wc_ns": 5000,
                    "barrier_set": ["t_inject"],
                    "t_dec_table": [[5, 4, 1200]],
                },
                "template_lut_sym": "lut_d5",
                "template_lut": [
                    {
                        "id": 0,
                        "kind": "clean",
                        "d_eff": 5,
                        "w_cut": 4,
                        "p_cyc": 1e-5,
                        "d_eps_drop": 1e-4,
                        "t_dec_ns": 1200,
                    }
                ],
            }
        },
        "budget": {
            "sweep_objective": "min_eps_wc",
            "sweep_candidates": [[5, 16]],
            "components": [
                {
                    "component_id": 0,
                    "active_patches": 1,
                    "eps_max": 0.1,
                    "beta_fault": 1e-6,
                    "alpha_cut": 1e-5,
                    "open_window_reserve": 0.0,
                    "watermark_policy": {"mode": "slack_fraction", "alpha": 0.5},
                    "template_lut_sym": "lut_d5",
                    "sync_gaps": [],
                },
                {
                    "component_id": 1,
                    "active_patches": 2,
                    "eps_max": 0.2,
                    "beta_fault": 1e-6,
                    "alpha_cut": 1e-5,
                    "open_window_reserve": 0.001,
                    "watermark_policy": {"mode": "absolute_margin", "margin_eps": 0.01},
                    "template_lut_sym": "lut_d5",
                    "sync_gaps": [{"start_cyc": 10, "len_cyc": 4}],
                },
            ],
        },
        "policy": {
            "select": "oldest_direct",
            "batch_commit": "full_seam_batch",
            "distill_trigger": "async_below_watermark",
            "watermark_pairs": 4,
            "f0_nominal": 0.99,
            "f_cross": 0.95,
            "f_discard": 0.90,
            "tau_coh_us": 500.0,
            "decay_model": "depolarizing_0.25",
            "link_rate_hz": 1000.0,
        },
        "stall_model": {
            "mode": "prefill",
            "W_max_cyc": None,
            "gamma_timeout": None,
            "gamma_stall": None,
            "plugin_id": "none",
            "contention_group": "default",
        },
    }


def _valid_witness_bundle_v2(
    *,
    verdict: str = "ADMIT",
    artifact_scope: str = "mlir_and_qir",
) -> dict[str, Any]:
    admitted = verdict == "ADMIT"
    qir_hash: str | None = ALT_HASH if (admitted and artifact_scope == "mlir_and_qir") else None
    selected: dict[str, Any] | None = (
        {
            "admitted_d": 5,
            "admitted_pool": 16,
            "profile_hash": ZERO_HASH,
            "D_buf_cyc": 8,
            "H_max_cyc": 4,
            "spec_cap_cyc": 2,
            "T_prog_cyc": 20,
            "K_merges": 1,
            "components": [
                {
                    "component_id": 0,
                    "active_patches": 1,
                    "eps_max": 0.1,
                    "eps_wc": 0.02,
                    "eps_slack": 0.08,
                    "T_prog_cyc": 10,
                    "M_max": 1,
                    "eps_fault_events": 0.005,
                    "eps_tail_overflow": 0.001,
                    "open_window_reserve": 0.0,
                    "R_idle_static": 0.0,
                    "watermark_policy": {"mode": "static_wc_v1_compat"},
                    "template_lut_sym": "lut_d5",
                },
                {
                    "component_id": 1,
                    "active_patches": 2,
                    "eps_max": 0.2,
                    "eps_wc": 0.05,
                    "eps_slack": 0.15,
                    "T_prog_cyc": 14,
                    "M_max": 1,
                    "eps_fault_events": 0.01,
                    "eps_tail_overflow": 0.002,
                    "open_window_reserve": 0.001,
                    "R_idle_static": 0.0004,
                    "watermark_policy": {"mode": "slack_fraction", "alpha": 0.5},
                    "template_lut_sym": "lut_d5",
                },
            ],
            "stall_verdict": {
                "mode": "prefill",
                "K_merges": 1,
                "required_pool": 15,
                "t_expire_cyc": 100,
                "last_merge_end_cyc": 20,
                "passed": True,
            },
        }
        if admitted
        else None
    )
    return {
        "ltc_version": "2.0",
        "verdict": verdict,
        "artifact_scope": artifact_scope,
        "hash_spec": {
            "algorithm": "sha256",
            "witness_canonicalization": "rfc8785_jcs_omit_witness_hash_v2",
            "ir_canonicalization": "mlir_generic_canonical_ssa_v2",
            "qir_canonicalization": "qir_ltc_projection_jcs_v2",
            "blank_witness_hash_literal": "",
        },
        "witness_hash": ZERO_HASH,
        "verified_ir_hash": ZERO_HASH if admitted else None,
        "verified_qir_hash": qir_hash,
        "inputs": {
            "profile_hash": ZERO_HASH if admitted else None,
            "profile_catalog_hash": ZERO_HASH,
            "envelope": {
                "k_max": 2,
                "k_resid": 1,
                "c_max": 2,
                "classes": ["data", "ancilla"],
                "reroute_mode": "relocate_clean",
                "template_scope": "bulk_edge_corner",
            },
            "budget": {
                "sweep_objective": "min_eps_wc",
                "sweep_candidates": [[5, 16]],
            },
            "components": [
                {
                    "component_id": 0,
                    "active_patches": 1,
                    "eps_max": 0.1,
                    "beta_fault": 1e-6,
                    "alpha_cut": 1e-5,
                    "open_window_reserve": 0.0,
                    "watermark_policy": {"mode": "static_wc_v1_compat"},
                    "template_lut_sym": "lut_d5",
                    "sync_gaps": [],
                },
                {
                    "component_id": 1,
                    "active_patches": 2,
                    "eps_max": 0.2,
                    "beta_fault": 1e-6,
                    "alpha_cut": 1e-5,
                    "open_window_reserve": 0.001,
                    "watermark_policy": {"mode": "slack_fraction", "alpha": 0.5},
                    "template_lut_sym": "lut_d5",
                    "sync_gaps": [{"start_cyc": 10, "len_cyc": 4}],
                },
            ],
            "policy": {
                "hash": ZERO_HASH,
                "select": "oldest_direct",
                "batch_commit": "full_seam_batch",
                "distill_trigger": "async_below_watermark",
                "watermark_pairs": 4,
                "f0_nominal": 0.99,
                "f_cross": 0.95,
                "f_discard": 0.90,
                "tau_coh_us": 500.0,
                "decay_model": "depolarizing_0.25",
                "link_rate_hz": 1000.0,
            },
            "stall_model": {
                "mode": "prefill",
                "W_max_cyc": None,
                "gamma_timeout": None,
                "gamma_stall": None,
                "plugin_id": "none",
                "contention_group": "default",
            },
        },
        "passes": [
            {
                "name": "ltc-hazard-verify",
                "dag_hash": ZERO_HASH,
                "component_eps_prog": [
                    {"component_id": 0, "eps_prog": 0.01},
                    {"component_id": 1, "eps_prog": 0.02},
                ],
            }
        ],
        "selected": selected,
        "candidates_trace": [
            {
                "d": 5,
                "pool": 16,
                "stage": "stall",
                "status": "ADMIT_CANDIDATE" if admitted else "REJECT",
            }
        ],
        "selection_rule": "min_eps_wc",
        "selected_objective_value": 0.07 if admitted else None,
    }


def _valid_qir_projection_v2(*, witness_hash_slot: str = "") -> dict[str, Any]:
    return {
        "projection_version": "qir_ltc_projection_jcs_v2",
        "module_metadata": {
            "version": "2.0",
            "profile": [ZERO_HASH, 5, 1000, 500, 1000, 32],
            "admitted_v2": [ZERO_HASH, 5, 16, 8, 4, 2, 20, 1, witness_hash_slot],
            "components": [
                {
                    "component_id": 0,
                    "active_patches": 1,
                    "eps_max": 0.1,
                    "eps_wc": 0.02,
                    "eps_slack": 0.08,
                    "T_prog_cyc": 10,
                    "M_max": 1,
                    "eps_fault_events": 0.005,
                    "eps_tail_overflow": 0.001,
                    "open_window_reserve": 0.0,
                    "R_idle_static": 0.0,
                    "watermark_policy": {"mode": "absolute_margin", "margin_eps": 0.01},
                    "template_lut_sym": "lut_d5",
                }
            ],
            "policy": [
                "oldest_direct",
                "full_seam_batch",
                "async_below_watermark",
                4,
                0.99,
                0.95,
                0.90,
                500.0,
                "depolarizing_0.25",
                1000.0,
            ],
            "stall": ["prefill", None, None, None, "none", "default"],
            "envelope": [2, 1, 2, ["ancilla", "data"], "relocate_clean", "bulk_edge_corner"],
            "template_lut": [
                {
                    "id": 0,
                    "kind": "clean",
                    "d_eff": 5,
                    "w_cut": 4,
                    "p_cyc": 1e-5,
                    "d_eps_drop": 1e-4,
                    "t_dec_ns": 1200,
                }
            ],
        },
        "functions": [
            {
                "name": "main",
                "params": ["ptr"],
                "blocks": [
                    {
                        "id": 0,
                        "ops": [
                            {
                                "op": "call",
                                "args": ["%0"],
                                "attrs": {
                                    "callee": "__quantum__ltc__code_convert",
                                    "ret_ty": "void",
                                },
                                "res": None,
                                "ltc": {
                                    "branch": ["hard_barrier"],
                                    "cyc": 5,
                                    "suffix": [{"component_id": 0, "eps_suffix": 0.01}],
                                    "comp": 0,
                                },
                            },
                            {
                                "op": "ret",
                                "args": [],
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


def _run_cli(
    module: str,
    args: list[str],
    *,
    hash_seed: str = "0",
) -> subprocess.CompletedProcess[bytes]:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = hash_seed
    return subprocess.run(
        [sys.executable, "-m", module, *args],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )


def _write_v2_mlir(path: Path) -> Path:
    path.write_text('module attributes {ltc.version = "2.0"} {}\n', encoding="utf-8")
    return path


def _write_v2_ll(path: Path, *, indirect: bool = False) -> Path:
    if indirect:
        path.write_text(
            '!qir.ltc.version = !{!0}\n!0 = !{!"2.0"}\n',
            encoding="utf-8",
        )
    else:
        path.write_text('!qir.ltc.version = !{!"2.0"}\n', encoding="utf-8")
    return path


def _write_json(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def test_schema_inventory_and_draft2020_12_validity() -> None:
    files = {p.name for p in SCHEMAS_DIR.glob("*.schema.json")}
    assert len(files) == 11
    assert V1_SCHEMAS.issubset(files)
    assert V2_SLICE1A_SCHEMAS.issubset(files)
    assert files == (V1_SCHEMAS | V2_SLICE1A_SCHEMAS)
    assert files.isdisjoint(DEFERRED_SCHEMAS)

    seen_ids: set[str] = set()
    for name in sorted(files):
        raw_bytes = (SCHEMAS_DIR / name).read_bytes()
        assert b"\r" not in raw_bytes, f"CR byte found in {name}"
        assert not raw_bytes.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM found in {name}"
        schema = json.loads(raw_bytes.decode("utf-8"))
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        Draft202012Validator.check_schema(schema)
        schema_id = schema["$id"]
        assert schema_id not in seen_ids
        seen_ids.add(schema_id)


def test_hardware_map_v2_schema_positive_and_negative() -> None:
    valid = _valid_hardware_map_v2()
    assert validate_hardware_map_v2_schema(valid) == ()

    # Out-of-range, bool, and float component_id values must fail with SCHEMA_VALIDATION_FAILED.
    for bad_cid in (-1, MAX_SAFE_INT + 1, 1.0, True):
        bad = copy.deepcopy(valid)
        bad["budget"]["components"][0]["component_id"] = bad_cid
        diags = validate_hardware_map_v2_schema(bad)
        assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    # Invalid watermark_policy variants and parameters.
    bad_policies: list[dict[str, Any]] = [
        {"mode": "unknown"},
        {"mode": "static_wc_v1_compat", "alpha": 0.5},
        {"mode": "slack_fraction"},
        {"mode": "slack_fraction", "alpha": 0.0},
        {"mode": "slack_fraction", "alpha": 1.0},
        {"mode": "slack_fraction", "alpha": -0.1},
        {"mode": "slack_fraction", "alpha": 0.5, "extra": 1},
        {"mode": "absolute_margin"},
        {"mode": "absolute_margin", "margin_eps": -1e-6},
        {"mode": "absolute_margin", "margin_eps": 0.1, "alpha": 0.5},
    ]
    for pol in bad_policies:
        bad = copy.deepcopy(valid)
        bad["budget"]["components"][0]["watermark_policy"] = pol
        diags = validate_hardware_map_v2_schema(bad)
        assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    # Missing required field and extra key (additionalProperties: false).
    missing = copy.deepcopy(valid)
    del missing["budget"]["components"][0]["sync_gaps"]
    diags = validate_hardware_map_v2_schema(missing)
    assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    extra = copy.deepcopy(valid)
    extra["unexpected"] = 123
    diags = validate_hardware_map_v2_schema(extra)
    assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    # seam_d != target_distance and float target_distance rejected.
    mismatch = copy.deepcopy(valid)
    mismatch["seam_d"] = 7
    diags = validate_hardware_map_v2_schema(mismatch)
    assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    float_dist = copy.deepcopy(valid)
    float_dist["target_distance"] = 5.0
    diags = validate_hardware_map_v2_schema(float_dist)
    assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    # Wrong schema_version marker.
    wrong_ver = copy.deepcopy(valid)
    wrong_ver["schema_version"] = "hardware_map_v1"
    diags = validate_hardware_map_v2_schema(wrong_ver)
    assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    # Non-finite Python float inputs rejected before Draft 2020-12 evaluation.
    for nf in (float("nan"), float("inf"), float("-inf")):
        bad = copy.deepcopy(valid)
        bad["budget"]["components"][0]["eps_max"] = nf
        diags = validate_hardware_map_v2_schema(bad)
        assert diags and diags[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED


def test_witness_bundle_v2_schema_positive_and_negative() -> None:
    assert validate_witness_bundle_v2_schema(_valid_witness_bundle_v2()) is None
    assert (
        validate_witness_bundle_v2_schema(
            _valid_witness_bundle_v2(verdict="ADMIT", artifact_scope="mlir_only")
        )
        is None
    )
    assert (
        validate_witness_bundle_v2_schema(
            _valid_witness_bundle_v2(verdict="REJECT", artifact_scope="mlir_only")
        )
        is None
    )

    valid = _valid_witness_bundle_v2()

    for bad_cid in (-1, MAX_SAFE_INT + 1, 0.0, False):
        bad_in = copy.deepcopy(valid)
        bad_in["inputs"]["components"][0]["component_id"] = bad_cid
        diag = validate_witness_bundle_v2_schema(bad_in)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

        bad_sel = copy.deepcopy(valid)
        bad_sel["selected"]["components"][0]["component_id"] = bad_cid
        diag = validate_witness_bundle_v2_schema(bad_sel)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    bad_pol = copy.deepcopy(valid)
    bad_pol["selected"]["components"][1]["watermark_policy"] = {
        "mode": "slack_fraction",
        "alpha": 1.0,
    }
    diag = validate_witness_bundle_v2_schema(bad_pol)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    bad_extra = copy.deepcopy(valid)
    bad_extra["extra_key"] = True
    diag = validate_witness_bundle_v2_schema(bad_extra)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    bad_missing = copy.deepcopy(valid)
    del bad_missing["selected"]["K_merges"]
    diag = validate_witness_bundle_v2_schema(bad_missing)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    bad_scope = _valid_witness_bundle_v2(verdict="ADMIT", artifact_scope="mlir_only")
    bad_scope["verified_qir_hash"] = ALT_HASH
    diag = validate_witness_bundle_v2_schema(bad_scope)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    for nf in (float("nan"), float("inf"), float("-inf")):
        bad_nf = copy.deepcopy(valid)
        bad_nf["selected"]["components"][0]["eps_slack"] = nf
        diag = validate_witness_bundle_v2_schema(bad_nf)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED


def test_qir_projection_v2_schema_positive_and_negative() -> None:
    valid = _valid_qir_projection_v2()
    assert validate_qir_projection_v2_schema(valid) is None

    stamped = _valid_qir_projection_v2(witness_hash_slot=ALT_HASH)
    unstamped_diag = validate_qir_projection_v2_schema(stamped, allow_stamped_witness_hash=False)
    assert unstamped_diag is not None and unstamped_diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED
    assert validate_qir_projection_v2_schema(stamped, allow_stamped_witness_hash=True) is None

    # 12-slot v1 admitted_v2 rejected.
    wrong_slots = copy.deepcopy(valid)
    wrong_slots["module_metadata"]["admitted_v2"] = [
        ZERO_HASH,
        5,
        16,
        8,
        4,
        2,
        20,
        1,
        0.02,
        0.08,
        "lut_d5",
        "",
    ]
    diag = validate_qir_projection_v2_schema(wrong_slots)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    for bad_cid in (-1, MAX_SAFE_INT + 1, 0.0, True):
        bad_comp = copy.deepcopy(valid)
        bad_comp["module_metadata"]["components"][0]["component_id"] = bad_cid
        diag = validate_qir_projection_v2_schema(bad_comp)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

        bad_suf = copy.deepcopy(valid)
        bad_suf["functions"][0]["blocks"][0]["ops"][0]["ltc"]["suffix"][0]["component_id"] = bad_cid
        diag = validate_qir_projection_v2_schema(bad_suf)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

        bad_op_comp = copy.deepcopy(valid)
        bad_op_comp["functions"][0]["blocks"][0]["ops"][0]["ltc"]["comp"] = bad_cid
        diag = validate_qir_projection_v2_schema(bad_op_comp)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    bad_extra = copy.deepcopy(valid)
    bad_extra["module_metadata"]["extra"] = 1
    diag = validate_qir_projection_v2_schema(bad_extra)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    bad_pol = copy.deepcopy(valid)
    bad_pol["module_metadata"]["components"][0]["watermark_policy"] = {
        "mode": "absolute_margin",
        "margin_eps": -0.5,
    }
    diag = validate_qir_projection_v2_schema(bad_pol)
    assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    for nf in (float("nan"), float("inf"), float("-inf")):
        bad_nf = copy.deepcopy(valid)
        bad_nf["functions"][0]["blocks"][0]["ops"][0]["ltc"]["suffix"][0]["eps_suffix"] = nf
        diag = validate_qir_projection_v2_schema(bad_nf)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED


def test_version_marker_detection_and_new_error_codes() -> None:
    assert CONTRACT_VERSIONS == ("1.0", "2.0")
    assert DEFAULT_CONTRACT_VERSION == "1.0"
    for name in (
        "V5_COMPONENT_BUDGET_MISSING",
        "V5_SYNC_GAP_INVALID",
        "V5_DERIVED_RESERVE_MISMATCH",
        "V2_WATERMARK_POLICY_INVALID",
        "V10C_COMPONENT_DUPLICATE_ID",
        "V10C_COMPONENT_ORDER_INVALID",
        "V10C_COMPONENT_SET_MISMATCH",
    ):
        assert ErrorCode[name].value == name

    # Comments and string literals must not trigger false-positive IR version markers.
    clean_mlir = '// ltc.version = "2.0"\nmodule attributes {ltc.version = "1.0"} {}\n'
    markers = detect_mlir_version_markers(clean_mlir, source="test.mlir")
    assert len(markers) == 1 and markers[0].version == "1.0"

    clean_ll = '; !qir.ltc.version = !{!"2.0"}\n!qir.ltc.version = !{!0}\n!0 = !{!"1.0"}\n'
    qir_markers = detect_qir_version_markers(clean_ll, source="test.ll")
    assert len(qir_markers) == 1 and qir_markers[0].version == "1.0"

    # Unversioned profile/lut JSON carries no markers.
    assert detect_json_version_markers({"machine": "x", "d": 5}, source="profile.json") == ()

    with pytest.raises(LtcError) as exc_info:
        check_contract_version_markers(
            "1.0",
            detect_mlir_version_markers(
                'module attributes {ltc.version = "2.0"} {}', source="a.mlir"
            ),
        )
    assert exc_info.value.diagnostic.code == ErrorCode.VERSION_UNSUPPORTED
    assert "--contract-version 2.0" in exc_info.value.diagnostic.message

    # Indirect QIR v2 node and mixed v1+v2 markers both fail closed.
    mixed_qir = '!qir.ltc.version = !{!0}\n!0 = !{!"1.0"}\n!qir.ltc.admitted_v2 = !{}\n'
    with pytest.raises(LtcError) as exc_qir:
        check_contract_version_markers(
            "2.0", detect_qir_version_markers(mixed_qir, source="mixed.ll")
        )
    assert exc_qir.value.diagnostic.code == ErrorCode.VERSION_UNSUPPORTED


def test_domain_separation_and_rng_seed_determinism() -> None:
    payload_bytes = b"canonical-sample"
    assert len({V2_IR_HASH_DOMAIN, V2_QIR_HASH_DOMAIN, V2_WITNESS_HASH_DOMAIN}) == 3
    assert compute_v2_verified_ir_hash(payload_bytes) != sha256_bytes(payload_bytes)
    assert compute_v2_verified_qir_hash(payload_bytes) != sha256_bytes(payload_bytes)

    sample_wit: dict[str, JsonValue] = {"ltc_version": "2.0", "witness_hash": ZERO_HASH, "x": 1}
    expected_v2_wit = sha256_bytes(
        V2_WITNESS_HASH_DOMAIN + canonicalize_jcs({"ltc_version": "2.0", "x": 1})
    )
    assert compute_v2_witness_hash(sample_wit) == expected_v2_wit
    assert compute_v2_witness_hash(sample_wit) != compute_witness_hash(sample_wit)
    assert compute_v2_witness_hash(sample_wit) != sha256_jcs({"ltc_version": "2.0", "x": 1})

    # Verify RFC §1.4 RNG seeds against independent hashlib reference calculation.
    expected_cult = digest_to_u64_be(
        hashlib.sha256(f"{V2_CULTIVATION_RNG_PREFIX}:42:3:1:7".encode("ascii")).digest()
    )
    v1_cult = digest_to_u64_be(
        hashlib.sha256(f"{V1_CULTIVATION_RNG_PREFIX}:42:3:7".encode("ascii")).digest()
    )
    assert derive_v2_cultivation_seed(42, 3, 1, 7) == expected_cult
    assert derive_v2_cultivation_seed(42, 3, 1, 7) != v1_cult

    expected_replay = digest_to_u64_be(
        hashlib.sha256(f"{V2_REPLAY_LATENCY_RNG_PREFIX}:42:3:0".encode("ascii")).digest()
    )
    assert derive_v2_replay_latency_seed(42, 3, 0) == expected_replay

    expected_branch = digest_to_u64_be(
        hashlib.sha256(f"{V2_BRANCH_RNG_PREFIX}:42:main:2".encode("ascii")).digest()
    )
    assert derive_v2_branch_seed(42, "main", 2) == expected_branch

    with pytest.raises(ValueError):
        derive_v2_cultivation_seed(42, -1, 0, 0)
    with pytest.raises(ValueError):
        derive_v2_cultivation_seed(True, 0, 0, 0)
    with pytest.raises(ValueError):
        derive_v2_branch_seed(0, "", 0)
    with pytest.raises(ValueError):
        digest_to_u64_be(b"short")


def test_cli_argparse_and_synth_lut_exclusion(tmp_path: Path) -> None:
    dummy = tmp_path / "dummy"
    dummy.write_text("{}", encoding="utf-8")

    # synth-lut must remain version-agnostic and reject --contract-version with argparse exit 2.
    synth = _run_cli(
        "qt_ltc.cli.main",
        [
            "synth-lut",
            "--profile",
            str(dummy),
            "--out",
            str(tmp_path / "o.json"),
            "--contract-version",
            "2.0",
        ],
    )
    assert synth.returncode == 2
    assert b"unrecognized arguments: --contract-version" in synth.stderr

    # Invalid --contract-version 3.0 must fail with argparse exit 2 across all 5 entry points.
    cli_invocations: list[tuple[str, list[str]]] = [
        ("qt_ltc.cli.main", ["verify", "--ir", str(dummy), "--contract-version", "3.0"]),
        (
            "qt_ltc.cli.main",
            [
                "admit",
                "--circuit",
                str(dummy),
                "--catalog",
                str(dummy),
                "--budget",
                str(dummy),
                "--policy",
                str(dummy),
                "--stall",
                str(dummy),
                "--out-dir",
                str(tmp_path / "out"),
                "--contract-version",
                "3.0",
            ],
        ),
        (
            "qt_ltc.cli.main",
            ["sim", "--ir", str(dummy), "--witness", str(dummy), "--contract-version", "3.0"],
        ),
        (
            "qt_ltc.cli.main",
            [
                "compile",
                "--pbc",
                str(dummy),
                "--hw-map",
                str(dummy),
                "--out-dir",
                str(tmp_path / "out"),
                "--contract-version",
                "3.0",
            ],
        ),
        ("qt_ltc.cli.qir_canonical", [str(dummy), "--contract-version", "3.0"]),
    ]
    for mod, args in cli_invocations:
        proc = _run_cli(mod, args)
        assert proc.returncode == 2, f"{mod} {args} returned {proc.returncode}"
        assert b"invalid choice" in proc.stderr


def test_cli_v2_missing_file_returns_cli_io_error_exit_2(tmp_path: Path) -> None:
    missing = tmp_path / "missing_file"
    invocations: list[tuple[str, list[str]]] = [
        (
            "qt_ltc.cli.main",
            ["verify", "--ir", str(missing), "--json", "--contract-version", "2.0"],
        ),
        (
            "qt_ltc.cli.main",
            [
                "admit",
                "--circuit",
                str(missing),
                "--catalog",
                str(missing),
                "--budget",
                str(missing),
                "--policy",
                str(missing),
                "--stall",
                str(missing),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        (
            "qt_ltc.cli.main",
            [
                "sim",
                "--ir",
                str(missing),
                "--witness",
                str(missing),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        (
            "qt_ltc.cli.main",
            [
                "compile",
                "--pbc",
                str(missing),
                "--hw-map",
                str(missing),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        ("qt_ltc.cli.qir_canonical", [str(missing), "--json", "--contract-version", "2.0"]),
    ]
    for mod, args in invocations:
        proc = _run_cli(mod, args)
        assert proc.returncode == 2, f"{mod} {args}: {proc.stdout!r} {proc.stderr!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        assert payload["diagnostics"][0]["code"] == "CLI_IO_ERROR"


@pytest.mark.parametrize(
    "bad_text",
    ["{malformed", '{"ltc_version": "2.0", "x": NaN}', '{"x": Infinity}', '{"x": -Infinity}'],
)
def test_cli_v2_malformed_and_nonfinite_json_exit_1(tmp_path: Path, bad_text: str) -> None:
    ir_v2 = _write_v2_mlir(tmp_path / "m.mlir")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text(bad_text, encoding="utf-8")
    empty_obj = _write_json(tmp_path / "empty.json", {})
    pbc_v2 = _write_json(tmp_path / "p.pbc.json", {"schema_version": "pbc_circuit_v2"})

    cases = [
        [
            "verify",
            "--ir",
            str(ir_v2),
            "--witness",
            str(bad_json),
            "--json",
            "--contract-version",
            "2.0",
        ],
        [
            "sim",
            "--ir",
            str(ir_v2),
            "--witness",
            str(bad_json),
            "--json",
            "--contract-version",
            "2.0",
        ],
        [
            "admit",
            "--circuit",
            str(ir_v2),
            "--catalog",
            str(bad_json),
            "--budget",
            str(empty_obj),
            "--policy",
            str(empty_obj),
            "--stall",
            str(empty_obj),
            "--out-dir",
            str(tmp_path / "out"),
            "--json",
            "--contract-version",
            "2.0",
        ],
        [
            "compile",
            "--pbc",
            str(pbc_v2),
            "--hw-map",
            str(bad_json),
            "--out-dir",
            str(tmp_path / "out"),
            "--json",
            "--contract-version",
            "2.0",
        ],
    ]
    for args in cases:
        proc = _run_cli("qt_ltc.cli.main", args)
        assert proc.returncode == 1, f"{args}: rc={proc.returncode} stdout={proc.stdout!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        assert payload["diagnostics"][0]["code"] == "SCHEMA_VALIDATION_FAILED"


def test_cli_v2_schema_failure_exit_1_and_transitional_slice1a_shims(tmp_path: Path) -> None:
    ir_v2 = _write_v2_mlir(tmp_path / "v2.mlir")
    ll_v2 = _write_v2_ll(tmp_path / "v2.ll", indirect=True)
    hw_v2 = _write_json(tmp_path / "hw_v2.json", _valid_hardware_map_v2())
    pbc_v2 = _write_json(tmp_path / "p_v2.json", {"schema_version": "pbc_circuit_v2"})
    wit_v2 = _write_json(tmp_path / "w_v2.json", _valid_witness_bundle_v2())
    empty_obj = _write_json(tmp_path / "empty.json", {})

    # Schema-invalid v2 JSON fails with SCHEMA_VALIDATION_FAILED exit 1.
    bad_hw_obj = _valid_hardware_map_v2()
    bad_hw_obj["budget"]["components"][0]["component_id"] = -1
    bad_hw = _write_json(tmp_path / "bad_hw.json", bad_hw_obj)
    proc_bad_hw = _run_cli(
        "qt_ltc.cli.main",
        [
            "compile",
            "--pbc",
            str(pbc_v2),
            "--hw-map",
            str(bad_hw),
            "--out-dir",
            str(tmp_path / "out"),
            "--json",
            "--contract-version",
            "2.0",
        ],
    )
    assert proc_bad_hw.returncode == 1
    assert json.loads(proc_bad_hw.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "SCHEMA_VALIDATION_FAILED"
    )

    bad_wit_obj = _valid_witness_bundle_v2()
    bad_wit_obj["selected"]["components"][0]["watermark_policy"] = {
        "mode": "slack_fraction",
        "alpha": 1.5,
    }
    bad_wit = _write_json(tmp_path / "bad_wit.json", bad_wit_obj)
    proc_bad_wit = _run_cli(
        "qt_ltc.cli.main",
        [
            "sim",
            "--ir",
            str(ir_v2),
            "--witness",
            str(bad_wit),
            "--json",
            "--contract-version",
            "2.0",
        ],
    )
    assert proc_bad_wit.returncode == 1
    assert json.loads(proc_bad_wit.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "SCHEMA_VALIDATION_FAILED"
    )

    # TRANSITIONAL SLICE 1A SHIM TESTS (ADR-023 §5.1 / §6):
    # Slices 1B (compile/admit/verify/qir-canonical) and 1C (sim) replace these assertions
    # with enabled-path assertions in the same PRs that remove each shim.
    shim_cases: list[tuple[str, list[str], str]] = [
        (
            "qt_ltc.cli.main",
            [
                "compile",
                "--pbc",
                str(pbc_v2),
                "--hw-map",
                str(hw_v2),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
                "--contract-version",
                "2.0",
            ],
            "Slice 1B",
        ),
        (
            "qt_ltc.cli.main",
            [
                "admit",
                "--circuit",
                str(ir_v2),
                "--catalog",
                str(empty_obj),
                "--budget",
                str(empty_obj),
                "--policy",
                str(empty_obj),
                "--stall",
                str(empty_obj),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
                "--contract-version",
                "2.0",
            ],
            "Slice 1B",
        ),
        (
            "qt_ltc.cli.main",
            [
                "verify",
                "--ir",
                str(ir_v2),
                "--witness",
                str(wit_v2),
                "--qir",
                str(ll_v2),
                "--json",
                "--contract-version",
                "2.0",
            ],
            "Slice 1B",
        ),
        (
            "qt_ltc.cli.qir_canonical",
            [str(ll_v2), "--json", "--contract-version", "2.0"],
            "Slice 1B",
        ),
        (
            "qt_ltc.cli.main",
            [
                "sim",
                "--ir",
                str(ir_v2),
                "--witness",
                str(wit_v2),
                "--json",
                "--contract-version",
                "2.0",
            ],
            "Slice 1C",
        ),
    ]
    for mod, args, expected_slice in shim_cases:
        proc = _run_cli(mod, args)
        assert proc.returncode == 1, f"{mod} {args}: rc={proc.returncode} stdout={proc.stdout!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        diag = payload["diagnostics"][0]
        assert diag["code"] == "VERSION_UNSUPPORTED"
        assert expected_slice in diag["message"]


def test_cli_cross_version_mixing_and_legacy_v1_exit_codes(tmp_path: Path) -> None:
    ir_v2 = _write_v2_mlir(tmp_path / "v2.mlir")
    ll_v2 = _write_v2_ll(tmp_path / "v2.ll")
    hw_v2 = _write_json(tmp_path / "hw_v2.json", _valid_hardware_map_v2())
    wit_v2 = _write_json(tmp_path / "w_v2.json", _valid_witness_bundle_v2())
    empty_obj = _write_json(tmp_path / "empty.json", {})
    hw_v1 = _write_json(tmp_path / "hw_v1.json", {"schema_version": "hardware_map_v1"})
    pbc_v1 = _write_json(tmp_path / "p_v1.json", {"schema_version": "pbc_circuit_v1"})

    # v2 artifacts passed under default 1.0 mode must fail with VERSION_UNSUPPORTED exit 1.
    v2_in_v1_cases: list[tuple[str, list[str]]] = [
        ("qt_ltc.cli.main", ["verify", "--ir", str(ir_v2), "--json"]),
        (
            "qt_ltc.cli.main",
            [
                "verify",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(wit_v2),
                "--json",
            ],
        ),
        (
            "qt_ltc.cli.main",
            [
                "admit",
                "--circuit",
                str(ir_v2),
                "--catalog",
                str(empty_obj),
                "--budget",
                str(empty_obj),
                "--policy",
                str(empty_obj),
                "--stall",
                str(empty_obj),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
            ],
        ),
        (
            "qt_ltc.cli.main",
            ["sim", "--ir", str(ir_v2), "--witness", str(GOLDEN_WITNESS), "--json"],
        ),
        (
            "qt_ltc.cli.main",
            [
                "compile",
                "--pbc",
                str(pbc_v1),
                "--hw-map",
                str(hw_v2),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
            ],
        ),
        ("qt_ltc.cli.qir_canonical", [str(ll_v2), "--json"]),
    ]
    for mod, args in v2_in_v1_cases:
        proc = _run_cli(mod, args)
        assert proc.returncode == 1, f"{mod} {args}: rc={proc.returncode} stdout={proc.stdout!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        assert payload["diagnostics"][0]["code"] == "VERSION_UNSUPPORTED"
        assert "--contract-version 2.0" in payload["diagnostics"][0]["message"]

    # v1 artifacts passed under --contract-version 2.0 must fail with VERSION_UNSUPPORTED exit 1.
    v1_in_v2_cases: list[tuple[str, list[str]]] = [
        (
            "qt_ltc.cli.main",
            ["verify", "--ir", str(GOLDEN_MLIR), "--json", "--contract-version", "2.0"],
        ),
        (
            "qt_ltc.cli.main",
            [
                "verify",
                "--ir",
                str(ir_v2),
                "--witness",
                str(GOLDEN_WITNESS),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        (
            "qt_ltc.cli.main",
            [
                "admit",
                "--circuit",
                str(GOLDEN_MLIR),
                "--catalog",
                str(empty_obj),
                "--budget",
                str(empty_obj),
                "--policy",
                str(empty_obj),
                "--stall",
                str(empty_obj),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        (
            "qt_ltc.cli.main",
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        (
            "qt_ltc.cli.main",
            [
                "compile",
                "--pbc",
                str(pbc_v1),
                "--hw-map",
                str(hw_v1),
                "--out-dir",
                str(tmp_path / "out"),
                "--json",
                "--contract-version",
                "2.0",
            ],
        ),
        ("qt_ltc.cli.qir_canonical", [str(GOLDEN_LL), "--json", "--contract-version", "2.0"]),
    ]
    for mod, args in v1_in_v2_cases:
        proc = _run_cli(mod, args)
        assert proc.returncode == 1, f"{mod} {args}: rc={proc.returncode} stdout={proc.stdout!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        assert payload["diagnostics"][0]["code"] == "VERSION_UNSUPPORTED"

    # Legacy v1.0 compile and sim malformed JSON config errors remain exit 2.
    bad_json = tmp_path / "bad_v1.json"
    bad_json.write_text("{broken", encoding="utf-8")

    proc_compile_v1 = _run_cli(
        "qt_ltc.cli.main",
        [
            "compile",
            "--pbc",
            str(pbc_v1),
            "--hw-map",
            str(bad_json),
            "--out-dir",
            str(tmp_path / "out"),
            "--json",
        ],
    )
    assert proc_compile_v1.returncode == 2

    proc_sim_v1 = _run_cli(
        "qt_ltc.cli.main",
        ["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(bad_json), "--json"],
    )
    assert proc_sim_v1.returncode == 2


def test_v1_golden_byte_parity_and_cross_hashseed_determinism(tmp_path: Path) -> None:
    # verify default vs explicit --contract-version 1.0 across PYTHONHASHSEED 1 vs 42.
    v_default_1 = _run_cli(
        "qt_ltc.cli.main",
        [
            "verify",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--qir",
            str(GOLDEN_LL),
            "--json",
        ],
        hash_seed="1",
    )
    v_explicit_42 = _run_cli(
        "qt_ltc.cli.main",
        [
            "verify",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--qir",
            str(GOLDEN_LL),
            "--json",
            "--contract-version",
            "1.0",
        ],
        hash_seed="42",
    )
    assert v_default_1.returncode == 0
    assert v_explicit_42.returncode == 0
    assert v_default_1.stdout == v_explicit_42.stdout
    assert b"\r\n" not in v_default_1.stdout

    # qir-canonical default vs explicit --contract-version 1.0.
    q_default = _run_cli("qt_ltc.cli.qir_canonical", [str(GOLDEN_LL), "--strip-witness-hash"])
    q_explicit = _run_cli(
        "qt_ltc.cli.qir_canonical",
        [str(GOLDEN_LL), "--strip-witness-hash", "--contract-version", "1.0"],
    )
    assert q_default.returncode == 0 and q_explicit.returncode == 0
    assert q_default.stdout == q_explicit.stdout

    # v2.0 transitional shim JSON is byte-identical across PYTHONHASHSEED 1 vs 42.
    ir_v2 = _write_v2_mlir(tmp_path / "v2.mlir")
    v2_s1 = _run_cli(
        "qt_ltc.cli.main",
        ["verify", "--ir", str(ir_v2), "--json", "--contract-version", "2.0"],
        hash_seed="1",
    )
    v2_s42 = _run_cli(
        "qt_ltc.cli.main",
        ["verify", "--ir", str(ir_v2), "--json", "--contract-version", "2.0"],
        hash_seed="42",
    )
    assert v2_s1.returncode == 1 and v2_s42.returncode == 1
    assert v2_s1.stdout == v2_s42.stdout

    # Pre-Slice 1A baseline byte parity (c718ec2) across all 5 CLI commands.
    assert len(v_default_1.stdout) == BASE_C718EC2_VERIFY_LEN
    assert sha256_bytes(v_default_1.stdout) == BASE_C718EC2_VERIFY_SHA256
    assert len(q_default.stdout) == BASE_C718EC2_QIR_CANON_LEN
    assert sha256_bytes(q_default.stdout) == BASE_C718EC2_QIR_CANON_SHA256

    for flag_set in ([], ["--contract-version", "1.0"]):
        admit_out = tmp_path / ("admit_v1_exp" if flag_set else "admit_v1_def")
        a_proc = _run_cli(
            "qt_ltc.cli.main",
            [
                "admit",
                "--circuit",
                str(GOLDEN_MLIR),
                "--catalog",
                str(VALID_DIR / "admission_catalog.json"),
                "--budget",
                str(VALID_DIR / "admission_budget.json"),
                "--policy",
                str(VALID_DIR / "admission_policy.json"),
                "--stall",
                str(VALID_DIR / "admission_stall.json"),
                "--out-dir",
                str(admit_out),
                "--artifact-scope",
                "mlir_only",
                "--json",
                *flag_set,
            ],
        )
        assert a_proc.returncode == 0, f"admit {flag_set}: {a_proc.stdout!r} {a_proc.stderr!r}"
        assert sorted(p.name for p in admit_out.iterdir()) == sorted(BASE_C718EC2_ADMIT_FILES)
        for fname, (exp_len, exp_sha) in BASE_C718EC2_ADMIT_FILES.items():
            raw = (admit_out / fname).read_bytes()
            assert len(raw) == exp_len, f"admit {fname} len drift"
            assert sha256_bytes(raw) == exp_sha, f"admit {fname} sha256 drift"

        compile_out = tmp_path / ("compile_v1_exp" if flag_set else "compile_v1_def")
        c_proc = _run_cli(
            "qt_ltc.cli.main",
            [
                "compile",
                "--pbc",
                str(BENCHMARKS_DIR / "pbc_five_op.json"),
                "--hw-map",
                str(BENCHMARKS_DIR / "hw_map_synthetic_d7.json"),
                "--out-dir",
                str(compile_out),
                "--json",
                *flag_set,
            ],
        )
        assert c_proc.returncode == 0, f"compile {flag_set}: {c_proc.stdout!r} {c_proc.stderr!r}"
        assert sorted(p.name for p in compile_out.iterdir()) == sorted(BASE_C718EC2_COMPILE_FILES)
        for fname, (exp_len, exp_sha) in BASE_C718EC2_COMPILE_FILES.items():
            raw = (compile_out / fname).read_bytes()
            assert len(raw) == exp_len, f"compile {fname} len drift"
            assert sha256_bytes(raw) == exp_sha, f"compile {fname} sha256 drift"

    # ADR-021 disabled-cultivation golden parity anchor (v0.2.1 RFC 8785 JCS digest).
    sim_res = simulate(
        GOLDEN_MLIR.read_text(encoding="utf-8"),
        GOLDEN_WITNESS.read_text(encoding="utf-8"),
        config=SimConfig(),
        cultivation_model=None,
    )
    audit_dict = sim_res.to_audit_log()
    assert len(canonicalize_jcs(audit_dict)) == V021_GOLDEN_AUDIT_LEN
    assert sha256_jcs(audit_dict) == V021_GOLDEN_AUDIT_SHA256
    # Verify explicit --contract-version 1.0 sim CLI output matches default and c718ec2 baseline.
    s_default = _run_cli(
        "qt_ltc.cli.main",
        ["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(GOLDEN_WITNESS), "--json"],
    )
    s_explicit = _run_cli(
        "qt_ltc.cli.main",
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--json",
            "--contract-version",
            "1.0",
        ],
    )
    assert s_default.returncode == 0 and s_explicit.returncode == 0
    assert s_default.stdout == s_explicit.stdout
    assert len(s_default.stdout) == BASE_C718EC2_SIM_LEN
    assert sha256_bytes(s_default.stdout) == BASE_C718EC2_SIM_SHA256
    s_audit = json.loads(s_default.stdout.decode("utf-8"))
    assert len(canonicalize_jcs(s_audit)) == V021_GOLDEN_AUDIT_LEN
    assert sha256_jcs(s_audit) == V021_GOLDEN_AUDIT_SHA256


def test_f1_replay_jsonl_and_fallback_cross_version_guards(tmp_path: Path) -> None:
    # Multi-line .jsonl replay with v2 marker on line 2 must fail closed in default/1.0 mode.
    for ext, marker_obj in (
        (".jsonl", {"schema_version": "ltc_stress_trace_v2"}),
        (".jsonl", {"sim_version": "2.0"}),
        (".json", {"schema_version": "ltc_stress_trace_v2"}),
    ):
        replay_path = tmp_path / f"mixed_{next(iter(marker_obj))}{ext}"
        replay_path.write_text(
            json.dumps(
                {"dataset_name": "d", "provenance": "p", "code_distance": 3, "num_rounds": 1}
            )
            + "\n"
            + json.dumps(marker_obj)
            + "\n"
            + json.dumps({"weights": [0]})
            + "\n",
            encoding="utf-8",
        )
        proc = _run_cli(
            "qt_ltc.cli.main",
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(replay_path),
                "--json",
            ],
        )
        assert proc.returncode == 1, f"{replay_path}: rc={proc.returncode} out={proc.stdout!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        assert payload["diagnostics"][0]["code"] == "VERSION_UNSUPPORTED"
        assert "--contract-version 2.0" in payload["diagnostics"][0]["message"]

    # Same-record non-finite constants (NaN/Infinity/-Infinity) must never mask v2 markers in v1.0 mode.
    for nf_tok in ("NaN", "Infinity", "-Infinity"):
        same_line_jsonl = tmp_path / f"same_line_{nf_tok}.jsonl"
        same_line_jsonl.write_text(
            f'{{"schema_version": "ltc_stress_trace_v2", "weights": [0], "junk": {nf_tok}}}\n',
            encoding="utf-8",
        )
        proc_same_jsonl = _run_cli(
            "qt_ltc.cli.main",
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(same_line_jsonl),
                "--json",
            ],
        )
        assert proc_same_jsonl.returncode == 1, (
            f"jsonl {nf_tok}: rc={proc_same_jsonl.returncode} out={proc_same_jsonl.stdout!r}"
        )
        payload_sj = json.loads(proc_same_jsonl.stdout.decode("utf-8"))
        assert payload_sj["diagnostics"][0]["code"] == "VERSION_UNSUPPORTED"
        assert "--contract-version 2.0" in payload_sj["diagnostics"][0]["message"]

    for nf_tok in ("NaN", "Infinity"):
        whole_doc_json = tmp_path / f"whole_doc_{nf_tok}.json"
        whole_doc_json.write_text(
            '{"schema_version": "ltc_stress_trace_v2", "dataset_name": "d", '
            '"provenance": "p", "code_distance": 3, "num_rounds": 1, '
            f'"num_detectors": 1, "shots": [[0]], "junk": {nf_tok}}}\n',
            encoding="utf-8",
        )
        proc_whole = _run_cli(
            "qt_ltc.cli.main",
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(whole_doc_json),
                "--json",
            ],
        )
        assert proc_whole.returncode == 1, (
            f"whole json {nf_tok}: rc={proc_whole.returncode} out={proc_whole.stdout!r}"
        )
        payload_w = json.loads(proc_whole.stdout.decode("utf-8"))
        assert payload_w["diagnostics"][0]["code"] == "VERSION_UNSUPPORTED"
        assert "--contract-version 2.0" in payload_w["diagnostics"][0]["message"]

    # Deeply nested line 1 in a .jsonl replay must not mask a v2 marker on line 2.
    deep_then_v2 = tmp_path / "deep_then_v2.jsonl"
    deep_then_v2.write_text(
        ('{"a":' * 1200 + "1" + "}" * 1200) + '\n{"sim_version": "2.0"}\n',
        encoding="utf-8",
    )
    proc_deep_v2 = _run_cli(
        "qt_ltc.cli.main",
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--replay",
            str(deep_then_v2),
            "--json",
        ],
    )
    assert proc_deep_v2.returncode == 1
    assert json.loads(proc_deep_v2.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "VERSION_UNSUPPORTED"
    )

    # _try_json_markers_v1 also catches a v2 marker sharing an object with NaN (e.g., compile --hw-map).
    pbc_v1 = _write_json(tmp_path / "p_v1_nf.json", {"schema_version": "pbc_circuit_v1"})
    hw_v2_nan = tmp_path / "hw_v2_nan.json"
    hw_v2_nan.write_text('{"schema_version": "hardware_map_v2", "junk": NaN}\n', encoding="utf-8")
    proc_hw_nf = _run_cli(
        "qt_ltc.cli.main",
        [
            "compile",
            "--pbc",
            str(pbc_v1),
            "--hw-map",
            str(hw_v2_nan),
            "--out-dir",
            str(tmp_path / "out_nf"),
            "--json",
        ],
    )
    assert proc_hw_nf.returncode == 1
    assert json.loads(proc_hw_nf.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "VERSION_UNSUPPORTED"
    )

    # Non-finite line 1 must not mask a v2 marker on line 2 in v1.0 mode.
    nan_then_v2 = tmp_path / "nan_then_v2.jsonl"
    nan_then_v2.write_text(
        '{"weights": [NaN]}\n{"sim_version": "2.0"}\n',
        encoding="utf-8",
    )
    proc_masked = _run_cli(
        "qt_ltc.cli.main",
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--replay",
            str(nan_then_v2),
            "--json",
        ],
    )
    assert proc_masked.returncode == 1
    assert json.loads(proc_masked.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "VERSION_UNSUPPORTED"
    )

    # Non-finite .jsonl replay under --contract-version 2.0 fails with SCHEMA_VALIDATION_FAILED exit 1.
    ir_v2 = _write_v2_mlir(tmp_path / "v2.mlir")
    wit_v2 = _write_json(tmp_path / "w_v2.json", _valid_witness_bundle_v2())
    nan_jsonl = tmp_path / "nan.jsonl"
    nan_jsonl.write_text('{"weights": [0]}\n{"weights": [NaN]}\n', encoding="utf-8")
    proc_nan_v2 = _run_cli(
        "qt_ltc.cli.main",
        [
            "sim",
            "--ir",
            str(ir_v2),
            "--witness",
            str(wit_v2),
            "--replay",
            str(nan_jsonl),
            "--json",
            "--contract-version",
            "2.0",
        ],
    )
    assert proc_nan_v2.returncode == 1
    assert json.loads(proc_nan_v2.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "SCHEMA_VALIDATION_FAILED"
    )

    # Existing valid v1.0 .jsonl replay continues to pass under --contract-version 1.0.
    valid_replay = SIM_FIXTURES_DIR / "syndrome_weights_sample.jsonl"
    proc_ok = _run_cli(
        "qt_ltc.cli.main",
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--replay",
            str(valid_replay),
            "--json",
            "--contract-version",
            "1.0",
        ],
    )
    assert proc_ok.returncode == 0, f"{proc_ok.stdout!r} {proc_ok.stderr!r}"


def test_f2_schema_guided_strict_integer_rejection() -> None:
    # Witness v2 stall_verdict prefill integer fields reject float 1.0 and bool True.
    for field in ("required_pool", "t_expire_cyc", "last_merge_end_cyc"):
        for bad_val in (1.0, True):
            bad_w = _valid_witness_bundle_v2()
            bad_w["selected"]["stall_verdict"][field] = bad_val
            diag = validate_witness_bundle_v2_schema(bad_w)
            assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED, (
                f"witness stall_verdict.{field}={bad_val!r} should fail"
            )

    # QIR v2 tuple/attribute integer positions reject float 1.0 and bool values.
    qir_mutations: list[tuple[str, Any]] = [
        ("branch", ["clifford_sinkable", 1.0]),
        ("branch", ["clifford_sinkable", True]),
    ]
    for _name, bad_branch in qir_mutations:
        bad_q = _valid_qir_projection_v2()
        bad_q["functions"][0]["blocks"][0]["ops"][0]["ltc"]["branch"] = bad_branch
        diag = validate_qir_projection_v2_schema(bad_q)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    inst_cases: list[dict[str, Any]] = [
        {
            "op": "alloca",
            "args": ["const:i64:1"],
            "attrs": {"ty": "i64", "align": 1.0},
            "res": "%1",
            "ltc": None,
        },
        {
            "op": "load",
            "args": ["%0"],
            "attrs": {"ty": "i64", "align": 8.0},
            "res": "%1",
            "ltc": None,
        },
        {
            "op": "store",
            "args": ["const:i64:0", "%0"],
            "attrs": {"ty": "i64", "align": 4.0},
            "res": None,
            "ltc": None,
        },
        {
            "op": "phi",
            "args": [],
            "attrs": {"ty": "i64", "in": [[1.0, "const:i64:0"]]},
            "res": "%1",
            "ltc": None,
        },
        {
            "op": "br",
            "args": [],
            "attrs": {"targets": [1.0]},
            "res": None,
            "ltc": None,
        },
        {
            "op": "br_cond",
            "args": ["const:i1:1"],
            "attrs": {"targets": [0, 1.0]},
            "res": None,
            "ltc": None,
        },
        {
            "op": "switch",
            "args": ["const:i64:0"],
            "attrs": {"ty": "i64", "default": 1.0, "cases": [[0, 1]]},
            "res": None,
            "ltc": None,
        },
        {
            "op": "switch",
            "args": ["const:i64:0"],
            "attrs": {"ty": "i64", "default": 0, "cases": [[1.0, 1]]},
            "res": None,
            "ltc": None,
        },
        {
            "op": "switch",
            "args": ["const:i64:0"],
            "attrs": {"ty": "i64", "default": 0, "cases": [[1, 1.0]]},
            "res": None,
            "ltc": None,
        },
    ]
    for bad_inst in inst_cases:
        bad_q = _valid_qir_projection_v2()
        bad_q["functions"][0]["blocks"][0]["ops"] = [bad_inst]
        diag = validate_qir_projection_v2_schema(bad_q)
        assert diag is not None and diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED, (
            f"QIR inst {bad_inst!r} should reject float integer"
        )

    # Stamped QIR v2 validator (allow_stamped_witness_hash=True) enforces strict integers too.
    stamped_bad_q = _valid_qir_projection_v2(witness_hash_slot=ALT_HASH)
    stamped_bad_q["functions"][0]["blocks"][0]["ops"][0]["ltc"]["branch"] = [
        "clifford_sinkable",
        1.0,
    ]
    diag_stamped_branch = validate_qir_projection_v2_schema(
        stamped_bad_q, allow_stamped_witness_hash=True
    )
    assert (
        diag_stamped_branch is not None
        and diag_stamped_branch.code == ErrorCode.SCHEMA_VALIDATION_FAILED
    )

    stamped_bad_cid = _valid_qir_projection_v2(witness_hash_slot=ALT_HASH)
    stamped_bad_cid["module_metadata"]["components"][0]["component_id"] = 0.0
    diag_stamped_cid = validate_qir_projection_v2_schema(
        stamped_bad_cid, allow_stamped_witness_hash=True
    )
    assert (
        diag_stamped_cid is not None and diag_stamped_cid.code == ErrorCode.SCHEMA_VALIDATION_FAILED
    )


def test_f3_legacy_json_recursion_error_hardening(tmp_path: Path) -> None:
    deep_text = '{"a":' * 1200 + "1" + "}" * 1200
    deep_file = tmp_path / "deep.json"
    deep_file.write_text(deep_text, encoding="utf-8")
    empty_obj = _write_json(tmp_path / "empty.json", {})

    # verify_artifacts() returns SCHEMA_VALIDATION_FAILED rather than leaking RecursionError.
    res = verify_artifacts(GOLDEN_MLIR.read_text(encoding="utf-8"), witness_text=deep_text)
    assert not res.passed
    assert res.diagnostics[0].code == ErrorCode.SCHEMA_VALIDATION_FAILED

    # Legacy v1.0 sim --witness returns structured SCHEMA_VALIDATION_FAILED with legacy exit 2.
    proc_sim = _run_cli(
        "qt_ltc.cli.main",
        ["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(deep_file), "--json"],
    )
    assert proc_sim.returncode == 2
    assert json.loads(proc_sim.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "SCHEMA_VALIDATION_FAILED"
    )

    # Legacy v1.0 admit --catalog returns structured SCHEMA_VALIDATION_FAILED with exit 1.
    proc_admit = _run_cli(
        "qt_ltc.cli.main",
        [
            "admit",
            "--circuit",
            str(GOLDEN_MLIR),
            "--catalog",
            str(deep_file),
            "--budget",
            str(empty_obj),
            "--policy",
            str(empty_obj),
            "--stall",
            str(empty_obj),
            "--out-dir",
            str(tmp_path / "out"),
            "--json",
        ],
    )
    assert proc_admit.returncode == 1
    assert json.loads(proc_admit.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "SCHEMA_VALIDATION_FAILED"
    )


def test_f6_verify_invalid_witness_v2_and_qir_bitcode_markers(tmp_path: Path) -> None:
    import llvmlite.binding as llvm  # type: ignore[import-untyped]

    ir_v2 = _write_v2_mlir(tmp_path / "v2.mlir")

    # verify CLI rejects invalid witness_bundle_v2 with SCHEMA_VALIDATION_FAILED exit 1.
    bad_wit_obj = _valid_witness_bundle_v2()
    bad_wit_obj["selected"]["stall_verdict"]["required_pool"] = 1.0
    bad_wit = _write_json(tmp_path / "bad_wit_v2.json", bad_wit_obj)
    proc_verify_bad = _run_cli(
        "qt_ltc.cli.main",
        [
            "verify",
            "--ir",
            str(ir_v2),
            "--witness",
            str(bad_wit),
            "--json",
            "--contract-version",
            "2.0",
        ],
    )
    assert proc_verify_bad.returncode == 1
    assert json.loads(proc_verify_bad.stdout.decode("utf-8"))["diagnostics"][0]["code"] == (
        "SCHEMA_VALIDATION_FAILED"
    )

    # Compile minimal v1.0 and v2.0 LLVM IR fixtures to .bc and verify normalized marker guards.
    v1_bc = tmp_path / "v1.bc"
    v2_bc = tmp_path / "v2.bc"
    v1_bc.write_bytes(llvm.parse_assembly(GOLDEN_LL.read_text(encoding="utf-8")).as_bitcode())
    v2_bc.write_bytes(
        llvm.parse_assembly('!qir.ltc.version = !{!0}\n!0 = !{!"2.0"}\n').as_bitcode()
    )

    bc_cases: list[tuple[str, list[str], str]] = [
        ("qt_ltc.cli.qir_canonical", [str(v2_bc), "--json"], "--contract-version 2.0"),
        (
            "qt_ltc.cli.qir_canonical",
            [str(v1_bc), "--json", "--contract-version", "2.0"],
            "cross-version",
        ),
        (
            "qt_ltc.cli.qir_canonical",
            [str(v2_bc), "--json", "--contract-version", "2.0"],
            "Slice 1B",
        ),
        (
            "qt_ltc.cli.main",
            ["verify", "--ir", str(GOLDEN_MLIR), "--qir", str(v2_bc), "--json"],
            "--contract-version 2.0",
        ),
        (
            "qt_ltc.cli.main",
            [
                "verify",
                "--ir",
                str(ir_v2),
                "--qir",
                str(v1_bc),
                "--json",
                "--contract-version",
                "2.0",
            ],
            "cross-version",
        ),
    ]
    for mod, args, expected_substring in bc_cases:
        proc = _run_cli(mod, args)
        assert proc.returncode == 1, f"{mod} {args}: rc={proc.returncode} out={proc.stdout!r}"
        payload = json.loads(proc.stdout.decode("utf-8"))
        diag = payload["diagnostics"][0]
        assert diag["code"] == "VERSION_UNSUPPORTED"
        assert expected_substring in diag["message"]
