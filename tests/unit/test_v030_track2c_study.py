from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
import tomllib
from collections.abc import Mapping
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.frontend.types import FrontendError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_track2c_cross_modality_study.py"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
SYNTH_HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"


def _load_study_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_track2c_cross_modality_study", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_json_lf(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _willow_d7_det_rounds() -> list[int]:
    rounds = [0] * 24
    for r in range(1, 30):
        rounds.extend([r] * 48)
    rounds.extend([30] * 24)
    return rounds


def _contains_key(obj: Any, target: str) -> bool:
    if isinstance(obj, Mapping):
        return any(k == target or _contains_key(v, target) for k, v in obj.items())
    if isinstance(obj, list):
        return any(_contains_key(item, target) for item in obj)
    return False


def _assert_three_stratum_invariants(
    stat: Mapping[str, Any],
    *,
    expected_all: int,
    expected_passed: int,
    expected_aborted: int,
) -> None:
    for stratum, expected_n in (
        ("all", expected_all),
        ("passed", expected_passed),
        ("aborted", expected_aborted),
    ):
        bucket = cast(Mapping[str, Any], stat[stratum])
        assert bucket["sample_count"] == expected_n
        if expected_n == 0:
            for field in ("mean", "p50", "p95", "p99", "max"):
                assert bucket[field] is None
        else:
            p50 = float(bucket["p50"])
            p95 = float(bucket["p95"])
            p99 = float(bucket["p99"])
            mx = float(bucket["max"])
            mean = float(bucket["mean"])
            assert 0.0 <= mean <= mx
            assert 0.0 <= p50 <= p95 <= p99 <= mx


def _assert_row_invariants(row: Mapping[str, Any], *, expected_shots: int) -> None:
    assert row["shots"] == expected_shots
    p = int(row["pass_count"])
    a = int(row["aborted_count"])
    f = int(row["fail_count"])
    assert p + a + f == expected_shots
    assert row["pass_rate"] == pytest.approx(p / expected_shots)
    ah = int(row["abort_headroom_count"])
    ac = int(row["abort_cultivation_timeout_count"])
    ao = int(row["abort_other_count"])
    assert ah + ac + ao == a
    assert row["batch_mode"] == "full_batch"
    _assert_three_stratum_invariants(
        cast(Mapping[str, Any], row["total_cycles"]),
        expected_all=expected_shots,
        expected_passed=p,
        expected_aborted=a,
    )
    _assert_three_stratum_invariants(
        cast(Mapping[str, Any], row["wait_cyc"]),
        expected_all=expected_shots,
        expected_passed=p,
        expected_aborted=a,
    )


def _create_temp_d7_willow_tree(
    root: Path,
    mod: Any,
    *,
    dataset_name: str = "willow_105Q_d7_X_r30",
    source_doi: str | None = None,
    manifest_doi: str | None = None,
    code_distance: int = 7,
    num_rounds: int = 31,
    num_detectors: int = 1440,
    provenance: str = "google_willow_zenodo_real_hardware",
    detector_rounds: list[int] | None = None,
    meta_override: bytes | None = None,
    b8_shots: int = 2,
    b8_override: bytes | None = None,
    omit_path: str | None = None,
) -> tuple[Path, Path]:
    willow_dir = root / "willow"
    synth_hw = cast(dict[str, Any], json.loads(SYNTH_HW_MAP_PATH.read_text(encoding="utf-8")))
    policy_bytes = (json.dumps(synth_hw["policy"], indent=2) + "\n").encode("utf-8")
    stall_bytes = (json.dumps(synth_hw["stall_model"], indent=2) + "\n").encode("utf-8")
    cat_d7_bytes = (json.dumps(synth_hw["catalog"], indent=2) + "\n").encode("utf-8")
    det_rounds = _willow_d7_det_rounds() if detector_rounds is None else detector_rounds
    meta_d7_bytes = (
        (
            json.dumps(
                {
                    "dataset_name": dataset_name,
                    "provenance": provenance,
                    "code_distance": code_distance,
                    "num_rounds": num_rounds,
                    "num_detectors": num_detectors,
                    "detector_rounds": det_rounds,
                    "source_doi": mod.EXTERNAL_DOI if source_doi is None else source_doi,
                },
                indent=2,
            )
            + "\n"
        ).encode("utf-8")
        if meta_override is None
        else meta_override
    )
    b8_d7_bytes = (
        b"\x00" * (((num_detectors + 7) // 8) * b8_shots) if b8_override is None else b8_override
    )

    file_payloads: dict[str, bytes] = {
        mod._REL_D7_META: meta_d7_bytes,
        mod._REL_D7_REAL_B8: b8_d7_bytes,
        mod._REL_D7_CATALOG: cat_d7_bytes,
        mod._REL_POLICY: policy_bytes,
        mod._REL_STALL: stall_bytes,
    }
    assert set(file_payloads.keys()) == set(mod.REQUIRED_WILLOW_CONTRAST_PATHS)

    entries: list[dict[str, Any]] = []
    for rel_path, content in sorted(file_payloads.items()):
        target = willow_dir / Path(*rel_path.split("/"))
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        if rel_path == omit_path:
            continue
        entries.append(
            {
                "path": rel_path,
                "size_bytes": len(content),
                "sha256": f"sha256:{hashlib.sha256(content).hexdigest()}",
            }
        )

    manifest_file = root / "custom_manifest.json"
    _write_json_lf(
        manifest_file,
        {
            "schema_version": "willow_external_manifest_v1",
            "source_doi": mod.EXTERNAL_DOI if manifest_doi is None else manifest_doi,
            "provenance_note": "Temporary test manifest covering Track 2C d=7 contrast files",
            "files": entries,
        },
    )
    return willow_dir, manifest_file


def test_track2c_smoke_cli_determinism_and_worker_parity(
    tmp_path: Path,
) -> None:
    mod = _load_study_module()
    out_w1_a = tmp_path / "w1_a"
    out_w1_b = tmp_path / "w1_b"
    out_w2 = tmp_path / "w2"

    for out_dir, workers in ((out_w1_a, "1"), (out_w1_b, "1"), (out_w2, "2")):
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--smoke",
                "--shots",
                "10",
                "--seed",
                "42",
                "--workers",
                workers,
                "--out-dir",
                str(out_dir),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr
        assert (
            "TRACK2C_OK mode=smoke shots=10 core_cells=11 willow_cells=0 static_v5_rows=120 "
            "fail_count=0 horizon_cap_count=0"
        ) in proc.stdout

    j_a = (out_w1_a / "report.json").read_bytes()
    j_b = (out_w1_b / "report.json").read_bytes()
    j_w2 = (out_w2 / "report.json").read_bytes()
    m_a = (out_w1_a / "report.md").read_bytes()
    m_b = (out_w1_b / "report.md").read_bytes()
    m_w2 = (out_w2 / "report.md").read_bytes()

    for blob in (j_a, j_b, j_w2, m_a, m_b, m_w2):
        assert not blob.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in blob

    assert j_a == j_b == j_w2
    assert m_a == m_b == m_w2

    report = cast(dict[str, Any], json.loads(j_a.decode("utf-8")))
    md_text = m_a.decode("utf-8")
    assert not _contains_key(report, "elapsed_s")
    assert "elapsed_s" not in md_text

    pyproject_obj = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    expected_ver = str(pyproject_obj["project"]["version"])
    assert report["report_version"] == "track2c_cross_modality_study_v1"
    assert report["qt_ltc_version"] == importlib.metadata.version("qt-ltc")
    assert report["pyproject_version"] == expected_ver
    assert report["mode"] == "smoke"
    assert report["core_cell_count"] == 11
    assert report["optional_willow_cell_count"] == 0
    assert report["total_replay_cells"] == 11
    assert report["total_fail_count"] == 0
    assert report["total_fail_horizon_cap_count"] == 0
    assert report["optional_willow_contrast_cells"] == []
    assert report["static_v5_row_count"] == 120
    assert len(report["static_v5_rows"]) == 120
    assert report["refill_supported_in_v1"] is False
    assert report["manifest_sha256"] is None
    assert report["source_doi"] is None
    assert report["external_immutability_precondition"] is None
    assert len(report["v1_observability_limitations"]) >= 5
    assert any("Draft 2020-12" in msg for msg in report["v1_observability_limitations"])

    parts = {row["part"] for row in report["cells"]}
    assert parts == {"A", "B", "C"}
    for row in report["cells"]:
        assert row["dataset_provenance"] == mod.CONTROL_DATASET_PROVENANCE
        assert str(row["raw_mlir_sha256"]).startswith("sha256:")
        assert str(row["effective_raw_mlir_sha256"]).startswith("sha256:")
        assert str(row["stamped_mlir_sha256"]).startswith("sha256:")
        assert row["stamped_mlir_sha256"] != row["effective_raw_mlir_sha256"]
        if row["circuit"] != "multicomp_five_op_prefill_raw":
            assert row["effective_raw_mlir_sha256"] == row["raw_mlir_sha256"]
        _assert_row_invariants(row, expected_shots=10)

    assert "## Core Replay Grid (`cells`)" in md_text
    assert "## Static `V5` Seam-Error Admission Matrix (`static_v5_rows`)" in md_text
    assert "## v1.0 Observability Limitations" in md_text
    assert "Summary Diagnostics | Candidate-Trace Diagnostics" in md_text
    assert "`total_fail_count=0`, `total_fail_horizon_cap_count=0`" in md_text
    assert "External immutability precondition:** None (CI all-zero control mode)." in md_text
    assert "CLI exits `0` once report writes succeed" in md_text
    assert "effective_raw_mlir_sha256" in md_text

    # Every Markdown table row must match its header's column count.
    table_cols: int | None = None
    for line in md_text.splitlines():
        if line.startswith("|") and line.endswith("|"):
            cols = line.count("|") - 1
            if table_cols is None:
                table_cols = cols
            else:
                assert cols == table_cols, f"Inconsistent Markdown table row: {line}"
        else:
            table_cols = None

    # Invalid CLI numeric bounds (lower and upper caps) fail closed with exit 2 and zero outputs.
    for bad_args in (
        ["--shots", "0"],
        ["--shots", str(mod.MAX_SHOTS + 1)],
        ["--shot-offset", "-1"],
        ["--workers", "0"],
        ["--workers", str(mod.MAX_WORKERS + 1)],
    ):
        bad_out = tmp_path / "bad_cli"
        rc_bad = mod.main([*bad_args, "--out-dir", str(bad_out)])
        assert rc_bad == 2
        assert not bad_out.exists()

    with pytest.raises(ValueError, match="shots must be a plain int in"):
        mod.run_track2c_study(shots=mod.MAX_SHOTS + 1, smoke=True)
    with pytest.raises(ValueError, match="workers must be a plain int in"):
        mod.run_track2c_study(shots=1, workers=mod.MAX_WORKERS + 1, smoke=True)


def test_track2c_grid_construction_static_v5_and_calibration() -> None:
    mod = _load_study_module()
    core_specs = mod.build_core_cell_specs(smoke=False)
    assert len(core_specs) == 58

    ids = [s.cell_id for s in core_specs]
    assert len(ids) == len(set(ids))

    by_part: dict[str, int] = {}
    for s in core_specs:
        by_part[s.part] = by_part.get(s.part, 0) + 1
        assert s.batch_mode == "full_batch"
        assert s.dataset_provenance == mod.CONTROL_DATASET_PROVENANCE
        if s.circuit == "multicomp_five_op_prefill_raw":
            assert s.distance == 9
            assert s.dataset == "clean_zero_d9"
        else:
            assert s.distance == 7
            assert s.dataset == "clean_zero_d7"
    assert by_part == {"A": 24, "B": 22, "C": 12}

    willow_specs = mod.build_willow_contrast_specs()
    assert len(willow_specs) == 6
    willow_ids = [s.cell_id for s in willow_specs]
    assert len(willow_ids) == len(set(willow_ids))
    assert set(willow_ids).isdisjoint(set(ids))
    for s in willow_specs:
        assert s.part == "C_willow"
        assert s.circuit == "qft_3q"
        assert s.dataset == "real_willow_d7_x_r30"
        assert s.distance == 7
        assert s.eps_max == 0.75
        assert s.dataset_provenance == mod.EXTERNAL_SYNDROME_PROVENANCE
        assert s.batch_mode == "full_batch"

    # Static V5 matrix: 5 benchmarks x 4 seam errors x 6 eps_max = 120 rows.
    base_hw = mod._load_json_dict(SYNTH_HW_MAP_PATH, label="synthetic_hw_map")
    mc_mod = mod.parse_mlir(mod.MULTICOMP_RAW_MLIR_PATH.read_text(encoding="utf-8"))
    v5_rows = mod.build_static_v5_rows(base_hw_dict=base_hw, multicomp_base_module=mc_mod)
    assert len(v5_rows) == 120

    by_key = {(r["circuit"], r["seam_error_cost"], r["eps_max"]): r for r in v5_rows}
    for row in v5_rows:
        assert row["batch_mode"] == "full_batch"
        if row["admitted"]:
            assert row["verdict"] == "ADMIT"
            assert isinstance(row["T_prog_cyc"], int)
            assert row["eps_wc"] is not None
            assert row["eps_slack"] is not None and row["eps_slack"] >= 0.0
        else:
            assert row["verdict"] == "REJECT"
            assert row["T_prog_cyc"] is None

    # High-error / low-eps_max cells hit V5_BUDGET_EXCEEDED; admitted ceilings pass.
    pbc_rej = by_key[("pbc_five_op", 0.05, 0.05)]
    assert pbc_rej["admitted"] is False
    assert "V5_BUDGET_EXCEEDED" in pbc_rej["diagnostic_codes"]
    assert pbc_rej["eps_slack"] < 0.0

    pbc_ok = by_key[("pbc_five_op", 0.05, 0.10)]
    assert pbc_ok["admitted"] is True
    assert pbc_ok["verdict"] == "ADMIT"
    assert pbc_ok["diagnostic_codes"] == []
    assert pbc_ok["candidate_trace_diagnostic_codes"] == []

    adder_rej = by_key[("adder_4q", 0.05, 0.10)]
    assert adder_rej["admitted"] is False
    assert "V5_BUDGET_EXCEEDED" in adder_rej["diagnostic_codes"]

    adder_ok = by_key[("adder_4q", 0.05, 0.50)]
    assert adder_ok["admitted"] is True
    assert adder_ok["eps_max"] <= 2.0 * adder_ok["eps_wc"]
    assert adder_ok["diagnostic_codes"] == []

    mc_rej = by_key[("multicomp_five_op_prefill_raw", 0.05, 0.05)]
    assert mc_rej["distance"] == 9
    assert mc_rej["admitted"] is False
    assert mc_rej["diagnostic_codes"] == ["ADMIT_NO_FEASIBLE_CANDIDATE", "V5_BUDGET_EXCEEDED"]
    assert "ADMIT_PROFILE_CATALOG_MISSING" in mc_rej["candidate_trace_diagnostic_codes"]
    assert mc_rej["D_buf_cyc"] == 14
    assert mc_rej["eps_wc"] is not None
    assert mc_rej["eps_slack"] is not None and mc_rej["eps_slack"] < 0.0

    mc_ok = by_key[("multicomp_five_op_prefill_raw", 0.05, 0.15)]
    assert mc_ok["distance"] == 9
    assert mc_ok["admitted"] is True
    assert mc_ok["diagnostic_codes"] == []
    assert "V9_PREFILL_POOL_INSUFFICIENT" in mc_ok["candidate_trace_diagnostic_codes"]
    assert "ADMIT_PROFILE_CATALOG_MISSING" in mc_ok["candidate_trace_diagnostic_codes"]

    # Multicomp mutations share raw_mlir_sha256 (source fixture) but get distinct
    # effective_raw_mlir_sha256 and stamped_mlir_sha256 digests.
    mc_raw_text = mod.MULTICOMP_RAW_MLIR_PATH.read_text(encoding="utf-8")
    mc_raw_sha = mod._sha256_text(mc_raw_text)
    mc_trace = cast(dict[str, Any], mod._load_json_dict(mod.MULTICOMP_TRACE_PATH, label="mc_trace"))
    mc_m1 = mod._rewrite_multicomp_module(
        mc_mod, eps_max=0.15, seam_error_cost=0.02, d_eps_drops=mod._PART_B_D_EPS_DROP
    )
    mc_m2 = mod._rewrite_multicomp_module(
        mc_mod, eps_max=0.15, seam_error_cost=0.05, d_eps_drops=mod._PART_B_D_EPS_DROP
    )
    b1 = mod._admit_and_verify_module(
        module=mc_m1,
        raw_mlir_sha256=mc_raw_sha,
        effective_raw_mlir_sha256=mod._sha256_text(mod.canonicalize_mlir(mc_m1)),
        stress_trace_dict=mc_trace,
        source_frontend="mlir_direct",
        context_label="mc_m1",
    )
    b2 = mod._admit_and_verify_module(
        module=mc_m2,
        raw_mlir_sha256=mc_raw_sha,
        effective_raw_mlir_sha256=mod._sha256_text(mod.canonicalize_mlir(mc_m2)),
        stress_trace_dict=mc_trace,
        source_frontend="mlir_direct",
        context_label="mc_m2",
    )
    assert b1.raw_mlir_sha256 == b2.raw_mlir_sha256 == mc_raw_sha
    assert b1.effective_raw_mlir_sha256 != b2.effective_raw_mlir_sha256
    assert b1.stamped_mlir_sha256 != b2.stamped_mlir_sha256

    # Part C calibration: LN_tight tail_scale_ns straddles the D_buf_cyc margin (4800 vs 5028).
    part_c_hw = mod._build_part_c_hw_params(base_hw)
    part_c_bundle = mod._compile_and_admit_step3(
        stem="pbc_five_op",
        eps_max=mod._PART_C_EPS,
        template_hw_dict=part_c_hw,
        active_patches=1,
        resid_tmpl_id=0,
        k_resid=0,
        catalog=part_c_hw["catalog"],
        policy=part_c_hw["policy"],
        stall_model=part_c_hw["stall_model"],
    )
    assert part_c_bundle.d_buf_cyc == 15
    assert part_c_bundle.d_buf_margin_ns == 5028
    ln_tight_scales = [
        lm.tail_scale_ns for name, lm, _topo in mod._PART_C_LATENCY_MODELS if "LN_tight" in name
    ]
    assert ln_tight_scales == [4800.0, 4800.0]
    for scale_ns in ln_tight_scales:
        assert 0.0 < (part_c_bundle.d_buf_margin_ns - scale_ns) < 500.0


def test_track2c_regime_behavior_and_observability_invariants() -> None:
    mod = _load_study_module()
    report = mod.run_track2c_study(
        shots=30,
        shot_offset=0,
        seed=42,
        workers=1,
        smoke=True,
    )
    assert report["core_cell_count"] == 11
    by_id = {row["cell_id"]: row for row in report["cells"]}

    for row in report["cells"]:
        _assert_row_invariants(row, expected_shots=30)

    # Part A I2_k1_a2_w2 triggers CULTIVATION_WAIT_TIMEOUT on multi-attempt shots.
    i2_row = by_id["A:pbc_five_op:clean_zero_d7:eps0.05:L0_clean:I2_k1_a2_w2"]
    assert i2_row["abort_cultivation_timeout_count"] > 0
    assert (
        i2_row["wait_cyc"]["aborted"]["sample_count"] == i2_row["abort_cultivation_timeout_count"]
    )
    assert i2_row["wait_cyc"]["aborted"]["max"] >= 2.0
    assert i2_row["T_expire_cyc"] == 1397
    assert i2_row["d_eps_drop"] == pytest.approx(0.02)

    # Part A I3_k4_a2_w10 emits ROTATE_SLOT Tier-1 discards.
    i3_row = by_id["A:pbc_five_op:clean_zero_d7:eps0.05:L0_clean:I3_k4_a2_w10"]
    assert i3_row["rotate_slot_effects_total"] > 0
    assert i3_row["tier1_incidents_total"] > 0
    assert i3_row["pass_count"] == 30

    # Part A I1_k1_a2_w10 under L2_ln_5pct produces HEADROOM_EXHAUSTED aborts.
    i1_l2 = by_id["A:pbc_five_op:clean_zero_d7:eps0.05:L2_ln_5pct:I1_k1_a2_w10"]
    assert i1_l2["abort_headroom_count"] > 0

    # Part B adder_4q err=0.05 / eps_max=0.50 clean run enters DEGRADED.
    adder_clean = by_id["B:adder_4q:clean_zero_d7:eps0.50:err0.05:L0_clean:full_batch"]
    assert adder_clean["pass_count"] == 30
    assert adder_clean["degraded_final_count"] == 30
    assert adder_clean["eps_max"] <= 2.0 * adder_clean["eps_wc"]

    # Part B multicomp d=9 binds clean_zero_d9 cleanly and enters DEGRADED.
    mc_clean = by_id[
        "B:multicomp_five_op_prefill_raw:clean_zero_d9:eps0.15:err0.05:L0_clean:full_batch"
    ]
    assert mc_clean["distance"] == 9
    assert mc_clean["dataset"] == "clean_zero_d9"
    assert mc_clean["pass_count"] == 30
    assert mc_clean["degraded_final_count"] == 30

    # Part C Pareto_5pct triggers HEADROOM_EXHAUSTED aborts while R0_clean stays 30/30.
    c_clean = by_id["C:pbc_five_op:clean_zero_d7:eps0.05:R0_clean:C0_disabled"]
    assert c_clean["pass_count"] == 30
    assert c_clean["aborted_count"] == 0
    assert c_clean["total_cycles"]["aborted"]["sample_count"] == 0
    assert c_clean["total_cycles"]["aborted"]["p50"] is None

    c_par = by_id["C:pbc_five_op:clean_zero_d7:eps0.05:Pareto_5pct:C0_disabled"]
    assert c_par["abort_headroom_count"] > 0

    # Strict kv int parser handles valid formats and rejects malformed payloads.
    assert (
        mod._require_kv_int(
            "CULTIVATION_ACCEPTED:op=5:wave=2:factory=3:wait_cyc=14",
            prefix="CULTIVATION_ACCEPTED:",
            key="wait_cyc",
            sep=":",
        )
        == 14
    )
    assert (
        mod._require_kv_int(
            "op=5;active_wait_cyc=28;max_wait_cyc=28;waves=4",
            prefix="op=",
            key="active_wait_cyc",
            sep=";",
        )
        == 28
    )
    for bad_text, prefix, key, sep in (
        ("WRONG:wait_cyc=14", "CULTIVATION_ACCEPTED:", "wait_cyc", ":"),
        ("CULTIVATION_ACCEPTED:op=5:wait_cyc=abc", "CULTIVATION_ACCEPTED:", "wait_cyc", ":"),
        ("op=5;active_wait_cyc=-1", "op=", "active_wait_cyc", ";"),
    ):
        with pytest.raises(RuntimeError):
            mod._require_kv_int(bad_text, prefix=prefix, key=key, sep=sep)


def test_track2c_worker_error_fidelity_cancel_and_broken_pool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    base_hw = mod._load_json_dict(SYNTH_HW_MAP_PATH, label="synthetic_hw_map")
    part_a_hw = mod._build_trapped_ion_hw_params(base_hw)
    bundle = mod._compile_and_admit_step3(
        stem="pbc_five_op",
        eps_max=mod._PART_A_EPS,
        template_hw_dict=part_a_hw,
        active_patches=1,
        resid_tmpl_id=0,
        k_resid=0,
        catalog=part_a_hw["catalog"],
        policy=part_a_hw["policy"],
        stall_model=part_a_hw["stall_model"],
    )
    spec = mod.build_core_cell_specs(smoke=True)[0]
    shots = mod._build_all_zero_shots(shots=2, shot_offset=0, num_rounds=31)
    ok_task = mod._ReplayCellTask(index=1, spec=spec, bundle=bundle, shots=shots, seed=7)
    bad_bundle = replace(bundle, stamped_mlir="not valid mlir")
    bad_task = mod._ReplayCellTask(index=0, spec=spec, bundle=bad_bundle, shots=shots, seed=7)

    # 1. Real spawned ProcessPoolExecutor(max_workers=2) preserves LtcError class/code.
    spawn_code = (
        "from dataclasses import replace; "
        "import run_track2c_cross_modality_study as mod; "
        "base_hw = mod._load_json_dict(mod.SYNTH_HW_MAP_PATH, label='synthetic_hw_map'); "
        "part_a_hw = mod._build_trapped_ion_hw_params(base_hw); "
        "bundle = mod._compile_and_admit_step3("
        "stem='pbc_five_op', eps_max=mod._PART_A_EPS, template_hw_dict=part_a_hw, "
        "active_patches=1, resid_tmpl_id=0, k_resid=0, catalog=part_a_hw['catalog'], "
        "policy=part_a_hw['policy'], stall_model=part_a_hw['stall_model']); "
        "spec = mod.build_core_cell_specs(smoke=True)[0]; "
        "shots = mod._build_all_zero_shots(shots=2, shot_offset=0, num_rounds=31); "
        "bad = mod._ReplayCellTask(index=0, spec=spec, "
        "bundle=replace(bundle, stamped_mlir='not valid mlir'), shots=shots, seed=7); "
        "ok = mod._ReplayCellTask(index=1, spec=spec, bundle=bundle, shots=shots, seed=7); "
        "mod._run_tasks([bad, ok], workers=2, t0=0.0)"
    )
    spawn_env = dict(os.environ)
    scripts_dir = str(REPO_ROOT / "scripts")
    existing_pp = spawn_env.get("PYTHONPATH", "")
    spawn_env["PYTHONPATH"] = (
        f"{scripts_dir}{os.pathsep}{existing_pp}" if existing_pp else scripts_dir
    )
    proc = subprocess.run(
        [sys.executable, "-c", spawn_code],
        cwd=str(REPO_ROOT),
        env=spawn_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "BrokenProcessPool" not in proc.stderr
    assert "LtcError [" in proc.stderr

    # 2. _execute_replay_cell_task_safe preserves FrontendError and LtcError payloads.
    def _raise_fe(_task: Any) -> dict[str, Any]:
        raise FrontendError("FRONTEND_PARSE_ERROR", "bad syntax", location="line 1, col 1")

    monkeypatch.setattr(mod, "_run_replay_cell", _raise_fe)
    fe_out = mod._execute_replay_cell_task_safe(ok_task)
    assert isinstance(fe_out, mod._WorkerTaskError)
    assert fe_out.exc_class == "FrontendError"
    assert fe_out.error_code == "FRONTEND_PARSE_ERROR"
    assert "FrontendError [FRONTEND_PARSE_ERROR]" in mod._format_worker_error(fe_out)

    def _raise_ltc(_task: Any) -> dict[str, Any]:
        raise LtcError.create(ErrorCode.PARSE_MLIR_SYNTAX, "PARSE", "broken IR")

    monkeypatch.setattr(mod, "_run_replay_cell", _raise_ltc)
    ltc_out = mod._execute_replay_cell_task_safe(ok_task)
    assert isinstance(ltc_out, mod._WorkerTaskError)
    assert ltc_out.exc_class == "LtcError"
    assert ltc_out.error_code == ErrorCode.PARSE_MLIR_SYNTAX.value

    # 3. workers=1 wraps unexpected exceptions symmetrically with workers>1.
    def _raise_key_error(_task: Any) -> dict[str, Any]:
        raise KeyError("boom_key")

    monkeypatch.setattr(mod, "_run_replay_cell", _raise_key_error)
    with pytest.raises(RuntimeError, match=r"KeyError: 'boom_key'"):
        mod._run_tasks([ok_task], workers=1, t0=0.0)

    # 4. Cancellation path calls pending.cancel() and shutdown(wait=True, cancel_futures=True).
    events: list[tuple[str, Any]] = []

    class _FakeFuture:
        def __init__(self, outcome: Any) -> None:
            self._outcome = outcome

        def result(self) -> Any:
            return self._outcome

        def cancel(self) -> bool:
            events.append(("cancel", None))
            return True

    class _FakeExecutor:
        def __init__(self, max_workers: int) -> None:
            events.append(("init", max_workers))

        def submit(self, _fn: Any, task: Any) -> _FakeFuture:
            if task.index == 0:
                return _FakeFuture(fe_out)
            return _FakeFuture((task.index, {"cell_id": "ok", "pass_count": 1, "shots": 1}))

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            events.append(("shutdown", (wait, cancel_futures)))

    monkeypatch.setattr(mod.concurrent.futures, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(mod.concurrent.futures, "as_completed", lambda futs: list(futs))
    with pytest.raises(RuntimeError, match=r"FrontendError \[FRONTEND_PARSE_ERROR\]"):
        mod._run_tasks([bad_task, ok_task], workers=2, t0=0.0)
    assert ("cancel", None) in events
    assert ("shutdown", (True, True)) in events

    # 5. BrokenProcessPool -> [WORKER_POOL_ERROR] exit 2 with zero outputs.
    def _raise_bpp(**_kwargs: Any) -> dict[str, Any]:
        raise BrokenProcessPool("pool crashed")

    monkeypatch.setattr(mod, "run_track2c_study", _raise_bpp)
    out_bpp = tmp_path / "bpp_fail"
    rc_bpp = mod.main(["--smoke", "--shots", "1", "--out-dir", str(out_bpp)])
    assert rc_bpp == 2
    assert "[WORKER_POOL_ERROR]" in capsys.readouterr().err
    assert not out_bpp.exists()

    # 6. PackageNotFoundError -> clean exit 2 with zero outputs.
    def _missing_pkg(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("qt-ltc")

    monkeypatch.undo()
    monkeypatch.setattr(mod.importlib.metadata, "version", _missing_pkg)
    out_pkg = tmp_path / "pkg_fail"
    rc_pkg = mod.main(["--smoke", "--shots", "1", "--out-dir", str(out_pkg)])
    assert rc_pkg == 2
    assert "not installed" in capsys.readouterr().err
    assert not out_pkg.exists()


def test_track2c_optional_willow_contrast_happy_and_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_temp_d7_willow_tree(tmp_path / "happy", mod, b8_shots=2)
    expected_sha = f"sha256:{hashlib.sha256(manifest_file.read_bytes()).hexdigest()}"

    out_ok = tmp_path / "out_ok"
    rc_ok = mod.main(
        [
            "--smoke",
            "--shots",
            "2",
            "--seed",
            "42",
            "--workers",
            "1",
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_ok),
        ]
    )
    assert rc_ok == 0
    assert "willow_cells=6" in capsys.readouterr().out
    report = cast(dict[str, Any], json.loads((out_ok / "report.json").read_text(encoding="utf-8")))
    assert report["core_cell_count"] == 11
    assert report["optional_willow_cell_count"] == 6
    assert report["total_replay_cells"] == 17
    assert report["manifest_sha256"] == expected_sha
    assert report["source_doi"] == mod.EXTERNAL_DOI
    assert report["external_immutability_precondition"] == mod.EXTERNAL_IMMUTABILITY_PRECONDITION
    ok_md = (out_ok / "report.md").read_text(encoding="utf-8")
    assert mod.EXTERNAL_IMMUTABILITY_PRECONDITION in ok_md
    assert len(report["optional_willow_contrast_cells"]) == 6
    for row in report["optional_willow_contrast_cells"]:
        assert row["part"] == "C_willow"
        assert row["dataset_provenance"] == mod.EXTERNAL_SYNDROME_PROVENANCE
        _assert_row_invariants(row, expected_shots=2)

    # Requesting more shots than available in .b8 fails closed with [EXTERNAL_MANIFEST_ERROR].
    out_short = tmp_path / "out_short"
    rc_short = mod.main(
        [
            "--smoke",
            "--shots",
            "5",
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_short),
        ]
    )
    assert rc_short == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_short.exists()

    # Excessive --shot-offset hitting load_b8_shots ValueError -> [EXTERNAL_MANIFEST_ERROR].
    out_off = tmp_path / "out_off"
    rc_off = mod.main(
        [
            "--smoke",
            "--shots",
            "1",
            "--shot-offset",
            "10",
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_off),
        ]
    )
    assert rc_off == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_off.exists()

    # Missing manifest file -> [EXTERNAL_MANIFEST_ERROR] exit 2, zero outputs.
    out_missing = tmp_path / "out_missing"
    rc_missing = mod.main(
        [
            "--smoke",
            "--shots",
            "1",
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(tmp_path / "no_such_manifest.json"),
            "--out-dir",
            str(out_missing),
        ]
    )
    assert rc_missing == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_missing.exists()

    # Manifest schema/path/digest/DOI/size/hash negative cases.
    base_manifest = cast(dict[str, Any], json.loads(manifest_file.read_text(encoding="utf-8")))
    bad_sv = tmp_path / "bad_sv.json"
    _write_json_lf(bad_sv, {**base_manifest, "schema_version": "wrong_v0"})
    with pytest.raises(mod.ExternalManifestError, match="schema_version"):
        mod.load_external_manifest(bad_sv)

    bad_dup = tmp_path / "bad_dup.json"
    _write_json_lf(
        bad_dup,
        {**base_manifest, "files": [base_manifest["files"][0], base_manifest["files"][0]]},
    )
    with pytest.raises(mod.ExternalManifestError, match="Duplicate"):
        mod.load_external_manifest(bad_dup)

    for bad_path in ("../escape.b8", "/abs/path.b8", "a\\b.b8", "C:/drive/x.b8"):
        p = tmp_path / "bad_path.json"
        bad_entry = {**base_manifest["files"][0], "path": bad_path}
        _write_json_lf(p, {**base_manifest, "files": [bad_entry]})
        with pytest.raises(mod.ExternalManifestError):
            mod.load_external_manifest(p)

    for bad_entry in (
        {**base_manifest["files"][0], "sha256": "sha256:ZZZZ"},
        {**base_manifest["files"][0], "size_bytes": True},
        {**base_manifest["files"][0], "size_bytes": -1},
    ):
        p = tmp_path / "bad_entry.json"
        _write_json_lf(p, {**base_manifest, "files": [bad_entry]})
        with pytest.raises(mod.ExternalManifestError):
            mod.load_external_manifest(p)

    # Missing required path via CLI -> [EXTERNAL_MANIFEST_ERROR] exit 2, zero outputs.
    omit_dir, omit_manifest = _create_temp_d7_willow_tree(
        tmp_path / "omit", mod, omit_path=mod._REL_D7_REAL_B8
    )
    out_omit = tmp_path / "out_omit"
    rc_omit = mod.main(
        [
            "--smoke",
            "--shots",
            "1",
            "--willow-dir",
            str(omit_dir),
            "--manifest",
            str(omit_manifest),
            "--out-dir",
            str(out_omit),
        ]
    )
    assert rc_omit == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_omit.exists()

    # Wrong DOI and metadata mismatches via CLI -> [EXTERNAL_MANIFEST_ERROR] exit 2, zero outputs.
    missing_prov_bytes = (
        json.dumps(
            {
                "dataset_name": "willow_105Q_d7_X_r30",
                "code_distance": 7,
                "num_rounds": 31,
                "num_detectors": 1440,
                "detector_rounds": _willow_d7_det_rounds(),
                "source_doi": mod.EXTERNAL_DOI,
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    for label, overrides in (
        ("bad_doi", {"manifest_doi": "10.5281/zenodo.99999999"}),
        ("bad_meta_doi", {"source_doi": "10.5281/zenodo.99999999"}),
        ("bad_ds", {"dataset_name": "wrong_ds"}),
        ("bad_dist", {"code_distance": 5}),
        ("bad_rounds", {"num_rounds": 15, "detector_rounds": [0] * 1440}),
        ("bad_prov", {"provenance": "synthetic"}),
        ("bad_dets", {"num_detectors": 1441, "detector_rounds": [0] * 1441}),
        ("bad_det_rounds", {"detector_rounds": [0] * 1440}),
        ("bad_meta_parse", {"num_rounds": 15}),
        ("bad_meta_missing_key", {"meta_override": missing_prov_bytes}),
        ("bad_meta_invalid_json", {"meta_override": b"{bad json\n"}),
        ("bad_meta_invalid_utf8", {"meta_override": b"\xff\xfe\x00\x00"}),
        ("bad_b8_truncated", {"b8_override": b"\x00" * 17}),
    ):
        bad_dir, bad_mf = _create_temp_d7_willow_tree(tmp_path / label, mod, **overrides)
        out_bad = tmp_path / f"out_{label}"
        rc_bad = mod.main(
            [
                "--smoke",
                "--shots",
                "1",
                "--willow-dir",
                str(bad_dir),
                "--manifest",
                str(bad_mf),
                "--out-dir",
                str(out_bad),
            ]
        )
        assert rc_bad == 2
        err_text = capsys.readouterr().err
        assert "[EXTERNAL_MANIFEST_ERROR]" in err_text
        if label.startswith("bad_meta_") and label != "bad_meta_doi":
            assert "Failed to load external d=7 metadata" in err_text
        if label == "bad_b8_truncated":
            assert "Failed to load external d=7 .b8 shots" in err_text
        assert not out_bad.exists()

    # Tampered file size, SHA-256 mismatch, and missing file.
    pol_path = willow_dir / Path(*mod._REL_POLICY.split("/"))
    orig_pol = pol_path.read_bytes()
    pol_path.write_bytes(orig_pol + b" ")
    with pytest.raises(mod.ExternalManifestError, match="Size mismatch"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    pol_path.write_bytes(b"X" + orig_pol[1:])
    with pytest.raises(mod.ExternalManifestError, match="SHA-256 mismatch"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    pol_path.unlink()
    with pytest.raises(mod.ExternalManifestError, match="Missing external manifest file"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    pol_path.write_bytes(orig_pol)

    # Resolved-path escape outside --willow-dir.
    orig_resolve = Path.resolve

    def _escape_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "policy.json":
            return (tmp_path / "outside.json").resolve()
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _escape_resolve)
    with pytest.raises(mod.ExternalManifestError, match="escapes"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    monkeypatch.undo()

    # Post-load TOCTOU modification detected -> [EXTERNAL_MANIFEST_ERROR] exit 2, zero outputs.
    orig_verify = mod.verify_external_manifest
    calls = {"n": 0}

    def _toctou_verify(wdir: Path, mpath: Path) -> Any:
        calls["n"] += 1
        manifest, digest = orig_verify(wdir, mpath)
        if calls["n"] >= 2:
            return manifest, "sha256:" + ("0" * 64)
        return manifest, digest

    monkeypatch.setattr(mod, "verify_external_manifest", _toctou_verify)
    out_toctou = tmp_path / "out_toctou"
    rc_toctou = mod.main(
        [
            "--smoke",
            "--shots",
            "1",
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_toctou),
        ]
    )
    assert rc_toctou == 2
    err_toctou = capsys.readouterr().err
    assert "[EXTERNAL_MANIFEST_ERROR]" in err_toctou
    assert "modified during load" in err_toctou
    assert not out_toctou.exists()


def test_track2c_transactional_write_outputs_and_fd_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    report = mod.run_track2c_study(shots=1, seed=7, workers=1, smoke=True)
    out_dir = tmp_path / "tx"
    out_json, out_md = mod._write_outputs(report, out_dir=out_dir)
    old_json = out_json.read_bytes()
    assert out_md.is_file()

    orig_replace = os.replace

    def _fail_md_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == out_md:
            raise OSError("md replace failed")
        orig_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_md_replace)
    with pytest.raises(OSError, match="md replace failed"):
        mod._write_outputs({**report, "seed": 999}, out_dir=out_dir)
    assert out_json.read_bytes() == old_json
    assert sorted(p.name for p in out_dir.iterdir()) == ["report.json", "report.md"]

    def _fail_double(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == out_md:
            raise OSError("md failed")
        if Path(src).suffix == ".bak":
            raise OSError("restore failed")
        orig_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_double)
    with pytest.raises(OSError, match="backup retained"):
        mod._write_outputs({**report, "seed": 999}, out_dir=out_dir)
    retained = list(out_dir.glob("*.bak"))
    assert len(retained) == 1
    assert retained[0].read_bytes() == old_json

    closed_fds: list[int] = []
    orig_close = os.close

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    def _fail_fdopen(_fd: int, _mode: str) -> Any:
        raise OSError("fdopen failed")

    monkeypatch.setattr(mod.os, "close", _spy_close)
    monkeypatch.setattr(mod.os, "fdopen", _fail_fdopen)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    with pytest.raises(OSError, match="fdopen failed"):
        mod._stage_temp_bytes(stage_dir / "x.json", b"{}\n", suffix=".tmp")
    assert len(closed_fds) == 1
    assert list(stage_dir.iterdir()) == []


def test_track2c_nonzero_failure_totals_and_plain_int_bounds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()

    # Plain-int API validation rejects booleans and floats directly.
    for kwargs in (
        {"shots": True},
        {"shots": 1.5},
        {"workers": False},
        {"workers": 1.5},
        {"shot_offset": True},
        {"shot_offset": 0.5},
        {"seed": True},
        {"seed": False},
        {"seed": 1.5},
    ):
        with pytest.raises(ValueError, match="plain int"):
            mod.run_track2c_study(**cast(dict[str, Any], {"smoke": True, **kwargs}))

    # Nonzero empirical fail_count / fail_horizon_cap_count propagate cleanly to
    # JSON, Markdown, and stdout while main() still exits 0 per documented policy.
    orig_run_tasks = mod._run_tasks

    def _inject_failures(tasks: Any, *, workers: int, t0: float) -> list[dict[str, Any]]:
        rows = cast(list[dict[str, Any]], orig_run_tasks(tasks, workers=workers, t0=t0))
        rows[0] = {
            **rows[0],
            "pass_count": 1,
            "aborted_count": 0,
            "abort_headroom_count": 0,
            "abort_cultivation_timeout_count": 0,
            "abort_other_count": 0,
            "fail_count": 2,
            "fail_horizon_cap_count": 1,
            "pass_rate": 1 / 3,
            "total_cycles": mod._three_stratum_summary([10.0, 20.0, 30.0], [10.0], []),
            "wait_cyc": mod._three_stratum_summary([0.0, 0.0, 0.0], [0.0], []),
        }
        rows[1] = {
            **rows[1],
            "pass_count": 2,
            "aborted_count": 0,
            "abort_headroom_count": 0,
            "abort_cultivation_timeout_count": 0,
            "abort_other_count": 0,
            "fail_count": 1,
            "fail_horizon_cap_count": 0,
            "pass_rate": 2 / 3,
            "total_cycles": mod._three_stratum_summary([10.0, 20.0, 30.0], [10.0, 20.0], []),
            "wait_cyc": mod._three_stratum_summary([0.0, 0.0, 0.0], [0.0, 0.0], []),
        }
        return rows

    monkeypatch.setattr(mod, "_run_tasks", _inject_failures)
    out_dir = tmp_path / "nonzero_fails"
    rc = mod.main(["--smoke", "--shots", "3", "--workers", "1", "--out-dir", str(out_dir)])
    assert rc == 0
    stdout_text = capsys.readouterr().out
    assert "fail_count=3 horizon_cap_count=1" in stdout_text
    report = cast(dict[str, Any], json.loads((out_dir / "report.json").read_text(encoding="utf-8")))
    for row in report["cells"]:
        _assert_row_invariants(row, expected_shots=3)
    assert report["total_fail_count"] == 3
    assert report["total_fail_horizon_cap_count"] == 1
    md_text = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "`total_fail_count=3`, `total_fail_horizon_cap_count=1`" in md_text
