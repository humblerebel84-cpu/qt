from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.frontend.types import FrontendError, HardwareMap
from qt_ltc.sim.zenodo_replay import (
    HeavyTailLatencyModel,
    ReplaySummary,
    SyndromeShot,
    ZenodoDatasetMeta,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = REPO_ROOT / "scripts" / "willow_external_manifest.json"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_track1_latency_study.py"
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
SYNTH_HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"


def _load_study_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_track1_latency_study", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _write_json_lf(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(payload, indent=2) + "\n").encode("utf-8"))


def _willow_det_rounds(boundary: int, bulk: int) -> list[int]:
    rounds = [0] * boundary
    for r in range(1, 30):
        rounds.extend([r] * bulk)
    rounds.extend([30] * boundary)
    return rounds


def _create_complete_temp_willow_tree(
    root: Path,
    mod: Any,
    *,
    omit_path: str | None = None,
    source_doi: str | None = None,
) -> tuple[Path, Path]:
    willow_dir = root / "willow"
    synth_hw = cast(dict[str, Any], json.loads(SYNTH_HW_MAP_PATH.read_text(encoding="utf-8")))
    policy_bytes = (json.dumps(synth_hw["policy"], indent=2) + "\n").encode("utf-8")
    stall_bytes = (json.dumps(synth_hw["stall_model"], indent=2) + "\n").encode("utf-8")
    cat_d7_bytes = (json.dumps(synth_hw["catalog"], indent=2) + "\n").encode("utf-8")
    cat_d5_entry = json.loads(json.dumps(synth_hw["catalog"]["7"]))
    cat_d5_entry["profile"]["d"] = 5
    cat_d5_entry["template_lut_sym"] = "lut_sc_grid_2d_d5_syn"
    for tmpl in cat_d5_entry["template_lut"]:
        tmpl["d_eff"] = min(int(tmpl["d_eff"]), 5)
    cat_d5_bytes = (json.dumps({"5": cat_d5_entry}, indent=2) + "\n").encode("utf-8")

    # Minimal valid metadata/binary placeholders matching external Willow 31-round geometry.
    d5_det_rounds = _willow_det_rounds(12, 24)
    d7_det_rounds = _willow_det_rounds(24, 48)
    meta_d5_bytes = (
        json.dumps(
            {
                "dataset_name": "real_willow_d5_x_r30",
                "provenance": "google_willow_zenodo_real_hardware",
                "code_distance": 5,
                "num_rounds": 31,
                "num_detectors": 720,
                "detector_rounds": d5_det_rounds,
                "source_doi": mod.EXTERNAL_DOI,
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    meta_d7_bytes = (
        json.dumps(
            {
                "dataset_name": "real_willow_d7_x_r30",
                "provenance": "google_willow_zenodo_real_hardware",
                "code_distance": 7,
                "num_rounds": 31,
                "num_detectors": 1440,
                "detector_rounds": d7_det_rounds,
                "source_doi": mod.EXTERNAL_DOI,
            },
            indent=2,
        )
        + "\n"
    ).encode("utf-8")
    b8_d5_bytes = b"\x00" * (720 // 8 * 2)
    b8_d7_bytes = b"\x00" * (1440 // 8 * 2)

    file_payloads: dict[str, bytes] = {
        mod._REL_D5_META: meta_d5_bytes,
        mod._REL_D5_REAL_B8: b8_d5_bytes,
        mod._REL_D5_ZERO_B8: b8_d5_bytes,
        mod._REL_D5_CATALOG: cat_d5_bytes,
        mod._REL_D7_META: meta_d7_bytes,
        mod._REL_D7_REAL_B8: b8_d7_bytes,
        mod._REL_D7_ZERO_B8: b8_d7_bytes,
        mod._REL_D7_CATALOG: cat_d7_bytes,
        mod._REL_POLICY: policy_bytes,
        mod._REL_STALL: stall_bytes,
    }
    assert set(file_payloads.keys()) == set(mod.REQUIRED_EXTERNAL_PATHS)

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
            "source_doi": mod.EXTERNAL_DOI if source_doi is None else source_doi,
            "provenance_note": "Temporary test manifest covering required paths",
            "files": entries,
        },
    )
    return willow_dir, manifest_file


def test_manifest_schema_has_no_dataset_payload_and_valid_hashes() -> None:
    mod = _load_study_module()
    manifest = cast(dict[str, Any], json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))
    assert manifest["schema_version"] == "willow_external_manifest_v1"
    assert manifest["source_doi"] == "10.5281/zenodo.13273331"
    assert isinstance(manifest["provenance_note"], str) and manifest["provenance_note"].strip()
    files = cast(list[dict[str, Any]], manifest["files"])
    assert len(files) == 10
    seen: set[str] = set()
    for entry in files:
        rel = str(entry["path"])
        assert rel not in seen
        seen.add(rel)
        assert not rel.startswith("/")
        assert "\\" not in rel
        assert ".." not in rel.split("/")
        assert isinstance(entry["size_bytes"], int) and not isinstance(entry["size_bytes"], bool)
        assert entry["size_bytes"] >= 0
        digest = str(entry["sha256"])
        assert digest.startswith("sha256:") and len(digest) == 71
        assert all(("0" <= ch <= "9") or ("a" <= ch <= "f") for ch in digest[7:])
    assert seen == set(mod.REQUIRED_EXTERNAL_PATHS)

    tracked_b8 = subprocess.run(
        ["git", "ls-files", "*.b8"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert tracked_b8 == ["tests/fixtures/sim/willow_schema_sample.b8"]


def test_custom_manifest_missing_required_path_rejected_before_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(
        tmp_path,
        mod,
        omit_path=mod._REL_D5_ZERO_B8,
    )
    out_json = tmp_path / "out" / "report.json"

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("verify_external_manifest/pipeline must not run when path is omitted")

    monkeypatch.setattr(mod, "verify_external_manifest", _forbidden)
    monkeypatch.setattr(mod, "load_zenodo_meta", _forbidden)

    with pytest.raises(mod.ExternalManifestError, match=mod._REL_D5_ZERO_B8):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42)

    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 2
    assert "EXTERNAL_MANIFEST_ERROR" in capsys.readouterr().err
    assert not out_json.exists()


def test_custom_manifest_wrong_doi_rejected_before_pipeline(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(
        tmp_path,
        mod,
        source_doi="10.5281/zenodo.99999999",
    )
    out_json = tmp_path / "out" / "report.json"

    def _forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("verify_external_manifest/pipeline must not run on wrong DOI")

    monkeypatch.setattr(mod, "verify_external_manifest", _forbidden)
    monkeypatch.setattr(mod, "load_zenodo_meta", _forbidden)

    with pytest.raises(mod.ExternalManifestError, match="source_doi mismatch"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42)

    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 2
    assert "source_doi mismatch" in capsys.readouterr().err
    assert not out_json.exists()


@pytest.mark.parametrize(
    ("name", "payload", "match"),
    [
        (
            "bad_schema_version",
            {
                "schema_version": "wrong_v99",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [{"path": "a.b8", "size_bytes": 1, "sha256": f"sha256:{'a' * 64}"}],
            },
            "schema_version",
        ),
        (
            "duplicate_paths",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [
                    {"path": "a.b8", "size_bytes": 1, "sha256": f"sha256:{'a' * 64}"},
                    {"path": "a.b8", "size_bytes": 1, "sha256": f"sha256:{'a' * 64}"},
                ],
            },
            "Duplicate manifest path",
        ),
        (
            "traversal_path",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [{"path": "../a.b8", "size_bytes": 1, "sha256": f"sha256:{'a' * 64}"}],
            },
            "unsafe segment",
        ),
        (
            "absolute_path",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [{"path": "/etc/passwd", "size_bytes": 1, "sha256": f"sha256:{'a' * 64}"}],
            },
            "must be relative",
        ),
        (
            "backslash_path",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [{"path": r"sub\a.b8", "size_bytes": 1, "sha256": f"sha256:{'a' * 64}"}],
            },
            "Invalid manifest relative path",
        ),
        (
            "malformed_sha256",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [{"path": "a.b8", "size_bytes": 1, "sha256": f"sha256:{'A' * 64}"}],
            },
            "sha256:<64-hex>",
        ),
        (
            "bool_size",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": [{"path": "a.b8", "size_bytes": True, "sha256": f"sha256:{'a' * 64}"}],
            },
            "non-negative int",
        ),
        (
            "non_object_entry",
            {
                "schema_version": "willow_external_manifest_v1",
                "source_doi": "10.5281/zenodo.13273331",
                "provenance_note": "note",
                "files": ["not-an-object"],
            },
            "must be an object",
        ),
    ],
)
def test_load_external_manifest_rejects_malformed_entries(
    tmp_path: Path,
    name: str,
    payload: dict[str, Any],
    match: str,
) -> None:
    mod = _load_study_module()
    bad_manifest = tmp_path / f"{name}.json"
    _write_json_lf(bad_manifest, payload)
    with pytest.raises(mod.ExternalManifestError, match=match):
        mod.load_external_manifest(bad_manifest)


def test_verify_external_manifest_fails_closed_on_missing_or_tampered_file(
    tmp_path: Path,
) -> None:
    mod = _load_study_module()
    willow_dir = tmp_path / "willow"
    sample_rel = "sub/sample.b8"
    sample_file = willow_dir / "sub" / "sample.b8"
    sample_file.parent.mkdir(parents=True)
    payload = b"0123456789abcdef"
    sample_file.write_bytes(payload)
    digest = f"sha256:{hashlib.sha256(payload).hexdigest()}"

    manifest_file = tmp_path / "mini_manifest.json"
    _write_json_lf(
        manifest_file,
        {
            "schema_version": "willow_external_manifest_v1",
            "source_doi": "10.5281/zenodo.13273331",
            "provenance_note": "Mini test manifest",
            "files": [
                {
                    "path": sample_rel,
                    "size_bytes": len(payload),
                    "sha256": digest,
                }
            ],
        },
    )

    verified = mod.verify_external_manifest(willow_dir, manifest_file)
    assert len(verified.files) == 1

    out_json = tmp_path / "out" / "report.json"

    # 1. Missing file fails closed with exit 2 and no partial output.
    sample_file.unlink()
    with pytest.raises(mod.ExternalManifestError, match="Missing external manifest file"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    assert (
        mod.main(
            [
                "--willow-dir",
                str(willow_dir),
                "--manifest",
                str(manifest_file),
                "--out-json",
                str(out_json),
            ]
        )
        == 2
    )
    assert not out_json.exists()

    # 2. Truncated file (size mismatch) fails closed with exit 2 and no partial output.
    sample_file.write_bytes(payload[:-1])
    with pytest.raises(mod.ExternalManifestError, match="Size mismatch"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    assert (
        mod.main(
            [
                "--willow-dir",
                str(willow_dir),
                "--manifest",
                str(manifest_file),
                "--out-json",
                str(out_json),
            ]
        )
        == 2
    )
    assert not out_json.exists()

    # 3. 1-byte tampered file (same length, SHA-256 mismatch) fails closed with exit 2.
    tampered = bytes([payload[0] ^ 0xFF]) + payload[1:]
    sample_file.write_bytes(tampered)
    with pytest.raises(mod.ExternalManifestError, match="SHA-256 mismatch"):
        mod.verify_external_manifest(willow_dir, manifest_file)
    assert (
        mod.main(
            [
                "--willow-dir",
                str(willow_dir),
                "--manifest",
                str(manifest_file),
                "--out-json",
                str(out_json),
            ]
        )
        == 2
    )
    assert not out_json.exists()


def test_output_collision_and_transactional_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()

    # 1. Colliding --out-json and --out-md (including relative alias) fails closed with exit 2.
    out_dir = tmp_path / "collide"
    out_dir.mkdir()
    same_a = out_dir / "report.out"
    same_b = out_dir / "sub" / ".." / "report.out"
    rc_collide = mod.main(
        [
            "--synthetic-smoke",
            "--shots",
            "1",
            "--out-json",
            str(same_a),
            "--out-md",
            str(same_b),
        ]
    )
    assert rc_collide == 2
    assert "resolve to the same path" in capsys.readouterr().err
    assert not same_a.exists()

    # 2. Unwritable --out-md pointing to an existing directory returns exit 2 and leaves no JSON.
    bad_md_dir = tmp_path / "existing_dir_as_md"
    bad_md_dir.mkdir()
    out_json_new = tmp_path / "tx_new" / "report.json"
    rc_dir = mod.main(
        [
            "--synthetic-smoke",
            "--shots",
            "1",
            "--out-json",
            str(out_json_new),
            "--out-md",
            str(bad_md_dir),
        ]
    )
    assert rc_dir == 2
    assert "error:" in capsys.readouterr().err
    assert not out_json_new.exists()

    # 3. Simulated second os.replace failure restores prior --out-json bytes and cleans temps.
    tx_dir = tmp_path / "tx_restore"
    tx_dir.mkdir()
    existing_json = tx_dir / "report.json"
    prior_bytes = b'{"prior": true}\n'
    existing_json.write_bytes(prior_bytes)
    target_md = tx_dir / "report.md"

    real_replace = os.replace
    calls = 0

    def _fail_second_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise PermissionError("simulated markdown replace failure")
        real_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_second_replace)
    rc_rollback = mod.main(
        [
            "--synthetic-smoke",
            "--shots",
            "1",
            "--out-json",
            str(existing_json),
            "--out-md",
            str(target_md),
        ]
    )
    assert rc_rollback == 2
    assert "simulated markdown replace failure" in capsys.readouterr().err
    assert existing_json.read_bytes() == prior_bytes
    assert not target_md.exists()
    assert sorted(p.name for p in tx_dir.iterdir()) == ["report.json"]

    # 4. Double failure (markdown replace AND restore replace fail) surfaces backup path and retains it.
    double_dir = tmp_path / "tx_double_fail"
    double_dir.mkdir()
    double_json = double_dir / "report.json"
    double_json.write_bytes(prior_bytes)
    double_md = double_dir / "report.md"

    double_calls = 0

    def _fail_second_and_third_replace(
        src: str | os.PathLike[str],
        dst: str | os.PathLike[str],
    ) -> None:
        nonlocal double_calls
        double_calls += 1
        if double_calls in (2, 3):
            raise PermissionError(f"simulated replace failure #{double_calls}")
        real_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_second_and_third_replace)
    rc_double = mod.main(
        [
            "--synthetic-smoke",
            "--shots",
            "1",
            "--out-json",
            str(double_json),
            "--out-md",
            str(double_md),
        ]
    )
    double_err = capsys.readouterr().err
    assert rc_double == 2
    assert "rollback restore" in double_err
    assert "backup retained at" in double_err
    assert not double_md.exists()
    bak_files = [p for p in double_dir.iterdir() if p.name.endswith(".json.bak")]
    assert len(bak_files) == 1
    assert bak_files[0].read_bytes() == prior_bytes
    assert not [p for p in double_dir.iterdir() if p.name.endswith(".tmp")]


def test_stage_temp_bytes_closes_fd_and_unlinks_when_fdopen_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    closed_fds: list[int] = []
    real_close = os.close

    def _fail_fdopen(fd: int, mode: str) -> Any:
        del fd, mode
        raise OSError("simulated fdopen failure")

    def _tracked_close(fd: int) -> None:
        closed_fds.append(fd)
        real_close(fd)

    monkeypatch.setattr(mod.os, "fdopen", _fail_fdopen)
    monkeypatch.setattr(mod.os, "close", _tracked_close)

    target = tmp_path / "target.json"
    with pytest.raises(OSError, match="simulated fdopen failure"):
        mod._stage_temp_bytes(target, b"{}\n", suffix=".json.tmp")
    assert len(closed_fds) == 1
    assert list(tmp_path.iterdir()) == []


def test_synthetic_smoke_byte_identical_determinism_across_runs_and_workers(
    tmp_path: Path,
) -> None:
    runs = (
        ("w1_a", "1"),
        ("w1_b", "1"),
        ("w2_a", "2"),
    )
    json_bytes_list: list[bytes] = []
    md_bytes_list: list[bytes] = []

    for label, workers in runs:
        out_json = tmp_path / label / "report.json"
        out_md = tmp_path / label / "report.md"
        proc = subprocess.run(
            [
                sys.executable,
                str(SCRIPT_PATH),
                "--synthetic-smoke",
                "--shots",
                "5",
                "--seed",
                "42",
                "--workers",
                workers,
                "--out-json",
                str(out_json),
                "--out-md",
                str(out_md),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
        assert "TRACK1_OK mode=synthetic_smoke shots=5 part_a=1 part_b=2 elapsed_s=" in proc.stdout
        j_raw = out_json.read_bytes()
        m_raw = out_md.read_bytes()
        assert b"\r" not in j_raw
        assert b"\r" not in m_raw
        json_bytes_list.append(j_raw)
        md_bytes_list.append(m_raw)

    assert json_bytes_list[0] == json_bytes_list[1] == json_bytes_list[2]
    assert md_bytes_list[0] == md_bytes_list[1] == md_bytes_list[2]

    data = cast(dict[str, Any], json.loads(json_bytes_list[0].decode("utf-8")))
    md_text = md_bytes_list[0].decode("utf-8")
    assert "elapsed_s" not in data
    assert "elapsed_s" not in md_text
    assert "**Elapsed:**" not in md_text

    prov = cast(dict[str, Any], data["provenance"])
    assert prov["hardware_catalog_source"] == "checked_in_synthetic_hw_map"
    assert prov["hardware_syndrome_source"] == "checked_in_synthetic_schema_sample"
    assert prov["control_dataset_source"] is None
    assert prov["hardware_replay_rounds"] == 9
    assert prov["compiled_circuit_op_costs"] == "synthetic_hand_authored_step3_benchmarks"
    assert prov["envelope_and_epoch_defaults_source"] == "synthetic_hand_authored_step3_benchmarks"
    assert prov["latency_excursion_model"] == "parameterized_heavy_tail_over_catalog_t_base_ns"
    assert prov["hardware_map_artifact_provenance"] == "synthetic"
    assert prov.get("caveat")

    ds_meta = cast(dict[str, dict[str, Any]], data["dataset_metadata"])
    assert len(ds_meta) == 1
    only_meta = next(iter(ds_meta.values()))
    assert only_meta["loaded_shots"] == 5
    assert only_meta["num_rounds"] == 9
    assert only_meta["dataset_provenance"] == "checked_in_synthetic_schema_sample"

    assert data["schema_version"] == "track1_latency_study_v1"
    assert data["manifest_verified"] is False
    assert data["skipped_part_b_configs"] == []
    assert len(data["part_a_feasibility"]) == 1
    assert data["part_a_feasibility"][0]["admitted"] is True
    assert len(data["part_b_replay"]) == 2
    for row in cast(list[dict[str, Any]], data["part_b_replay"]):
        assert row["dataset_provenance"] == "checked_in_synthetic_schema_sample"

    assert "## Provenance" in md_text
    assert "## Dataset Metadata" in md_text
    assert "## Part A — Static Admission Feasibility Matrix" in md_text
    assert "## Skipped Part B Configurations" in md_text
    assert "## Part B — Runtime Replay & Latency-Sensitivity Sweep" in md_text
    assert "| `qft_3q` |" in md_text


def test_external_orchestration_provenance_order_counts_and_shot_validation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(tmp_path, mod)
    call_order: list[str] = []

    real_validate = mod.validate_required_external_manifest
    real_verify = mod.verify_external_manifest

    def _tracked_validate(*args: Any, **kwargs: Any) -> Any:
        call_order.append("validate_required")
        return real_validate(*args, **kwargs)

    def _tracked_verify(*args: Any, **kwargs: Any) -> Any:
        call_order.append("verify_manifest")
        return real_verify(*args, **kwargs)

    captured_hw_provenances: list[str] = []
    real_parse_hw = mod.parse_hardware_map_mapping

    def _tracked_parse_hw(mapping: dict[str, Any]) -> HardwareMap:
        captured_hw_provenances.append(str(mapping["provenance"]))
        return cast(HardwareMap, real_parse_hw(mapping))

    captured_replay_provenances: list[tuple[str, str]] = []

    def _fake_replay(
        stamped_mlir: str,
        stamped_witness: str,
        shots: Sequence[SyndromeShot],
        latency_model: HeavyTailLatencyModel,
        *,
        dataset_name: str,
        provenance: str,
        config: Any,
        seed: int,
        base_stress_events: Sequence[Any],
    ) -> ReplaySummary:
        del stamped_mlir, stamped_witness, latency_model, config, seed, base_stress_events
        captured_replay_provenances.append((dataset_name, provenance))
        audit_logs = tuple(
            {
                "eps_remaining_final": 0.4,
                "summary": {"accumulated_hazards": 0.05, "epochs_committed": 1},
                "final_component_states": [{"state": "NOMINAL"}],
                "incidents": [],
            }
            for _ in shots
        )
        return ReplaySummary(
            dataset_name=dataset_name,
            provenance=provenance,
            shots_replayed=len(shots),
            shots_passed=len(shots),
            shots_aborted=0,
            shots_invariant_violation=0,
            tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
            latency_summary_ns={},
            audit_logs=cast(Any, audit_logs),
        )

    class _FakeArtifacts:
        def __init__(self, t_prog: int) -> None:
            self.raw_mlir_text = "stub"
            self.stress_trace_dict: dict[str, Any] = {
                "schema_version": "ltc_stress_trace_v1",
                "events": [],
            }
            self.manifest_dict = {"required_pool": 100, "planned_total_latency_cyc": t_prog}

    def _fake_eval(
        *,
        stem: str,
        distance: int,
        active_patches: int,
        eps_max: float,
        base_hw_dict: dict[str, Any],
        resid_tmpl_id: int,
        k_resid: int,
        catalog: dict[str, Any],
        policy: dict[str, Any],
        stall_model: dict[str, Any],
        pool_override: int | None = None,
    ) -> tuple[dict[str, Any], Any, str | None, str | None]:
        del resid_tmpl_id, k_resid, pool_override
        hw_dict = mod._build_hw_map_dict(
            base_hw_dict=base_hw_dict,
            target_distance=distance,
            active_patches=active_patches,
            resid_tmpl_id=0,
            k_resid=0,
            catalog=catalog,
            policy=policy,
            stall_model=stall_model,
            eps_max=eps_max,
            pool_size=100,
        )
        _tracked_parse_hw(hw_dict)
        t_prog = 63 if stem == "pbc_five_op" else 182
        admitted = active_patches == 1
        row = {
            "circuit": stem,
            "distance": distance,
            "active_patches": active_patches,
            "eps_max": float(eps_max),
            "compiled": True,
            "admitted": admitted,
            "rejection_codes": [] if admitted else ["V5_BUDGET_EXCEEDED"],
            "error_message": None,
            "T_prog_cyc": t_prog,
            "required_pool": 100,
            "selected_pool": 100,
            "D_buf_cyc": 10,
            "eps_wc": 0.25 if admitted else 1.5,
            "eps_slack": (eps_max - 0.25) if admitted else (eps_max - 1.5),
        }
        return (
            row,
            _FakeArtifacts(t_prog) if admitted else None,
            "mlir" if admitted else None,
            "{}" if admitted else None,
        )

    def _fake_load_shots(
        path: Path,
        meta: Any,
        *,
        shot_offset: int,
        max_shots: int,
    ) -> list[SyndromeShot]:
        del path, shot_offset
        return [
            SyndromeShot(shot_index=i, round_weights=(0,) * int(meta.num_rounds))
            for i in range(max_shots)
        ]

    monkeypatch.setattr(mod, "validate_required_external_manifest", _tracked_validate)
    monkeypatch.setattr(mod, "verify_external_manifest", _tracked_verify)
    monkeypatch.setattr(mod, "_evaluate_static_admission", _fake_eval)
    monkeypatch.setattr(mod, "replay_zenodo_slice", _fake_replay)
    monkeypatch.setattr(mod, "load_b8_shots", _fake_load_shots)

    report = mod.run_external_willow_study(
        willow_dir,
        manifest_file,
        shots=2,
        seed=42,
        workers=1,
    )
    assert call_order == ["validate_required", "verify_manifest", "validate_required"]
    assert captured_hw_provenances and set(captured_hw_provenances) == {"synthetic"}
    assert len(report["part_a_feasibility"]) == 13
    assert len(report["part_b_replay"]) == 130
    assert report["skipped_part_b_configs"] == []
    assert "elapsed_s" not in report

    prov = report["provenance"]
    assert prov["hardware_catalog_source"] == "external_google_willow_adr016_calibrated_catalogs"
    assert prov["hardware_syndrome_source"] == mod.EXTERNAL_SYNDROME_PROVENANCE
    assert prov["control_dataset_source"] == "all_zero_synthetic_control"
    assert prov["hardware_map_artifact_provenance"] == "synthetic"
    assert prov["hardware_replay_rounds"] == 31
    assert "31-round" in prov["caveat"]
    assert "63-182-cycle" in prov["caveat"]

    for ds_name, ds_prov in captured_replay_provenances:
        if ds_name.startswith("clean_zero_"):
            assert ds_prov == "all_zero_synthetic_control"
        else:
            assert ds_prov == mod.EXTERNAL_SYNDROME_PROVENANCE

    for row in report["part_b_replay"]:
        if row["dataset"].startswith("clean_zero_"):
            assert row["dataset_provenance"] == "all_zero_synthetic_control"
        else:
            assert row["dataset_provenance"] == mod.EXTERNAL_SYNDROME_PROVENANCE

    # Mismatched shot counts across datasets must fail closed.
    def _mismatched_shots(
        path: Path,
        meta: Any,
        *,
        shot_offset: int,
        max_shots: int,
    ) -> list[SyndromeShot]:
        del shot_offset, max_shots
        n = 1 if "clean_zero_d7" in str(path) else 2
        return [
            SyndromeShot(shot_index=i, round_weights=(0,) * int(meta.num_rounds)) for i in range(n)
        ]

    monkeypatch.setattr(mod, "load_b8_shots", _mismatched_shots)
    with pytest.raises(ValueError, match="Mismatched loaded shot counts"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)

    # Zero-shot dataset must fail closed.
    def _empty_shots(
        path: Path,
        meta: Any,
        *,
        shot_offset: int,
        max_shots: int,
    ) -> list[SyndromeShot]:
        del path, meta, shot_offset, max_shots
        return []

    monkeypatch.setattr(mod, "load_b8_shots", _empty_shots)
    with pytest.raises(ValueError, match="returned 0 shots"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)


def test_evaluate_static_admission_narrows_exception_handling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    hw = cast(dict[str, Any], json.loads(SYNTH_HW_MAP_PATH.read_text(encoding="utf-8")))

    def _raise_frontend(stem: str, hw_map: HardwareMap) -> Any:
        del stem, hw_map
        raise FrontendError("FRONTEND_PARSE_ERROR", "synthetic parse failure")

    monkeypatch.setattr(mod, "_compile_benchmark", _raise_frontend)
    row, art, mlir, wit = mod._evaluate_static_admission(
        stem="qft_3q",
        distance=7,
        active_patches=1,
        eps_max=0.99,
        base_hw_dict=hw,
        resid_tmpl_id=0,
        k_resid=0,
        catalog=hw["catalog"],
        policy=hw["policy"],
        stall_model=hw["stall_model"],
    )
    assert row["compiled"] is False
    assert row["rejection_codes"] == ["FRONTEND_PARSE_ERROR"]
    assert art is None and mlir is None and wit is None

    def _raise_runtime(stem: str, hw_map: HardwareMap) -> Any:
        del stem, hw_map
        raise RuntimeError("unexpected compiler crash")

    monkeypatch.setattr(mod, "_compile_benchmark", _raise_runtime)
    with pytest.raises(RuntimeError, match="unexpected compiler crash"):
        mod._evaluate_static_admission(
            stem="qft_3q",
            distance=7,
            active_patches=1,
            eps_max=0.99,
            base_hw_dict=hw,
            resid_tmpl_id=0,
            k_resid=0,
            catalog=hw["catalog"],
            policy=hw["policy"],
            stall_model=hw["stall_model"],
        )


def test_manifest_toctou_skip_guards_and_replay_invariants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(tmp_path, mod)

    # 1. Manifest modified between initial load and verify_external_manifest fails closed.
    loaded_once = mod.load_external_manifest(manifest_file)
    tampered_manifest = mod.VerifiedManifest(
        schema_version=loaded_once.schema_version,
        source_doi=loaded_once.source_doi,
        provenance_note="modified mid-verification",
        files=loaded_once.files,
    )
    monkeypatch.setattr(mod, "verify_external_manifest", lambda w, m: tampered_manifest)
    with pytest.raises(mod.ExternalManifestError, match="Manifest modified during verification"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)

    # 2. _summarize_replay rejects provenance mismatch, shots < 1, negative counts,
    # shot-sum mismatch, and audit_logs length drift.
    model = HeavyTailLatencyModel(p_tail=0.0, tail_dist="pareto", tail_scale_ns=1.0, tail_alpha=2.0)
    ok_audit = {
        "eps_remaining_final": 0.4,
        "summary": {"accumulated_hazards": 0.05, "epochs_committed": 1},
        "final_component_states": [{"state": "NOMINAL"}],
        "incidents": [],
    }
    bad_prov = ReplaySummary(
        dataset_name="clean_zero_d7",
        provenance="wrong_prov",
        shots_replayed=1,
        shots_passed=1,
        shots_aborted=0,
        shots_invariant_violation=0,
        tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
        latency_summary_ns={},
        audit_logs=cast(Any, (ok_audit,)),
    )
    with pytest.raises(RuntimeError, match="Replay provenance mismatch"):
        mod._summarize_replay(
            circuit="qft_3q",
            distance=7,
            dataset="clean_zero_d7",
            dataset_provenance="all_zero_synthetic_control",
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            summary=bad_prov,
        )

    zero_shots = ReplaySummary(
        dataset_name="clean_zero_d7",
        provenance="all_zero_synthetic_control",
        shots_replayed=0,
        shots_passed=0,
        shots_aborted=0,
        shots_invariant_violation=0,
        tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
        latency_summary_ns={},
        audit_logs=(),
    )
    with pytest.raises(RuntimeError, match="has shots=0"):
        mod._summarize_replay(
            circuit="qft_3q",
            distance=7,
            dataset="clean_zero_d7",
            dataset_provenance="all_zero_synthetic_control",
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            summary=zero_shots,
        )

    neg_count = ReplaySummary(
        dataset_name="clean_zero_d7",
        provenance="all_zero_synthetic_control",
        shots_replayed=1,
        shots_passed=2,
        shots_aborted=-1,
        shots_invariant_violation=0,
        tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
        latency_summary_ns={},
        audit_logs=cast(Any, (ok_audit,)),
    )
    with pytest.raises(RuntimeError, match="Negative shot counts"):
        mod._summarize_replay(
            circuit="qft_3q",
            distance=7,
            dataset="clean_zero_d7",
            dataset_provenance="all_zero_synthetic_control",
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            summary=neg_count,
        )

    bad_sum = ReplaySummary(
        dataset_name="clean_zero_d7",
        provenance="all_zero_synthetic_control",
        shots_replayed=2,
        shots_passed=1,
        shots_aborted=0,
        shots_invariant_violation=0,
        tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
        latency_summary_ns={},
        audit_logs=cast(Any, (ok_audit, ok_audit)),
    )
    with pytest.raises(RuntimeError, match="Replay shot accounting mismatch"):
        mod._summarize_replay(
            circuit="qft_3q",
            distance=7,
            dataset="clean_zero_d7",
            dataset_provenance="all_zero_synthetic_control",
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            summary=bad_sum,
        )

    bad_audit_len = ReplaySummary(
        dataset_name="clean_zero_d7",
        provenance="all_zero_synthetic_control",
        shots_replayed=2,
        shots_passed=2,
        shots_aborted=0,
        shots_invariant_violation=0,
        tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
        latency_summary_ns={},
        audit_logs=cast(Any, (ok_audit,)),
    )
    with pytest.raises(RuntimeError, match="Replay audit_logs length mismatch"):
        mod._summarize_replay(
            circuit="qft_3q",
            distance=7,
            dataset="clean_zero_d7",
            dataset_provenance="all_zero_synthetic_control",
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            summary=bad_audit_len,
        )

    # 3. Custom manifest records skipped_part_b_configs; default manifest rejects any skip.
    class _FakeArtifacts:
        def __init__(self, t_prog: int) -> None:
            self.raw_mlir_text = "stub"
            self.stress_trace_dict: dict[str, Any] = {
                "schema_version": "ltc_stress_trace_v1",
                "events": [],
            }
            self.manifest_dict = {"required_pool": 100, "planned_total_latency_cyc": t_prog}

    def _eval_skip_adder55(
        *,
        stem: str,
        distance: int,
        active_patches: int,
        eps_max: float,
        base_hw_dict: dict[str, Any],
        resid_tmpl_id: int,
        k_resid: int,
        catalog: dict[str, Any],
        policy: dict[str, Any],
        stall_model: dict[str, Any],
        pool_override: int | None = None,
    ) -> tuple[dict[str, Any], Any, str | None, str | None]:
        del base_hw_dict, resid_tmpl_id, k_resid, catalog, policy, stall_model, pool_override
        admitted = active_patches == 1 and not (
            stem == "adder_4q" and distance == 7 and eps_max == 0.55
        )
        t_prog = 63 if stem == "pbc_five_op" else 182
        row = {
            "circuit": stem,
            "distance": distance,
            "active_patches": active_patches,
            "eps_max": float(eps_max),
            "compiled": True,
            "admitted": admitted,
            "rejection_codes": [] if admitted else ["V5_BUDGET_EXCEEDED"],
            "error_message": None,
            "T_prog_cyc": t_prog,
            "required_pool": 100,
            "selected_pool": 100,
            "D_buf_cyc": 10,
            "eps_wc": 0.25 if admitted else 1.5,
            "eps_slack": (eps_max - 0.25) if admitted else (eps_max - 1.5),
        }
        return (
            row,
            _FakeArtifacts(t_prog) if admitted else None,
            "mlir" if admitted else None,
            "{}" if admitted else None,
        )

    def _fake_shots(
        path: Path,
        meta: Any,
        *,
        shot_offset: int,
        max_shots: int,
    ) -> list[SyndromeShot]:
        del path, shot_offset
        return [
            SyndromeShot(shot_index=i, round_weights=(0,) * int(meta.num_rounds))
            for i in range(max_shots)
        ]

    def _ok_replay(
        stamped_mlir: str,
        stamped_witness: str,
        shots: Sequence[SyndromeShot],
        latency_model: HeavyTailLatencyModel,
        *,
        dataset_name: str,
        provenance: str,
        config: Any,
        seed: int,
        base_stress_events: Sequence[Any],
    ) -> ReplaySummary:
        del stamped_mlir, stamped_witness, latency_model, config, seed, base_stress_events
        return ReplaySummary(
            dataset_name=dataset_name,
            provenance=provenance,
            shots_replayed=len(shots),
            shots_passed=len(shots),
            shots_aborted=0,
            shots_invariant_violation=0,
            tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
            latency_summary_ns={},
            audit_logs=cast(Any, tuple(ok_audit for _ in shots)),
        )

    monkeypatch.setattr(mod, "verify_external_manifest", lambda w, m: mod.load_external_manifest(m))
    monkeypatch.setattr(mod, "_evaluate_static_admission", _eval_skip_adder55)
    monkeypatch.setattr(mod, "load_b8_shots", _fake_shots)
    monkeypatch.setattr(mod, "replay_zenodo_slice", _ok_replay)

    custom_report = mod.run_external_willow_study(
        willow_dir,
        manifest_file,
        shots=2,
        seed=42,
        workers=1,
    )
    assert len(custom_report["part_a_feasibility"]) == 13
    assert len(custom_report["part_b_replay"]) == 120
    assert custom_report["skipped_part_b_configs"] == [
        {
            "circuit": "adder_4q",
            "distance": 7,
            "eps_max": 0.55,
            "reason": "V5_BUDGET_EXCEEDED",
        }
    ]

    # Default manifest must fail closed when any Part B config is skipped.
    monkeypatch.setattr(mod, "load_external_manifest", lambda p: loaded_once)
    monkeypatch.setattr(mod, "verify_external_manifest", lambda w, m: loaded_once)
    with pytest.raises(RuntimeError, match="expected 130 Part B rows with 0 skips"):
        mod.run_external_willow_study(
            willow_dir,
            mod.DEFAULT_MANIFEST_PATH,
            shots=2,
            seed=42,
            workers=1,
        )

    # 4. Invariant violation (fail_count > 0) and row shot mismatch fail closed.
    def _fail_count_replay(
        stamped_mlir: str,
        stamped_witness: str,
        shots: Sequence[SyndromeShot],
        latency_model: HeavyTailLatencyModel,
        *,
        dataset_name: str,
        provenance: str,
        config: Any,
        seed: int,
        base_stress_events: Sequence[Any],
    ) -> ReplaySummary:
        del stamped_mlir, stamped_witness, latency_model, config, seed, base_stress_events
        return ReplaySummary(
            dataset_name=dataset_name,
            provenance=provenance,
            shots_replayed=len(shots),
            shots_passed=len(shots) - 1,
            shots_aborted=0,
            shots_invariant_violation=1,
            tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
            latency_summary_ns={},
            audit_logs=cast(Any, tuple(ok_audit for _ in shots)),
        )

    monkeypatch.setattr(mod, "replay_zenodo_slice", _fail_count_replay)
    with pytest.raises(RuntimeError, match="Part B invariant violation"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)

    def _short_row_replay(
        stamped_mlir: str,
        stamped_witness: str,
        shots: Sequence[SyndromeShot],
        latency_model: HeavyTailLatencyModel,
        *,
        dataset_name: str,
        provenance: str,
        config: Any,
        seed: int,
        base_stress_events: Sequence[Any],
    ) -> ReplaySummary:
        del stamped_mlir, stamped_witness, latency_model, config, seed, base_stress_events
        return ReplaySummary(
            dataset_name=dataset_name,
            provenance=provenance,
            shots_replayed=1,
            shots_passed=1,
            shots_aborted=0,
            shots_invariant_violation=0,
            tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
            latency_summary_ns={},
            audit_logs=cast(Any, (ok_audit,)),
        )

    monkeypatch.setattr(mod, "replay_zenodo_slice", _short_row_replay)
    with pytest.raises(RuntimeError, match="Part B row shot mismatch"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)


def test_synthetic_smoke_fails_closed_on_invariant_violation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    ok_audit = {
        "eps_remaining_final": 0.4,
        "summary": {"accumulated_hazards": 0.05, "epochs_committed": 1},
        "final_component_states": [{"state": "NOMINAL"}],
        "incidents": [],
    }

    def _violating_replay(
        stamped_mlir: str,
        stamped_witness: str,
        shots: Sequence[SyndromeShot],
        latency_model: HeavyTailLatencyModel,
        *,
        dataset_name: str,
        provenance: str,
        config: Any,
        seed: int,
        base_stress_events: Sequence[Any],
    ) -> ReplaySummary:
        del stamped_mlir, stamped_witness, latency_model, config, seed, base_stress_events
        return ReplaySummary(
            dataset_name=dataset_name,
            provenance=provenance,
            shots_replayed=len(shots),
            shots_passed=max(0, len(shots) - 1),
            shots_aborted=0,
            shots_invariant_violation=1,
            tier_incident_totals={"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0},
            latency_summary_ns={},
            audit_logs=cast(Any, tuple(ok_audit for _ in shots)),
        )

    monkeypatch.setattr(mod, "replay_zenodo_slice", _violating_replay)
    with pytest.raises(RuntimeError, match="Synthetic smoke invariant violation"):
        mod.run_synthetic_smoke(shots=2, seed=42, workers=1)

    out_json = tmp_path / "smoke_fail" / "report.json"
    out_md = tmp_path / "smoke_fail" / "report.md"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--shots",
            "2",
            "--seed",
            "42",
            "--workers",
            "1",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
        ]
    )
    assert rc == 2
    assert "Synthetic smoke invariant violation" in capsys.readouterr().err
    assert not out_json.exists()
    assert not out_md.exists()


def test_worker_exception_fidelity_and_broken_pool_handling(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    model = HeavyTailLatencyModel(p_tail=0.0, tail_dist="pareto", tail_scale_ns=1.0, tail_alpha=2.0)
    bad_tasks = [
        mod._ReplayCellTask(
            index=0,
            circuit="qft_3q",
            distance=7,
            dataset_label="real_willow_d7_x_r30",
            dataset_provenance=mod.EXTERNAL_SYNDROME_PROVENANCE,
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            stamped_mlir="not valid mlir",
            stamped_witness="{}",
            stress_trace_dict={"schema_version": "ltc_stress_trace_v1", "events": []},
            shots=(SyndromeShot(shot_index=0, round_weights=(0,)),),
            seed=42,
        ),
        mod._ReplayCellTask(
            index=1,
            circuit="qft_3q",
            distance=7,
            dataset_label="clean_zero_d7",
            dataset_provenance=mod.CONTROL_DATASET_PROVENANCE,
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            stamped_mlir="not valid mlir",
            stamped_witness="{}",
            stress_trace_dict={"schema_version": "ltc_stress_trace_v1", "events": []},
            shots=(SyndromeShot(shot_index=0, round_weights=(0,)),),
            seed=42,
        ),
    ]

    # Real spawned workers under workers=2 preserve LtcError class, code, and message.
    # Run in a child interpreter with scripts/ on PYTHONPATH so Windows spawn can import
    # run_track1_latency_study identically to CLI execution.
    probe_code = (
        "import run_track1_latency_study as mod\n"
        "from qt_ltc.sim.zenodo_replay import HeavyTailLatencyModel, SyndromeShot\n"
        "model = HeavyTailLatencyModel(p_tail=0.0, tail_dist='pareto', tail_scale_ns=1.0, tail_alpha=2.0)\n"
        "tasks = [\n"
        "    mod._ReplayCellTask(\n"
        "        index=i, circuit='qft_3q', distance=7, dataset_label='clean_zero_d7',\n"
        "        dataset_provenance=mod.CONTROL_DATASET_PROVENANCE, eps_max=0.99,\n"
        "        regime_name='R0_clean_baseline', latency_model=model,\n"
        "        stamped_mlir='not valid mlir', stamped_witness='{}',\n"
        "        stress_trace_dict={'schema_version': 'ltc_stress_trace_v1', 'events': []},\n"
        "        shots=(SyndromeShot(shot_index=0, round_weights=(0,)),), seed=42,\n"
        "    )\n"
        "    for i in (0, 1)\n"
        "]\n"
        "try:\n"
        "    mod._run_tasks(tasks, workers=2, t0=0.0)\n"
        "except RuntimeError as exc:\n"
        "    print(f'CAPTURED:{type(exc).__name__}:{exc}')\n"
        "else:\n"
        "    raise SystemExit('expected RuntimeError from worker task')\n"
    )
    child_env = dict(os.environ)
    scripts_dir = str(REPO_ROOT / "scripts")
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = (
        f"{scripts_dir}{os.pathsep}{existing_pp}" if existing_pp else scripts_dir
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        env=child_env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "CAPTURED:RuntimeError:" in proc.stdout
    assert "failed with LtcError [WITNESS_POSTCONDITION_FAILED]:" in proc.stdout
    assert "Replay requires an ADMIT witness bundle, got verdict=None" in proc.stdout
    assert "BrokenProcessPool" not in proc.stdout

    # _execute_replay_cell_task_safe also preserves FrontendError code and message.
    def _raise_frontend(task: Any) -> Any:
        del task
        raise FrontendError("FRONTEND_PARSE_ERROR", "worker frontend parse boom")

    monkeypatch.setattr(mod, "_execute_replay_cell_task", _raise_frontend)
    safe_err = mod._execute_replay_cell_task_safe(bad_tasks[0])
    assert isinstance(safe_err, mod._WorkerTaskError)
    assert safe_err.exc_class == "FrontendError"
    assert safe_err.error_code == "FRONTEND_PARSE_ERROR"
    assert "worker frontend parse boom" in safe_err.message

    # main() catches BrokenProcessPool explicitly with [WORKER_POOL_ERROR] and exit 2.
    def _raise_broken(**kwargs: Any) -> Any:
        del kwargs
        raise BrokenProcessPool("simulated pool crash")

    monkeypatch.setattr(mod, "run_synthetic_smoke", _raise_broken)
    out_json = tmp_path / "broken_pool" / "report.json"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--shots",
            "1",
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 2
    assert "[WORKER_POOL_ERROR]" in capsys.readouterr().err
    assert not out_json.exists()


def test_verify_external_manifest_wraps_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(tmp_path, mod)

    def _deny_hash(path: Path) -> str:
        raise PermissionError(f"denied reading {path.name}")

    monkeypatch.setattr(mod, "_sha256_file", _deny_hash)
    with pytest.raises(mod.ExternalManifestError, match="Failed to read external manifest file"):
        mod.verify_external_manifest(willow_dir, manifest_file)

    out_json = tmp_path / "oserr" / "report.json"
    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "[EXTERNAL_MANIFEST_ERROR]" in err
    assert "Failed to read external manifest file" in err
    assert not out_json.exists()


def test_external_metadata_crosschecks_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(tmp_path, mod)
    out_json = tmp_path / "bad_meta" / "report.json"

    real_load_meta = mod.load_zenodo_meta

    # 1. Mismatched source_doi fails closed with [EXTERNAL_MANIFEST_ERROR] and exit 2.
    d5_det_rounds = tuple(_willow_det_rounds(12, 24))
    d7_det_rounds = tuple(_willow_det_rounds(24, 48))

    def _bad_doi_meta(path: Path) -> ZenodoDatasetMeta:
        if path.name == "d7_meta_preview.json":
            return ZenodoDatasetMeta(
                dataset_name="bad_doi",
                provenance="google_willow_zenodo_real_hardware",
                code_distance=7,
                num_rounds=31,
                num_detectors=1440,
                detector_rounds=d7_det_rounds,
                source_doi="10.5281/zenodo.99999999",
            )
        return cast(ZenodoDatasetMeta, real_load_meta(path))

    monkeypatch.setattr(mod, "load_zenodo_meta", _bad_doi_meta)
    with pytest.raises(mod.ExternalManifestError, match="Metadata source_doi mismatch"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)
    rc_doi = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc_doi == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_json.exists()

    # 2. Mismatched code_distance (d=9 in d7 slot) fails closed before loading .b8 shots.
    def _bad_dist_meta(path: Path) -> ZenodoDatasetMeta:
        if path.name == "d7_meta_preview.json":
            return ZenodoDatasetMeta(
                dataset_name="bad_dist",
                provenance="google_willow_zenodo_real_hardware",
                code_distance=9,
                num_rounds=31,
                num_detectors=1440,
                detector_rounds=d7_det_rounds,
                source_doi=mod.EXTERNAL_DOI,
            )
        return cast(ZenodoDatasetMeta, real_load_meta(path))

    def _forbidden_load_b8(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("load_b8_shots must not run when metadata cross-check fails")

    monkeypatch.setattr(mod, "load_zenodo_meta", _bad_dist_meta)
    monkeypatch.setattr(mod, "load_b8_shots", _forbidden_load_b8)
    with pytest.raises(mod.ExternalManifestError, match="Metadata code_distance mismatch"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)
    rc_dist = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc_dist == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_json.exists()

    # 3. Real hardware metadata tagged with control provenance fails closed.
    def _bad_prov_meta(path: Path) -> ZenodoDatasetMeta:
        if path.name == "d5_r30_meta_preview.json":
            return ZenodoDatasetMeta(
                dataset_name="bad_prov",
                provenance=mod.CONTROL_DATASET_PROVENANCE,
                code_distance=5,
                num_rounds=31,
                num_detectors=720,
                detector_rounds=d5_det_rounds,
                source_doi=mod.EXTERNAL_DOI,
            )
        return cast(ZenodoDatasetMeta, real_load_meta(path))

    monkeypatch.setattr(mod, "load_zenodo_meta", _bad_prov_meta)
    with pytest.raises(mod.ExternalManifestError, match="Metadata provenance mismatch"):
        mod.run_external_willow_study(willow_dir, manifest_file, shots=2, seed=42, workers=1)


def test_validate_external_dataset_meta_rejects_rounds_detectors_and_provenance() -> None:
    mod = _load_study_module()
    d5_det_rounds = tuple(_willow_det_rounds(12, 24))

    bad_rounds = ZenodoDatasetMeta(
        dataset_name="bad_rounds",
        provenance=mod.EXPECTED_EXTERNAL_PROVENANCE,
        code_distance=5,
        num_rounds=3,
        num_detectors=24,
        source_doi=mod.EXTERNAL_DOI,
    )
    with pytest.raises(mod.ExternalManifestError, match="Metadata num_rounds mismatch"):
        mod._validate_external_dataset_meta(
            bad_rounds,
            label="real_willow_d5_x_r30",
            expected_doi=mod.EXTERNAL_DOI,
            expected_distance=5,
            expected_rounds=31,
            expected_detectors=720,
            expected_provenance=mod.EXPECTED_EXTERNAL_PROVENANCE,
        )

    bad_detectors = ZenodoDatasetMeta(
        dataset_name="bad_det",
        provenance=mod.EXPECTED_EXTERNAL_PROVENANCE,
        code_distance=5,
        num_rounds=31,
        num_detectors=62,
        source_doi=mod.EXTERNAL_DOI,
    )
    with pytest.raises(mod.ExternalManifestError, match="Metadata num_detectors mismatch"):
        mod._validate_external_dataset_meta(
            bad_detectors,
            label="real_willow_d5_x_r30",
            expected_doi=mod.EXTERNAL_DOI,
            expected_distance=5,
            expected_rounds=31,
            expected_detectors=720,
            expected_provenance=mod.EXPECTED_EXTERNAL_PROVENANCE,
        )

    bad_prov = ZenodoDatasetMeta(
        dataset_name="bad_prov",
        provenance="unexpected_hardware_label",
        code_distance=5,
        num_rounds=31,
        num_detectors=720,
        detector_rounds=d5_det_rounds,
        source_doi=mod.EXTERNAL_DOI,
    )
    with pytest.raises(mod.ExternalManifestError, match="Metadata provenance mismatch"):
        mod._validate_external_dataset_meta(
            bad_prov,
            label="real_willow_d5_x_r30",
            expected_doi=mod.EXTERNAL_DOI,
            expected_distance=5,
            expected_rounds=31,
            expected_detectors=720,
            expected_provenance=mod.EXPECTED_EXTERNAL_PROVENANCE,
        )


def test_verify_external_manifest_wraps_root_oserror(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_complete_temp_willow_tree(tmp_path, mod)
    out_json = tmp_path / "root_oserr" / "report.json"

    real_is_dir = Path.is_dir
    real_resolve = Path.resolve

    def _deny_is_dir(self: Path) -> bool:
        if self == willow_dir:
            raise PermissionError("root is_dir denied")
        return real_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", _deny_is_dir)
    with pytest.raises(
        mod.ExternalManifestError, match="Failed to inspect external Willow directory"
    ):
        mod.verify_external_manifest(willow_dir, manifest_file)
    rc_isdir = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-json",
            str(out_json),
        ]
    )
    assert rc_isdir == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_json.exists()

    monkeypatch.setattr(Path, "is_dir", real_is_dir)

    def _deny_resolve(self: Path, strict: bool = False) -> Path:
        if self == willow_dir:
            raise PermissionError("root resolve denied")
        return real_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _deny_resolve)
    with pytest.raises(
        mod.ExternalManifestError, match="Failed to inspect external Willow directory"
    ):
        mod.verify_external_manifest(willow_dir, manifest_file)


def test_run_tasks_cancels_queued_futures_on_worker_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    model = HeavyTailLatencyModel(p_tail=0.0, tail_dist="pareto", tail_scale_ns=1.0, tail_alpha=2.0)
    tasks = [
        mod._ReplayCellTask(
            index=i,
            circuit="qft_3q",
            distance=7,
            dataset_label="clean_zero_d7",
            dataset_provenance=mod.CONTROL_DATASET_PROVENANCE,
            eps_max=0.99,
            regime_name="R0_clean_baseline",
            latency_model=model,
            stamped_mlir="stub",
            stamped_witness="{}",
            stress_trace_dict={"schema_version": "ltc_stress_trace_v1", "events": []},
            shots=(SyndromeShot(shot_index=0, round_weights=(0,)),),
            seed=42,
        )
        for i in (0, 1)
    ]

    class _FakeFuture:
        def __init__(self, payload: Any) -> None:
            self._payload = payload
            self.cancelled = False

        def result(self) -> Any:
            return self._payload

        def cancel(self) -> bool:
            self.cancelled = True
            return True

    shutdown_calls: list[tuple[bool, bool]] = []
    submitted: list[_FakeFuture] = []

    class _FakeExecutor:
        def __init__(self, *, max_workers: int) -> None:
            del max_workers
            self._queue = list(planned_outcomes)

        def submit(self, fn: Any, task: Any) -> _FakeFuture:
            del fn, task
            fut = _FakeFuture(self._queue.pop(0))
            submitted.append(fut)
            return fut

        def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
            shutdown_calls.append((wait, cancel_futures))

    monkeypatch.setattr(mod.concurrent.futures, "ProcessPoolExecutor", _FakeExecutor)
    monkeypatch.setattr(mod.concurrent.futures, "as_completed", lambda futs: list(futs))

    # Error path cancels pending futures and shuts down with cancel_futures=True.
    planned_outcomes: list[Any] = [
        mod._WorkerTaskError(
            index=0,
            exc_class="FrontendError",
            error_code="FRONTEND_PARSE_ERROR",
            message="boom",
        ),
        (
            1,
            {
                "circuit": "qft_3q",
                "distance": 7,
                "dataset": "clean_zero_d7",
                "eps_max": 0.99,
                "regime": "R0_clean_baseline",
                "pass_count": 1,
                "shots": 1,
            },
        ),
    ]
    with pytest.raises(RuntimeError, match=r"FrontendError \[FRONTEND_PARSE_ERROR\]: boom"):
        mod._run_tasks(tasks, workers=2, t0=0.0)
    assert shutdown_calls == [(True, True)]
    assert all(f.cancelled for f in submitted)

    # Normal completion does not cancel futures and shuts down with cancel_futures=False.
    shutdown_calls.clear()
    submitted.clear()
    planned_outcomes = [
        (
            0,
            {
                "circuit": "qft_3q",
                "distance": 7,
                "dataset": "clean_zero_d7",
                "eps_max": 0.99,
                "regime": "R0_clean_baseline",
                "pass_count": 1,
                "shots": 1,
            },
        ),
        (
            1,
            {
                "circuit": "qft_3q",
                "distance": 7,
                "dataset": "clean_zero_d7",
                "eps_max": 0.99,
                "regime": "R0_clean_baseline",
                "pass_count": 1,
                "shots": 1,
            },
        ),
    ]
    results = mod._run_tasks(tasks, workers=2, t0=0.0)
    assert len(results) == 2
    assert shutdown_calls == [(True, False)]
    assert not any(f.cancelled for f in submitted)
