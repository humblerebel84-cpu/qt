from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.frontend.types import FrontendError

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_track2a_cultivation_study.py"
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
SYNTH_HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"


def _load_study_module() -> Any:
    spec = importlib.util.spec_from_file_location("run_track2a_cultivation_study", SCRIPT_PATH)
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


def _create_temp_d7_willow_tree(
    root: Path,
    mod: Any,
    *,
    dataset_name: str = "real_willow_d7_x_r30",
    source_doi: str | None = None,
    manifest_doi: str | None = None,
    code_distance: int = 7,
    num_rounds: int = 31,
    num_detectors: int = 1440,
    provenance: str = "google_willow_zenodo_real_hardware",
    detector_rounds: list[int] | None = None,
    zero_b8_override: bytes | None = None,
    omit_path: str | None = None,
) -> tuple[Path, Path]:
    willow_dir = root / "willow"
    synth_hw = cast(dict[str, Any], json.loads(SYNTH_HW_MAP_PATH.read_text(encoding="utf-8")))
    policy_bytes = (json.dumps(synth_hw["policy"], indent=2) + "\n").encode("utf-8")
    stall_bytes = (json.dumps(synth_hw["stall_model"], indent=2) + "\n").encode("utf-8")
    cat_d7_bytes = (json.dumps(synth_hw["catalog"], indent=2) + "\n").encode("utf-8")
    det_rounds = _willow_d7_det_rounds() if detector_rounds is None else detector_rounds
    meta_d7_bytes = (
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
    b8_d7_bytes = b"\x00" * ((num_detectors + 7) // 8 * 2)
    zero_bytes = b8_d7_bytes if zero_b8_override is None else zero_b8_override

    file_payloads: dict[str, bytes] = {
        mod._REL_D7_META: meta_d7_bytes,
        mod._REL_D7_REAL_B8: b8_d7_bytes,
        mod._REL_D7_ZERO_B8: zero_bytes,
        mod._REL_D7_CATALOG: cat_d7_bytes,
        mod._REL_POLICY: policy_bytes,
        mod._REL_STALL: stall_bytes,
    }
    assert set(file_payloads.keys()) == set(mod.REQUIRED_D7_EXTERNAL_PATHS)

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
            "provenance_note": "Temporary test manifest covering Track 2A d=7 files",
            "files": entries,
        },
    )
    return willow_dir, manifest_file


def test_track2a_default_grid_exact_134_plus_1_structure() -> None:
    mod = _load_study_module()
    specs, parity_spec = mod.build_external_cell_specs()
    assert len(specs) == 134
    assert parity_spec is not None

    cell_ids = [s.cell_id for s in specs]
    assert len(cell_ids) == len(set(cell_ids))
    assert parity_spec.cell_id not in cell_ids

    by_part: dict[str, int] = {}
    for s in specs:
        by_part[s.part] = by_part.get(s.part, 0) + 1
    assert by_part == {"A": 60, "B": 20, "C": 12, "D": 24, "E": 18}

    # No p_accept == 0.04 or 1.0 profiles allowed in locked matrix.
    for s in specs:
        if s.cultivation_model is not None:
            assert s.cultivation_model.p_accept not in (0.04, 1.0)

    # All 4 att7_k16_mw0 cells must be retained in Part B.
    mw0_cells = [s for s in specs if s.part == "B" and s.profile_name == "att7_k16_mw0"]
    assert len(mw0_cells) == 4
    assert {(s.circuit, s.eps_max) for s in mw0_cells} == {
        ("pbc_five_op", 0.55),
        ("pbc_five_op", 0.75),
        ("adder_4q", 0.55),
        ("adder_4q", 0.75),
    }
    assert all(
        s.cultivation_model is not None and s.cultivation_model.max_wait_cyc == 0 for s in mw0_cells
    )

    # All C0_disabled controls retained in Part A (12), Part D (8), and Part E (3).
    c0_by_part: dict[str, int] = {}
    for s in specs:
        if s.profile_name == "C0_disabled":
            assert s.cultivation_model is None
            c0_by_part[s.part] = c0_by_part.get(s.part, 0) + 1
    assert c0_by_part == {"A": 12, "D": 8, "E": 3}

    # 135th verification cell targets exact Part E qft_3q eps_max=0.75 R0 p008_k8 cell.
    assert parity_spec.part == "parity"
    assert parity_spec.source_frontend == "qasm3_lowered"
    assert parity_spec.circuit == "qft_3q"
    assert parity_spec.dataset == "real_willow_d7_x_r30"
    assert parity_spec.eps_max == 0.75
    assert parity_spec.regime_name == "R0_clean_baseline"
    assert parity_spec.profile_name == "p008_k8"
    assert parity_spec.cultivation_model is not None
    assert parity_spec.cultivation_model.p_accept == 0.08
    assert parity_spec.cultivation_model.parallel_factories == 8
    assert parity_spec.cultivation_model.attempt_cyc == 7
    assert parity_spec.cultivation_model.max_wait_cyc is None
    assert parity_spec.cultivation_model.initial_ready_states == 0

    paired_matches = [
        s
        for s in specs
        if s.part == "E"
        and s.circuit == "qft_3q"
        and s.eps_max == 0.75
        and s.regime_name == "R0_clean_baseline"
        and s.profile_name == "p008_k8"
    ]
    assert len(paired_matches) == 1

    # Custom --benchmarks override handles subsets and invalid inputs cleanly.
    assert mod.parse_benchmarks_arg(None) is None
    assert mod.parse_benchmarks_arg("qft_3q, ising_3q") == ("qft_3q", "ising_3q")
    ising_specs, ising_parity = mod.build_external_cell_specs(benchmarks=("ising_3q",))
    assert len(ising_specs) == 18
    assert all(s.circuit == "ising_3q" and s.part == "E" for s in ising_specs)
    assert ising_parity is None
    for bad in ("", "unknown_circ", "qft_3q,qft_3q"):
        with pytest.raises(ValueError):
            mod.parse_benchmarks_arg(bad)


def test_track2a_synthetic_smoke_workers_parity_and_invariants(
    tmp_path: Path,
) -> None:
    out1 = tmp_path / "run_w1"
    out2 = tmp_path / "run_w2"
    proc1 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--synthetic-smoke",
            "--shots",
            "10",
            "--seed",
            "42",
            "--workers",
            "1",
            "--out-dir",
            str(out1),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, f"stderr:\n{proc1.stderr}\nstdout:\n{proc1.stdout}"
    assert "TRACK2A_OK mode=synthetic_smoke shots=10" in proc1.stdout

    proc2 = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--synthetic-smoke",
            "--shots",
            "10",
            "--seed",
            "42",
            "--workers",
            "2",
            "--out-dir",
            str(out2),
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"stderr:\n{proc2.stderr}\nstdout:\n{proc2.stdout}"
    assert "TRACK2A_OK mode=synthetic_smoke shots=10" in proc2.stdout

    j1_bytes = (out1 / "report.json").read_bytes()
    j2_bytes = (out2 / "report.json").read_bytes()
    m1_bytes = (out1 / "report.md").read_bytes()
    m2_bytes = (out2 / "report.md").read_bytes()

    for raw in (j1_bytes, j2_bytes, m1_bytes, m2_bytes):
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in raw
        assert "\ufffd" not in raw.decode("utf-8")

    # Byte-identical determinism across workers=1 vs workers=2.
    assert j1_bytes == j2_bytes
    assert m1_bytes == m2_bytes
    assert hashlib.sha256(j1_bytes).hexdigest() == hashlib.sha256(j2_bytes).hexdigest()

    report = cast(dict[str, Any], json.loads(j1_bytes.decode("utf-8")))
    assert report["report_version"] == "track2a_cultivation_study_v1"
    assert report["mode"] == "synthetic_smoke"
    assert report["shots_per_cell"] == 10
    assert report["study_cell_count"] == 6
    assert report["verification_cell_count"] == 1
    assert report["total_replay_cells"] == 7
    assert (
        report["study_cell_count"] + report["verification_cell_count"]
        == report["total_replay_cells"]
    )

    cells = cast(list[dict[str, Any]], report["cells"])
    assert {c["part"] for c in cells} == {"A", "B", "C", "D", "E"}
    assert all(c["part"] != "parity" for c in cells)

    # Check 135th verification cell is separate and verified identical.
    parity = cast(dict[str, Any], report["qasm3_parity_check"])
    assert parity["parity_verified"] is True
    assert parity["source_frontend"] == "qasm3_lowered"
    assert parity["paired_source_frontend"] == "qasm2_lowered"
    assert parity["raw_mlir_sha256"] == parity["paired_raw_mlir_sha256"]
    assert parity["mismatches"] == []

    # Check per-cell accounting invariants & cultivation telemetry.
    for row in cells:
        assert "cultivation_model" in row
        assert "latency_model" in row
        assert row["pass_count"] + row["aborted_count"] + row["fail_count"] == 10
        assert (
            row["abort_headroom_count"]
            + row["abort_cultivation_timeout_count"]
            + row["abort_other_count"]
            == row["aborted_count"]
        )
        # Cultivation-only runs emit one ROTATE_SLOT effect per Tier-1 cultivation discard.
        assert row["rotate_slot_effects_total"] == row["tier1_incidents_total"]
        if row["profile_name"] == "C0_disabled":
            assert row["cultivation_model"] is None
            assert row["tier1_incidents_total"] == 0
            assert row["cultivation_accepted_total"] == 0
        if row["profile_name"] == "p008_k1_ready1":
            # Full-stock ready state for 1 t_inject op -> 0 discards, 1 ready consumed per shot.
            assert row["tier1_incidents_total"] == 0
            assert row["rotate_slot_effects_total"] == 0
            assert row["ready_consumed_total"] == 10
            assert row["cultivation_accepted_total"] == 0
        if row["profile_name"] == "att7_k16_mw0":
            assert row["abort_cultivation_timeout_count"] + row["pass_count"] == 10
            assert row["abort_cultivation_timeout_count"] > 0

    # Ensure --out-dir never leaves staged .tmp or .bak files behind.
    assert sorted(p.name for p in out1.iterdir()) == ["report.json", "report.md"]


def test_track2a_determinism_repeated_runs(tmp_path: Path) -> None:
    mod = _load_study_module()
    r1 = tmp_path / "r1"
    r2 = tmp_path / "r2"
    assert (
        mod.main(["--synthetic-smoke", "--shots", "6", "--seed", "99", "--out-dir", str(r1)]) == 0
    )
    assert (
        mod.main(["--synthetic-smoke", "--shots", "6", "--seed", "99", "--out-dir", str(r2)]) == 0
    )
    h1 = hashlib.sha256((r1 / "report.json").read_bytes()).hexdigest()
    h2 = hashlib.sha256((r2 / "report.json").read_bytes()).hexdigest()
    assert h1 == h2


def test_track2a_manifest_oserror_fail_closed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_temp_d7_willow_tree(tmp_path, mod)
    out_dir = tmp_path / "out"

    # 1. OSError on willow_dir.is_dir()
    orig_is_dir = Path.is_dir

    def _fail_is_dir(self: Path) -> bool:
        if self == willow_dir:
            raise OSError("root is_dir denied")
        return orig_is_dir(self)

    monkeypatch.setattr(Path, "is_dir", _fail_is_dir)
    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_dir.exists()
    monkeypatch.setattr(Path, "is_dir", orig_is_dir)

    # 2. OSError on willow_dir.resolve()
    orig_resolve = Path.resolve

    def _fail_resolve(self: Path, strict: bool = False) -> Path:
        if self == willow_dir:
            raise OSError("root resolve denied")
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _fail_resolve)
    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_dir.exists()
    monkeypatch.setattr(Path, "resolve", orig_resolve)

    # 3. OSError on _sha256_file()
    def _fail_sha(path: Path) -> str:
        raise OSError(f"read denied: {path}")

    monkeypatch.setattr(mod, "_sha256_file", _fail_sha)
    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 2
    assert "[EXTERNAL_MANIFEST_ERROR]" in capsys.readouterr().err
    assert not out_dir.exists()


@pytest.mark.parametrize(
    ("override_kwargs", "expected_msg"),
    [
        ({"dataset_name": "wrong_name"}, "dataset_name mismatch"),
        ({"source_doi": "10.5281/zenodo.99999999"}, "source_doi mismatch"),
        ({"code_distance": 5}, "code_distance mismatch"),
        (
            {"num_rounds": 30, "detector_rounds": [0] * 1440},
            "num_rounds mismatch",
        ),
        (
            {"num_detectors": 720, "detector_rounds": [0] * 720},
            "num_detectors mismatch",
        ),
        (
            {"detector_rounds": [0] * 1440},
            "detector_rounds geometry mismatch",
        ),
        ({"provenance": "wrong_provenance"}, "provenance mismatch"),
    ],
)
def test_track2a_external_metadata_mismatch_fail_closed(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    override_kwargs: dict[str, Any],
    expected_msg: str,
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_temp_d7_willow_tree(tmp_path, mod, **override_kwargs)
    out_dir = tmp_path / "out"
    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_dir),
            "--shots",
            "2",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "[EXTERNAL_MANIFEST_ERROR]" in err
    assert expected_msg in err
    assert not out_dir.exists()


def test_track2a_worker_exception_fidelity_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    report = mod.run_synthetic_smoke(shots=2, seed=7, workers=1, benchmarks=("pbc_five_op",))
    assert report["study_cell_count"] == 5

    # Build a real _ReplayCellTask with corrupted stamped_mlir to trigger LtcError in a spawned worker.
    specs, _ = mod.build_external_cell_specs(benchmarks=("pbc_five_op",))
    hw_base = json.loads(SYNTH_HW_MAP_PATH.read_text(encoding="utf-8"))
    bundle = mod._compile_and_admit(
        stem="pbc_five_op",
        eps_max=float(hw_base["budget"]["eps_max"]),
        base_hw_dict=hw_base,
        active_patches=int(hw_base["active_patches"]),
        resid_tmpl_id=int(hw_base["resid_tmpl_id"]),
        k_resid=int(hw_base["envelope"]["k_resid"]),
        catalog=hw_base["catalog"],
        policy=hw_base["policy"],
        stall_model=hw_base["stall_model"],
        pool_override=1600,
    )
    meta = mod.load_zenodo_meta(mod.SYNTH_META_PATH)
    shots = tuple(mod.load_b8_shots(mod.SYNTH_B8_PATH, meta, max_shots=2))
    bad_spec = specs[0]
    bad_spec = replace(
        bad_spec, dataset=meta.dataset_name, dataset_provenance=mod.SYNTH_SAMPLE_PROVENANCE
    )
    bad_task = mod._ReplayCellTask(
        index=0,
        spec=bad_spec,
        raw_mlir_sha256=bundle.raw_mlir_sha256,
        stamped_mlir="not valid mlir",
        stamped_witness=bundle.stamped_witness,
        stress_trace_dict=bundle.stress_trace_dict,
        shots=shots,
        seed=7,
        eps_wc=bundle.eps_wc,
        eps_slack=bundle.eps_slack,
        t_prog_cyc=bundle.t_prog_cyc,
        d_buf_cyc=bundle.d_buf_cyc,
    )
    ok_task = mod._ReplayCellTask(
        index=1,
        spec=bad_spec,
        raw_mlir_sha256=bundle.raw_mlir_sha256,
        stamped_mlir=bundle.stamped_mlir,
        stamped_witness=bundle.stamped_witness,
        stress_trace_dict=bundle.stress_trace_dict,
        shots=shots,
        seed=7,
        eps_wc=bundle.eps_wc,
        eps_slack=bundle.eps_slack,
        t_prog_cyc=bundle.t_prog_cyc,
        d_buf_cyc=bundle.d_buf_cyc,
    )

    # 1. Real spawned ProcessPoolExecutor(max_workers=2) preserves LtcError class/code without BrokenProcessPool.
    # Pass scripts/ on PYTHONPATH so Windows spawn workers import the standalone script cleanly.
    spawn_code = (
        "import json; "
        "from dataclasses import replace; "
        "import run_track2a_cultivation_study as mod; "
        "specs, _ = mod.build_external_cell_specs(benchmarks=('pbc_five_op',)); "
        "hw_base = json.loads(mod.SYNTH_HW_MAP_PATH.read_text(encoding='utf-8')); "
        "bundle = mod._compile_and_admit("
        "stem='pbc_five_op', eps_max=float(hw_base['budget']['eps_max']), "
        "base_hw_dict=hw_base, active_patches=int(hw_base['active_patches']), "
        "resid_tmpl_id=int(hw_base['resid_tmpl_id']), k_resid=int(hw_base['envelope']['k_resid']), "
        "catalog=hw_base['catalog'], policy=hw_base['policy'], "
        "stall_model=hw_base['stall_model'], pool_override=1600); "
        "meta = mod.load_zenodo_meta(mod.SYNTH_META_PATH); "
        "shots = tuple(mod.load_b8_shots(mod.SYNTH_B8_PATH, meta, max_shots=2)); "
        "spec = replace(specs[0], dataset=meta.dataset_name, "
        "dataset_provenance=mod.SYNTH_SAMPLE_PROVENANCE); "
        "bad = mod._ReplayCellTask(index=0, spec=spec, raw_mlir_sha256=bundle.raw_mlir_sha256, "
        "stamped_mlir='not valid mlir', stamped_witness=bundle.stamped_witness, "
        "stress_trace_dict=bundle.stress_trace_dict, shots=shots, seed=7, "
        "eps_wc=bundle.eps_wc, eps_slack=bundle.eps_slack, "
        "t_prog_cyc=bundle.t_prog_cyc, d_buf_cyc=bundle.d_buf_cyc); "
        "ok = replace(bad, index=1, stamped_mlir=bundle.stamped_mlir); "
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

    # 2. _execute_replay_cell_task_safe preserves FrontendError and LtcError payloads verbatim.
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

    # 3. Cancellation path invokes pending.cancel() and executor.shutdown(wait=True, cancel_futures=True).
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


def test_track2a_benchmark_validation_every_entrypoint(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_temp_d7_willow_tree(tmp_path, mod)

    # build_external_cell_specs rejects empty, unknown, duplicate, and raw str inputs.
    for bad in ((), ("unknown",), ("qft_3q", "qft_3q"), "qft_3q"):
        with pytest.raises(ValueError):
            mod.build_external_cell_specs(benchmarks=bad)

    # run_external_cultivation_study rejects empty/unknown/duplicate benchmarks.
    for bad in ((), ("unknown",), ("pbc_five_op", "pbc_five_op")):
        with pytest.raises(ValueError):
            mod.run_external_cultivation_study(
                willow_dir,
                manifest_file,
                shots=1,
                benchmarks=bad,
            )

    # run_synthetic_smoke rejects unsupported adder_4q/ising_3q (never silently drops them).
    for bad_syn in ((), ("adder_4q",), ("pbc_five_op", "adder_4q"), ("ising_3q",)):
        with pytest.raises(ValueError):
            mod.run_synthetic_smoke(shots=1, benchmarks=bad_syn)

    # CLI --synthetic-smoke --benchmarks pbc_five_op,adder_4q fails closed exit 2.
    out_dir = tmp_path / "syn_bad"
    rc = mod.main(
        [
            "--synthetic-smoke",
            "--benchmarks",
            "pbc_five_op,adder_4q",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 2
    assert "adder_4q" in capsys.readouterr().err
    assert not out_dir.exists()


def test_track2a_external_happy_path_parity_and_determinism(tmp_path: Path) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_temp_d7_willow_tree(tmp_path, mod)
    expected_manifest_sha = f"sha256:{hashlib.sha256(manifest_file.read_bytes()).hexdigest()}"

    out1 = tmp_path / "ext_run1"
    out2 = tmp_path / "ext_run2"
    for out_dir in (out1, out2):
        rc = mod.main(
            [
                "--willow-dir",
                str(willow_dir),
                "--manifest",
                str(manifest_file),
                "--out-dir",
                str(out_dir),
                "--shots",
                "1",
                "--seed",
                "42",
                "--workers",
                "1",
                "--benchmarks",
                "qft_3q",
            ]
        )
        assert rc == 0

    j1 = (out1 / "report.json").read_bytes()
    j2 = (out2 / "report.json").read_bytes()
    assert j1 == j2
    report = cast(dict[str, Any], json.loads(j1.decode("utf-8")))
    assert report["mode"] == "external_willow"
    assert report["manifest_sha256"] == expected_manifest_sha
    assert report["source_doi"] == mod.EXTERNAL_DOI
    assert report["study_cell_count"] == 18
    assert report["verification_cell_count"] == 1
    assert report["total_replay_cells"] == 19
    assert report["provenance"]["hardware_replay_rounds"] == 31
    assert "31-round syndrome prefix" in report["provenance"]["caveat"]

    parity = cast(dict[str, Any], report["qasm3_parity_check"])
    assert parity["parity_verified"] is True
    assert parity["source_frontend"] == "qasm3_lowered"
    assert parity["paired_source_frontend"] == "qasm2_lowered"
    assert parity["raw_mlir_sha256"] == parity["paired_raw_mlir_sha256"]

    md_text = (out1 / "report.md").read_text(encoding="utf-8")
    assert "Hardware replay rounds:" in md_text
    assert "31-round syndrome prefix" in md_text


def test_track2a_nonzero_control_and_toctou_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()
    nonzero_b8 = b"\x01" + (b"\x00" * ((1440 + 7) // 8 * 2 - 1))
    willow_dir, manifest_file = _create_temp_d7_willow_tree(
        tmp_path / "nz",
        mod,
        zero_b8_override=nonzero_b8,
    )
    out_nz = tmp_path / "out_nz"
    rc = mod.main(
        [
            "--willow-dir",
            str(willow_dir),
            "--manifest",
            str(manifest_file),
            "--out-dir",
            str(out_nz),
            "--shots",
            "1",
            "--benchmarks",
            "pbc_five_op",
        ]
    )
    assert rc == 2
    err = capsys.readouterr().err
    assert "[EXTERNAL_MANIFEST_ERROR]" in err
    assert "non-zero syndrome weight" in err
    assert not out_nz.exists()

    # Post-load TOCTOU detection: second verify_external_manifest call sees a changed digest.
    clean_dir, clean_manifest = _create_temp_d7_willow_tree(tmp_path / "toctou", mod)
    orig_verify = mod.verify_external_manifest
    calls = {"n": 0}

    def _toctou_verify(wdir: Path, mpath: Path) -> Any:
        calls["n"] += 1
        manifest, digest = orig_verify(wdir, mpath)
        if calls["n"] >= 2:
            return manifest, "sha256:" + ("0" * 64)
        return manifest, digest

    monkeypatch.setattr(mod, "verify_external_manifest", _toctou_verify)
    out_t = tmp_path / "out_toctou"
    rc_t = mod.main(
        [
            "--willow-dir",
            str(clean_dir),
            "--manifest",
            str(clean_manifest),
            "--out-dir",
            str(out_t),
            "--shots",
            "1",
            "--benchmarks",
            "pbc_five_op",
        ]
    )
    assert rc_t == 2
    assert "modified during load" in capsys.readouterr().err
    assert not out_t.exists()


def test_track2a_manifest_validation_negative_cases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    willow_dir, manifest_file = _create_temp_d7_willow_tree(tmp_path, mod)
    base_manifest = cast(dict[str, Any], json.loads(manifest_file.read_text(encoding="utf-8")))

    # 1. Wrong schema_version.
    bad_sv = tmp_path / "bad_sv.json"
    _write_json_lf(bad_sv, {**base_manifest, "schema_version": "wrong_v0"})
    with pytest.raises(mod.ExternalManifestError, match="schema_version"):
        mod.load_external_manifest(bad_sv)

    # 2. Duplicate path entry.
    bad_dup = tmp_path / "bad_dup.json"
    _write_json_lf(
        bad_dup,
        {**base_manifest, "files": [base_manifest["files"][0], base_manifest["files"][0]]},
    )
    with pytest.raises(mod.ExternalManifestError, match="Duplicate"):
        mod.load_external_manifest(bad_dup)

    # 3. Unsafe traversal / absolute / backslash paths.
    for bad_path in ("../escape.b8", "/abs/path.b8", "a\\b.b8", "C:/drive/x.b8"):
        p = tmp_path / "bad_path.json"
        bad_entry = {**base_manifest["files"][0], "path": bad_path}
        _write_json_lf(p, {**base_manifest, "files": [bad_entry]})
        with pytest.raises(mod.ExternalManifestError):
            mod.load_external_manifest(p)

    # 4. Invalid sha256 digest and bool/negative size_bytes.
    for bad_entry in (
        {**base_manifest["files"][0], "sha256": "sha256:ZZZZ"},
        {**base_manifest["files"][0], "size_bytes": True},
        {**base_manifest["files"][0], "size_bytes": -1},
    ):
        p = tmp_path / "bad_entry.json"
        _write_json_lf(p, {**base_manifest, "files": [bad_entry]})
        with pytest.raises(mod.ExternalManifestError):
            mod.load_external_manifest(p)

    # 5. Missing required path & wrong DOI.
    omit_dir, omit_manifest = _create_temp_d7_willow_tree(
        tmp_path / "omit", mod, omit_path=mod._REL_D7_ZERO_B8
    )
    with pytest.raises(mod.ExternalManifestError, match=mod._REL_D7_ZERO_B8):
        mod.run_external_cultivation_study(omit_dir, omit_manifest, shots=1)

    doi_dir, doi_manifest = _create_temp_d7_willow_tree(
        tmp_path / "doi", mod, manifest_doi="10.5281/zenodo.99999999"
    )
    with pytest.raises(mod.ExternalManifestError, match="source_doi mismatch"):
        mod.run_external_cultivation_study(doi_dir, doi_manifest, shots=1)

    # 6. Missing external file, wrong size, wrong SHA-256.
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

    # 7. Resolved-path escape outside --willow-dir.
    orig_resolve = Path.resolve

    def _escape_resolve(self: Path, strict: bool = False) -> Path:
        if self.name == "policy.json":
            return (tmp_path / "outside.json").resolve()
        return orig_resolve(self, strict=strict)

    monkeypatch.setattr(Path, "resolve", _escape_resolve)
    with pytest.raises(mod.ExternalManifestError, match="escapes"):
        mod.verify_external_manifest(willow_dir, manifest_file)


def test_track2a_transactional_write_outputs_and_fd_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load_study_module()
    report = mod.run_synthetic_smoke(shots=1, seed=7, workers=1, benchmarks=("pbc_five_op",))
    out_dir = tmp_path / "tx"
    out_json, out_md = mod._write_outputs(report, out_dir=out_dir)
    old_json = out_json.read_bytes()
    assert out_md.is_file()

    # 1. Single failure on second replace rolls back existing report.json.
    orig_replace = os.replace

    def _fail_md_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == out_md:
            raise OSError("md replace failed")
        orig_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_md_replace)
    modified = {**report, "seed": 999}
    with pytest.raises(OSError, match="md replace failed"):
        mod._write_outputs(modified, out_dir=out_dir)
    assert out_json.read_bytes() == old_json
    assert sorted(p.name for p in out_dir.iterdir()) == ["report.json", "report.md"]

    # 2. Failure without pre-existing report.json removes partial report.json.
    fresh_dir = tmp_path / "tx_fresh"

    def _fail_fresh_md(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == fresh_dir / "report.md":
            raise OSError("fresh md failed")
        orig_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_fresh_md)
    with pytest.raises(OSError, match="fresh md failed"):
        mod._write_outputs(report, out_dir=fresh_dir)
    assert not (fresh_dir / "report.json").exists()
    assert not (fresh_dir / "report.md").exists()

    # 3. Double failure (md replace fails + rollback restore fails) retains .json.bak.
    def _fail_double(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        if Path(dst) == out_md:
            raise OSError("md failed")
        if Path(src).suffix == ".bak":
            raise OSError("restore failed")
        orig_replace(src, dst)

    monkeypatch.setattr(mod.os, "replace", _fail_double)
    with pytest.raises(OSError, match="backup retained"):
        mod._write_outputs(modified, out_dir=out_dir)
    retained = list(out_dir.glob("*.bak"))
    assert len(retained) == 1
    assert retained[0].read_bytes() == old_json

    # 4. _stage_temp_bytes closes raw fd and removes temp file when fdopen fails.
    closed_fds: list[int] = []
    orig_close = os.close

    def _spy_close(fd: int) -> None:
        closed_fds.append(fd)
        orig_close(fd)

    def _fail_fdopen(fd: int, mode: str) -> Any:
        raise OSError("fdopen failed")

    monkeypatch.setattr(mod.os, "close", _spy_close)
    monkeypatch.setattr(mod.os, "fdopen", _fail_fdopen)
    stage_dir = tmp_path / "stage"
    stage_dir.mkdir()
    with pytest.raises(OSError, match="fdopen failed"):
        mod._stage_temp_bytes(stage_dir / "x.json", b"{}\n", suffix=".tmp")
    assert len(closed_fds) == 1
    assert list(stage_dir.iterdir()) == []


def test_track2a_parity_frontend_tokens_and_symmetric_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mod = _load_study_module()

    # F6: strict kv int parsing (positive simulator formats + negative malformed formats).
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
        ("CULTIVATION_ACCEPTED:op=5:wave=2", "CULTIVATION_ACCEPTED:", "wait_cyc", ":"),
        ("CULTIVATION_ACCEPTED:op=5:wait_cyc=abc", "CULTIVATION_ACCEPTED:", "wait_cyc", ":"),
        ("op=5;active_wait_cyc=-1", "op=", "active_wait_cyc", ";"),
    ):
        with pytest.raises(RuntimeError):
            mod._require_kv_int(bad_text, prefix=prefix, key=key, sep=sep)

    # Confirm nonzero wait_cyc_per_shot telemetry appears in synthetic smoke cultivation runs.
    smoke = mod.run_synthetic_smoke(shots=10, seed=42, workers=1, benchmarks=("pbc_five_op",))
    cult_row = next(r for r in smoke["cells"] if r["profile_name"] == "p008_k8")
    assert cult_row["wait_cyc_per_shot"]["max"] > 0.0

    # Parity negative mutations (raw_mlir_sha256 and pass_count).
    qft_smoke = mod.run_synthetic_smoke(shots=2, seed=42, workers=1, benchmarks=("qft_3q",))
    q2_row = qft_smoke["cells"][0]
    q3_row = qft_smoke["qasm3_parity_check"]["result"]
    with pytest.raises(RuntimeError, match="raw_mlir_sha256"):
        mod._verify_qasm3_parity(
            qasm2_row=q2_row,
            qasm3_row={**q3_row, "raw_mlir_sha256": "sha256:" + ("0" * 64)},
        )
    with pytest.raises(RuntimeError, match="pass_count"):
        mod._verify_qasm3_parity(
            qasm2_row=q2_row,
            qasm3_row={**q3_row, "pass_count": int(q3_row["pass_count"]) + 1},
        )

    # F5: _assert_bundle_frontend rejects disagreement between spec and compiled manifest.
    specs, _ = mod.build_external_cell_specs(benchmarks=("pbc_five_op",))
    wrong_bundle = mod._CompiledBundle(
        raw_mlir_sha256="sha256:" + ("0" * 64),
        stamped_mlir="",
        stamped_witness="",
        stress_trace_dict={},
        eps_wc=0.0,
        eps_slack=0.0,
        t_prog_cyc=1,
        d_buf_cyc=1,
        source_frontend="qasm2_lowered",
    )
    with pytest.raises(RuntimeError, match="source_frontend mismatch"):
        mod._assert_bundle_frontend(wrong_bundle, specs[0])

    # F7: workers=1 wraps unexpected exceptions symmetrically with workers>1.
    hw_base = json.loads(SYNTH_HW_MAP_PATH.read_text(encoding="utf-8"))
    bundle = mod._compile_and_admit(
        stem="pbc_five_op",
        eps_max=float(hw_base["budget"]["eps_max"]),
        base_hw_dict=hw_base,
        active_patches=int(hw_base["active_patches"]),
        resid_tmpl_id=int(hw_base["resid_tmpl_id"]),
        k_resid=int(hw_base["envelope"]["k_resid"]),
        catalog=hw_base["catalog"],
        policy=hw_base["policy"],
        stall_model=hw_base["stall_model"],
        pool_override=1600,
    )
    meta = mod.load_zenodo_meta(mod.SYNTH_META_PATH)
    shots = tuple(mod.load_b8_shots(mod.SYNTH_B8_PATH, meta, max_shots=1))
    dummy_task = mod._ReplayCellTask(
        index=0,
        spec=specs[0],
        raw_mlir_sha256=bundle.raw_mlir_sha256,
        stamped_mlir=bundle.stamped_mlir,
        stamped_witness=bundle.stamped_witness,
        stress_trace_dict=bundle.stress_trace_dict,
        shots=shots,
        seed=1,
        eps_wc=bundle.eps_wc,
        eps_slack=bundle.eps_slack,
        t_prog_cyc=bundle.t_prog_cyc,
        d_buf_cyc=bundle.d_buf_cyc,
    )

    orig_run_replay = mod._run_replay_cell

    def _raise_key_error(_task: Any) -> dict[str, Any]:
        raise KeyError("boom_key")

    monkeypatch.setattr(mod, "_run_replay_cell", _raise_key_error)
    with pytest.raises(RuntimeError, match=r"KeyError: 'boom_key'"):
        mod._run_tasks([dummy_task], workers=1, t0=0.0)
    monkeypatch.setattr(mod, "_run_replay_cell", orig_run_replay)

    # F7: PackageNotFoundError handled cleanly in main() with exit 2.
    def _missing_pkg(_name: str) -> str:
        raise importlib.metadata.PackageNotFoundError("qt-ltc")

    monkeypatch.setattr(mod.importlib.metadata, "version", _missing_pkg)
    out_pkg = tmp_path / "pkg_fail"
    rc_pkg = mod.main(["--synthetic-smoke", "--shots", "1", "--out-dir", str(out_pkg)])
    assert rc_pkg == 2
    assert "not installed" in capsys.readouterr().err
    assert not out_pkg.exists()

    # BrokenProcessPool mapped to [WORKER_POOL_ERROR] exit 2 in main().
    def _raise_bpp(**_kwargs: Any) -> dict[str, Any]:
        raise BrokenProcessPool("pool crashed")

    monkeypatch.setattr(mod, "run_synthetic_smoke", _raise_bpp)
    out_bpp = tmp_path / "bpp_fail"
    rc_bpp = mod.main(["--synthetic-smoke", "--shots", "1", "--out-dir", str(out_bpp)])
    assert rc_bpp == 2
    assert "[WORKER_POOL_ERROR]" in capsys.readouterr().err
    assert not out_bpp.exists()
