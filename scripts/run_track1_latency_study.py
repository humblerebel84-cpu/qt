#!/usr/bin/env python3
"""Track 1 external-data calibration and decoder-latency sensitivity harness.

Verifies SHA-256 digests and byte sizes of external Google Willow Zenodo
artifacts before running the unmodified v0.2.0 compile -> admit -> verify ->
replay_zenodo_slice pipeline. Never modifies src/, schemas/, or external inputs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import copy
import hashlib
import json
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, cast

from qt_ltc.admission import CatalogEntry, build_profile_catalog, run_admission_gate
from qt_ltc.cli.stress_trace import parse_stress_trace_mapping
from qt_ltc.core.errors import LtcError
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.frontend import (
    FrontendError,
    compile_pbc_to_ltc,
    compile_qasm2_to_ltc,
    load_pbc_circuit_file,
)
from qt_ltc.frontend.loaders import parse_hardware_map_mapping
from qt_ltc.frontend.types import CompileArtifacts, HardwareMap
from qt_ltc.sim.types import ScheduledStressEvent, SimConfig
from qt_ltc.sim.zenodo_replay import (
    HeavyTailLatencyModel,
    ReplaySummary,
    SyndromeShot,
    ZenodoDatasetMeta,
    load_b8_shots,
    load_zenodo_meta,
    replay_zenodo_slice,
)
from qt_ltc.verifier.engine import verify_artifacts

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST_PATH = REPO_ROOT / "scripts" / "willow_external_manifest.json"
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
SYNTH_HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"
SYNTH_B8_PATH = REPO_ROOT / "tests" / "fixtures" / "sim" / "willow_schema_sample.b8"
SYNTH_META_PATH = REPO_ROOT / "tests" / "fixtures" / "sim" / "willow_schema_sample.meta.json"

MANIFEST_SCHEMA_VERSION = "willow_external_manifest_v1"
REPORT_SCHEMA_VERSION = "track1_latency_study_v1"
EXTERNAL_DOI = "10.5281/zenodo.13273331"
EXTERNAL_SYNDROME_PROVENANCE = f"external_google_willow_zenodo_{EXTERNAL_DOI}"
EXPECTED_EXTERNAL_PROVENANCE = "google_willow_zenodo_real_hardware"
EXPECTED_EXTERNAL_ROUNDS = 31
EXPECTED_D5_DETECTORS = 720
EXPECTED_D7_DETECTORS = 1440
CONTROL_DATASET_PROVENANCE = "all_zero_synthetic_control"
SYNTH_SAMPLE_PROVENANCE = "checked_in_synthetic_schema_sample"
EXTERNAL_CATALOG_SOURCE = "external_google_willow_adr016_calibrated_catalogs"
SYNTH_CATALOG_SOURCE = "checked_in_synthetic_hw_map"
SYNTH_OP_COSTS_SOURCE = "synthetic_hand_authored_step3_benchmarks"
SYNTH_ENVELOPE_SOURCE = "synthetic_hand_authored_step3_benchmarks"
LATENCY_MODEL_SOURCE = "parameterized_heavy_tail_over_catalog_t_base_ns"
EPS_MAX_GRID: tuple[float, ...] = (0.55, 0.75, 0.99)
FEASIBILITY_EPS_MAX = 0.99

_REL_D5_META = "d5_r30_meta_preview.json"
_REL_D5_REAL_B8 = "google_105Q_surface_code_d3_d5_d7/d5_at_q8_7/X/r30/detection_events.b8"
_REL_D5_ZERO_B8 = "track2_rerun/clean_zero_d5.b8"
_REL_D5_CATALOG = "track2_rerun/inputs/willow_cal_d5_degraded_catalog.json"

_REL_D7_META = "step3_d7/d7_meta_preview.json"
_REL_D7_REAL_B8 = "google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/X/r30/detection_events.b8"
_REL_D7_ZERO_B8 = "track2_rerun/clean_zero_d7.b8"
_REL_D7_CATALOG = "track2_rerun/inputs/willow_cal_d7_w14_degraded_catalog.json"

_REL_POLICY = "step3_d5/inputs/policy.json"
_REL_STALL = "step3_d5/inputs/stall_prefill.json"

REQUIRED_EXTERNAL_PATHS: frozenset[str] = frozenset(
    {
        _REL_D5_META,
        _REL_D5_REAL_B8,
        _REL_D5_ZERO_B8,
        _REL_D5_CATALOG,
        _REL_D7_META,
        _REL_D7_REAL_B8,
        _REL_D7_ZERO_B8,
        _REL_D7_CATALOG,
        _REL_POLICY,
        _REL_STALL,
    }
)

_LATENCY_REGIMES: tuple[tuple[str, HeavyTailLatencyModel], ...] = (
    (
        "R0_clean_baseline",
        HeavyTailLatencyModel(
            p_tail=0.0,
            tail_dist="pareto",
            tail_scale_ns=1.0,
            tail_alpha=2.0,
        ),
    ),
    (
        "R1_mild_tail_1us",
        HeavyTailLatencyModel(
            p_tail=0.001,
            tail_dist="pareto",
            tail_scale_ns=1000.0,
            tail_alpha=2.0,
        ),
    ),
    (
        "R2_moderate_tail_6us",
        HeavyTailLatencyModel(
            p_tail=0.01,
            tail_dist="pareto",
            tail_scale_ns=6350.0,
            tail_alpha=2.0,
        ),
    ),
    (
        "R3_heavy_tail_53us",
        HeavyTailLatencyModel(
            p_tail=0.05,
            tail_dist="pareto",
            tail_scale_ns=53000.0,
            tail_alpha=2.0,
        ),
    ),
    (
        "R4_severe_burst_90us",
        HeavyTailLatencyModel(
            p_tail=0.10,
            tail_dist="pareto",
            tail_scale_ns=90000.0,
            tail_alpha=1.8,
        ),
    ),
)

_SYNTH_REGIME_NAMES = frozenset({"R0_clean_baseline", "R3_heavy_tail_53us"})
_QASM_BENCHMARKS: tuple[tuple[str, int], ...] = (
    ("qft_3q", 3),
    ("adder_4q", 4),
    ("ising_3q", 3),
)


class ExternalManifestError(RuntimeError):
    """Raised when the external Willow manifest or any referenced file fails verification."""


@dataclass(frozen=True, slots=True)
class ManifestFileEntry:
    path: str
    size_bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class VerifiedManifest:
    schema_version: str
    source_doi: str
    provenance_note: str
    files: tuple[ManifestFileEntry, ...]


def _is_plain_nonneg_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _is_valid_sha256_digest(value: object) -> bool:
    if not isinstance(value, str) or not value.startswith("sha256:") or len(value) != 71:
        return False
    hex_part = value[7:]
    return all(("0" <= ch <= "9") or ("a" <= ch <= "f") for ch in hex_part)


def _validate_relative_manifest_path(raw_path: object) -> str:
    if not isinstance(raw_path, str) or not raw_path or "\\" in raw_path:
        raise ExternalManifestError(f"Invalid manifest relative path: {raw_path!r}")
    if raw_path.startswith("/") or (len(raw_path) >= 2 and raw_path[1] == ":"):
        raise ExternalManifestError(f"Manifest path must be relative: {raw_path!r}")
    posix = PurePosixPath(raw_path)
    if posix.is_absolute() or any(part in ("..", "") for part in posix.parts):
        raise ExternalManifestError(f"Manifest path contains unsafe segment: {raw_path!r}")
    return posix.as_posix()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return f"sha256:{digest.hexdigest()}"


def _load_json_dict(path: Path, *, label: str) -> dict[str, Any]:
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ExternalManifestError(f"Failed to read {label} JSON {path}: {exc}") from exc
    if not isinstance(loaded, dict):
        raise ExternalManifestError(f"{label} JSON {path} must have a top-level object")
    return loaded


def load_external_manifest(manifest_path: Path) -> VerifiedManifest:
    """Parse and structurally validate scripts/willow_external_manifest.json."""
    raw = _load_json_dict(manifest_path, label="manifest")
    sv = raw.get("schema_version")
    if sv != MANIFEST_SCHEMA_VERSION:
        raise ExternalManifestError(
            f"Unsupported manifest schema_version {sv!r}; expected {MANIFEST_SCHEMA_VERSION!r}"
        )
    source_doi = raw.get("source_doi")
    if not isinstance(source_doi, str) or not source_doi.strip():
        raise ExternalManifestError("Manifest source_doi must be a non-empty string")
    provenance_note = raw.get("provenance_note")
    if not isinstance(provenance_note, str) or not provenance_note.strip():
        raise ExternalManifestError("Manifest provenance_note must be a non-empty string")
    files_raw = raw.get("files")
    if not isinstance(files_raw, list) or not files_raw:
        raise ExternalManifestError("Manifest files must be a non-empty list")

    entries: list[ManifestFileEntry] = []
    seen_paths: set[str] = set()
    for idx, item in enumerate(files_raw):
        if not isinstance(item, Mapping):
            raise ExternalManifestError(f"Manifest files[{idx}] must be an object")
        rel_path = _validate_relative_manifest_path(item.get("path"))
        if rel_path in seen_paths:
            raise ExternalManifestError(f"Duplicate manifest path entry: {rel_path!r}")
        seen_paths.add(rel_path)
        size_bytes = item.get("size_bytes")
        if not _is_plain_nonneg_int(size_bytes):
            raise ExternalManifestError(
                f"Manifest files[{idx}].size_bytes must be a non-negative int, got {size_bytes!r}"
            )
        sha256_val = item.get("sha256")
        if not _is_valid_sha256_digest(sha256_val):
            raise ExternalManifestError(
                f"Manifest files[{idx}].sha256 must match sha256:<64-hex>, got {sha256_val!r}"
            )
        entries.append(
            ManifestFileEntry(
                path=rel_path,
                size_bytes=cast(int, size_bytes),
                sha256=cast(str, sha256_val),
            )
        )
    return VerifiedManifest(
        schema_version=cast(str, sv),
        source_doi=source_doi,
        provenance_note=provenance_note,
        files=tuple(entries),
    )


def validate_required_external_manifest(
    manifest: VerifiedManifest,
    *,
    required_paths: frozenset[str] = REQUIRED_EXTERNAL_PATHS,
    expected_doi: str = EXTERNAL_DOI,
) -> None:
    """Fail closed if manifest DOI mismatches or any required input path is omitted."""
    if manifest.source_doi != expected_doi:
        raise ExternalManifestError(
            f"Manifest source_doi mismatch: expected {expected_doi!r}, got {manifest.source_doi!r}"
        )
    manifest_paths = {entry.path for entry in manifest.files}
    missing = sorted(required_paths - manifest_paths)
    if missing:
        raise ExternalManifestError(f"Manifest omits required external files: {', '.join(missing)}")


def verify_external_manifest(willow_dir: Path, manifest_path: Path) -> VerifiedManifest:
    """Fail-closed check that every file in manifest exists with exact size and SHA-256.

    Verifies only entries present in the supplied manifest; direct callers enforcing
    full external-study coverage must invoke ``validate_required_external_manifest()``
    first (as ``run_external_willow_study()`` does).
    """
    manifest = load_external_manifest(manifest_path)
    try:
        root_is_dir = willow_dir.is_dir()
        resolved_root = willow_dir.resolve()
    except OSError as exc:
        raise ExternalManifestError(
            f"Failed to inspect external Willow directory {willow_dir}: {exc}"
        ) from exc
    if not root_is_dir:
        raise ExternalManifestError(f"External Willow directory does not exist: {willow_dir}")
    for entry in manifest.files:
        try:
            target = (resolved_root / Path(*entry.path.split("/"))).resolve()
        except OSError as exc:
            raise ExternalManifestError(
                f"Failed to resolve external manifest path {entry.path!r}: {exc}"
            ) from exc
        try:
            _ = target.relative_to(resolved_root)
        except ValueError as exc:
            raise ExternalManifestError(
                f"Manifest path escapes --willow-dir: {entry.path!r}"
            ) from exc
        try:
            is_file = target.is_file()
        except OSError as exc:
            raise ExternalManifestError(
                f"Failed to inspect external manifest file {entry.path}: {exc}"
            ) from exc
        if not is_file:
            raise ExternalManifestError(
                f"Missing external manifest file: {entry.path} (expected under {willow_dir})"
            )
        try:
            actual_size = target.stat().st_size
        except OSError as exc:
            raise ExternalManifestError(
                f"Failed to stat external manifest file {entry.path}: {exc}"
            ) from exc
        if actual_size != entry.size_bytes:
            raise ExternalManifestError(
                f"Size mismatch for {entry.path}: expected {entry.size_bytes} bytes, got {actual_size}"
            )
        try:
            actual_hash = _sha256_file(target)
        except OSError as exc:
            raise ExternalManifestError(
                f"Failed to read external manifest file {entry.path}: {exc}"
            ) from exc
        if actual_hash != entry.sha256:
            raise ExternalManifestError(
                f"SHA-256 mismatch for {entry.path}: expected {entry.sha256}, got {actual_hash}"
            )
    return manifest


def _stage_temp_bytes(target_path: Path, data: bytes, *, suffix: str) -> Path:
    fd, raw_name = tempfile.mkstemp(
        prefix=f".{target_path.name}.",
        suffix=suffix,
        dir=str(target_path.parent),
    )
    temp_path = Path(raw_name)
    fd_owned = True
    try:
        handle = os.fdopen(fd, "wb")
        fd_owned = False
        with handle:
            handle.write(data)
            handle.flush()
    except BaseException:
        if fd_owned:
            with contextlib.suppress(OSError):
                os.close(fd)
        with contextlib.suppress(OSError):
            temp_path.unlink(missing_ok=True)
        raise
    return temp_path


def _build_hw_map_dict(
    *,
    base_hw_dict: dict[str, Any],
    target_distance: int,
    active_patches: int,
    resid_tmpl_id: int,
    k_resid: int,
    catalog: dict[str, Any],
    policy: dict[str, Any],
    stall_model: dict[str, Any],
    eps_max: float,
    pool_size: int,
) -> dict[str, Any]:
    hw = copy.deepcopy(base_hw_dict)
    # op_costs, envelope, and epoch_defaults come from hand-authored synthetic fixtures,
    # so the compiled HardwareMap artifact must stay conservatively tagged "synthetic".
    hw["provenance"] = "synthetic"
    hw["target_distance"] = target_distance
    hw["seam_d"] = target_distance
    hw["active_patches"] = active_patches
    hw["resid_tmpl_id"] = resid_tmpl_id
    hw["envelope"]["k_resid"] = k_resid
    hw["catalog"] = copy.deepcopy(catalog)
    hw["policy"] = copy.deepcopy(policy)
    hw["stall_model"] = copy.deepcopy(stall_model)
    hw["budget"]["eps_max"] = float(eps_max)
    hw["budget"]["sweep_candidates"] = [[target_distance, pool_size]]
    return hw


def _compile_benchmark(
    stem: str,
    hw_map: HardwareMap,
) -> CompileArtifacts:
    if stem == "pbc_five_op":
        pbc_circuit = load_pbc_circuit_file(BENCH_DIR / "pbc_five_op.json")
        return compile_pbc_to_ltc(pbc_circuit, hw_map)
    qasm_text = (BENCH_DIR / f"{stem}.qasm").read_text(encoding="utf-8")
    return compile_qasm2_to_ltc(qasm_text, hw_map, circuit_name=stem)


def _frontend_rejection_row(
    *,
    stem: str,
    distance: int,
    active_patches: int,
    eps_max: float,
    exc: FrontendError,
) -> dict[str, Any]:
    return {
        "circuit": stem,
        "distance": distance,
        "active_patches": active_patches,
        "eps_max": float(eps_max),
        "compiled": False,
        "admitted": False,
        "rejection_codes": [exc.code],
        "error_message": str(exc),
        "T_prog_cyc": None,
        "required_pool": None,
        "selected_pool": None,
        "D_buf_cyc": None,
        "eps_wc": None,
        "eps_slack": None,
    }


def _evaluate_static_admission(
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
) -> tuple[dict[str, Any], CompileArtifacts | None, str | None, str | None]:
    init_pool = pool_override if pool_override is not None else 1600
    hw_dict = _build_hw_map_dict(
        base_hw_dict=base_hw_dict,
        target_distance=distance,
        active_patches=active_patches,
        resid_tmpl_id=resid_tmpl_id,
        k_resid=k_resid,
        catalog=catalog,
        policy=policy,
        stall_model=stall_model,
        eps_max=eps_max,
        pool_size=init_pool,
    )
    hw_obj = parse_hardware_map_mapping(hw_dict)
    try:
        artifacts = _compile_benchmark(stem, hw_obj)
    except FrontendError as exc:
        return (
            _frontend_rejection_row(
                stem=stem,
                distance=distance,
                active_patches=active_patches,
                eps_max=eps_max,
                exc=exc,
            ),
            None,
            None,
            None,
        )

    req_pool = int(cast(int, artifacts.manifest_dict["required_pool"]))
    t_prog = int(cast(int, artifacts.manifest_dict["planned_total_latency_cyc"]))
    chosen_pool = pool_override if pool_override is not None else max(1, req_pool)

    if chosen_pool != init_pool:
        hw_dict = _build_hw_map_dict(
            base_hw_dict=base_hw_dict,
            target_distance=distance,
            active_patches=active_patches,
            resid_tmpl_id=resid_tmpl_id,
            k_resid=k_resid,
            catalog=catalog,
            policy=policy,
            stall_model=stall_model,
            eps_max=eps_max,
            pool_size=chosen_pool,
        )
        hw_obj = parse_hardware_map_mapping(hw_dict)
        try:
            artifacts = _compile_benchmark(stem, hw_obj)
        except FrontendError as exc:
            return (
                _frontend_rejection_row(
                    stem=stem,
                    distance=distance,
                    active_patches=active_patches,
                    eps_max=eps_max,
                    exc=exc,
                ),
                None,
                None,
                None,
            )

    cat = build_profile_catalog(
        [
            CatalogEntry(
                profile=hw_obj.target_profile,
                template_lut=hw_obj.target_template_lut,
                template_lut_sym=hw_obj.target_template_lut_sym,
            )
        ]
    )
    gate_res = run_admission_gate(
        parse_mlir(artifacts.raw_mlir_text),
        cat,
        artifact_scope="mlir_and_qir",
    )
    if not gate_res.passed or gate_res.stamped_bundle is None:
        rej_codes = sorted(
            {
                *(d.code.value for d in gate_res.diagnostics),
                *(t.reason for t in gate_res.candidates_trace if t.reason is not None),
            }
        )
        trace0 = gate_res.candidates_trace[0] if gate_res.candidates_trace else None
        return (
            {
                "circuit": stem,
                "distance": distance,
                "active_patches": active_patches,
                "eps_max": float(eps_max),
                "compiled": True,
                "admitted": False,
                "rejection_codes": rej_codes,
                "error_message": None,
                "T_prog_cyc": t_prog,
                "required_pool": req_pool,
                "selected_pool": chosen_pool,
                "D_buf_cyc": trace0.D_buf_cyc if trace0 is not None else None,
                "eps_wc": trace0.eps_wc if trace0 is not None else None,
                "eps_slack": trace0.eps_slack if trace0 is not None else None,
            },
            artifacts,
            None,
            None,
        )

    stamped_mlir = gate_res.stamped_bundle.stamped_mlir_text
    stamped_witness = gate_res.stamped_bundle.stamped_witness_json
    stamped_qir = gate_res.stamped_bundle.stamped_qir_text
    verify_res = verify_artifacts(
        stamped_mlir,
        witness_text=stamped_witness,
        qir_text=stamped_qir,
    )
    if not verify_res.passed:
        first = verify_res.diagnostics[0]
        raise LtcError(first, extra_diagnostics=verify_res.diagnostics[1:])

    selected = cast(Mapping[str, Any], gate_res.witness["selected"])
    arith = cast(Mapping[str, Any], selected["arithmetic"])
    return (
        {
            "circuit": stem,
            "distance": distance,
            "active_patches": active_patches,
            "eps_max": float(eps_max),
            "compiled": True,
            "admitted": True,
            "rejection_codes": [],
            "error_message": None,
            "T_prog_cyc": int(selected["T_prog_cyc"]),
            "required_pool": req_pool,
            "selected_pool": gate_res.selected_pool,
            "D_buf_cyc": int(selected["D_buf_cyc"]),
            "eps_wc": float(arith["eps_wc"]),
            "eps_slack": float(arith["eps_slack"]),
        },
        artifacts,
        stamped_mlir,
        stamped_witness,
    )


def _summarize_replay(
    *,
    circuit: str,
    distance: int,
    dataset: str,
    dataset_provenance: str,
    eps_max: float,
    regime_name: str,
    latency_model: HeavyTailLatencyModel,
    summary: ReplaySummary,
) -> dict[str, Any]:
    pass_count = summary.shots_passed
    aborted_count = summary.shots_aborted
    fail_count = summary.shots_invariant_violation
    shots_n = summary.shots_replayed

    if summary.provenance != dataset_provenance:
        raise RuntimeError(
            f"Replay provenance mismatch for {circuit} d={distance} {dataset}: "
            f"expected {dataset_provenance!r}, got {summary.provenance!r}"
        )
    if shots_n < 1:
        raise RuntimeError(
            f"Replay summary for {circuit} d={distance} {dataset} has shots={shots_n}"
        )
    if pass_count < 0 or aborted_count < 0 or fail_count < 0:
        raise RuntimeError(
            f"Negative shot counts in replay summary for {circuit} d={distance} {dataset}: "
            f"pass={pass_count}, aborted={aborted_count}, fail={fail_count}"
        )
    if pass_count + aborted_count + fail_count != shots_n:
        raise RuntimeError(
            f"Replay shot accounting mismatch for {circuit} d={distance} {dataset}: "
            f"{pass_count}+{aborted_count}+{fail_count} != {shots_n}"
        )
    if len(summary.audit_logs) != shots_n:
        raise RuntimeError(
            f"Replay audit_logs length mismatch for {circuit} d={distance} {dataset}: "
            f"{len(summary.audit_logs)} != {shots_n}"
        )

    eps_finals: list[float] = []
    max_hazards = 0.0
    degraded_final_count = 0
    total_late_verdicts = 0
    total_tier2_late_fallbacks = 0
    total_tier2_epoch_timeouts = 0
    total_tier4_aborts = int(summary.tier_incident_totals["tier4"])
    epochs_committed_total = 0

    for audit in summary.audit_logs:
        eps_finals.append(float(cast(float, audit["eps_remaining_final"])))
        audit_summary = cast(Mapping[str, Any], audit["summary"])
        haz = float(audit_summary["accumulated_hazards"])
        if haz > max_hazards:
            max_hazards = haz
        epochs_committed_total += int(audit_summary["epochs_committed"])

        comp_states = cast(list[Mapping[str, Any]], audit["final_component_states"])
        if any(str(st["state"]) == "DEGRADED" for st in comp_states):
            degraded_final_count += 1

        incidents = cast(list[Mapping[str, Any]], audit["incidents"])
        for inc in incidents:
            kind = str(inc["kind"])
            tier = int(inc["tier"])
            detail = str(inc["detail"])
            if kind == "LATE_VERDICT_FALLBACK":
                total_tier2_late_fallbacks += 1
                total_late_verdicts += 1
            elif kind == "EPOCH_DRAIN_TIMEOUT":
                total_tier2_epoch_timeouts += 1
            elif tier == 4 and "Late verdict" in detail:
                total_late_verdicts += 1

    return {
        "circuit": circuit,
        "distance": distance,
        "dataset": dataset,
        "dataset_provenance": summary.provenance,
        "eps_max": float(eps_max),
        "regime": regime_name,
        "latency_params": {
            "p_tail": latency_model.p_tail,
            "tail_dist": latency_model.tail_dist,
            "tail_scale_ns": latency_model.tail_scale_ns,
            "tail_alpha": latency_model.tail_alpha,
        },
        "shots": shots_n,
        "pass_count": pass_count,
        "fail_count": fail_count,
        "aborted_count": aborted_count,
        "pass_rate": (pass_count / shots_n) if shots_n > 0 else 0.0,
        "degraded_final_count": degraded_final_count,
        "min_eps_remaining": min(eps_finals) if eps_finals else 0.0,
        "mean_eps_remaining": (sum(eps_finals) / len(eps_finals)) if eps_finals else 0.0,
        "max_accumulated_hazards": max_hazards,
        "total_late_verdicts": total_late_verdicts,
        "total_tier2_late_fallbacks": total_tier2_late_fallbacks,
        "total_tier2_epoch_timeouts": total_tier2_epoch_timeouts,
        "total_tier4_aborts": total_tier4_aborts,
        "epochs_committed_total": epochs_committed_total,
    }


def _stress_events_from_artifacts(artifacts: CompileArtifacts) -> tuple[ScheduledStressEvent, ...]:
    parsed = parse_stress_trace_mapping(cast(Mapping[str, object], artifacts.stress_trace_dict))
    return tuple(ScheduledStressEvent(cycle=ev.cycle, event=ev) for ev in parsed)


def _run_replay_cell(
    *,
    circuit: str,
    distance: int,
    dataset_label: str,
    dataset_provenance: str,
    eps_max: float,
    regime_name: str,
    latency_model: HeavyTailLatencyModel,
    stamped_mlir: str,
    stamped_witness: str,
    base_stress_events: tuple[ScheduledStressEvent, ...],
    shots: Sequence[SyndromeShot],
    seed: int,
) -> dict[str, Any]:
    summary = replay_zenodo_slice(
        stamped_mlir,
        stamped_witness,
        shots,
        latency_model,
        dataset_name=dataset_label,
        provenance=dataset_provenance,
        config=SimConfig(seed=seed),
        seed=seed,
        base_stress_events=base_stress_events,
    )
    return _summarize_replay(
        circuit=circuit,
        distance=distance,
        dataset=dataset_label,
        dataset_provenance=dataset_provenance,
        eps_max=eps_max,
        regime_name=regime_name,
        latency_model=latency_model,
        summary=summary,
    )


def _run_tasks(
    tasks: Sequence[_ReplayCellTask],
    *,
    workers: int,
    t0: float,
) -> list[dict[str, Any]]:
    total_tasks = len(tasks)
    indexed_results: list[tuple[int, dict[str, Any]]] = []
    if workers == 1 or total_tasks <= 1:
        for task in tasks:
            idx, res = _execute_replay_cell_task(task)
            indexed_results.append((idx, res))
            sys.stderr.write(
                f"[{len(indexed_results)}/{total_tasks}] {res['circuit']} d={res['distance']} "
                f"{res['dataset']} eps={res['eps_max']:.2f} {res['regime']} "
                f"pass={res['pass_count']}/{res['shots']} ({time.monotonic() - t0:.1f}s)\n"
            )
            sys.stderr.flush()
    else:
        executor = concurrent.futures.ProcessPoolExecutor(max_workers=workers)
        futures: list[concurrent.futures.Future[tuple[int, dict[str, Any]] | _WorkerTaskError]] = []
        cancel_on_exit = True
        try:
            futures = [executor.submit(_execute_replay_cell_task_safe, task) for task in tasks]
            for fut in concurrent.futures.as_completed(futures):
                outcome = fut.result()
                if isinstance(outcome, _WorkerTaskError):
                    raise RuntimeError(_format_worker_error(outcome))
                idx, res = outcome
                indexed_results.append((idx, res))
                sys.stderr.write(
                    f"[{len(indexed_results)}/{total_tasks}] {res['circuit']} d={res['distance']} "
                    f"{res['dataset']} eps={res['eps_max']:.2f} {res['regime']} "
                    f"pass={res['pass_count']}/{res['shots']} ({time.monotonic() - t0:.1f}s)\n"
                )
                sys.stderr.flush()
            cancel_on_exit = False
        finally:
            if cancel_on_exit:
                for pending in futures:
                    pending.cancel()
                executor.shutdown(wait=True, cancel_futures=True)
            else:
                executor.shutdown(wait=True)
    indexed_results.sort(key=lambda pair: pair[0])
    return [res for _, res in indexed_results]


def _hardware_replay_rounds(
    dataset_metadata: Mapping[str, Mapping[str, Any]],
) -> int | dict[str, int]:
    rounds_map = {
        label: int(entry["num_rounds"]) for label, entry in sorted(dataset_metadata.items())
    }
    unique_rounds = set(rounds_map.values())
    if len(unique_rounds) == 1:
        return next(iter(unique_rounds))
    return rounds_map


def _build_external_caveat(
    *,
    dataset_metadata: Mapping[str, Mapping[str, Any]],
    replayed_t_progs: Sequence[tuple[str, int]],
) -> str:
    unique_rounds = sorted({int(entry["num_rounds"]) for entry in dataset_metadata.values()})
    if not unique_rounds:
        rounds_desc = "0-round"
    elif len(unique_rounds) == 1:
        rounds_desc = f"{unique_rounds[0]}-round"
    else:
        rounds_desc = f"{unique_rounds[0]}-{unique_rounds[-1]}-round"

    if not replayed_t_progs:
        return (
            f"Replay configured with a {rounds_desc} hardware syndrome prefix "
            "(real Willow plus all-zero synthetic control), with zero replayed schedules."
        )
    by_circuit: dict[str, list[int]] = {}
    for circuit, t_prog in replayed_t_progs:
        by_circuit.setdefault(circuit, [])
        if t_prog not in by_circuit[circuit]:
            by_circuit[circuit].append(t_prog)
    all_t = sorted({t_prog for _, t_prog in replayed_t_progs})
    range_desc = f"{all_t[0]}-cycle" if len(all_t) == 1 else f"{all_t[0]}-{all_t[-1]}-cycle"
    per_circuit_parts = [
        f"{circuit}={'/'.join(str(v) for v in sorted(vals))}"
        for circuit, vals in sorted(by_circuit.items())
    ]
    return (
        f"Replay injects a {rounds_desc} syndrome prefix (real Willow plus all-zero synthetic "
        f"control) onto {range_desc} compiled schedules ({', '.join(per_circuit_parts)})."
    )


def _validate_replay_rows(
    replay_results: Sequence[Mapping[str, Any]],
    *,
    expected_shots: int,
    dataset_metadata: Mapping[str, Mapping[str, Any]],
    label: str,
) -> None:
    for r in replay_results:
        r_shots = int(r["shots"])
        r_pass = int(r["pass_count"])
        r_abort = int(r["aborted_count"])
        r_fail = int(r["fail_count"])
        r_ds = str(r["dataset"])
        if r_shots != expected_shots:
            raise RuntimeError(
                f"{label} row shot mismatch for {r['circuit']} d={r['distance']} "
                f"{r_ds} {r['regime']}: expected {expected_shots}, got {r_shots}"
            )
        if r_pass + r_abort + r_fail != r_shots:
            raise RuntimeError(
                f"{label} row accounting mismatch for {r['circuit']} d={r['distance']} "
                f"{r_ds} {r['regime']}: {r_pass}+{r_abort}+{r_fail} != {r_shots}"
            )
        if r_fail != 0:
            raise RuntimeError(
                f"{label} invariant violation in {r['circuit']} d={r['distance']} "
                f"{r_ds} {r['regime']}: fail_count={r_fail}"
            )
        expected_prov = str(dataset_metadata[r_ds]["dataset_provenance"])
        if str(r["dataset_provenance"]) != expected_prov:
            raise RuntimeError(
                f"{label} provenance mismatch for {r_ds}: "
                f"expected {expected_prov!r}, got {r['dataset_provenance']!r}"
            )


def run_synthetic_smoke(
    *,
    shots: int = 5,
    shot_offset: int = 0,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, Any]:
    """Run CI-safe Track 1 pipeline smoke over checked-in synthetic fixtures."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    t0 = time.monotonic()
    hw_base = _load_json_dict(SYNTH_HW_MAP_PATH, label="synthetic_hw_map")
    meta = load_zenodo_meta(SYNTH_META_PATH)
    loaded_shots = tuple(
        load_b8_shots(
            SYNTH_B8_PATH,
            meta,
            shot_offset=shot_offset,
            max_shots=shots,
        )
    )
    if not loaded_shots:
        raise ValueError(f"Synthetic smoke dataset {meta.dataset_name!r} returned 0 shots")
    synth_catalog = cast(dict[str, Any], hw_base["catalog"])
    synth_policy = cast(dict[str, Any], hw_base["policy"])
    synth_stall = cast(dict[str, Any], hw_base["stall_model"])
    eps_max = float(hw_base["budget"]["eps_max"])

    row, artifacts, stamped_mlir, stamped_witness = _evaluate_static_admission(
        stem="qft_3q",
        distance=int(hw_base["target_distance"]),
        active_patches=int(hw_base["active_patches"]),
        eps_max=eps_max,
        base_hw_dict=hw_base,
        resid_tmpl_id=int(hw_base["resid_tmpl_id"]),
        k_resid=int(hw_base["envelope"]["k_resid"]),
        catalog=synth_catalog,
        policy=synth_policy,
        stall_model=synth_stall,
        pool_override=1600,
    )
    if not row["admitted"] or artifacts is None or stamped_mlir is None or stamped_witness is None:
        raise RuntimeError(f"Synthetic smoke admission failed unexpectedly: {row}")

    tasks: list[_ReplayCellTask] = []
    for regime_name, model in _LATENCY_REGIMES:
        if regime_name not in _SYNTH_REGIME_NAMES:
            continue
        tasks.append(
            _ReplayCellTask(
                index=len(tasks),
                circuit="qft_3q",
                distance=int(hw_base["target_distance"]),
                dataset_label=meta.dataset_name,
                dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                eps_max=eps_max,
                regime_name=regime_name,
                latency_model=model,
                stamped_mlir=stamped_mlir,
                stamped_witness=stamped_witness,
                stress_trace_dict=artifacts.stress_trace_dict,
                shots=loaded_shots,
                seed=seed,
            )
        )
    replay_results = _run_tasks(tasks, workers=workers, t0=t0)
    dataset_metadata: dict[str, dict[str, Any]] = {
        meta.dataset_name: {
            "loaded_shots": len(loaded_shots),
            "num_rounds": meta.num_rounds,
            "code_distance": meta.code_distance,
            "dataset_provenance": SYNTH_SAMPLE_PROVENANCE,
        }
    }
    _validate_replay_rows(
        replay_results,
        expected_shots=len(loaded_shots),
        dataset_metadata=dataset_metadata,
        label="Synthetic smoke",
    )
    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "mode": "synthetic_smoke",
        "seed": seed,
        "shots_per_cell": len(loaded_shots),
        "shot_offset": shot_offset,
        "dataset_metadata": dataset_metadata,
        "provenance": {
            "hardware_catalog_source": SYNTH_CATALOG_SOURCE,
            "hardware_syndrome_source": SYNTH_SAMPLE_PROVENANCE,
            "control_dataset_source": None,
            "hardware_replay_rounds": _hardware_replay_rounds(dataset_metadata),
            "compiled_circuit_op_costs": SYNTH_OP_COSTS_SOURCE,
            "envelope_and_epoch_defaults_source": SYNTH_ENVELOPE_SOURCE,
            "latency_excursion_model": LATENCY_MODEL_SOURCE,
            "hardware_map_artifact_provenance": "synthetic",
            "caveat": (
                f"Replay injects a {meta.num_rounds}-round synthetic syndrome prefix onto "
                f"{row['T_prog_cyc']}-cycle compiled schedules."
            ),
        },
        "manifest_verified": False,
        "skipped_part_b_configs": [],
        "part_a_feasibility": [row],
        "part_b_replay": replay_results,
    }


@dataclass(frozen=True, slots=True)
class _ReplayCellTask:
    index: int
    circuit: str
    distance: int
    dataset_label: str
    dataset_provenance: str
    eps_max: float
    regime_name: str
    latency_model: HeavyTailLatencyModel
    stamped_mlir: str
    stamped_witness: str
    stress_trace_dict: dict[str, JsonValue]
    shots: tuple[SyndromeShot, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class _WorkerTaskError:
    index: int
    exc_class: str
    error_code: str | None
    message: str


def _format_worker_error(err: _WorkerTaskError) -> str:
    code_part = f" [{err.error_code}]" if err.error_code is not None else ""
    return f"Replay worker task {err.index} failed with {err.exc_class}{code_part}: {err.message}"


def _execute_replay_cell_task(task: _ReplayCellTask) -> tuple[int, dict[str, Any]]:
    parsed = parse_stress_trace_mapping(cast(Mapping[str, object], task.stress_trace_dict))
    base_stress_events = tuple(ScheduledStressEvent(cycle=ev.cycle, event=ev) for ev in parsed)
    result = _run_replay_cell(
        circuit=task.circuit,
        distance=task.distance,
        dataset_label=task.dataset_label,
        dataset_provenance=task.dataset_provenance,
        eps_max=task.eps_max,
        regime_name=task.regime_name,
        latency_model=task.latency_model,
        stamped_mlir=task.stamped_mlir,
        stamped_witness=task.stamped_witness,
        base_stress_events=base_stress_events,
        shots=task.shots,
        seed=task.seed,
    )
    return task.index, result


def _execute_replay_cell_task_safe(
    task: _ReplayCellTask,
) -> tuple[int, dict[str, Any]] | _WorkerTaskError:
    try:
        return _execute_replay_cell_task(task)
    except Exception as exc:
        if isinstance(exc, LtcError):
            code: str | None = exc.diagnostic.code.value
        elif isinstance(exc, FrontendError):
            code = exc.code
        else:
            code = None
        return _WorkerTaskError(
            index=task.index,
            exc_class=type(exc).__name__,
            error_code=code,
            message=str(exc),
        )


def _validate_external_dataset_meta(
    meta: ZenodoDatasetMeta,
    *,
    label: str,
    expected_doi: str,
    expected_distance: int,
    expected_rounds: int,
    expected_detectors: int,
    expected_provenance: str,
) -> None:
    if meta.source_doi != expected_doi:
        raise ExternalManifestError(
            f"Metadata source_doi mismatch for {label}: "
            f"expected {expected_doi!r}, got {meta.source_doi!r}"
        )
    if meta.code_distance != expected_distance:
        raise ExternalManifestError(
            f"Metadata code_distance mismatch for {label}: "
            f"expected {expected_distance}, got {meta.code_distance}"
        )
    if meta.num_rounds != expected_rounds:
        raise ExternalManifestError(
            f"Metadata num_rounds mismatch for {label}: "
            f"expected {expected_rounds}, got {meta.num_rounds}"
        )
    if meta.num_detectors != expected_detectors:
        raise ExternalManifestError(
            f"Metadata num_detectors mismatch for {label}: "
            f"expected {expected_detectors}, got {meta.num_detectors}"
        )
    if meta.provenance != expected_provenance:
        raise ExternalManifestError(
            f"Metadata provenance mismatch for {label}: "
            f"expected {expected_provenance!r}, got {meta.provenance!r}"
        )


def run_external_willow_study(
    willow_dir: Path,
    manifest_path: Path,
    *,
    shots: int = 1000,
    shot_offset: int = 0,
    seed: int = 42,
    workers: int = 1,
) -> dict[str, Any]:
    """Verify external Willow manifest coverage and checksums, then run Parts A and B.

    Caller precondition: ``willow_dir`` must remain immutable for the duration of
    this run because ``qt_ltc.sim.zenodo_replay.load_zenodo_meta`` and
    ``load_b8_shots`` open verified paths directly from the filesystem.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    manifest_struct = load_external_manifest(manifest_path)
    validate_required_external_manifest(manifest_struct)
    manifest = verify_external_manifest(willow_dir, manifest_path)
    validate_required_external_manifest(manifest)
    if manifest != manifest_struct:
        raise ExternalManifestError(f"Manifest modified during verification: {manifest_path}")
    t0 = time.monotonic()

    base_hw = _load_json_dict(SYNTH_HW_MAP_PATH, label="base_hw_map")
    policy = _load_json_dict(willow_dir / _REL_POLICY, label="policy")
    stall = _load_json_dict(willow_dir / _REL_STALL, label="stall_model")
    cat_d5 = _load_json_dict(willow_dir / _REL_D5_CATALOG, label="catalog_d5")
    cat_d7 = _load_json_dict(willow_dir / _REL_D7_CATALOG, label="catalog_d7")

    meta_d5 = load_zenodo_meta(willow_dir / _REL_D5_META)
    meta_d7 = load_zenodo_meta(willow_dir / _REL_D7_META)
    _validate_external_dataset_meta(
        meta_d5,
        label="real_willow_d5_x_r30",
        expected_doi=manifest.source_doi,
        expected_distance=5,
        expected_rounds=EXPECTED_EXTERNAL_ROUNDS,
        expected_detectors=EXPECTED_D5_DETECTORS,
        expected_provenance=EXPECTED_EXTERNAL_PROVENANCE,
    )
    _validate_external_dataset_meta(
        meta_d7,
        label="real_willow_d7_x_r30",
        expected_doi=manifest.source_doi,
        expected_distance=7,
        expected_rounds=EXPECTED_EXTERNAL_ROUNDS,
        expected_detectors=EXPECTED_D7_DETECTORS,
        expected_provenance=EXPECTED_EXTERNAL_PROVENANCE,
    )
    control_meta_d5 = replace(
        meta_d5,
        dataset_name="clean_zero_d5",
        provenance=CONTROL_DATASET_PROVENANCE,
    )
    control_meta_d7 = replace(
        meta_d7,
        dataset_name="clean_zero_d7",
        provenance=CONTROL_DATASET_PROVENANCE,
    )
    shots_d5_real = tuple(
        load_b8_shots(
            willow_dir / _REL_D5_REAL_B8,
            meta_d5,
            shot_offset=shot_offset,
            max_shots=shots,
        )
    )
    shots_d5_zero = tuple(
        load_b8_shots(
            willow_dir / _REL_D5_ZERO_B8,
            control_meta_d5,
            shot_offset=shot_offset,
            max_shots=shots,
        )
    )
    shots_d7_real = tuple(
        load_b8_shots(
            willow_dir / _REL_D7_REAL_B8,
            meta_d7,
            shot_offset=shot_offset,
            max_shots=shots,
        )
    )
    shots_d7_zero = tuple(
        load_b8_shots(
            willow_dir / _REL_D7_ZERO_B8,
            control_meta_d7,
            shot_offset=shot_offset,
            max_shots=shots,
        )
    )

    dataset_metadata: dict[str, dict[str, Any]] = {
        "real_willow_d5_x_r30": {
            "loaded_shots": len(shots_d5_real),
            "num_rounds": meta_d5.num_rounds,
            "code_distance": meta_d5.code_distance,
            "dataset_provenance": EXTERNAL_SYNDROME_PROVENANCE,
        },
        "clean_zero_d5": {
            "loaded_shots": len(shots_d5_zero),
            "num_rounds": control_meta_d5.num_rounds,
            "code_distance": control_meta_d5.code_distance,
            "dataset_provenance": CONTROL_DATASET_PROVENANCE,
        },
        "real_willow_d7_x_r30": {
            "loaded_shots": len(shots_d7_real),
            "num_rounds": meta_d7.num_rounds,
            "code_distance": meta_d7.code_distance,
            "dataset_provenance": EXTERNAL_SYNDROME_PROVENANCE,
        },
        "clean_zero_d7": {
            "loaded_shots": len(shots_d7_zero),
            "num_rounds": control_meta_d7.num_rounds,
            "code_distance": control_meta_d7.code_distance,
            "dataset_provenance": CONTROL_DATASET_PROVENANCE,
        },
    }
    shot_counts = {label: int(entry["loaded_shots"]) for label, entry in dataset_metadata.items()}
    for label, count in sorted(shot_counts.items()):
        if count < 1:
            raise ValueError(f"External dataset {label!r} returned 0 shots")
    unique_counts = set(shot_counts.values())
    if len(unique_counts) != 1:
        raise ValueError(f"Mismatched loaded shot counts across external datasets: {shot_counts}")
    common_shots = next(iter(unique_counts))

    # Part A — Static Admission Feasibility Matrix (eps_max = 0.99 ceiling).
    part_a_rows: list[dict[str, Any]] = []
    for stem, num_qubits in _QASM_BENCHMARKS:
        for distance, catalog in ((5, cat_d5), (7, cat_d7)):
            for active_patches in (1, num_qubits):
                row, _, _, _ = _evaluate_static_admission(
                    stem=stem,
                    distance=distance,
                    active_patches=active_patches,
                    eps_max=FEASIBILITY_EPS_MAX,
                    base_hw_dict=base_hw,
                    resid_tmpl_id=0,
                    k_resid=0,
                    catalog=catalog,
                    policy=policy,
                    stall_model=stall,
                )
                part_a_rows.append(row)

    pbc_row, _, _, _ = _evaluate_static_admission(
        stem="pbc_five_op",
        distance=7,
        active_patches=1,
        eps_max=FEASIBILITY_EPS_MAX,
        base_hw_dict=base_hw,
        resid_tmpl_id=0,
        k_resid=0,
        catalog=cat_d7,
        policy=policy,
        stall_model=stall,
    )
    part_a_rows.append(pbc_row)

    # Part B — Collect deterministic replay cell tasks.
    tasks: list[_ReplayCellTask] = []
    skipped_part_b_configs: list[dict[str, Any]] = []
    replayed_t_progs: list[tuple[str, int]] = []
    d7_circuits: list[str] = [stem for stem, _ in _QASM_BENCHMARKS] + ["pbc_five_op"]
    for stem in d7_circuits:
        for eps_max in EPS_MAX_GRID:
            adm_row, artifacts, stamped_mlir, stamped_witness = _evaluate_static_admission(
                stem=stem,
                distance=7,
                active_patches=1,
                eps_max=eps_max,
                base_hw_dict=base_hw,
                resid_tmpl_id=0,
                k_resid=0,
                catalog=cat_d7,
                policy=policy,
                stall_model=stall,
            )
            if (
                not adm_row["admitted"]
                or artifacts is None
                or stamped_mlir is None
                or stamped_witness is None
            ):
                rej_codes = cast(list[str], adm_row["rejection_codes"])
                reason = (
                    ", ".join(rej_codes)
                    if rej_codes
                    else str(adm_row["error_message"] or "unadmitted")
                )
                skipped_part_b_configs.append(
                    {
                        "circuit": stem,
                        "distance": 7,
                        "eps_max": float(eps_max),
                        "reason": reason,
                    }
                )
                continue
            replayed_t_progs.append((stem, int(adm_row["T_prog_cyc"])))
            for ds_label, ds_shots, ds_prov in (
                ("real_willow_d7_x_r30", shots_d7_real, EXTERNAL_SYNDROME_PROVENANCE),
                ("clean_zero_d7", shots_d7_zero, control_meta_d7.provenance),
            ):
                for regime_name, model in _LATENCY_REGIMES:
                    tasks.append(
                        _ReplayCellTask(
                            index=len(tasks),
                            circuit=stem,
                            distance=7,
                            dataset_label=ds_label,
                            dataset_provenance=ds_prov,
                            eps_max=eps_max,
                            regime_name=regime_name,
                            latency_model=model,
                            stamped_mlir=stamped_mlir,
                            stamped_witness=stamped_witness,
                            stress_trace_dict=artifacts.stress_trace_dict,
                            shots=ds_shots,
                            seed=seed,
                        )
                    )

    # d=5 vs. d=7 comparison on ising_3q at eps_max = 0.99 (d=7 rows already queued above).
    ising_d5_row, ising_d5_art, ising_d5_mlir, ising_d5_wit = _evaluate_static_admission(
        stem="ising_3q",
        distance=5,
        active_patches=1,
        eps_max=0.99,
        base_hw_dict=base_hw,
        resid_tmpl_id=0,
        k_resid=0,
        catalog=cat_d5,
        policy=policy,
        stall_model=stall,
    )
    if (
        ising_d5_row["admitted"]
        and ising_d5_art is not None
        and ising_d5_mlir is not None
        and ising_d5_wit is not None
    ):
        replayed_t_progs.append(("ising_3q", int(ising_d5_row["T_prog_cyc"])))
        for ds_label, ds_shots, ds_prov in (
            ("real_willow_d5_x_r30", shots_d5_real, EXTERNAL_SYNDROME_PROVENANCE),
            ("clean_zero_d5", shots_d5_zero, control_meta_d5.provenance),
        ):
            for regime_name, model in _LATENCY_REGIMES:
                tasks.append(
                    _ReplayCellTask(
                        index=len(tasks),
                        circuit="ising_3q",
                        distance=5,
                        dataset_label=ds_label,
                        dataset_provenance=ds_prov,
                        eps_max=0.99,
                        regime_name=regime_name,
                        latency_model=model,
                        stamped_mlir=ising_d5_mlir,
                        stamped_witness=ising_d5_wit,
                        stress_trace_dict=ising_d5_art.stress_trace_dict,
                        shots=ds_shots,
                        seed=seed,
                    )
                )
    else:
        rej_codes = cast(list[str], ising_d5_row["rejection_codes"])
        reason = (
            ", ".join(rej_codes)
            if rej_codes
            else str(ising_d5_row["error_message"] or "unadmitted")
        )
        skipped_part_b_configs.append(
            {
                "circuit": "ising_3q",
                "distance": 5,
                "eps_max": 0.99,
                "reason": reason,
            }
        )

    replay_results = _run_tasks(tasks, workers=workers, t0=t0)

    if len(part_a_rows) != 13:
        raise RuntimeError(f"Expected 13 Part A feasibility rows, got {len(part_a_rows)}")
    if len(replay_results) + len(skipped_part_b_configs) * 10 != 130:
        raise RuntimeError(
            "Expected Part B accounting replay + skipped*10 == 130, got "
            f"replay={len(replay_results)}, skipped={len(skipped_part_b_configs)}"
        )
    if manifest_path.resolve() == DEFAULT_MANIFEST_PATH.resolve() and (
        len(replay_results) != 130 or skipped_part_b_configs
    ):
        raise RuntimeError(
            "Default manifest external study expected 130 Part B rows with 0 skips, got "
            f"replay={len(replay_results)}, skipped={skipped_part_b_configs}"
        )
    _validate_replay_rows(
        replay_results,
        expected_shots=common_shots,
        dataset_metadata=dataset_metadata,
        label="Part B",
    )

    return {
        "schema_version": REPORT_SCHEMA_VERSION,
        "mode": "external_willow",
        "seed": seed,
        "shots_per_cell": common_shots,
        "shot_offset": shot_offset,
        "dataset_metadata": dataset_metadata,
        "provenance": {
            "hardware_catalog_source": EXTERNAL_CATALOG_SOURCE,
            "hardware_syndrome_source": EXTERNAL_SYNDROME_PROVENANCE,
            "control_dataset_source": CONTROL_DATASET_PROVENANCE,
            "hardware_replay_rounds": _hardware_replay_rounds(dataset_metadata),
            "compiled_circuit_op_costs": SYNTH_OP_COSTS_SOURCE,
            "envelope_and_epoch_defaults_source": SYNTH_ENVELOPE_SOURCE,
            "latency_excursion_model": LATENCY_MODEL_SOURCE,
            "hardware_map_artifact_provenance": "synthetic",
            "caveat": _build_external_caveat(
                dataset_metadata=dataset_metadata,
                replayed_t_progs=replayed_t_progs,
            ),
        },
        "manifest_verified": True,
        "manifest_file_count": len(manifest.files),
        "skipped_part_b_configs": skipped_part_b_configs,
        "part_a_feasibility": part_a_rows,
        "part_b_replay": replay_results,
    }


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render deterministic Markdown summary tables directly from a Track 1 JSON report."""
    prov = cast(Mapping[str, Any], report["provenance"])
    ds_meta = cast(Mapping[str, Mapping[str, Any]], report["dataset_metadata"])
    skipped = cast(list[Mapping[str, Any]], report.get("skipped_part_b_configs", []))
    lines: list[str] = [
        "# Track 1 Latency-Sensitivity Study Report",
        "",
        f"- **Mode:** `{report['mode']}`",
        f"- **Seed / Shots / Offset:** `seed={report['seed']}`, "
        f"`shots={report['shots_per_cell']}`, `shot_offset={report['shot_offset']}`",
        f"- **Manifest verified:** `{report['manifest_verified']}`",
        "",
        "## Provenance",
        "",
        f"- `hardware_catalog_source`: `{prov['hardware_catalog_source']}`",
        f"- `hardware_syndrome_source`: `{prov['hardware_syndrome_source']}`",
        f"- `control_dataset_source`: `{prov['control_dataset_source']}`",
        f"- `hardware_replay_rounds`: `{prov['hardware_replay_rounds']}`",
        f"- `compiled_circuit_op_costs`: `{prov['compiled_circuit_op_costs']}`",
        f"- `envelope_and_epoch_defaults_source`: `{prov['envelope_and_epoch_defaults_source']}`",
        f"- `latency_excursion_model`: `{prov['latency_excursion_model']}`",
        f"- `hardware_map_artifact_provenance`: `{prov['hardware_map_artifact_provenance']}`",
        f"- `caveat`: {prov['caveat']}",
        "",
        "## Dataset Metadata",
        "",
        "| Dataset | Loaded Shots | Rounds | Code Distance | Dataset Provenance |",
        "|---|---:|---:|---:|---|",
    ]
    for label, entry in sorted(ds_meta.items()):
        lines.append(
            f"| `{label}` | {entry['loaded_shots']} | {entry['num_rounds']} | "
            f"{entry['code_distance']} | `{entry['dataset_provenance']}` |"
        )

    lines.extend(
        [
            "",
            "## Part A — Static Admission Feasibility Matrix",
            "",
            "| Circuit | d | active_patches | eps_max | Admitted | T_prog_cyc | req_pool | D_buf_cyc | eps_wc | eps_slack | Rejection Codes |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in cast(list[Mapping[str, Any]], report["part_a_feasibility"]):
        eps_wc_str = f"{row['eps_wc']:.6f}" if row["eps_wc"] is not None else "—"
        eps_sl_str = f"{row['eps_slack']:.6f}" if row["eps_slack"] is not None else "—"
        rej = ", ".join(row["rejection_codes"]) if row["rejection_codes"] else "—"
        lines.append(
            f"| `{row['circuit']}` | {row['distance']} | {row['active_patches']} | "
            f"{row['eps_max']:.2f} | `{row['admitted']}` | {row['T_prog_cyc']} | "
            f"{row['required_pool']} | {row['D_buf_cyc']} | {eps_wc_str} | {eps_sl_str} | {rej} |"
        )

    lines.extend(["", "## Skipped Part B Configurations", ""])
    if not skipped:
        lines.append("None (0 skipped).")
    else:
        for item in skipped:
            lines.append(
                f"- `{item['circuit']}` `d={item['distance']}` `eps_max={item['eps_max']:.2f}`: "
                f"{item['reason']}"
            )

    lines.extend(
        [
            "",
            "## Part B — Runtime Replay & Latency-Sensitivity Sweep",
            "",
            "| Circuit | d | Dataset | Dataset Provenance | eps_max | Regime | Shots | Pass | Fail | Aborted | Pass Rate | Degraded Final | Min eps_rem | Mean eps_rem | Max Haz | Late Verdicts | Tier-4 Aborts | Epochs Committed |",
            "|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in cast(list[Mapping[str, Any]], report["part_b_replay"]):
        lines.append(
            f"| `{row['circuit']}` | {row['distance']} | `{row['dataset']}` | "
            f"`{row['dataset_provenance']}` | {row['eps_max']:.2f} | `{row['regime']}` | "
            f"{row['shots']} | {row['pass_count']} | {row['fail_count']} | "
            f"{row['aborted_count']} | {row['pass_rate']:.4f} | {row['degraded_final_count']} | "
            f"{row['min_eps_remaining']:.6f} | {row['mean_eps_remaining']:.6f} | "
            f"{row['max_accumulated_hazards']:.6f} | {row['total_late_verdicts']} | "
            f"{row['total_tier4_aborts']} | {row['epochs_committed_total']} |"
        )
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Track 1 checksum-verified external Google Willow calibration and "
            "heavy-tail decoder-latency sensitivity study harness."
        )
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--willow-dir",
        type=Path,
        default=None,
        help="Path to external Willow scratch directory (e.g., C:\\scratch\\willow)",
    )
    mode.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run CI-safe smoke mode over checked-in synthetic fixtures",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to external manifest JSON (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--out-json",
        required=True,
        type=Path,
        help="Output path for deterministic sort_keys=True JSON report",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=None,
        help="Optional output path for deterministic Markdown summary tables",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help=(
            "Maximum shots loaded per replay dataset from --shot-offset "
            "(default: 1000 for --willow-dir, 5 for --synthetic-smoke); "
            "capped by available shots"
        ),
    )
    parser.add_argument(
        "--shot-offset",
        type=int,
        default=0,
        help="Zero-based starting shot index (default: 0)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic base RNG seed (default: 42)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Worker processes for parallel Part B replay cells (default: 1)",
    )
    return parser


def _write_outputs(
    report: Mapping[str, Any],
    *,
    out_json: Path,
    out_md: Path | None,
) -> None:
    if out_md is not None and out_json.resolve() == out_md.resolve():
        raise ValueError(f"--out-json and --out-md resolve to the same path: {out_json.resolve()}")

    json_bytes = (
        (json.dumps(cast(JsonValue, report), indent=2, sort_keys=True) + "\n")
        .replace("\r\n", "\n")
        .encode("utf-8")
    )
    md_bytes = (
        render_markdown_report(report).replace("\r\n", "\n").encode("utf-8")
        if out_md is not None
        else None
    )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    if out_md is not None:
        out_md.parent.mkdir(parents=True, exist_ok=True)

    json_tmp: Path | None = None
    md_tmp: Path | None = None
    json_bak: Path | None = None
    json_replaced = False
    retain_bak = False
    try:
        json_tmp = _stage_temp_bytes(out_json, json_bytes, suffix=".json.tmp")
        if md_bytes is not None and out_md is not None:
            md_tmp = _stage_temp_bytes(out_md, md_bytes, suffix=".md.tmp")
        if out_json.is_file():
            json_bak = _stage_temp_bytes(out_json, out_json.read_bytes(), suffix=".json.bak")
        os.replace(json_tmp, out_json)
        json_tmp = None
        json_replaced = True
        if md_tmp is not None and out_md is not None:
            os.replace(md_tmp, out_md)
            md_tmp = None
    except BaseException as primary_exc:
        if json_replaced:
            if json_bak is not None:
                try:
                    os.replace(json_bak, out_json)
                    json_bak = None
                except OSError as restore_exc:
                    retain_bak = True
                    raise OSError(
                        f"{primary_exc}; rollback restore of {out_json} failed "
                        f"({restore_exc}); backup retained at {json_bak}"
                    ) from restore_exc
            else:
                try:
                    out_json.unlink(missing_ok=True)
                except OSError as unlink_exc:
                    raise OSError(
                        f"{primary_exc}; rollback removal of {out_json} failed ({unlink_exc})"
                    ) from unlink_exc
        raise
    finally:
        for leftover in (json_tmp, md_tmp, json_bak):
            if leftover is None or (retain_bak and leftover == json_bak):
                continue
            with contextlib.suppress(OSError):
                leftover.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    shots = args.shots if args.shots is not None else (5 if args.synthetic_smoke else 1000)
    if shots < 1:
        sys.stderr.write(f"error: --shots must be >= 1, got {shots}\n")
        return 2
    if args.shot_offset < 0:
        sys.stderr.write(f"error: --shot-offset must be >= 0, got {args.shot_offset}\n")
        return 2
    if args.workers < 1:
        sys.stderr.write(f"error: --workers must be >= 1, got {args.workers}\n")
        return 2

    t0 = time.monotonic()
    try:
        if args.out_md is not None and args.out_json.resolve() == args.out_md.resolve():
            raise ValueError(
                f"--out-json and --out-md resolve to the same path: {args.out_json.resolve()}"
            )
        if args.synthetic_smoke:
            report = run_synthetic_smoke(
                shots=shots,
                shot_offset=args.shot_offset,
                seed=args.seed,
                workers=args.workers,
            )
        else:
            assert args.willow_dir is not None
            report = run_external_willow_study(
                args.willow_dir,
                args.manifest,
                shots=shots,
                shot_offset=args.shot_offset,
                seed=args.seed,
                workers=args.workers,
            )
        _write_outputs(report, out_json=args.out_json, out_md=args.out_md)
    except ExternalManifestError as exc:
        sys.stderr.write(f"error: [EXTERNAL_MANIFEST_ERROR] {exc}\n")
        return 2
    except BrokenProcessPool as exc:
        sys.stderr.write(f"error: [WORKER_POOL_ERROR] Replay worker process pool broke: {exc}\n")
        return 2
    except (OSError, ValueError, RuntimeError, LtcError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    elapsed_s = round(time.monotonic() - t0, 3)
    sys.stdout.write(
        f"TRACK1_OK mode={report['mode']} shots={report['shots_per_cell']} "
        f"part_a={len(report['part_a_feasibility'])} part_b={len(report['part_b_replay'])} "
        f"elapsed_s={elapsed_s}\n"
    )
    return 0


__all__ = [
    "CONTROL_DATASET_PROVENANCE",
    "EXTERNAL_DOI",
    "EXTERNAL_SYNDROME_PROVENANCE",
    "REQUIRED_EXTERNAL_PATHS",
    "SYNTH_SAMPLE_PROVENANCE",
    "ExternalManifestError",
    "ManifestFileEntry",
    "VerifiedManifest",
    "load_external_manifest",
    "main",
    "render_markdown_report",
    "run_external_willow_study",
    "run_synthetic_smoke",
    "validate_required_external_manifest",
    "verify_external_manifest",
]


if __name__ == "__main__":
    raise SystemExit(main())
