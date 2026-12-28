#!/usr/bin/env python3
"""Track 2A empirical magic-state cultivation sweep harness (ADR-021).

Verifies SHA-256 digests and byte sizes of external Google Willow Zenodo d=7
artifacts before executing the unmodified v0.3.0 compile -> admit -> verify ->
replay_zenodo_slice(..., cultivation_model=...) pipeline across the locked
5-part study matrix (134 cells) plus the 135th OpenQASM 3.0 parity check.

Standalone pure-stdlib + qt_ltc script: never imports sibling scripts/ modules
and never modifies src/, schemas/, docs/, or external inputs.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import copy
import hashlib
import importlib.metadata
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from qt_ltc.admission import CatalogEntry, build_profile_catalog, run_admission_gate
from qt_ltc.cli.stress_trace import parse_stress_trace_mapping
from qt_ltc.core.errors import LtcError
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.frontend import (
    FrontendError,
    compile_pbc_to_ltc,
    compile_qasm2_to_ltc,
    compile_qasm3_to_ltc,
    load_pbc_circuit_file,
)
from qt_ltc.frontend.loaders import parse_hardware_map_mapping
from qt_ltc.frontend.types import CompileArtifacts, HardwareMap
from qt_ltc.sim.types import CultivationModel, ScheduledStressEvent, SimConfig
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
REPORT_SCHEMA_VERSION = "track2a_cultivation_study_v1"
EXTERNAL_DOI = "10.5281/zenodo.13273331"
EXTERNAL_SYNDROME_PROVENANCE = f"external_google_willow_zenodo_{EXTERNAL_DOI}"
EXPECTED_EXTERNAL_DATASET_NAME = "willow_105Q_d7_X_r30"
EXPECTED_EXTERNAL_PROVENANCE = "google_willow_zenodo_real_hardware"
EXPECTED_EXTERNAL_DISTANCE = 7
EXPECTED_EXTERNAL_ROUNDS = 31
EXPECTED_D7_DETECTORS = 1440
EXPECTED_D7_DETECTOR_ROUNDS: tuple[int, ...] = tuple(
    ([0] * 24) + [r for r in range(1, 30) for _ in range(48)] + ([30] * 24)
)
CONTROL_DATASET_PROVENANCE = "all_zero_synthetic_control"
SYNTH_SAMPLE_PROVENANCE = "checked_in_synthetic_schema_sample"
EXTERNAL_CATALOG_SOURCE = "external_google_willow_adr016_calibrated_catalogs"
SYNTH_CATALOG_SOURCE = "checked_in_synthetic_hw_map"
SYNTH_OP_COSTS_SOURCE = "synthetic_hand_authored_step3_benchmarks"
SYNTH_ENVELOPE_SOURCE = "synthetic_hand_authored_step3_benchmarks"
LATENCY_MODEL_SOURCE = "parameterized_heavy_tail_over_catalog_t_base_ns"
CULTIVATION_MODEL_SOURCE = "adr021_post_selection_retry_stress_model"

_REL_D7_META = "step3_d7/d7_meta_preview.json"
_REL_D7_REAL_B8 = "google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/X/r30/detection_events.b8"
_REL_D7_ZERO_B8 = "track2_rerun/clean_zero_d7.b8"
_REL_D7_CATALOG = "track2_rerun/inputs/willow_cal_d7_w14_degraded_catalog.json"
_REL_POLICY = "step3_d5/inputs/policy.json"
_REL_STALL = "step3_d5/inputs/stall_prefill.json"

REQUIRED_D7_EXTERNAL_PATHS: frozenset[str] = frozenset(
    {
        _REL_D7_META,
        _REL_D7_REAL_B8,
        _REL_D7_ZERO_B8,
        _REL_D7_CATALOG,
        _REL_POLICY,
        _REL_STALL,
    }
)

ALL_BENCHMARKS: tuple[str, ...] = ("pbc_five_op", "adder_4q", "qft_3q", "ising_3q")
SYNTHETIC_SMOKE_BENCHMARKS: tuple[str, ...] = ("pbc_five_op", "qft_3q")
PART_ABCD_BENCHMARKS: tuple[str, ...] = ("pbc_five_op", "adder_4q")
PART_E_DEFAULT_BENCHMARKS: tuple[str, ...] = ("qft_3q",)

_QFT_3Q_QASM3: str = """OPENQASM 3.0;
include "stdgates.inc";
// Unrolled 3-qubit Clifford+T Quantum Fourier Transform (QFT-3)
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

_LATENCY_REGIMES: dict[str, HeavyTailLatencyModel] = {
    "R0_clean_baseline": HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
    ),
    "R2_moderate_tail_6us": HeavyTailLatencyModel(
        p_tail=0.01,
        tail_dist="pareto",
        tail_scale_ns=6350.0,
        tail_alpha=2.0,
    ),
    "R3_heavy_tail_53us": HeavyTailLatencyModel(
        p_tail=0.05,
        tail_dist="pareto",
        tail_scale_ns=53000.0,
        tail_alpha=2.0,
    ),
}

_PART_A_EPS: tuple[float, ...] = (0.55, 0.75, 0.99)
_PART_A_PROFILES: tuple[tuple[str, CultivationModel | None], ...] = (
    ("C0_disabled", None),
    (
        "p008_k1",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=1),
    ),
    (
        "p008_k8",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=8),
    ),
    (
        "p008_k16",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=16),
    ),
    (
        "p008_k32",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=32),
    ),
)

_PART_B_EPS: tuple[float, ...] = (0.55, 0.75)
_PART_B_PROFILES: tuple[tuple[str, CultivationModel], ...] = (
    (
        "att7_k1_mw28",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=1, max_wait_cyc=28),
    ),
    (
        "att7_k8_mw28",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=8, max_wait_cyc=28),
    ),
    (
        "att7_k16_mw0",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=16, max_wait_cyc=0),
    ),
    (
        "att14_k8_mwNone",
        CultivationModel(p_accept=0.08, attempt_cyc=14, parallel_factories=8, max_wait_cyc=None),
    ),
    (
        "att14_k16_mwNone",
        CultivationModel(p_accept=0.08, attempt_cyc=14, parallel_factories=16, max_wait_cyc=None),
    ),
)

_PART_C_EPS: tuple[float, ...] = (0.55, 0.75)
_PART_C_PROFILES_BY_BENCH: dict[str, tuple[tuple[str, CultivationModel], ...]] = {
    "adder_4q": (
        (
            "p008_k8_ready4",
            CultivationModel(
                p_accept=0.08,
                attempt_cyc=7,
                parallel_factories=8,
                initial_ready_states=4,
            ),
        ),
        (
            "p008_k8_ready8",
            CultivationModel(
                p_accept=0.08,
                attempt_cyc=7,
                parallel_factories=8,
                initial_ready_states=8,
            ),
        ),
        (
            "p008_k1_ready4",
            CultivationModel(
                p_accept=0.08,
                attempt_cyc=7,
                parallel_factories=1,
                initial_ready_states=4,
            ),
        ),
        (
            "p020_k8_ready0",
            CultivationModel(
                p_accept=0.20,
                attempt_cyc=7,
                parallel_factories=8,
                initial_ready_states=0,
            ),
        ),
    ),
    "pbc_five_op": (
        (
            "p008_k1_ready1",
            CultivationModel(
                p_accept=0.08,
                attempt_cyc=7,
                parallel_factories=1,
                initial_ready_states=1,
            ),
        ),
        (
            "p020_k1_ready0",
            CultivationModel(
                p_accept=0.20,
                attempt_cyc=7,
                parallel_factories=1,
                initial_ready_states=0,
            ),
        ),
    ),
}

_PART_D_EPS: tuple[float, ...] = (0.75, 0.99)
_PART_D_PROFILES: tuple[tuple[str, CultivationModel | None], ...] = (
    ("C0_disabled", None),
    (
        "p008_k8",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=8),
    ),
    (
        "p008_k16",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=16),
    ),
)
_PART_D_REGIMES: tuple[str, ...] = ("R2_moderate_tail_6us", "R3_heavy_tail_53us")

_PART_E_EPS: tuple[float, ...] = (0.55, 0.75, 0.99)
_PART_E_CONFIGS: tuple[tuple[str, CultivationModel | None, str], ...] = (
    ("C0_disabled", None, "R0_clean_baseline"),
    (
        "p008_k1",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=1),
        "R0_clean_baseline",
    ),
    (
        "p008_k8",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=8),
        "R0_clean_baseline",
    ),
    (
        "p008_k16",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=16),
        "R0_clean_baseline",
    ),
    (
        "p008_k8_ready3",
        CultivationModel(
            p_accept=0.08,
            attempt_cyc=7,
            parallel_factories=8,
            initial_ready_states=3,
        ),
        "R0_clean_baseline",
    ),
    (
        "p008_k8",
        CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=8),
        "R3_heavy_tail_53us",
    ),
)

_PARITY_EXTERNAL_EPS = 0.75
_PARITY_REGIME = "R0_clean_baseline"
_PARITY_PROFILE_NAME = "p008_k8"
_PARITY_CULTIVATION = CultivationModel(p_accept=0.08, attempt_cyc=7, parallel_factories=8)

_PARITY_COMPARE_KEYS: tuple[str, ...] = (
    "pass_count",
    "degraded_final_count",
    "aborted_count",
    "fail_count",
    "pass_rate",
    "abort_headroom_count",
    "abort_cultivation_timeout_count",
    "abort_other_count",
    "fail_horizon_cap_count",
    "tier1_incidents_total",
    "tier2_incidents_total",
    "tier3_incidents_total",
    "tier4_incidents_total",
    "rotate_slot_effects_total",
    "ready_consumed_total",
    "cultivation_accepted_total",
    "tier1_per_shot",
    "wait_cyc_per_shot",
    "total_cycles",
    "eps_remaining_final",
    "epochs_committed_total",
)


class ExternalManifestError(RuntimeError):
    """Raised when the external Willow manifest, metadata, or files fail verification."""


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


@dataclass(frozen=True, slots=True)
class _CellSpec:
    cell_id: str
    part: str
    circuit: str
    dataset: str
    dataset_provenance: str
    eps_max: float
    regime_name: str
    latency_model: HeavyTailLatencyModel
    profile_name: str
    cultivation_model: CultivationModel | None
    source_frontend: Literal["pbc_direct", "qasm2_lowered", "qasm3_lowered"]


@dataclass(frozen=True, slots=True)
class _ReplayCellTask:
    index: int
    spec: _CellSpec
    raw_mlir_sha256: str
    stamped_mlir: str
    stamped_witness: str
    stress_trace_dict: dict[str, JsonValue]
    shots: tuple[SyndromeShot, ...]
    seed: int
    eps_wc: float
    eps_slack: float
    t_prog_cyc: int
    d_buf_cyc: int


@dataclass(frozen=True, slots=True)
class _WorkerTaskError:
    index: int
    exc_class: str
    error_code: str | None
    message: str


@dataclass(frozen=True, slots=True)
class _CompiledBundle:
    raw_mlir_sha256: str
    stamped_mlir: str
    stamped_witness: str
    stress_trace_dict: dict[str, JsonValue]
    eps_wc: float
    eps_slack: float
    t_prog_cyc: int
    d_buf_cyc: int
    source_frontend: Literal["pbc_direct", "qasm2_lowered", "qasm3_lowered"]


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
    required_paths: frozenset[str] = REQUIRED_D7_EXTERNAL_PATHS,
    expected_doi: str = EXTERNAL_DOI,
) -> None:
    """Fail closed if manifest DOI mismatches or any required d=7 input path is omitted."""
    if manifest.source_doi != expected_doi:
        raise ExternalManifestError(
            f"Manifest source_doi mismatch: expected {expected_doi!r}, got {manifest.source_doi!r}"
        )
    manifest_paths = {entry.path for entry in manifest.files}
    missing = sorted(required_paths - manifest_paths)
    if missing:
        raise ExternalManifestError(f"Manifest omits required external files: {', '.join(missing)}")


def verify_external_manifest(willow_dir: Path, manifest_path: Path) -> tuple[VerifiedManifest, str]:
    """Fail-closed check that every file in manifest exists with exact size and SHA-256."""
    manifest = load_external_manifest(manifest_path)
    try:
        manifest_digest = _sha256_file(manifest_path)
    except OSError as exc:
        raise ExternalManifestError(f"Failed to read manifest file {manifest_path}: {exc}") from exc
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
    return manifest, manifest_digest


def _validate_external_d7_metadata(
    meta: ZenodoDatasetMeta,
    *,
    expected_doi: str,
) -> None:
    if meta.dataset_name != EXPECTED_EXTERNAL_DATASET_NAME:
        raise ExternalManifestError(
            f"Metadata dataset_name mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            f"expected {EXPECTED_EXTERNAL_DATASET_NAME!r}, got {meta.dataset_name!r}"
        )
    if meta.source_doi != expected_doi:
        raise ExternalManifestError(
            f"Metadata source_doi mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            f"expected {expected_doi!r}, got {meta.source_doi!r}"
        )
    if meta.code_distance != EXPECTED_EXTERNAL_DISTANCE:
        raise ExternalManifestError(
            f"Metadata code_distance mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            f"expected {EXPECTED_EXTERNAL_DISTANCE}, got {meta.code_distance}"
        )
    if meta.num_rounds != EXPECTED_EXTERNAL_ROUNDS:
        raise ExternalManifestError(
            f"Metadata num_rounds mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            f"expected {EXPECTED_EXTERNAL_ROUNDS}, got {meta.num_rounds}"
        )
    if meta.num_detectors != EXPECTED_D7_DETECTORS:
        raise ExternalManifestError(
            f"Metadata num_detectors mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            f"expected {EXPECTED_D7_DETECTORS}, got {meta.num_detectors}"
        )
    if meta.detector_rounds != EXPECTED_D7_DETECTOR_ROUNDS:
        raise ExternalManifestError(
            f"Metadata detector_rounds geometry mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            "expected Willow d=7 24-boundary/48-bulk/24-boundary layout across 31 rounds"
        )
    if meta.provenance != EXPECTED_EXTERNAL_PROVENANCE:
        raise ExternalManifestError(
            f"Metadata provenance mismatch for {EXPECTED_EXTERNAL_DATASET_NAME}: "
            f"expected {EXPECTED_EXTERNAL_PROVENANCE!r}, got {meta.provenance!r}"
        )


def _validate_all_zero_control_shots(shots: Sequence[SyndromeShot], *, label: str) -> None:
    for shot in shots:
        for round_idx, weight in enumerate(shot.round_weights):
            if weight != 0:
                raise ExternalManifestError(
                    f"Control dataset {label} contains non-zero syndrome weight "
                    f"w={weight} at shot_index={shot.shot_index}, round={round_idx}"
                )


def _assert_bundle_frontend(bundle: _CompiledBundle, spec: _CellSpec) -> None:
    if bundle.source_frontend != spec.source_frontend:
        raise RuntimeError(
            f"Compiled source_frontend mismatch for {spec.cell_id}: "
            f"spec={spec.source_frontend!r}, compiled={bundle.source_frontend!r}"
        )


def _cultivation_to_dict(model: CultivationModel | None) -> dict[str, JsonValue] | None:
    if model is None:
        return None
    return {
        "p_accept": model.p_accept,
        "attempt_cyc": model.attempt_cyc,
        "parallel_factories": model.parallel_factories,
        "initial_ready_states": model.initial_ready_states,
        "max_wait_cyc": model.max_wait_cyc,
    }


def _latency_to_dict(model: HeavyTailLatencyModel) -> dict[str, JsonValue]:
    return {
        "p_tail": model.p_tail,
        "tail_dist": model.tail_dist,
        "tail_scale_ns": model.tail_scale_ns,
        "tail_alpha": model.tail_alpha,
        "tail_sigma": model.tail_sigma,
        "weight_slope": model.weight_slope,
        "w_nominal": model.w_nominal,
        "warmup_shots": model.warmup_shots,
        "warmup_scale_ns": model.warmup_scale_ns,
    }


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


def _compile_source(
    stem: str,
    hw_map: HardwareMap,
    *,
    use_qasm3: bool = False,
) -> CompileArtifacts:
    if use_qasm3:
        if stem != "qft_3q":
            raise ValueError(f"OpenQASM 3 parity source is defined only for qft_3q, got {stem!r}")
        return compile_qasm3_to_ltc(_QFT_3Q_QASM3, hw_map, circuit_name=stem)
    if stem == "pbc_five_op":
        pbc_circuit = load_pbc_circuit_file(BENCH_DIR / "pbc_five_op.json")
        return compile_pbc_to_ltc(pbc_circuit, hw_map)
    qasm_text = (BENCH_DIR / f"{stem}.qasm").read_text(encoding="utf-8")
    return compile_qasm2_to_ltc(qasm_text, hw_map, circuit_name=stem)


def _compile_and_admit(
    *,
    stem: str,
    eps_max: float,
    base_hw_dict: dict[str, Any],
    active_patches: int,
    resid_tmpl_id: int,
    k_resid: int,
    catalog: dict[str, Any],
    policy: dict[str, Any],
    stall_model: dict[str, Any],
    pool_override: int | None = None,
    use_qasm3: bool = False,
) -> _CompiledBundle:
    init_pool = pool_override if pool_override is not None else 1600
    hw_dict = _build_hw_map_dict(
        base_hw_dict=base_hw_dict,
        target_distance=EXPECTED_EXTERNAL_DISTANCE,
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
    artifacts = _compile_source(stem, hw_obj, use_qasm3=use_qasm3)
    req_pool = int(cast(int, artifacts.manifest_dict["required_pool"]))
    chosen_pool = pool_override if pool_override is not None else max(1, req_pool)

    if chosen_pool != init_pool:
        hw_dict = _build_hw_map_dict(
            base_hw_dict=base_hw_dict,
            target_distance=EXPECTED_EXTERNAL_DISTANCE,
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
        artifacts = _compile_source(stem, hw_obj, use_qasm3=use_qasm3)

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
        raise RuntimeError(
            f"Admission failed for {stem} eps_max={eps_max:.2f} (use_qasm3={use_qasm3}): {rej_codes}"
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
    src_prov = cast(
        Literal["pbc_direct", "qasm2_lowered", "qasm3_lowered"],
        str(artifacts.manifest_dict["source_provenance"]),
    )
    return _CompiledBundle(
        raw_mlir_sha256=str(artifacts.manifest_dict["raw_mlir_sha256"]),
        stamped_mlir=stamped_mlir,
        stamped_witness=stamped_witness,
        stress_trace_dict=artifacts.stress_trace_dict,
        eps_wc=float(arith["eps_wc"]),
        eps_slack=float(arith["eps_slack"]),
        t_prog_cyc=int(selected["T_prog_cyc"]),
        d_buf_cyc=int(selected["D_buf_cyc"]),
        source_frontend=src_prov,
    )


def _source_frontend_for_bench(
    stem: str,
) -> Literal["pbc_direct", "qasm2_lowered"]:
    return "pbc_direct" if stem == "pbc_five_op" else "qasm2_lowered"


def _make_cell_id(
    *,
    part: str,
    circuit: str,
    dataset: str,
    eps_max: float,
    regime_name: str,
    profile_name: str,
) -> str:
    return f"{part}:{circuit}:{dataset}:eps{eps_max:.2f}:{regime_name}:{profile_name}"


def _validate_benchmarks(
    benchmarks: Sequence[str] | None,
    *,
    allowed: tuple[str, ...] = ALL_BENCHMARKS,
    label: str = "--benchmarks",
) -> tuple[str, ...] | None:
    if benchmarks is None:
        return None
    if isinstance(benchmarks, (str, bytes)):
        raise ValueError(
            f"{label} must be a sequence of benchmark names, not raw {type(benchmarks).__name__}"
        )
    items = list(benchmarks)
    if not items:
        raise ValueError(f"{label} must contain at least one benchmark name")
    allowed_set = frozenset(allowed)
    seen: set[str] = set()
    validated: list[str] = []
    for name in items:
        if not isinstance(name, str) or name not in allowed_set:
            raise ValueError(
                f"Unsupported benchmark {name!r} for {label}; allowed values: {', '.join(allowed)}"
            )
        if name in seen:
            raise ValueError(f"Duplicate benchmark {name!r} in {label}")
        seen.add(name)
        validated.append(name)
    return tuple(validated)


def parse_benchmarks_arg(raw: str | None) -> tuple[str, ...] | None:
    """Parse optional --benchmarks CSV override; None preserves the locked 134+1 matrix."""
    if raw is None:
        return None
    parts = [item.strip() for item in raw.split(",") if item.strip()]
    return _validate_benchmarks(parts, allowed=ALL_BENCHMARKS, label="--benchmarks")


def build_external_cell_specs(
    *,
    benchmarks: Sequence[str] | None = None,
) -> tuple[tuple[_CellSpec, ...], _CellSpec | None]:
    """Build the locked 134-cell Track 2A matrix plus the 135th OpenQASM 3 parity spec."""
    validated = _validate_benchmarks(benchmarks, allowed=ALL_BENCHMARKS, label="benchmarks")
    selected = set(ALL_BENCHMARKS) if validated is None else set(validated)
    abcd_benches = [b for b in PART_ABCD_BENCHMARKS if b in selected]
    e_benches = [b for b in PART_E_DEFAULT_BENCHMARKS if b in selected]
    if validated is not None and "ising_3q" in selected:
        e_benches.append("ising_3q")

    specs: list[_CellSpec] = []
    real_ds = ("real_willow_d7_x_r30", EXTERNAL_SYNDROME_PROVENANCE)
    zero_ds = ("clean_zero_d7", CONTROL_DATASET_PROVENANCE)
    r0 = _LATENCY_REGIMES["R0_clean_baseline"]

    # Part A (default: 2 benchmarks x 2 datasets x 3 eps x 5 profiles = 60 cells).
    for stem in abcd_benches:
        sf = _source_frontend_for_bench(stem)
        for ds_label, ds_prov in (real_ds, zero_ds):
            for eps in _PART_A_EPS:
                for prof_name, cult_model in _PART_A_PROFILES:
                    specs.append(
                        _CellSpec(
                            cell_id=_make_cell_id(
                                part="A",
                                circuit=stem,
                                dataset=ds_label,
                                eps_max=eps,
                                regime_name="R0_clean_baseline",
                                profile_name=prof_name,
                            ),
                            part="A",
                            circuit=stem,
                            dataset=ds_label,
                            dataset_provenance=ds_prov,
                            eps_max=eps,
                            regime_name="R0_clean_baseline",
                            latency_model=r0,
                            profile_name=prof_name,
                            cultivation_model=cult_model,
                            source_frontend=sf,
                        )
                    )

    # Part B (default: 2 benchmarks x 1 dataset x 2 eps x 5 profiles = 20 cells).
    for stem in abcd_benches:
        sf = _source_frontend_for_bench(stem)
        for eps in _PART_B_EPS:
            for prof_name, cult_model in _PART_B_PROFILES:
                specs.append(
                    _CellSpec(
                        cell_id=_make_cell_id(
                            part="B",
                            circuit=stem,
                            dataset=real_ds[0],
                            eps_max=eps,
                            regime_name="R0_clean_baseline",
                            profile_name=prof_name,
                        ),
                        part="B",
                        circuit=stem,
                        dataset=real_ds[0],
                        dataset_provenance=real_ds[1],
                        eps_max=eps,
                        regime_name="R0_clean_baseline",
                        latency_model=r0,
                        profile_name=prof_name,
                        cultivation_model=cult_model,
                        source_frontend=sf,
                    )
                )

    # Part C (default: 1 dataset x 2 eps x (4 adder_4q + 2 pbc_five_op) = 12 cells).
    for stem in abcd_benches:
        sf = _source_frontend_for_bench(stem)
        for eps in _PART_C_EPS:
            for prof_name, cult_model in _PART_C_PROFILES_BY_BENCH[stem]:
                specs.append(
                    _CellSpec(
                        cell_id=_make_cell_id(
                            part="C",
                            circuit=stem,
                            dataset=real_ds[0],
                            eps_max=eps,
                            regime_name="R0_clean_baseline",
                            profile_name=prof_name,
                        ),
                        part="C",
                        circuit=stem,
                        dataset=real_ds[0],
                        dataset_provenance=real_ds[1],
                        eps_max=eps,
                        regime_name="R0_clean_baseline",
                        latency_model=r0,
                        profile_name=prof_name,
                        cultivation_model=cult_model,
                        source_frontend=sf,
                    )
                )

    # Part D (default: 2 benchmarks x 1 dataset x 2 eps x 3 profiles x 2 regimes = 24 cells).
    for stem in abcd_benches:
        sf = _source_frontend_for_bench(stem)
        for eps in _PART_D_EPS:
            for prof_name, cult_model in _PART_D_PROFILES:
                for reg_name in _PART_D_REGIMES:
                    specs.append(
                        _CellSpec(
                            cell_id=_make_cell_id(
                                part="D",
                                circuit=stem,
                                dataset=real_ds[0],
                                eps_max=eps,
                                regime_name=reg_name,
                                profile_name=prof_name,
                            ),
                            part="D",
                            circuit=stem,
                            dataset=real_ds[0],
                            dataset_provenance=real_ds[1],
                            eps_max=eps,
                            regime_name=reg_name,
                            latency_model=_LATENCY_REGIMES[reg_name],
                            profile_name=prof_name,
                            cultivation_model=cult_model,
                            source_frontend=sf,
                        )
                    )

    # Part E (default: qft_3q x 1 dataset x 3 eps x 6 (profile, regime) pairs = 18 cells).
    for stem in e_benches:
        sf = _source_frontend_for_bench(stem)
        for eps in _PART_E_EPS:
            for prof_name, cult_model, reg_name in _PART_E_CONFIGS:
                specs.append(
                    _CellSpec(
                        cell_id=_make_cell_id(
                            part="E",
                            circuit=stem,
                            dataset=real_ds[0],
                            eps_max=eps,
                            regime_name=reg_name,
                            profile_name=prof_name,
                        ),
                        part="E",
                        circuit=stem,
                        dataset=real_ds[0],
                        dataset_provenance=real_ds[1],
                        eps_max=eps,
                        regime_name=reg_name,
                        latency_model=_LATENCY_REGIMES[reg_name],
                        profile_name=prof_name,
                        cultivation_model=cult_model,
                        source_frontend=sf,
                    )
                )

    if not specs:
        raise ValueError(
            f"Track 2A external study selected 0 cells for benchmarks={sorted(selected)}"
        )
    ids = [s.cell_id for s in specs]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate cell_id detected while building Track 2A cell matrix")

    parity_spec: _CellSpec | None = None
    if "qft_3q" in selected:
        parity_spec = _CellSpec(
            cell_id=(
                f"verify:qasm3_parity:qft_3q:{real_ds[0]}"
                f":eps{_PARITY_EXTERNAL_EPS:.2f}:{_PARITY_REGIME}:{_PARITY_PROFILE_NAME}"
            ),
            part="parity",
            circuit="qft_3q",
            dataset=real_ds[0],
            dataset_provenance=real_ds[1],
            eps_max=_PARITY_EXTERNAL_EPS,
            regime_name=_PARITY_REGIME,
            latency_model=_LATENCY_REGIMES[_PARITY_REGIME],
            profile_name=_PARITY_PROFILE_NAME,
            cultivation_model=_PARITY_CULTIVATION,
            source_frontend="qasm3_lowered",
        )
    return tuple(specs), parity_spec


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return 0.0
    if n == 1:
        return float(sorted_vals[0])
    pos = q * float(n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def _dist_summary(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(v) for v in values)
    return {
        "mean": (sum(ordered) / len(ordered)) if ordered else 0.0,
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "max": float(ordered[-1]) if ordered else 0.0,
    }


def _eps_dist_summary(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(v) for v in values)
    return {
        "min": float(ordered[0]) if ordered else 0.0,
        "mean": (sum(ordered) / len(ordered)) if ordered else 0.0,
        "p50": _percentile(ordered, 0.50),
    }


def _require_kv_int(text: str, *, prefix: str, key: str, sep: str) -> int:
    if not text.startswith(prefix):
        raise RuntimeError(
            f"Malformed supervisor record {text!r}: expected prefix {prefix!r} for {key!r}"
        )
    for part in text.split(sep):
        if part.startswith(f"{key}="):
            raw = part[len(key) + 1 :]
            if raw and raw.isascii() and raw.isdigit():
                return int(raw)
            raise RuntimeError(
                f"Malformed integer value {raw!r} for {key!r} in supervisor record {text!r}"
            )
    raise RuntimeError(f"Missing required key {key!r} in supervisor record {text!r}")


def _summarize_replay(
    *,
    task: _ReplayCellTask,
    summary: ReplaySummary,
) -> dict[str, Any]:
    spec = task.spec
    pass_count = summary.shots_passed
    aborted_count = summary.shots_aborted
    fail_count = summary.shots_invariant_violation
    shots_n = summary.shots_replayed

    if summary.provenance != spec.dataset_provenance:
        raise RuntimeError(
            f"Replay provenance mismatch for {spec.cell_id}: "
            f"expected {spec.dataset_provenance!r}, got {summary.provenance!r}"
        )
    if shots_n < 1:
        raise RuntimeError(f"Replay summary for {spec.cell_id} has shots={shots_n}")
    if pass_count < 0 or aborted_count < 0 or fail_count < 0:
        raise RuntimeError(
            f"Negative shot counts in replay summary for {spec.cell_id}: "
            f"pass={pass_count}, aborted={aborted_count}, fail={fail_count}"
        )
    if pass_count + aborted_count + fail_count != shots_n:
        raise RuntimeError(
            f"Replay shot accounting mismatch for {spec.cell_id}: "
            f"{pass_count}+{aborted_count}+{fail_count} != {shots_n}"
        )
    if len(summary.audit_logs) != shots_n:
        raise RuntimeError(
            f"Replay audit_logs length mismatch for {spec.cell_id}: "
            f"{len(summary.audit_logs)} != {shots_n}"
        )

    degraded_final_count = 0
    abort_headroom_count = 0
    abort_cultivation_timeout_count = 0
    abort_other_count = 0
    fail_horizon_cap_count = 0
    rotate_slot_effects_total = 0
    ready_consumed_total = 0
    cultivation_accepted_total = 0
    epochs_committed_total = 0
    wait_cyc_samples: list[float] = []
    total_cycle_samples: list[float] = []
    eps_final_samples: list[float] = []

    for audit in summary.audit_logs:
        verdict = str(audit["verdict"])
        eps_final_samples.append(float(cast(float, audit["eps_remaining_final"])))
        total_cycle_samples.append(float(cast(int, audit["total_cycles"])))
        audit_summary = cast(Mapping[str, Any], audit["summary"])
        epochs_committed_total += int(audit_summary["epochs_committed"])

        comp_states = cast(list[Mapping[str, Any]], audit["final_component_states"])
        if any(str(st["state"]) == "DEGRADED" for st in comp_states):
            degraded_final_count += 1

        incidents = cast(list[Mapping[str, Any]], audit["incidents"])
        has_cult_timeout = False
        has_headroom = False
        shot_wait_cyc = 0
        for inc in incidents:
            kind = str(inc["kind"])
            if kind == "CULTIVATION_WAIT_TIMEOUT":
                has_cult_timeout = True
                shot_wait_cyc += _require_kv_int(
                    str(inc["detail"]),
                    prefix="op=",
                    key="active_wait_cyc",
                    sep=";",
                )
            elif kind == "HEADROOM_EXHAUSTED":
                has_headroom = True

        if verdict == "ABORTED":
            if has_cult_timeout:
                abort_cultivation_timeout_count += 1
            elif has_headroom:
                abort_headroom_count += 1
            else:
                abort_other_count += 1
        elif verdict == "FAIL" and (
            audit.get("truncated") is True or audit.get("horizon_cap_exceeded") is not None
        ):
            fail_horizon_cap_count += 1

        effects_raw = audit.get("effects", ())
        effects = cast(Sequence[Mapping[str, Any]], effects_raw)
        for eff in effects:
            eff_text = str(eff["effect"])
            if eff_text.startswith("ROTATE_SLOT:"):
                rotate_slot_effects_total += 1
            elif eff_text.startswith("CULTIVATION_READY_CONSUMED:"):
                ready_consumed_total += 1
            elif eff_text.startswith("CULTIVATION_ACCEPTED:"):
                cultivation_accepted_total += 1
                shot_wait_cyc += _require_kv_int(
                    eff_text,
                    prefix="CULTIVATION_ACCEPTED:",
                    key="wait_cyc",
                    sep=":",
                )
        wait_cyc_samples.append(float(shot_wait_cyc))

    if abort_headroom_count + abort_cultivation_timeout_count + abort_other_count != aborted_count:
        raise RuntimeError(
            f"Abort-cause partition mismatch for {spec.cell_id}: "
            f"{abort_headroom_count}+{abort_cultivation_timeout_count}+{abort_other_count} "
            f"!= {aborted_count}"
        )

    tier1_total = int(summary.tier_incident_totals["tier1"])
    tier2_total = int(summary.tier_incident_totals["tier2"])
    tier3_total = int(summary.tier_incident_totals["tier3"])
    tier4_total = int(summary.tier_incident_totals["tier4"])

    return {
        "cell_id": spec.cell_id,
        "part": spec.part,
        "circuit": spec.circuit,
        "distance": EXPECTED_EXTERNAL_DISTANCE,
        "dataset": spec.dataset,
        "dataset_provenance": summary.provenance,
        "source_frontend": spec.source_frontend,
        "raw_mlir_sha256": task.raw_mlir_sha256,
        "eps_max": float(spec.eps_max),
        "eps_wc": task.eps_wc,
        "eps_slack": task.eps_slack,
        "T_prog_cyc": task.t_prog_cyc,
        "D_buf_cyc": task.d_buf_cyc,
        "regime": spec.regime_name,
        "latency_model": _latency_to_dict(spec.latency_model),
        "profile_name": spec.profile_name,
        "cultivation_model": _cultivation_to_dict(spec.cultivation_model),
        "shots": shots_n,
        "pass_count": pass_count,
        "degraded_final_count": degraded_final_count,
        "aborted_count": aborted_count,
        "fail_count": fail_count,
        "pass_rate": pass_count / shots_n,
        "abort_headroom_count": abort_headroom_count,
        "abort_cultivation_timeout_count": abort_cultivation_timeout_count,
        "abort_other_count": abort_other_count,
        "fail_horizon_cap_count": fail_horizon_cap_count,
        "tier1_incidents_total": tier1_total,
        "tier2_incidents_total": tier2_total,
        "tier3_incidents_total": tier3_total,
        "tier4_incidents_total": tier4_total,
        "rotate_slot_effects_total": rotate_slot_effects_total,
        "ready_consumed_total": ready_consumed_total,
        "cultivation_accepted_total": cultivation_accepted_total,
        "tier1_per_shot": tier1_total / shots_n,
        "wait_cyc_per_shot": _dist_summary(wait_cyc_samples),
        "total_cycles": _dist_summary(total_cycle_samples),
        "eps_remaining_final": _eps_dist_summary(eps_final_samples),
        "epochs_committed_total": epochs_committed_total,
    }


def _format_worker_error(err: _WorkerTaskError) -> str:
    code_part = f" [{err.error_code}]" if err.error_code is not None else ""
    return f"Replay worker task {err.index} failed with {err.exc_class}{code_part}: {err.message}"


def _run_replay_cell(task: _ReplayCellTask) -> dict[str, Any]:
    parsed = parse_stress_trace_mapping(cast(Mapping[str, object], task.stress_trace_dict))
    base_stress_events = tuple(ScheduledStressEvent(cycle=ev.cycle, event=ev) for ev in parsed)
    summary = replay_zenodo_slice(
        task.stamped_mlir,
        task.stamped_witness,
        task.shots,
        task.spec.latency_model,
        dataset_name=task.spec.dataset,
        provenance=task.spec.dataset_provenance,
        config=SimConfig(seed=task.seed),
        seed=task.seed,
        cultivation_model=task.spec.cultivation_model,
        base_stress_events=base_stress_events,
    )
    return _summarize_replay(task=task, summary=summary)


def _execute_replay_cell_task(task: _ReplayCellTask) -> tuple[int, dict[str, Any]]:
    return task.index, _run_replay_cell(task)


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
            outcome = _execute_replay_cell_task_safe(task)
            if isinstance(outcome, _WorkerTaskError):
                raise RuntimeError(_format_worker_error(outcome))
            idx, res = outcome
            indexed_results.append((idx, res))
            sys.stderr.write(
                f"[{len(indexed_results)}/{total_tasks}] {res['cell_id']} "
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
                    f"[{len(indexed_results)}/{total_tasks}] {res['cell_id']} "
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


def _verify_qasm3_parity(
    *,
    qasm2_row: Mapping[str, Any],
    qasm3_row: Mapping[str, Any],
) -> dict[str, Any]:
    mismatches: list[str] = []
    if qasm3_row["raw_mlir_sha256"] != qasm2_row["raw_mlir_sha256"]:
        mismatches.append(
            f"raw_mlir_sha256: qasm3={qasm3_row['raw_mlir_sha256']} "
            f"!= qasm2={qasm2_row['raw_mlir_sha256']}"
        )
    for key in _PARITY_COMPARE_KEYS:
        if qasm3_row[key] != qasm2_row[key]:
            mismatches.append(f"{key}: qasm3={qasm3_row[key]!r} != qasm2={qasm2_row[key]!r}")
    if mismatches:
        raise RuntimeError(
            "OpenQASM 3.0 parity check failed against paired Part E qft_3q cell: "
            + "; ".join(mismatches)
        )
    return {
        "verification_cell_id": qasm3_row["cell_id"],
        "paired_study_cell_id": qasm2_row["cell_id"],
        "source_frontend": qasm3_row["source_frontend"],
        "paired_source_frontend": qasm2_row["source_frontend"],
        "raw_mlir_sha256": qasm3_row["raw_mlir_sha256"],
        "paired_raw_mlir_sha256": qasm2_row["raw_mlir_sha256"],
        "parity_verified": True,
        "mismatches": [],
        "result": dict(qasm3_row),
    }


def _qt_ltc_version() -> str:
    try:
        return importlib.metadata.version("qt-ltc")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "qt-ltc distribution metadata is not installed; install the package before running"
        ) from exc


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


def _build_replay_caveat(
    *,
    mode: Literal["external_willow", "synthetic_smoke"],
    dataset_metadata: Mapping[str, Mapping[str, Any]],
    study_cells: Sequence[Mapping[str, Any]],
) -> str:
    unique_rounds = sorted({int(entry["num_rounds"]) for entry in dataset_metadata.values()})
    if not unique_rounds:
        rounds_desc = "0-round"
    elif len(unique_rounds) == 1:
        rounds_desc = f"{unique_rounds[0]}-round"
    else:
        rounds_desc = f"{unique_rounds[0]}-{unique_rounds[-1]}-round"
    by_circuit: dict[str, set[int]] = {}
    for row in study_cells:
        by_circuit.setdefault(str(row["circuit"]), set()).add(int(row["T_prog_cyc"]))
    all_t = sorted({t for vals in by_circuit.values() for t in vals})
    if not all_t:
        sched_desc = "zero compiled schedules"
    else:
        range_desc = f"{all_t[0]}-cycle" if len(all_t) == 1 else f"{all_t[0]}-{all_t[-1]}-cycle"
        parts = [
            f"{circuit}={'/'.join(str(v) for v in sorted(vals))}"
            for circuit, vals in sorted(by_circuit.items())
        ]
        sched_desc = f"{range_desc} compiled schedules ({', '.join(parts)})"
    src_desc = (
        "real Willow plus all-zero synthetic control"
        if mode == "external_willow"
        else "synthetic schema sample"
    )
    return (
        f"Replay injects a {rounds_desc} syndrome prefix ({src_desc}) onto {sched_desc}; "
        "cycles beyond the syndrome prefix draw no further syndrome weights or latency excursions."
    )


def _assemble_report(
    *,
    mode: Literal["external_willow", "synthetic_smoke"],
    seed: int,
    shot_offset: int,
    shots_per_cell: int,
    manifest_sha256: str | None,
    source_doi: str | None,
    dataset_metadata: Mapping[str, Mapping[str, Any]],
    catalog_source: str,
    syndrome_source: str,
    control_source: str | None,
    study_cells: Sequence[Mapping[str, Any]],
    parity_check: Mapping[str, Any] | None,
) -> dict[str, Any]:
    study_count = len(study_cells)
    verif_count = 1 if parity_check is not None else 0
    return {
        "report_version": REPORT_SCHEMA_VERSION,
        "qt_ltc_version": _qt_ltc_version(),
        "mode": mode,
        "seed": seed,
        "shot_offset": shot_offset,
        "shots_per_cell": shots_per_cell,
        "study_cell_count": study_count,
        "verification_cell_count": verif_count,
        "total_replay_cells": study_count + verif_count,
        "manifest_sha256": manifest_sha256,
        "source_doi": source_doi,
        "dataset_metadata": dict(dataset_metadata),
        "provenance": {
            "hardware_catalog_source": catalog_source,
            "hardware_syndrome_source": syndrome_source,
            "control_dataset_source": control_source,
            "hardware_replay_rounds": _hardware_replay_rounds(dataset_metadata),
            "compiled_circuit_op_costs": SYNTH_OP_COSTS_SOURCE,
            "envelope_and_epoch_defaults_source": SYNTH_ENVELOPE_SOURCE,
            "latency_excursion_model": LATENCY_MODEL_SOURCE,
            "cultivation_stress_model": CULTIVATION_MODEL_SOURCE,
            "hardware_map_artifact_provenance": "synthetic",
            "caveat": _build_replay_caveat(
                mode=mode,
                dataset_metadata=dataset_metadata,
                study_cells=study_cells,
            ),
            "note": (
                "wait_cyc_per_shot sums recorded active_wait_cyc from CULTIVATION_ACCEPTED "
                "effects and CULTIVATION_WAIT_TIMEOUT incident details per shot; mid-wait "
                "HEADROOM_EXHAUSTED aborts emit no final wait record."
            ),
        },
        "cells": [dict(row) for row in study_cells],
        "qasm3_parity_check": dict(parity_check) if parity_check is not None else None,
    }


def _validate_all_cell_rows(
    cells: Sequence[Mapping[str, Any]],
    *,
    expected_shots: int,
) -> None:
    for row in cells:
        shots_n = int(row["shots"])
        if shots_n != expected_shots:
            raise RuntimeError(
                f"Cell {row['cell_id']} shot mismatch: expected {expected_shots}, got {shots_n}"
            )
        p = int(row["pass_count"])
        a = int(row["aborted_count"])
        f = int(row["fail_count"])
        if p + a + f != shots_n:
            raise RuntimeError(
                f"Cell {row['cell_id']} verdict sum mismatch: {p}+{a}+{f} != {shots_n}"
            )
        ah = int(row["abort_headroom_count"])
        ac = int(row["abort_cultivation_timeout_count"])
        ao = int(row["abort_other_count"])
        if ah + ac + ao != a:
            raise RuntimeError(
                f"Cell {row['cell_id']} abort partition mismatch: {ah}+{ac}+{ao} != {a}"
            )


def run_external_cultivation_study(
    willow_dir: Path,
    manifest_path: Path,
    *,
    shots: int = 1000,
    shot_offset: int = 0,
    seed: int = 42,
    workers: int = 1,
    benchmarks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Verify external Willow d=7 manifest/metadata and run the Track 2A cultivation sweep.

    Caller precondition: ``willow_dir`` and ``manifest_path`` must remain immutable
    for the duration of this run because ``qt_ltc.sim.zenodo_replay.load_zenodo_meta``
    and ``load_b8_shots`` reopen verified paths directly from the filesystem. A
    post-load manifest/checksum re-verification detects mutations occurring during loading.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if shot_offset < 0:
        raise ValueError(f"shot_offset must be >= 0, got {shot_offset}")
    validated_benchmarks = _validate_benchmarks(
        benchmarks,
        allowed=ALL_BENCHMARKS,
        label="benchmarks",
    )

    manifest_struct = load_external_manifest(manifest_path)
    validate_required_external_manifest(manifest_struct)
    manifest, manifest_sha256 = verify_external_manifest(willow_dir, manifest_path)
    validate_required_external_manifest(manifest)
    if manifest != manifest_struct:
        raise ExternalManifestError(f"Manifest modified during verification: {manifest_path}")

    t0 = time.monotonic()
    base_hw = _load_json_dict(SYNTH_HW_MAP_PATH, label="base_hw_map")
    policy = _load_json_dict(willow_dir / _REL_POLICY, label="policy")
    stall = _load_json_dict(willow_dir / _REL_STALL, label="stall_model")
    cat_d7 = _load_json_dict(willow_dir / _REL_D7_CATALOG, label="catalog_d7")

    meta_d7 = load_zenodo_meta(willow_dir / _REL_D7_META)
    _validate_external_d7_metadata(meta_d7, expected_doi=manifest.source_doi)
    control_meta_d7 = replace(
        meta_d7,
        dataset_name="clean_zero_d7",
        provenance=CONTROL_DATASET_PROVENANCE,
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
    post_manifest, post_manifest_sha256 = verify_external_manifest(willow_dir, manifest_path)
    validate_required_external_manifest(post_manifest)
    if post_manifest != manifest or post_manifest_sha256 != manifest_sha256:
        raise ExternalManifestError(
            f"External Willow directory or manifest modified during load: {willow_dir}"
        )
    _validate_all_zero_control_shots(shots_d7_zero, label="clean_zero_d7")
    if not shots_d7_real or not shots_d7_zero:
        raise ValueError("External d=7 datasets returned 0 shots")
    if len(shots_d7_real) != len(shots_d7_zero):
        raise ValueError(
            f"Mismatched loaded shot counts across d=7 datasets: "
            f"real={len(shots_d7_real)}, zero={len(shots_d7_zero)}"
        )
    common_shots = len(shots_d7_real)
    shots_by_ds: dict[str, tuple[SyndromeShot, ...]] = {
        "real_willow_d7_x_r30": shots_d7_real,
        "clean_zero_d7": shots_d7_zero,
    }
    dataset_metadata: dict[str, dict[str, Any]] = {
        "real_willow_d7_x_r30": {
            "loaded_shots": len(shots_d7_real),
            "num_rounds": meta_d7.num_rounds,
            "code_distance": meta_d7.code_distance,
            "num_detectors": meta_d7.num_detectors,
            "dataset_provenance": EXTERNAL_SYNDROME_PROVENANCE,
        },
        "clean_zero_d7": {
            "loaded_shots": len(shots_d7_zero),
            "num_rounds": control_meta_d7.num_rounds,
            "code_distance": control_meta_d7.code_distance,
            "num_detectors": control_meta_d7.num_detectors,
            "dataset_provenance": CONTROL_DATASET_PROVENANCE,
        },
    }

    study_specs, parity_spec = build_external_cell_specs(benchmarks=validated_benchmarks)
    bundle_cache: dict[tuple[str, float, bool], _CompiledBundle] = {}

    def _get_bundle(stem: str, eps_max: float, use_qasm3: bool) -> _CompiledBundle:
        key = (stem, float(eps_max), use_qasm3)
        if key not in bundle_cache:
            bundle_cache[key] = _compile_and_admit(
                stem=stem,
                eps_max=eps_max,
                base_hw_dict=base_hw,
                active_patches=1,
                resid_tmpl_id=0,
                k_resid=0,
                catalog=cat_d7,
                policy=policy,
                stall_model=stall,
                use_qasm3=use_qasm3,
            )
        return bundle_cache[key]

    tasks: list[_ReplayCellTask] = []
    for spec in study_specs:
        bundle = _get_bundle(spec.circuit, spec.eps_max, False)
        _assert_bundle_frontend(bundle, spec)
        tasks.append(
            _ReplayCellTask(
                index=len(tasks),
                spec=spec,
                raw_mlir_sha256=bundle.raw_mlir_sha256,
                stamped_mlir=bundle.stamped_mlir,
                stamped_witness=bundle.stamped_witness,
                stress_trace_dict=bundle.stress_trace_dict,
                shots=shots_by_ds[spec.dataset],
                seed=seed,
                eps_wc=bundle.eps_wc,
                eps_slack=bundle.eps_slack,
                t_prog_cyc=bundle.t_prog_cyc,
                d_buf_cyc=bundle.d_buf_cyc,
            )
        )

    parity_index: int | None = None
    if parity_spec is not None:
        parity_bundle = _get_bundle(parity_spec.circuit, parity_spec.eps_max, True)
        _assert_bundle_frontend(parity_bundle, parity_spec)
        parity_index = len(tasks)
        tasks.append(
            _ReplayCellTask(
                index=parity_index,
                spec=parity_spec,
                raw_mlir_sha256=parity_bundle.raw_mlir_sha256,
                stamped_mlir=parity_bundle.stamped_mlir,
                stamped_witness=parity_bundle.stamped_witness,
                stress_trace_dict=parity_bundle.stress_trace_dict,
                shots=shots_by_ds[parity_spec.dataset],
                seed=seed,
                eps_wc=parity_bundle.eps_wc,
                eps_slack=parity_bundle.eps_slack,
                t_prog_cyc=parity_bundle.t_prog_cyc,
                d_buf_cyc=parity_bundle.d_buf_cyc,
            )
        )

    all_rows = _run_tasks(tasks, workers=workers, t0=t0)
    _validate_all_cell_rows(all_rows, expected_shots=common_shots)

    if parity_index is not None:
        study_rows = all_rows[:parity_index]
        parity_row = all_rows[parity_index]
        paired_id = _make_cell_id(
            part="E",
            circuit="qft_3q",
            dataset="real_willow_d7_x_r30",
            eps_max=_PARITY_EXTERNAL_EPS,
            regime_name=_PARITY_REGIME,
            profile_name=_PARITY_PROFILE_NAME,
        )
        paired_row = next((row for row in study_rows if row["cell_id"] == paired_id), None)
        if paired_row is None:
            raise RuntimeError(f"Paired Part E cell {paired_id!r} missing for QASM 3 parity check")
        parity_check: dict[str, Any] | None = _verify_qasm3_parity(
            qasm2_row=paired_row,
            qasm3_row=parity_row,
        )
    else:
        study_rows = all_rows
        parity_check = None

    return _assemble_report(
        mode="external_willow",
        seed=seed,
        shot_offset=shot_offset,
        shots_per_cell=common_shots,
        manifest_sha256=manifest_sha256,
        source_doi=manifest.source_doi,
        dataset_metadata=dataset_metadata,
        catalog_source=EXTERNAL_CATALOG_SOURCE,
        syndrome_source=EXTERNAL_SYNDROME_PROVENANCE,
        control_source=CONTROL_DATASET_PROVENANCE,
        study_cells=study_rows,
        parity_check=parity_check,
    )


def run_synthetic_smoke(
    *,
    shots: int = 10,
    shot_offset: int = 0,
    seed: int = 42,
    workers: int = 1,
    benchmarks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Run CI-safe Track 2A smoke sweep across Parts A-E plus the OpenQASM 3 parity cell."""
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    if shot_offset < 0:
        raise ValueError(f"shot_offset must be >= 0, got {shot_offset}")
    validated_benchmarks = _validate_benchmarks(
        benchmarks,
        allowed=SYNTHETIC_SMOKE_BENCHMARKS,
        label="synthetic smoke benchmarks",
    )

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
    synth_eps = float(hw_base["budget"]["eps_max"])
    synth_ap = int(hw_base["active_patches"])
    synth_resid = int(hw_base["resid_tmpl_id"])
    synth_k_resid = int(hw_base["envelope"]["k_resid"])
    r0 = _LATENCY_REGIMES["R0_clean_baseline"]
    r3 = _LATENCY_REGIMES["R3_heavy_tail_53us"]

    selected = (
        set(SYNTHETIC_SMOKE_BENCHMARKS)
        if validated_benchmarks is None
        else set(validated_benchmarks)
    )
    specs: list[_CellSpec] = []
    if "pbc_five_op" in selected:
        specs.extend(
            [
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="A",
                        circuit="pbc_five_op",
                        dataset=meta.dataset_name,
                        eps_max=synth_eps,
                        regime_name="R0_clean_baseline",
                        profile_name="C0_disabled",
                    ),
                    part="A",
                    circuit="pbc_five_op",
                    dataset=meta.dataset_name,
                    dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                    eps_max=synth_eps,
                    regime_name="R0_clean_baseline",
                    latency_model=r0,
                    profile_name="C0_disabled",
                    cultivation_model=None,
                    source_frontend="pbc_direct",
                ),
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="A",
                        circuit="pbc_five_op",
                        dataset=meta.dataset_name,
                        eps_max=synth_eps,
                        regime_name="R0_clean_baseline",
                        profile_name="p008_k8",
                    ),
                    part="A",
                    circuit="pbc_five_op",
                    dataset=meta.dataset_name,
                    dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                    eps_max=synth_eps,
                    regime_name="R0_clean_baseline",
                    latency_model=r0,
                    profile_name="p008_k8",
                    cultivation_model=CultivationModel(
                        p_accept=0.08,
                        attempt_cyc=7,
                        parallel_factories=8,
                    ),
                    source_frontend="pbc_direct",
                ),
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="B",
                        circuit="pbc_five_op",
                        dataset=meta.dataset_name,
                        eps_max=synth_eps,
                        regime_name="R0_clean_baseline",
                        profile_name="att7_k16_mw0",
                    ),
                    part="B",
                    circuit="pbc_five_op",
                    dataset=meta.dataset_name,
                    dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                    eps_max=synth_eps,
                    regime_name="R0_clean_baseline",
                    latency_model=r0,
                    profile_name="att7_k16_mw0",
                    cultivation_model=CultivationModel(
                        p_accept=0.08,
                        attempt_cyc=7,
                        parallel_factories=16,
                        max_wait_cyc=0,
                    ),
                    source_frontend="pbc_direct",
                ),
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="C",
                        circuit="pbc_five_op",
                        dataset=meta.dataset_name,
                        eps_max=synth_eps,
                        regime_name="R0_clean_baseline",
                        profile_name="p008_k1_ready1",
                    ),
                    part="C",
                    circuit="pbc_five_op",
                    dataset=meta.dataset_name,
                    dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                    eps_max=synth_eps,
                    regime_name="R0_clean_baseline",
                    latency_model=r0,
                    profile_name="p008_k1_ready1",
                    cultivation_model=CultivationModel(
                        p_accept=0.08,
                        attempt_cyc=7,
                        parallel_factories=1,
                        initial_ready_states=1,
                    ),
                    source_frontend="pbc_direct",
                ),
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="D",
                        circuit="pbc_five_op",
                        dataset=meta.dataset_name,
                        eps_max=synth_eps,
                        regime_name="R3_heavy_tail_53us",
                        profile_name="p008_k8",
                    ),
                    part="D",
                    circuit="pbc_five_op",
                    dataset=meta.dataset_name,
                    dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                    eps_max=synth_eps,
                    regime_name="R3_heavy_tail_53us",
                    latency_model=r3,
                    profile_name="p008_k8",
                    cultivation_model=CultivationModel(
                        p_accept=0.08,
                        attempt_cyc=7,
                        parallel_factories=8,
                    ),
                    source_frontend="pbc_direct",
                ),
            ]
        )

    if "qft_3q" in selected:
        specs.append(
            _CellSpec(
                cell_id=_make_cell_id(
                    part="E",
                    circuit="qft_3q",
                    dataset=meta.dataset_name,
                    eps_max=synth_eps,
                    regime_name="R0_clean_baseline",
                    profile_name=_PARITY_PROFILE_NAME,
                ),
                part="E",
                circuit="qft_3q",
                dataset=meta.dataset_name,
                dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
                eps_max=synth_eps,
                regime_name="R0_clean_baseline",
                latency_model=r0,
                profile_name=_PARITY_PROFILE_NAME,
                cultivation_model=_PARITY_CULTIVATION,
                source_frontend="qasm2_lowered",
            )
        )

    parity_spec: _CellSpec | None = None
    if "qft_3q" in selected:
        parity_spec = _CellSpec(
            cell_id=(
                f"verify:qasm3_parity:qft_3q:{meta.dataset_name}"
                f":eps{synth_eps:.2f}:{_PARITY_REGIME}:{_PARITY_PROFILE_NAME}"
            ),
            part="parity",
            circuit="qft_3q",
            dataset=meta.dataset_name,
            dataset_provenance=SYNTH_SAMPLE_PROVENANCE,
            eps_max=synth_eps,
            regime_name=_PARITY_REGIME,
            latency_model=r0,
            profile_name=_PARITY_PROFILE_NAME,
            cultivation_model=_PARITY_CULTIVATION,
            source_frontend="qasm3_lowered",
        )

    if not specs:
        raise ValueError(f"Synthetic smoke selected 0 cells for benchmarks={sorted(selected)}")

    bundle_cache: dict[tuple[str, bool], _CompiledBundle] = {}

    def _get_bundle(stem: str, use_qasm3: bool) -> _CompiledBundle:
        key = (stem, use_qasm3)
        if key not in bundle_cache:
            bundle_cache[key] = _compile_and_admit(
                stem=stem,
                eps_max=synth_eps,
                base_hw_dict=hw_base,
                active_patches=synth_ap,
                resid_tmpl_id=synth_resid,
                k_resid=synth_k_resid,
                catalog=synth_catalog,
                policy=synth_policy,
                stall_model=synth_stall,
                pool_override=1600,
                use_qasm3=use_qasm3,
            )
        return bundle_cache[key]

    tasks: list[_ReplayCellTask] = []
    for spec in specs:
        bundle = _get_bundle(spec.circuit, False)
        _assert_bundle_frontend(bundle, spec)
        tasks.append(
            _ReplayCellTask(
                index=len(tasks),
                spec=spec,
                raw_mlir_sha256=bundle.raw_mlir_sha256,
                stamped_mlir=bundle.stamped_mlir,
                stamped_witness=bundle.stamped_witness,
                stress_trace_dict=bundle.stress_trace_dict,
                shots=loaded_shots,
                seed=seed,
                eps_wc=bundle.eps_wc,
                eps_slack=bundle.eps_slack,
                t_prog_cyc=bundle.t_prog_cyc,
                d_buf_cyc=bundle.d_buf_cyc,
            )
        )

    parity_index: int | None = None
    if parity_spec is not None:
        parity_bundle = _get_bundle(parity_spec.circuit, True)
        _assert_bundle_frontend(parity_bundle, parity_spec)
        parity_index = len(tasks)
        tasks.append(
            _ReplayCellTask(
                index=parity_index,
                spec=parity_spec,
                raw_mlir_sha256=parity_bundle.raw_mlir_sha256,
                stamped_mlir=parity_bundle.stamped_mlir,
                stamped_witness=parity_bundle.stamped_witness,
                stress_trace_dict=parity_bundle.stress_trace_dict,
                shots=loaded_shots,
                seed=seed,
                eps_wc=parity_bundle.eps_wc,
                eps_slack=parity_bundle.eps_slack,
                t_prog_cyc=parity_bundle.t_prog_cyc,
                d_buf_cyc=parity_bundle.d_buf_cyc,
            )
        )

    all_rows = _run_tasks(tasks, workers=workers, t0=t0)
    _validate_all_cell_rows(all_rows, expected_shots=len(loaded_shots))

    if parity_index is not None:
        study_rows = all_rows[:parity_index]
        parity_row = all_rows[parity_index]
        paired_id = _make_cell_id(
            part="E",
            circuit="qft_3q",
            dataset=meta.dataset_name,
            eps_max=synth_eps,
            regime_name="R0_clean_baseline",
            profile_name=_PARITY_PROFILE_NAME,
        )
        paired_row = next((row for row in study_rows if row["cell_id"] == paired_id), None)
        if paired_row is None:
            raise RuntimeError(f"Paired Part E cell {paired_id!r} missing for QASM 3 parity check")
        parity_check: dict[str, Any] | None = _verify_qasm3_parity(
            qasm2_row=paired_row,
            qasm3_row=parity_row,
        )
    else:
        study_rows = all_rows
        parity_check = None

    dataset_metadata: dict[str, dict[str, Any]] = {
        meta.dataset_name: {
            "loaded_shots": len(loaded_shots),
            "num_rounds": meta.num_rounds,
            "code_distance": meta.code_distance,
            "num_detectors": meta.num_detectors,
            "dataset_provenance": SYNTH_SAMPLE_PROVENANCE,
        }
    }
    return _assemble_report(
        mode="synthetic_smoke",
        seed=seed,
        shot_offset=shot_offset,
        shots_per_cell=len(loaded_shots),
        manifest_sha256=None,
        source_doi=None,
        dataset_metadata=dataset_metadata,
        catalog_source=SYNTH_CATALOG_SOURCE,
        syndrome_source=SYNTH_SAMPLE_PROVENANCE,
        control_source=None,
        study_cells=study_rows,
        parity_check=parity_check,
    )


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render deterministic Markdown summary tables directly from a Track 2A JSON report."""
    prov = cast(Mapping[str, Any], report["provenance"])
    lines: list[str] = [
        "# Track 2A Magic-State Cultivation Sweep Report",
        "",
        f"- **Report version:** `{report['report_version']}`",
        f"- **qt-ltc version:** `{report['qt_ltc_version']}`",
        f"- **Mode:** `{report['mode']}`",
        f"- **Seed / Shots / Offset:** `seed={report['seed']}`, "
        f"`shots_per_cell={report['shots_per_cell']}`, `shot_offset={report['shot_offset']}`",
        f"- **Cell counts:** `study_cell_count={report['study_cell_count']}`, "
        f"`verification_cell_count={report['verification_cell_count']}`, "
        f"`total_replay_cells={report['total_replay_cells']}`",
        f"- **Manifest SHA-256:** `{report['manifest_sha256']}`",
        f"- **Source DOI:** `{report['source_doi']}`",
        f"- **Hardware replay rounds:** `{prov['hardware_replay_rounds']}`",
        f"- **Caveat:** {prov['caveat']}",
        "",
        "## Dataset Metadata",
        "",
        "| Dataset | Loaded Shots | Rounds | Code Distance | Detectors | Provenance |",
        "|---|---:|---:|---:|---:|---|",
    ]
    ds_meta = cast(Mapping[str, Mapping[str, Any]], report["dataset_metadata"])
    for label, entry in sorted(ds_meta.items()):
        lines.append(
            f"| `{label}` | {entry['loaded_shots']} | {entry['num_rounds']} | "
            f"{entry['code_distance']} | {entry['num_detectors']} | `{entry['dataset_provenance']}` |"
        )

    lines.extend(
        [
            "",
            "## Study Grid (`cells`)",
            "",
            "| Part | Circuit | Dataset | eps_max | Regime | Profile | Pass | Degraded | Aborted | Fail | Pass Rate | Abort HR | Abort CultTO | T1/shot | Wait p50/p95/max | TotCyc p50/p95/max | eps_rem min/mean |",
            "|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for row in cast(list[Mapping[str, Any]], report["cells"]):
        wt = cast(Mapping[str, float], row["wait_cyc_per_shot"])
        tc = cast(Mapping[str, float], row["total_cycles"])
        er = cast(Mapping[str, float], row["eps_remaining_final"])
        lines.append(
            f"| {row['part']} | `{row['circuit']}` | `{row['dataset']}` | "
            f"{row['eps_max']:.2f} | `{row['regime']}` | `{row['profile_name']}` | "
            f"{row['pass_count']} | {row['degraded_final_count']} | {row['aborted_count']} | "
            f"{row['fail_count']} | {row['pass_rate']:.4f} | {row['abort_headroom_count']} | "
            f"{row['abort_cultivation_timeout_count']} | {row['tier1_per_shot']:.2f} | "
            f"{wt['p50']:.1f}/{wt['p95']:.1f}/{wt['max']:.1f} | "
            f"{tc['p50']:.1f}/{tc['p95']:.1f}/{tc['max']:.1f} | "
            f"{er['min']:.6f}/{er['mean']:.6f} |"
        )

    parity = cast(Mapping[str, Any] | None, report.get("qasm3_parity_check"))
    lines.extend(["", "## 135th Verification Cell (`qasm3_parity_check`)", ""])
    if parity is None:
        lines.append("Not executed (qft_3q excluded by `--benchmarks`).")
    else:
        lines.extend(
            [
                f"- **Verification cell ID:** `{parity['verification_cell_id']}`",
                f"- **Paired Part E study cell ID:** `{parity['paired_study_cell_id']}`",
                f"- **Source frontend:** `{parity['source_frontend']}` vs. `{parity['paired_source_frontend']}`",
                f"- **`raw_mlir_sha256`:** `{parity['raw_mlir_sha256']}`",
                f"- **Parity verified:** `{parity['parity_verified']}`",
            ]
        )
    return "\n".join(lines) + "\n"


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


def _write_outputs(report: Mapping[str, Any], *, out_dir: Path) -> tuple[Path, Path]:
    out_json = out_dir / "report.json"
    out_md = out_dir / "report.md"
    json_bytes = (
        (json.dumps(cast(JsonValue, report), indent=2, sort_keys=True) + "\n")
        .replace("\r\n", "\n")
        .encode("utf-8")
    )
    md_bytes = render_markdown_report(report).replace("\r\n", "\n").encode("utf-8")
    out_dir.mkdir(parents=True, exist_ok=True)

    json_tmp: Path | None = None
    md_tmp: Path | None = None
    json_bak: Path | None = None
    json_replaced = False
    retain_bak = False
    try:
        json_tmp = _stage_temp_bytes(out_json, json_bytes, suffix=".json.tmp")
        md_tmp = _stage_temp_bytes(out_md, md_bytes, suffix=".md.tmp")
        if out_json.is_file():
            json_bak = _stage_temp_bytes(out_json, out_json.read_bytes(), suffix=".json.bak")
        os.replace(json_tmp, out_json)
        json_tmp = None
        json_replaced = True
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
    return out_json, out_md


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Track 2A standalone empirical magic-state cultivation sweep harness "
            "(ADR-021, 134 study cells + 135th OpenQASM 3.0 parity verification cell)."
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
        help="Run CI-safe smoke subset over checked-in synthetic fixtures",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to external manifest JSON (default: {DEFAULT_MANIFEST_PATH})",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        help="Output directory where report.json and report.md are written transactionally",
    )
    parser.add_argument(
        "--shots",
        type=int,
        default=None,
        help=(
            "Maximum shots loaded per dataset starting from --shot-offset "
            "(default: 1000 for --willow-dir, 10 for --synthetic-smoke); "
            "report.json shots_per_cell records the actual verified common count"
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
        help="Worker processes for parallel replay cells (default: 1)",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=None,
        help=(
            "Optional comma-separated reproducibility override "
            f"(subset of: {', '.join(ALL_BENCHMARKS)}); default runs the locked 134+1 matrix"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    shots = args.shots if args.shots is not None else (10 if args.synthetic_smoke else 1000)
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
        benchmarks = parse_benchmarks_arg(args.benchmarks)
        if args.synthetic_smoke:
            report = run_synthetic_smoke(
                shots=shots,
                shot_offset=args.shot_offset,
                seed=args.seed,
                workers=args.workers,
                benchmarks=benchmarks,
            )
        else:
            assert args.willow_dir is not None
            report = run_external_cultivation_study(
                args.willow_dir,
                args.manifest,
                shots=shots,
                shot_offset=args.shot_offset,
                seed=args.seed,
                workers=args.workers,
                benchmarks=benchmarks,
            )
        _write_outputs(report, out_dir=args.out_dir)
    except ExternalManifestError as exc:
        sys.stderr.write(f"error: [EXTERNAL_MANIFEST_ERROR] {exc}\n")
        return 2
    except BrokenProcessPool as exc:
        sys.stderr.write(f"error: [WORKER_POOL_ERROR] Replay worker process pool broke: {exc}\n")
        return 2
    except (OSError, ValueError, RuntimeError, LtcError, FrontendError) as exc:
        sys.stderr.write(f"error: {exc}\n")
        return 2

    elapsed_s = round(time.monotonic() - t0, 3)
    sys.stdout.write(
        f"TRACK2A_OK mode={report['mode']} shots={report['shots_per_cell']} "
        f"study_cells={report['study_cell_count']} "
        f"verification_cells={report['verification_cell_count']} "
        f"total_cells={report['total_replay_cells']} elapsed_s={elapsed_s}\n"
    )
    return 0


__all__ = [
    "ALL_BENCHMARKS",
    "CONTROL_DATASET_PROVENANCE",
    "DEFAULT_MANIFEST_PATH",
    "EXPECTED_D7_DETECTORS",
    "EXPECTED_D7_DETECTOR_ROUNDS",
    "EXPECTED_EXTERNAL_DATASET_NAME",
    "EXPECTED_EXTERNAL_DISTANCE",
    "EXPECTED_EXTERNAL_PROVENANCE",
    "EXPECTED_EXTERNAL_ROUNDS",
    "EXTERNAL_DOI",
    "EXTERNAL_SYNDROME_PROVENANCE",
    "REPORT_SCHEMA_VERSION",
    "REQUIRED_D7_EXTERNAL_PATHS",
    "SYNTHETIC_SMOKE_BENCHMARKS",
    "SYNTH_SAMPLE_PROVENANCE",
    "ExternalManifestError",
    "ManifestFileEntry",
    "VerifiedManifest",
    "build_external_cell_specs",
    "load_external_manifest",
    "main",
    "parse_benchmarks_arg",
    "render_markdown_report",
    "run_external_cultivation_study",
    "run_synthetic_smoke",
    "validate_required_external_manifest",
    "verify_external_manifest",
]


if __name__ == "__main__":
    raise SystemExit(main())
