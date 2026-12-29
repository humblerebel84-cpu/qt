#!/usr/bin/env python3
"""Track 2C cross-modality stress study harness (v0.3.0 baseline).

Evaluates three CI self-contained stress regimes on the unmodified qt-ltc v0.3.0
compile -> admit -> verify -> replay_zenodo_slice pipeline (plus an optional
local-only --willow-dir contrast leg in Part C):
  - Part A (24 cells): trapped-ion ms-scale timing + high-keep cultivation (p=0.85)
  - Part B (22 cells + 120 static V5 rows): modular high-error seam merges (1%-5%)
  - Part C (12 core cells; +6 optional Willow): two-stage lognormal vs. Pareto tail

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
import tomllib
from collections.abc import Mapping, Sequence
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal, cast

from qt_ltc.admission import CatalogEntry, build_profile_catalog, run_admission_gate
from qt_ltc.cli.stress_trace import parse_stress_trace_mapping
from qt_ltc.core.constants import compute_t_expire_cyc
from qt_ltc.core.errors import LtcError
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.mlir_printer import canonicalize_mlir
from qt_ltc.core.model import MlirModule
from qt_ltc.frontend import (
    FrontendError,
    compile_pbc_to_ltc,
    compile_qasm2_to_ltc,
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
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"
BENCH_DIR = REPO_ROOT / "tests" / "fixtures" / "step3_benchmarks"
SYNTH_HW_MAP_PATH = BENCH_DIR / "hw_map_synthetic_d7.json"
MULTICOMP_RAW_MLIR_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "step2_multicomp" / "multicomp_five_op_prefill_raw.mlir"
)
MULTICOMP_TRACE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "step2_multicomp" / "trace_nominal_empty.json"
)

MANIFEST_SCHEMA_VERSION = "willow_external_manifest_v1"
REPORT_SCHEMA_VERSION = "track2c_cross_modality_study_v1"
MAX_SHOTS = 100_000
MAX_WORKERS = 64
EXTERNAL_IMMUTABILITY_PRECONDITION = (
    "External --willow-dir and --manifest inputs must remain immutable for the duration of "
    "the run; pre-/post-load checksum checks detect persistent mutations but cannot observe "
    "a mutate-then-restore race between path-based reads."
)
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
EXPECTED_D9_ROUNDS = 31
EXPECTED_D9_DISTANCE = 9
EXPECTED_D9_SYNTH_DETECTORS = 31
CONTROL_DATASET_PROVENANCE = "all_zero_synthetic_control"

_REL_D7_META = "step3_d7/d7_meta_preview.json"
_REL_D7_REAL_B8 = "google_105Q_surface_code_d3_d5_d7/d7_at_q6_7/X/r30/detection_events.b8"
_REL_D7_CATALOG = "track2_rerun/inputs/willow_cal_d7_w14_degraded_catalog.json"
_REL_POLICY = "step3_d5/inputs/policy.json"
_REL_STALL = "step3_d5/inputs/stall_prefill.json"

REQUIRED_WILLOW_CONTRAST_PATHS: frozenset[str] = frozenset(
    {
        _REL_D7_META,
        _REL_D7_REAL_B8,
        _REL_D7_CATALOG,
        _REL_POLICY,
        _REL_STALL,
    }
)

STATIC_V5_BENCHMARKS: tuple[str, ...] = (
    "pbc_five_op",
    "ising_3q",
    "qft_3q",
    "adder_4q",
    "multicomp_five_op_prefill_raw",
)
STATIC_V5_EPS_GRID: tuple[float, ...] = (0.01, 0.05, 0.10, 0.15, 0.25, 0.50)
STATIC_V5_SEAM_ERRORS: tuple[float | None, ...] = (None, 0.01, 0.02, 0.05)

# Part A: trapped-ion ms-scale timing + high-keep cultivation (24 cells).
_PART_A_CIRCUITS: tuple[str, ...] = ("pbc_five_op", "qft_3q")
_PART_A_EPS: float = 0.05
_PART_A_D_EPS_DROP: tuple[float, float, float] = (0.02, 0.022, 0.025)
_PART_A_CULTIVATION_PROFILES: tuple[tuple[str, CultivationModel | None], ...] = (
    ("C0_disabled", None),
    (
        "I1_k1_a2_w10",
        CultivationModel(p_accept=0.85, attempt_cyc=2, parallel_factories=1, max_wait_cyc=10),
    ),
    (
        "I2_k1_a2_w2",
        CultivationModel(p_accept=0.85, attempt_cyc=2, parallel_factories=1, max_wait_cyc=2),
    ),
    (
        "I3_k4_a2_w10",
        CultivationModel(p_accept=0.85, attempt_cyc=2, parallel_factories=4, max_wait_cyc=10),
    ),
)
_PART_A_LATENCY_MODELS: dict[str, HeavyTailLatencyModel] = {
    "L0_clean": HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="lognormal",
        tail_scale_ns=1.0,
        tail_sigma=0.20,
    ),
    "L1_ln_1pct": HeavyTailLatencyModel(
        p_tail=0.01,
        tail_dist="lognormal",
        tail_scale_ns=5_000_000.0,
        tail_sigma=0.20,
    ),
    "L2_ln_5pct": HeavyTailLatencyModel(
        p_tail=0.05,
        tail_dist="lognormal",
        tail_scale_ns=5_000_000.0,
        tail_sigma=0.20,
    ),
}

# Part B: modular high-error interconnect seam stress (22 cells, full_batch only).
_PART_B_D_EPS_DROP: tuple[float, float, float] = (0.020, 0.025, 0.030)
_PART_B_LATENCY_MODELS: dict[str, HeavyTailLatencyModel] = {
    "L0_clean": HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="lognormal",
        tail_scale_ns=1.0,
        tail_sigma=0.20,
    ),
    "L2_ln_5pct": HeavyTailLatencyModel(
        p_tail=0.05,
        tail_dist="lognormal",
        tail_scale_ns=5_000.0,
        tail_sigma=0.20,
    ),
}
_PART_B_CONFIGS: tuple[tuple[str, float, tuple[float, ...], str, int], ...] = (
    ("pbc_five_op", 0.10, (0.01, 0.02, 0.05), "clean_zero_d7", 7),
    ("ising_3q", 0.25, (0.01, 0.02, 0.05), "clean_zero_d7", 7),
    ("adder_4q", 0.50, (0.01, 0.05), "clean_zero_d7", 7),
    ("multicomp_five_op_prefill_raw", 0.15, (0.01, 0.02, 0.05), "clean_zero_d9", 9),
)

# Part C: two-stage pre-decoder surrogate vs. single-tier heavy tail (12 core cells; +6 Willow).
_PART_C_CIRCUITS: tuple[str, ...] = ("pbc_five_op", "qft_3q")
_PART_C_EPS: float = 0.05
_PART_C_WILLOW_EPS: float = 0.75
_PART_C_D_EPS_DROP: tuple[float, float, float] = (0.02, 0.022, 0.025)
_PART_C_LATENCY_MODELS: tuple[tuple[str, HeavyTailLatencyModel, str], ...] = (
    (
        "R0_clean",
        HeavyTailLatencyModel(
            p_tail=0.0,
            tail_dist="pareto",
            tail_scale_ns=1.0,
            tail_alpha=2.0,
        ),
        "single_tier_nominal",
    ),
    (
        "LN_tight_1pct",
        HeavyTailLatencyModel(
            p_tail=0.01,
            tail_dist="lognormal",
            tail_scale_ns=4_800.0,
            tail_sigma=0.20,
        ),
        "two_stage_predecoder_surrogate",
    ),
    (
        "LN_tight_5pct",
        HeavyTailLatencyModel(
            p_tail=0.05,
            tail_dist="lognormal",
            tail_scale_ns=4_800.0,
            tail_sigma=0.20,
        ),
        "two_stage_predecoder_surrogate",
    ),
    (
        "LN_wide_5pct",
        HeavyTailLatencyModel(
            p_tail=0.05,
            tail_dist="lognormal",
            tail_scale_ns=4_800.0,
            tail_sigma=0.80,
        ),
        "two_stage_predecoder_surrogate",
    ),
    (
        "Pareto_1pct",
        HeavyTailLatencyModel(
            p_tail=0.01,
            tail_dist="pareto",
            tail_scale_ns=6_350.0,
            tail_alpha=2.0,
        ),
        "single_tier_heavy_tail",
    ),
    (
        "Pareto_5pct",
        HeavyTailLatencyModel(
            p_tail=0.05,
            tail_dist="pareto",
            tail_scale_ns=53_000.0,
            tail_alpha=2.0,
        ),
        "single_tier_heavy_tail",
    ),
)

_V1_OBSERVABILITY_LIMITATIONS: tuple[str, ...] = (
    "Preempted cultivation state (open_gate active_wait_cyc/waves) is unobservable on "
    "mid-wait HEADROOM_EXHAUSTED aborts in frozen sim_audit_log v1.0.",
    "Tier-1 cultivation failed post-selection attempts and unselected surplus passing "
    "slots both emit generic Tier1DiscardEvent with untyped integer slot_id in v1.0.",
    "n_idle_cyc tracks only WaitTimeoutEvent ticks (reset to 0 on EpochCommitEvent), "
    "not general inter-op or cultivation-wait idle cycles.",
    "DEGRADED attribution records only the final-state snapshot; transient mid-run "
    "DEGRADED episodes that recover to RUNNING before exit are not captured in v1.0.",
    "HeavyTailLatencyModel supports only 'pareto' and 'lognormal' continuous excursions "
    "above point-mass t_base_ns (no discrete two-point mixture or correlated queue).",
    "Seam mode 'refill' / 'refill_seam_batch' is rejected by v1.0 runtime simulator "
    "(SIM_UNSUPPORTED_SEAM_MODE); all Part B replay cells use 'full_batch' exclusively.",
    "Report schema 'track2c_cross_modality_study_v1' has no Draft 2020-12 JSON Schema under "
    "the frozen 8-file schemas/ directory; UTF-8/LF, JSON structure, and table columns are "
    "verified directly by unit tests.",
)


class ExternalManifestError(RuntimeError):
    """Raised when the optional external Willow manifest, metadata, or files fail checks."""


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
    part: Literal["A", "B", "C", "C_willow"]
    circuit: str
    distance: int
    dataset: str
    dataset_provenance: str
    hardware_modality: str
    decoder_topology: str
    batch_mode: Literal["full_batch"]
    eps_max: float
    seam_error_cost: float | None
    regime_name: str
    latency_model: HeavyTailLatencyModel
    profile_name: str
    cultivation_model: CultivationModel | None
    source_frontend: Literal["pbc_direct", "qasm2_lowered", "mlir_direct"]


@dataclass(frozen=True, slots=True)
class _CompiledBundle:
    raw_mlir_sha256: str
    effective_raw_mlir_sha256: str
    stamped_mlir_sha256: str
    stamped_mlir: str
    stamped_witness: str
    stress_trace_dict: dict[str, JsonValue]
    eps_wc: float
    eps_slack: float
    t_prog_cyc: int
    d_buf_cyc: int
    d_eps_drop: float
    d_buf_margin_ns: int
    t_base_ns: int
    t_expire_cyc: int | None
    source_frontend: Literal["pbc_direct", "qasm2_lowered", "mlir_direct"]


@dataclass(frozen=True, slots=True)
class _ReplayCellTask:
    index: int
    spec: _CellSpec
    bundle: _CompiledBundle
    shots: tuple[SyndromeShot, ...]
    seed: int


@dataclass(frozen=True, slots=True)
class _WorkerTaskError:
    index: int
    exc_class: str
    error_code: str | None
    message: str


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


def _sha256_text(text: str) -> str:
    return f"sha256:{hashlib.sha256(text.encode('utf-8')).hexdigest()}"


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
    """Parse and structurally validate the external Willow manifest JSON."""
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
    required_paths: frozenset[str] = REQUIRED_WILLOW_CONTRAST_PATHS,
    expected_doi: str = EXTERNAL_DOI,
) -> None:
    """Fail closed if manifest DOI mismatches or any required Willow contrast path is missing."""
    if manifest.source_doi != expected_doi:
        raise ExternalManifestError(
            f"Manifest source_doi mismatch: expected {expected_doi!r}, got {manifest.source_doi!r}"
        )
    manifest_paths = {entry.path for entry in manifest.files}
    missing = sorted(required_paths - manifest_paths)
    if missing:
        raise ExternalManifestError(f"Manifest omits required external files: {', '.join(missing)}")


def verify_external_manifest(willow_dir: Path, manifest_path: Path) -> tuple[VerifiedManifest, str]:
    """Fail-closed check that every manifest entry exists with exact size and SHA-256."""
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


def _build_all_zero_shots(
    *, shots: int, shot_offset: int, num_rounds: int
) -> tuple[SyndromeShot, ...]:
    zeros = (0,) * num_rounds
    return tuple(
        SyndromeShot(shot_index=shot_offset + idx, round_weights=zeros) for idx in range(shots)
    )


def _build_trapped_ion_hw_params(base_hw: Mapping[str, Any]) -> dict[str, Any]:
    hw = copy.deepcopy(dict(base_hw))
    hw["provenance"] = "synthetic"
    hw["active_patches"] = 1
    hw["resid_tmpl_id"] = 0
    hw["envelope"]["k_resid"] = 0
    prof = hw["catalog"]["7"]["profile"]
    prof["machine"] = "trapped_ion_qccd_syn"
    prof["tau_se_ns"] = 1_000_000
    prof["t_io_ns"] = 1_200_000
    prof["t_dec0_ns"] = 4_000_000
    prof["t_solve_wc_ns"] = 3_500_000
    prof["D_hw_max_cyc"] = 64
    prof["t_dec_table"] = [
        [3, 6, 1_666_666],
        [5, 10, 2_500_000],
        [7, 14, 5_000_000],
        [9, 18, 7_000_000],
    ]
    t_decs = (5_000_000, 5_500_000, 6_000_000)
    for row, t_dec_ns, d_drop in zip(
        hw["catalog"]["7"]["template_lut"],
        t_decs,
        _PART_A_D_EPS_DROP,
        strict=True,
    ):
        row["t_dec_ns"] = t_dec_ns
        row["d_eps_drop"] = d_drop
    hw["policy"]["tau_coh_us"] = 10_000_000.0
    return hw


def _build_part_b_d7_hw_params(base_hw: Mapping[str, Any]) -> dict[str, Any]:
    hw = copy.deepcopy(dict(base_hw))
    hw["provenance"] = "synthetic"
    for row, d_drop in zip(hw["catalog"]["7"]["template_lut"], _PART_B_D_EPS_DROP, strict=True):
        row["d_eps_drop"] = d_drop
    return hw


def _build_part_c_hw_params(base_hw: Mapping[str, Any]) -> dict[str, Any]:
    hw = copy.deepcopy(dict(base_hw))
    hw["provenance"] = "synthetic"
    hw["active_patches"] = 1
    hw["resid_tmpl_id"] = 0
    hw["envelope"]["k_resid"] = 0
    prof = hw["catalog"]["7"]["profile"]
    prof["tau_se_ns"] = 1_000
    prof["t_io_ns"] = 1_220
    prof["t_dec0_ns"] = 4_100
    prof["D_hw_max_cyc"] = 32
    prof["t_dec_table"] = [
        [3, 6, 1_672],
        [5, 10, 2_602],
        [7, 14, 4_652],
        [9, 18, 9_652],
    ]
    t_decs = (4_652, 5_120, 9_652)
    for row, t_dec_ns, d_drop in zip(
        hw["catalog"]["7"]["template_lut"],
        t_decs,
        _PART_C_D_EPS_DROP,
        strict=True,
    ):
        row["t_dec_ns"] = t_dec_ns
        row["d_eps_drop"] = d_drop
    return hw


def _build_hw_map_dict(
    *,
    template_hw_dict: Mapping[str, Any],
    target_distance: int,
    active_patches: int,
    resid_tmpl_id: int,
    k_resid: int,
    catalog: Mapping[str, Any],
    policy: Mapping[str, Any],
    stall_model: Mapping[str, Any],
    eps_max: float,
    pool_size: int,
    seam_error_cost: float | None = None,
) -> dict[str, Any]:
    hw = copy.deepcopy(dict(template_hw_dict))
    hw["provenance"] = "synthetic"
    hw["target_distance"] = target_distance
    hw["seam_d"] = target_distance
    hw["active_patches"] = active_patches
    hw["resid_tmpl_id"] = resid_tmpl_id
    hw["envelope"]["k_resid"] = k_resid
    hw["catalog"] = copy.deepcopy(dict(catalog))
    hw["policy"] = copy.deepcopy(dict(policy))
    hw["stall_model"] = copy.deepcopy(dict(stall_model))
    hw["budget"]["eps_max"] = float(eps_max)
    hw["budget"]["sweep_candidates"] = [[target_distance, pool_size]]
    if seam_error_cost is not None:
        hw["op_costs"]["remote_seam_merge"]["error_cost"] = float(seam_error_cost)
    return hw


def _compile_step3_source(stem: str, hw_map: HardwareMap) -> CompileArtifacts:
    if stem == "pbc_five_op":
        pbc_circuit = load_pbc_circuit_file(BENCH_DIR / "pbc_five_op.json")
        return compile_pbc_to_ltc(pbc_circuit, hw_map)
    qasm_text = (BENCH_DIR / f"{stem}.qasm").read_text(encoding="utf-8")
    return compile_qasm2_to_ltc(qasm_text, hw_map, circuit_name=stem)


def _rewrite_multicomp_module(
    base_module: MlirModule,
    *,
    eps_max: float,
    seam_error_cost: float | None,
    d_eps_drops: tuple[float, float, float] | None,
) -> MlirModule:
    new_funcs = []
    for func in base_module.functions:
        new_blocks = []
        for blk in func.body.blocks:
            new_ops = []
            for op in blk.ops:
                if op.op_name == "ltc.remote_seam_merge" and seam_error_cost is not None:
                    attrs_map = dict(op.attrs)
                    attrs_map["error_cost"] = float(seam_error_cost)
                    op = replace(op, attrs=tuple(sorted(attrs_map.items(), key=lambda kv: kv[0])))
                new_ops.append(op)
            new_blocks.append(replace(blk, ops=tuple(new_ops)))
        new_funcs.append(replace(func, body=replace(func.body, blocks=tuple(new_blocks))))
    new_lut = base_module.template_lut
    if d_eps_drops is not None:
        new_lut = tuple(
            replace(entry, d_eps_drop=float(d_drop))
            for entry, d_drop in zip(base_module.template_lut, d_eps_drops, strict=True)
        )
    return replace(
        base_module,
        functions=tuple(new_funcs),
        template_lut=new_lut,
        budget=replace(base_module.budget, eps_max=float(eps_max)),
    )


def _admit_and_verify_module(
    *,
    module: MlirModule,
    raw_mlir_sha256: str,
    effective_raw_mlir_sha256: str | None = None,
    stress_trace_dict: dict[str, JsonValue],
    source_frontend: Literal["pbc_direct", "qasm2_lowered", "mlir_direct"],
    context_label: str,
) -> _CompiledBundle:
    cat = build_profile_catalog(
        [
            CatalogEntry(
                profile=module.profile,
                template_lut=module.template_lut,
                template_lut_sym=module.template_lut_sym,
            )
        ]
    )
    gate_res = run_admission_gate(module, cat, artifact_scope="mlir_and_qir")
    if not gate_res.passed or gate_res.stamped_bundle is None:
        rej_codes = sorted(
            {
                *(d.code.value for d in gate_res.diagnostics),
                *(t.reason for t in gate_res.candidates_trace if t.reason is not None),
            }
        )
        raise RuntimeError(f"Admission failed for {context_label}: {rej_codes}")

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
    parsed_admitted = parse_mlir(stamped_mlir)
    resid_tmpl = next(
        (
            entry
            for entry in parsed_admitted.template_lut
            if entry.id == parsed_admitted.resid_tmpl_id
        ),
        None,
    )
    if resid_tmpl is None:
        raise RuntimeError(
            f"Residual template {parsed_admitted.resid_tmpl_id} missing in {context_label}"
        )
    d_buf_cyc = int(selected["D_buf_cyc"])
    t_base_ns = int(
        parsed_admitted.profile.t_io_ns + parsed_admitted.profile.t_dec0_ns + resid_tmpl.t_dec_ns
    )
    d_buf_margin_ns = d_buf_cyc * int(parsed_admitted.profile.tau_se_ns) - t_base_ns
    t_expire_cyc = compute_t_expire_cyc(parsed_admitted.policy, parsed_admitted.profile.tau_se_ns)
    return _CompiledBundle(
        raw_mlir_sha256=raw_mlir_sha256,
        effective_raw_mlir_sha256=(
            raw_mlir_sha256 if effective_raw_mlir_sha256 is None else effective_raw_mlir_sha256
        ),
        stamped_mlir_sha256=_sha256_text(stamped_mlir),
        stamped_mlir=stamped_mlir,
        stamped_witness=stamped_witness,
        stress_trace_dict=stress_trace_dict,
        eps_wc=float(arith["eps_wc"]),
        eps_slack=float(arith["eps_slack"]),
        t_prog_cyc=int(selected["T_prog_cyc"]),
        d_buf_cyc=d_buf_cyc,
        d_eps_drop=float(resid_tmpl.d_eps_drop),
        d_buf_margin_ns=d_buf_margin_ns,
        t_base_ns=t_base_ns,
        t_expire_cyc=t_expire_cyc,
        source_frontend=source_frontend,
    )


def _compile_and_admit_step3(
    *,
    stem: str,
    eps_max: float,
    template_hw_dict: Mapping[str, Any],
    active_patches: int,
    resid_tmpl_id: int,
    k_resid: int,
    catalog: Mapping[str, Any],
    policy: Mapping[str, Any],
    stall_model: Mapping[str, Any],
    seam_error_cost: float | None = None,
    pool_override: int | None = None,
) -> _CompiledBundle:
    init_pool = pool_override if pool_override is not None else 1600
    hw_dict = _build_hw_map_dict(
        template_hw_dict=template_hw_dict,
        target_distance=EXPECTED_EXTERNAL_DISTANCE,
        active_patches=active_patches,
        resid_tmpl_id=resid_tmpl_id,
        k_resid=k_resid,
        catalog=catalog,
        policy=policy,
        stall_model=stall_model,
        eps_max=eps_max,
        pool_size=init_pool,
        seam_error_cost=seam_error_cost,
    )
    hw_obj = parse_hardware_map_mapping(hw_dict)
    artifacts = _compile_step3_source(stem, hw_obj)
    req_pool = int(cast(int, artifacts.manifest_dict["required_pool"]))
    chosen_pool = pool_override if pool_override is not None else max(1, req_pool)
    if chosen_pool != init_pool:
        hw_dict = _build_hw_map_dict(
            template_hw_dict=template_hw_dict,
            target_distance=EXPECTED_EXTERNAL_DISTANCE,
            active_patches=active_patches,
            resid_tmpl_id=resid_tmpl_id,
            k_resid=k_resid,
            catalog=catalog,
            policy=policy,
            stall_model=stall_model,
            eps_max=eps_max,
            pool_size=chosen_pool,
            seam_error_cost=seam_error_cost,
        )
        hw_obj = parse_hardware_map_mapping(hw_dict)
        artifacts = _compile_step3_source(stem, hw_obj)
    src_prov = cast(
        Literal["pbc_direct", "qasm2_lowered"],
        str(artifacts.manifest_dict["source_provenance"]),
    )
    return _admit_and_verify_module(
        module=parse_mlir(artifacts.raw_mlir_text),
        raw_mlir_sha256=str(artifacts.manifest_dict["raw_mlir_sha256"]),
        stress_trace_dict=artifacts.stress_trace_dict,
        source_frontend=src_prov,
        context_label=f"{stem} eps_max={eps_max} seam_err={seam_error_cost}",
    )


def _source_frontend_for_bench(stem: str) -> Literal["pbc_direct", "qasm2_lowered", "mlir_direct"]:
    if stem == "pbc_five_op":
        return "pbc_direct"
    if stem == "multicomp_five_op_prefill_raw":
        return "mlir_direct"
    return "qasm2_lowered"


def _make_cell_id(
    *,
    part: str,
    circuit: str,
    dataset: str,
    eps_max: float,
    regime_name: str,
    profile_name: str,
    seam_error_cost: float | None = None,
) -> str:
    err_tag = f":err{seam_error_cost:g}" if seam_error_cost is not None else ""
    return f"{part}:{circuit}:{dataset}:eps{eps_max:.2f}{err_tag}:{regime_name}:{profile_name}"


def build_core_cell_specs(*, smoke: bool = False) -> tuple[_CellSpec, ...]:
    """Build the locked 58-cell core Track 2C matrix (or compact 11-cell smoke subset)."""
    specs: list[_CellSpec] = []
    if smoke:
        # Part A smoke (4 cells): covers C0_disabled, I1@L2, I2 timeout, I3 k=4 ROTATE_SLOT.
        for prof_name, cult_model, reg_name in (
            ("C0_disabled", None, "L0_clean"),
            (
                "I1_k1_a2_w10",
                CultivationModel(
                    p_accept=0.85, attempt_cyc=2, parallel_factories=1, max_wait_cyc=10
                ),
                "L2_ln_5pct",
            ),
            (
                "I2_k1_a2_w2",
                CultivationModel(
                    p_accept=0.85, attempt_cyc=2, parallel_factories=1, max_wait_cyc=2
                ),
                "L0_clean",
            ),
            (
                "I3_k4_a2_w10",
                CultivationModel(
                    p_accept=0.85, attempt_cyc=2, parallel_factories=4, max_wait_cyc=10
                ),
                "L0_clean",
            ),
        ):
            specs.append(
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="A",
                        circuit="pbc_five_op",
                        dataset="clean_zero_d7",
                        eps_max=_PART_A_EPS,
                        regime_name=reg_name,
                        profile_name=prof_name,
                    ),
                    part="A",
                    circuit="pbc_five_op",
                    distance=7,
                    dataset="clean_zero_d7",
                    dataset_provenance=CONTROL_DATASET_PROVENANCE,
                    hardware_modality="trapped_ion_synthetic",
                    decoder_topology="two_stage_predecoder_surrogate",
                    batch_mode="full_batch",
                    eps_max=_PART_A_EPS,
                    seam_error_cost=None,
                    regime_name=reg_name,
                    latency_model=_PART_A_LATENCY_MODELS[reg_name],
                    profile_name=prof_name,
                    cultivation_model=cult_model,
                    source_frontend="pbc_direct",
                )
            )
        # Part B smoke (4 cells): covers pbc_five_op, adder_4q DEGRADED/L2, and d=9 multicomp.
        for circuit, eps_max, err_cost, reg_name, dataset, dist in (
            ("pbc_five_op", 0.10, 0.05, "L0_clean", "clean_zero_d7", 7),
            ("adder_4q", 0.50, 0.05, "L0_clean", "clean_zero_d7", 7),
            ("adder_4q", 0.50, 0.05, "L2_ln_5pct", "clean_zero_d7", 7),
            ("multicomp_five_op_prefill_raw", 0.15, 0.05, "L0_clean", "clean_zero_d9", 9),
        ):
            specs.append(
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="B",
                        circuit=circuit,
                        dataset=dataset,
                        eps_max=eps_max,
                        seam_error_cost=err_cost,
                        regime_name=reg_name,
                        profile_name="full_batch",
                    ),
                    part="B",
                    circuit=circuit,
                    distance=dist,
                    dataset=dataset,
                    dataset_provenance=CONTROL_DATASET_PROVENANCE,
                    hardware_modality="modular_synthetic",
                    decoder_topology=(
                        "single_tier_nominal"
                        if reg_name == "L0_clean"
                        else "two_stage_predecoder_surrogate"
                    ),
                    batch_mode="full_batch",
                    eps_max=eps_max,
                    seam_error_cost=err_cost,
                    regime_name=reg_name,
                    latency_model=_PART_B_LATENCY_MODELS[reg_name],
                    profile_name="full_batch",
                    cultivation_model=None,
                    source_frontend=_source_frontend_for_bench(circuit),
                )
            )
        # Part C smoke (3 cells): R0_clean, LN_tight_5pct, Pareto_5pct.
        part_c_map = {name: (lm, topo) for name, lm, topo in _PART_C_LATENCY_MODELS}
        for reg_name in ("R0_clean", "LN_tight_5pct", "Pareto_5pct"):
            lm, topo = part_c_map[reg_name]
            specs.append(
                _CellSpec(
                    cell_id=_make_cell_id(
                        part="C",
                        circuit="pbc_five_op",
                        dataset="clean_zero_d7",
                        eps_max=_PART_C_EPS,
                        regime_name=reg_name,
                        profile_name="C0_disabled",
                    ),
                    part="C",
                    circuit="pbc_five_op",
                    distance=7,
                    dataset="clean_zero_d7",
                    dataset_provenance=CONTROL_DATASET_PROVENANCE,
                    hardware_modality="superconducting_synthetic",
                    decoder_topology=topo,
                    batch_mode="full_batch",
                    eps_max=_PART_C_EPS,
                    seam_error_cost=None,
                    regime_name=reg_name,
                    latency_model=lm,
                    profile_name="C0_disabled",
                    cultivation_model=None,
                    source_frontend="pbc_direct",
                )
            )
    else:
        # Part A (24 cells): 2 circuits x 4 cultivation configs x 3 latency regimes.
        for circuit in _PART_A_CIRCUITS:
            sf = _source_frontend_for_bench(circuit)
            for prof_name, cult_model in _PART_A_CULTIVATION_PROFILES:
                for reg_name, lm in _PART_A_LATENCY_MODELS.items():
                    specs.append(
                        _CellSpec(
                            cell_id=_make_cell_id(
                                part="A",
                                circuit=circuit,
                                dataset="clean_zero_d7",
                                eps_max=_PART_A_EPS,
                                regime_name=reg_name,
                                profile_name=prof_name,
                            ),
                            part="A",
                            circuit=circuit,
                            distance=7,
                            dataset="clean_zero_d7",
                            dataset_provenance=CONTROL_DATASET_PROVENANCE,
                            hardware_modality="trapped_ion_synthetic",
                            decoder_topology=(
                                "single_tier_nominal"
                                if reg_name == "L0_clean"
                                else "two_stage_predecoder_surrogate"
                            ),
                            batch_mode="full_batch",
                            eps_max=_PART_A_EPS,
                            seam_error_cost=None,
                            regime_name=reg_name,
                            latency_model=lm,
                            profile_name=prof_name,
                            cultivation_model=cult_model,
                            source_frontend=sf,
                        )
                    )
        # Part B (22 cells): (3 + 3 + 2 + 3) = 11 (circuit, err) pairs x 2 latency regimes.
        for circuit, eps_max, errs, dataset, dist in _PART_B_CONFIGS:
            sf = _source_frontend_for_bench(circuit)
            for err_cost in errs:
                for reg_name, lm in _PART_B_LATENCY_MODELS.items():
                    specs.append(
                        _CellSpec(
                            cell_id=_make_cell_id(
                                part="B",
                                circuit=circuit,
                                dataset=dataset,
                                eps_max=eps_max,
                                seam_error_cost=err_cost,
                                regime_name=reg_name,
                                profile_name="full_batch",
                            ),
                            part="B",
                            circuit=circuit,
                            distance=dist,
                            dataset=dataset,
                            dataset_provenance=CONTROL_DATASET_PROVENANCE,
                            hardware_modality="modular_synthetic",
                            decoder_topology=(
                                "single_tier_nominal"
                                if reg_name == "L0_clean"
                                else "two_stage_predecoder_surrogate"
                            ),
                            batch_mode="full_batch",
                            eps_max=eps_max,
                            seam_error_cost=err_cost,
                            regime_name=reg_name,
                            latency_model=lm,
                            profile_name="full_batch",
                            cultivation_model=None,
                            source_frontend=sf,
                        )
                    )
        # Part C (12 core cells): 2 circuits x 6 latency profiles.
        for circuit in _PART_C_CIRCUITS:
            sf = _source_frontend_for_bench(circuit)
            for reg_name, lm, topo in _PART_C_LATENCY_MODELS:
                specs.append(
                    _CellSpec(
                        cell_id=_make_cell_id(
                            part="C",
                            circuit=circuit,
                            dataset="clean_zero_d7",
                            eps_max=_PART_C_EPS,
                            regime_name=reg_name,
                            profile_name="C0_disabled",
                        ),
                        part="C",
                        circuit=circuit,
                        distance=7,
                        dataset="clean_zero_d7",
                        dataset_provenance=CONTROL_DATASET_PROVENANCE,
                        hardware_modality="superconducting_synthetic",
                        decoder_topology=topo,
                        batch_mode="full_batch",
                        eps_max=_PART_C_EPS,
                        seam_error_cost=None,
                        regime_name=reg_name,
                        latency_model=lm,
                        profile_name="C0_disabled",
                        cultivation_model=None,
                        source_frontend=sf,
                    )
                )

    ids = [s.cell_id for s in specs]
    if len(ids) != len(set(ids)):
        raise RuntimeError("Duplicate cell_id detected while building Track 2C core matrix")
    return tuple(specs)


def build_willow_contrast_specs() -> tuple[_CellSpec, ...]:
    """Build the 6 optional local-only real Willow d=7 contrast cells for Part C."""
    specs: list[_CellSpec] = []
    for reg_name, lm, topo in _PART_C_LATENCY_MODELS:
        specs.append(
            _CellSpec(
                cell_id=_make_cell_id(
                    part="C_willow",
                    circuit="qft_3q",
                    dataset="real_willow_d7_x_r30",
                    eps_max=_PART_C_WILLOW_EPS,
                    regime_name=reg_name,
                    profile_name="C0_disabled",
                ),
                part="C_willow",
                circuit="qft_3q",
                distance=7,
                dataset="real_willow_d7_x_r30",
                dataset_provenance=EXTERNAL_SYNDROME_PROVENANCE,
                hardware_modality="superconducting_willow_external",
                decoder_topology=topo,
                batch_mode="full_batch",
                eps_max=_PART_C_WILLOW_EPS,
                seam_error_cost=None,
                regime_name=reg_name,
                latency_model=lm,
                profile_name="C0_disabled",
                cultivation_model=None,
                source_frontend="qasm2_lowered",
            )
        )
    return tuple(specs)


def build_static_v5_rows(
    *,
    base_hw_dict: Mapping[str, Any],
    multicomp_base_module: MlirModule,
) -> list[dict[str, Any]]:
    """Evaluate the 120-row static V5 seam-error admission cliff matrix (zero replay shots)."""
    rows: list[dict[str, Any]] = []
    base_d7_err = float(base_hw_dict["op_costs"]["remote_seam_merge"]["error_cost"])
    mc_base_err_raw = next(
        dict(op.attrs)["error_cost"]
        for func in multicomp_base_module.functions
        for blk in func.body.blocks
        for op in blk.ops
        if op.op_name == "ltc.remote_seam_merge"
    )
    if not isinstance(mc_base_err_raw, (int, float)) or isinstance(mc_base_err_raw, bool):
        raise RuntimeError(
            f"Expected numeric error_cost on multicomp seam op, got {mc_base_err_raw!r}"
        )
    mc_base_err = float(mc_base_err_raw)
    for circuit in STATIC_V5_BENCHMARKS:
        is_mc = circuit == "multicomp_five_op_prefill_raw"
        base_err = mc_base_err if is_mc else base_d7_err
        for err_opt in STATIC_V5_SEAM_ERRORS:
            err_val = base_err if err_opt is None else err_opt
            for eps_max in STATIC_V5_EPS_GRID:
                if is_mc:
                    mod = _rewrite_multicomp_module(
                        multicomp_base_module,
                        eps_max=eps_max,
                        seam_error_cost=err_val,
                        d_eps_drops=None,
                    )
                    cat = build_profile_catalog(
                        [
                            CatalogEntry(
                                profile=mod.profile,
                                template_lut=mod.template_lut,
                                template_lut_sym=mod.template_lut_sym,
                            )
                        ]
                    )
                    dist = mod.profile.d
                else:
                    hw_dict = _build_hw_map_dict(
                        template_hw_dict=base_hw_dict,
                        target_distance=7,
                        active_patches=int(base_hw_dict["active_patches"]),
                        resid_tmpl_id=int(base_hw_dict["resid_tmpl_id"]),
                        k_resid=int(base_hw_dict["envelope"]["k_resid"]),
                        catalog=cast(Mapping[str, Any], base_hw_dict["catalog"]),
                        policy=cast(Mapping[str, Any], base_hw_dict["policy"]),
                        stall_model=cast(Mapping[str, Any], base_hw_dict["stall_model"]),
                        eps_max=eps_max,
                        pool_size=1600,
                        seam_error_cost=err_val,
                    )
                    hw_obj = parse_hardware_map_mapping(hw_dict)
                    art = _compile_step3_source(circuit, hw_obj)
                    mod = parse_mlir(art.raw_mlir_text)
                    cat = build_profile_catalog(
                        [
                            CatalogEntry(
                                profile=hw_obj.target_profile,
                                template_lut=hw_obj.target_template_lut,
                                template_lut_sym=hw_obj.target_template_lut_sym,
                            )
                        ]
                    )
                    dist = 7
                gate_res = run_admission_gate(mod, cat, artifact_scope="mlir_only")
                candidate_trace_diag_codes = sorted(
                    {
                        *(d.code.value for d in gate_res.diagnostics),
                        *(t.reason for t in gate_res.candidates_trace if t.reason is not None),
                    }
                )
                if gate_res.passed and gate_res.stamped_bundle is not None:
                    diag_codes = sorted({d.code.value for d in gate_res.diagnostics})
                    selected = cast(Mapping[str, Any], gate_res.witness["selected"])
                    arith = cast(Mapping[str, Any], selected["arithmetic"])
                    eps_wc: float | None = float(arith["eps_wc"])
                    eps_slack: float | None = float(arith["eps_slack"])
                    t_prog_cyc: int | None = int(selected["T_prog_cyc"])
                    d_buf_cyc: int | None = int(selected["D_buf_cyc"])
                else:
                    diag_codes = sorted(
                        {
                            *(d.code.value for d in gate_res.diagnostics),
                            *(
                                t.reason
                                for t in gate_res.candidates_trace
                                if t.d == dist and t.reason is not None
                            ),
                        }
                    )
                    trace_entry = next(
                        (
                            entry
                            for entry in gate_res.candidates_trace
                            if entry.d == dist and entry.eps_wc is not None
                        ),
                        gate_res.candidates_trace[0] if gate_res.candidates_trace else None,
                    )
                    eps_wc = trace_entry.eps_wc if trace_entry is not None else None
                    eps_slack = trace_entry.eps_slack if trace_entry is not None else None
                    t_prog_cyc = None
                    d_buf_cyc = trace_entry.D_buf_cyc if trace_entry is not None else None
                rows.append(
                    {
                        "circuit": circuit,
                        "distance": dist,
                        "batch_mode": "full_batch",
                        "seam_error_cost": err_val,
                        "is_base_error_cost": err_opt is None,
                        "eps_max": float(eps_max),
                        "admitted": bool(gate_res.passed),
                        "verdict": gate_res.verdict,
                        "T_prog_cyc": t_prog_cyc,
                        "D_buf_cyc": d_buf_cyc,
                        "eps_wc": eps_wc,
                        "eps_slack": eps_slack,
                        "diagnostic_codes": diag_codes,
                        "candidate_trace_diagnostic_codes": candidate_trace_diag_codes,
                    }
                )
    return rows


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = q * float(n - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - float(lo)
    return float(sorted_vals[lo]) + frac * (float(sorted_vals[hi]) - float(sorted_vals[lo]))


def _stratified_dist(values: Sequence[float]) -> dict[str, int | float | None]:
    if not values:
        return {
            "sample_count": 0,
            "mean": None,
            "p50": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    ordered = sorted(float(v) for v in values)
    return {
        "sample_count": len(ordered),
        "mean": sum(ordered) / len(ordered),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "max": float(ordered[-1]),
    }


def _three_stratum_summary(
    all_vals: Sequence[float],
    passed_vals: Sequence[float],
    aborted_vals: Sequence[float],
) -> dict[str, dict[str, int | float | None]]:
    return {
        "all": _stratified_dist(all_vals),
        "passed": _stratified_dist(passed_vals),
        "aborted": _stratified_dist(aborted_vals),
    }


def _eps_dist_summary(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(v) for v in values)
    return {
        "min": float(ordered[0]) if ordered else 0.0,
        "mean": (sum(ordered) / len(ordered)) if ordered else 0.0,
        "p50": _percentile(ordered, 0.50) if ordered else 0.0,
    }


def _hazard_dist_summary(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(float(v) for v in values)
    return {
        "mean": (sum(ordered) / len(ordered)) if ordered else 0.0,
        "p50": _percentile(ordered, 0.50) if ordered else 0.0,
        "max": float(ordered[-1]) if ordered else 0.0,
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


def _summarize_replay(*, task: _ReplayCellTask, summary: ReplaySummary) -> dict[str, Any]:
    spec = task.spec
    bundle = task.bundle
    pass_count = summary.shots_passed
    aborted_count = summary.shots_aborted
    fail_count = summary.shots_invariant_violation
    shots_n = summary.shots_replayed

    if summary.provenance != spec.dataset_provenance:
        raise RuntimeError(
            f"Replay provenance mismatch for {spec.cell_id}: "
            f"expected {spec.dataset_provenance!r}, got {summary.provenance!r}"
        )
    if shots_n < 1 or pass_count < 0 or aborted_count < 0 or fail_count < 0:
        raise RuntimeError(f"Invalid shot counts for {spec.cell_id}")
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
    n_idle_cyc_total = 0
    total_all: list[float] = []
    total_passed: list[float] = []
    total_aborted: list[float] = []
    wait_all: list[float] = []
    wait_passed: list[float] = []
    wait_aborted: list[float] = []
    eps_final_samples: list[float] = []
    hazard_samples: list[float] = []

    for audit in summary.audit_logs:
        verdict = str(audit["verdict"])
        tot_cyc = float(cast(int, audit["total_cycles"]))
        eps_final_samples.append(float(cast(float, audit["eps_remaining_final"])))
        audit_summary = cast(Mapping[str, Any], audit["summary"])
        hazard_samples.append(float(audit_summary["accumulated_hazards"]))
        epochs_committed_total += int(audit_summary["epochs_committed"])

        comp_states = cast(list[Mapping[str, Any]], audit["final_component_states"])
        if any(str(st["state"]) == "DEGRADED" for st in comp_states):
            degraded_final_count += 1
        n_idle_cyc_total += sum(int(st["n_idle_cyc"]) for st in comp_states)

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
        for eff in cast(Sequence[Mapping[str, Any]], effects_raw):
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

        total_all.append(tot_cyc)
        wait_all.append(float(shot_wait_cyc))
        if verdict == "PASS":
            total_passed.append(tot_cyc)
            wait_passed.append(float(shot_wait_cyc))
        elif verdict == "ABORTED":
            total_aborted.append(tot_cyc)
            wait_aborted.append(float(shot_wait_cyc))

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
        "distance": spec.distance,
        "dataset": spec.dataset,
        "dataset_provenance": summary.provenance,
        "hardware_modality": spec.hardware_modality,
        "decoder_topology": spec.decoder_topology,
        "batch_mode": spec.batch_mode,
        "source_frontend": spec.source_frontend,
        "raw_mlir_sha256": bundle.raw_mlir_sha256,
        "effective_raw_mlir_sha256": bundle.effective_raw_mlir_sha256,
        "stamped_mlir_sha256": bundle.stamped_mlir_sha256,
        "eps_max": float(spec.eps_max),
        "seam_error_cost": spec.seam_error_cost,
        "eps_wc": bundle.eps_wc,
        "eps_slack": bundle.eps_slack,
        "T_prog_cyc": bundle.t_prog_cyc,
        "D_buf_cyc": bundle.d_buf_cyc,
        "T_expire_cyc": bundle.t_expire_cyc,
        "t_base_ns": bundle.t_base_ns,
        "d_buf_margin_ns": bundle.d_buf_margin_ns,
        "d_eps_drop": bundle.d_eps_drop,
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
        "n_idle_cyc_total": n_idle_cyc_total,
        "epochs_committed_total": epochs_committed_total,
        "eps_remaining_final": _eps_dist_summary(eps_final_samples),
        "accumulated_hazards": _hazard_dist_summary(hazard_samples),
        "latency_summary_ns": dict(summary.latency_summary_ns),
        "total_cycles": _three_stratum_summary(total_all, total_passed, total_aborted),
        "wait_cyc": _three_stratum_summary(wait_all, wait_passed, wait_aborted),
    }


def _format_worker_error(err: _WorkerTaskError) -> str:
    code_part = f" [{err.error_code}]" if err.error_code is not None else ""
    return f"Replay worker task {err.index} failed with {err.exc_class}{code_part}: {err.message}"


def _run_replay_cell(task: _ReplayCellTask) -> dict[str, Any]:
    parsed = parse_stress_trace_mapping(cast(Mapping[str, object], task.bundle.stress_trace_dict))
    base_stress_events = tuple(ScheduledStressEvent(cycle=ev.cycle, event=ev) for ev in parsed)
    summary = replay_zenodo_slice(
        task.bundle.stamped_mlir,
        task.bundle.stamped_witness,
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


def _validate_all_cell_rows(cells: Sequence[Mapping[str, Any]], *, expected_shots: int) -> None:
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


def _qt_ltc_version() -> str:
    try:
        return importlib.metadata.version("qt-ltc")
    except importlib.metadata.PackageNotFoundError as exc:
        raise RuntimeError(
            "qt-ltc distribution metadata is not installed; install the package before running"
        ) from exc


def _pyproject_version() -> str:
    raw = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    project = raw.get("project")
    if not isinstance(project, Mapping) or not isinstance(project.get("version"), str):
        raise RuntimeError(f"Failed to read project.version from {PYPROJECT_PATH}")
    return str(project["version"])


def run_track2c_study(
    *,
    shots: int = 1000,
    shot_offset: int = 0,
    seed: int = 42,
    workers: int = 1,
    smoke: bool = False,
    willow_dir: Path | None = None,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
) -> dict[str, Any]:
    """Run the Track 2C cross-modality stress study (CI core + optional Willow contrast)."""
    if not _is_plain_nonneg_int(workers) or workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"workers must be a plain int in [1, {MAX_WORKERS}], got {workers!r}")
    if not _is_plain_nonneg_int(shots) or shots < 1 or shots > MAX_SHOTS:
        raise ValueError(f"shots must be a plain int in [1, {MAX_SHOTS}], got {shots!r}")
    if not _is_plain_nonneg_int(shot_offset):
        raise ValueError(f"shot_offset must be a non-negative plain int, got {shot_offset!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be a plain int, got {seed!r}")

    t0 = time.monotonic()
    manifest_sha256: str | None = None
    source_doi: str | None = None
    willow_shots: tuple[SyndromeShot, ...] | None = None
    willow_cat: dict[str, Any] | None = None
    willow_policy: dict[str, Any] | None = None
    willow_stall: dict[str, Any] | None = None
    willow_meta: ZenodoDatasetMeta | None = None

    if willow_dir is not None:
        manifest_struct = load_external_manifest(manifest_path)
        validate_required_external_manifest(manifest_struct)
        manifest, manifest_sha256 = verify_external_manifest(willow_dir, manifest_path)
        validate_required_external_manifest(manifest)
        if manifest != manifest_struct:
            raise ExternalManifestError(f"Manifest modified during verification: {manifest_path}")
        source_doi = manifest.source_doi
        willow_policy = _load_json_dict(willow_dir / _REL_POLICY, label="policy")
        willow_stall = _load_json_dict(willow_dir / _REL_STALL, label="stall_model")
        willow_cat = _load_json_dict(willow_dir / _REL_D7_CATALOG, label="catalog_d7")
        meta_path = willow_dir / _REL_D7_META
        try:
            willow_meta = load_zenodo_meta(meta_path)
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise ExternalManifestError(
                f"Failed to load external d=7 metadata {meta_path}: {exc}"
            ) from exc
        _validate_external_d7_metadata(willow_meta, expected_doi=manifest.source_doi)
        b8_path = willow_dir / _REL_D7_REAL_B8
        try:
            willow_shots = tuple(
                load_b8_shots(
                    b8_path,
                    willow_meta,
                    shot_offset=shot_offset,
                    max_shots=shots,
                )
            )
        except (OSError, ValueError) as exc:
            raise ExternalManifestError(
                f"Failed to load external d=7 .b8 shots {b8_path}: {exc}"
            ) from exc
        post_manifest, post_manifest_sha256 = verify_external_manifest(willow_dir, manifest_path)
        validate_required_external_manifest(post_manifest)
        if post_manifest != manifest or post_manifest_sha256 != manifest_sha256:
            raise ExternalManifestError(
                f"External Willow directory or manifest modified during load: {willow_dir}"
            )
        if len(willow_shots) != shots:
            raise ExternalManifestError(
                f"Requested {shots} shots at offset {shot_offset}, but external Willow dataset "
                f"returned {len(willow_shots)} shots"
            )

    base_hw = _load_json_dict(SYNTH_HW_MAP_PATH, label="synthetic_hw_map")
    part_a_hw = _build_trapped_ion_hw_params(base_hw)
    part_b_d7_hw = _build_part_b_d7_hw_params(base_hw)
    part_c_hw = _build_part_c_hw_params(base_hw)

    multicomp_raw_text = MULTICOMP_RAW_MLIR_PATH.read_text(encoding="utf-8")
    multicomp_raw_sha256 = (
        f"sha256:{hashlib.sha256(multicomp_raw_text.encode('utf-8')).hexdigest()}"
    )
    multicomp_base_module = parse_mlir(multicomp_raw_text)
    multicomp_trace_dict = cast(
        dict[str, JsonValue],
        _load_json_dict(MULTICOMP_TRACE_PATH, label="multicomp_trace"),
    )

    static_v5_rows = build_static_v5_rows(
        base_hw_dict=base_hw,
        multicomp_base_module=multicomp_base_module,
    )

    shots_by_ds: dict[str, tuple[SyndromeShot, ...]] = {
        "clean_zero_d7": _build_all_zero_shots(
            shots=shots,
            shot_offset=shot_offset,
            num_rounds=EXPECTED_EXTERNAL_ROUNDS,
        ),
        "clean_zero_d9": _build_all_zero_shots(
            shots=shots,
            shot_offset=shot_offset,
            num_rounds=EXPECTED_D9_ROUNDS,
        ),
    }
    dataset_metadata: dict[str, dict[str, Any]] = {
        "clean_zero_d7": {
            "loaded_shots": shots,
            "num_rounds": EXPECTED_EXTERNAL_ROUNDS,
            "code_distance": EXPECTED_EXTERNAL_DISTANCE,
            "num_detectors": EXPECTED_D7_DETECTORS,
            "dataset_provenance": CONTROL_DATASET_PROVENANCE,
        },
        "clean_zero_d9": {
            "loaded_shots": shots,
            "num_rounds": EXPECTED_D9_ROUNDS,
            "code_distance": EXPECTED_D9_DISTANCE,
            "num_detectors": EXPECTED_D9_SYNTH_DETECTORS,
            "dataset_provenance": CONTROL_DATASET_PROVENANCE,
        },
    }
    if willow_shots is not None and willow_meta is not None:
        shots_by_ds["real_willow_d7_x_r30"] = willow_shots
        dataset_metadata["real_willow_d7_x_r30"] = {
            "loaded_shots": len(willow_shots),
            "num_rounds": willow_meta.num_rounds,
            "code_distance": willow_meta.code_distance,
            "num_detectors": willow_meta.num_detectors,
            "dataset_provenance": EXTERNAL_SYNDROME_PROVENANCE,
        }

    bundle_cache: dict[tuple[str, str, float, float | None], _CompiledBundle] = {}

    def _get_bundle(spec: _CellSpec) -> _CompiledBundle:
        key = (spec.part, spec.circuit, float(spec.eps_max), spec.seam_error_cost)
        if key in bundle_cache:
            return bundle_cache[key]
        if spec.part == "A":
            bundle = _compile_and_admit_step3(
                stem=spec.circuit,
                eps_max=spec.eps_max,
                template_hw_dict=part_a_hw,
                active_patches=1,
                resid_tmpl_id=0,
                k_resid=0,
                catalog=cast(Mapping[str, Any], part_a_hw["catalog"]),
                policy=cast(Mapping[str, Any], part_a_hw["policy"]),
                stall_model=cast(Mapping[str, Any], part_a_hw["stall_model"]),
            )
        elif spec.part == "B":
            if spec.circuit == "multicomp_five_op_prefill_raw":
                mc_mod = _rewrite_multicomp_module(
                    multicomp_base_module,
                    eps_max=spec.eps_max,
                    seam_error_cost=spec.seam_error_cost,
                    d_eps_drops=_PART_B_D_EPS_DROP,
                )
                effective_mc_sha = _sha256_text(canonicalize_mlir(mc_mod))
                bundle = _admit_and_verify_module(
                    module=mc_mod,
                    raw_mlir_sha256=multicomp_raw_sha256,
                    effective_raw_mlir_sha256=effective_mc_sha,
                    stress_trace_dict=multicomp_trace_dict,
                    source_frontend="mlir_direct",
                    context_label=(
                        f"{spec.circuit} eps_max={spec.eps_max} seam_err={spec.seam_error_cost}"
                    ),
                )
            else:
                bundle = _compile_and_admit_step3(
                    stem=spec.circuit,
                    eps_max=spec.eps_max,
                    template_hw_dict=part_b_d7_hw,
                    active_patches=int(part_b_d7_hw["active_patches"]),
                    resid_tmpl_id=int(part_b_d7_hw["resid_tmpl_id"]),
                    k_resid=int(part_b_d7_hw["envelope"]["k_resid"]),
                    catalog=cast(Mapping[str, Any], part_b_d7_hw["catalog"]),
                    policy=cast(Mapping[str, Any], part_b_d7_hw["policy"]),
                    stall_model=cast(Mapping[str, Any], part_b_d7_hw["stall_model"]),
                    seam_error_cost=spec.seam_error_cost,
                )
        elif spec.part == "C":
            bundle = _compile_and_admit_step3(
                stem=spec.circuit,
                eps_max=spec.eps_max,
                template_hw_dict=part_c_hw,
                active_patches=1,
                resid_tmpl_id=0,
                k_resid=0,
                catalog=cast(Mapping[str, Any], part_c_hw["catalog"]),
                policy=cast(Mapping[str, Any], part_c_hw["policy"]),
                stall_model=cast(Mapping[str, Any], part_c_hw["stall_model"]),
            )
        else:
            assert willow_cat is not None and willow_policy is not None and willow_stall is not None
            bundle = _compile_and_admit_step3(
                stem=spec.circuit,
                eps_max=spec.eps_max,
                template_hw_dict=base_hw,
                active_patches=1,
                resid_tmpl_id=0,
                k_resid=0,
                catalog=willow_cat,
                policy=willow_policy,
                stall_model=willow_stall,
            )
        bundle_cache[key] = bundle
        return bundle

    core_specs = build_core_cell_specs(smoke=smoke)
    willow_specs: tuple[_CellSpec, ...] = (
        build_willow_contrast_specs() if willow_dir is not None else ()
    )

    tasks: list[_ReplayCellTask] = []
    for spec in (*core_specs, *willow_specs):
        bundle = _get_bundle(spec)
        tasks.append(
            _ReplayCellTask(
                index=len(tasks),
                spec=spec,
                bundle=bundle,
                shots=shots_by_ds[spec.dataset],
                seed=seed,
            )
        )

    all_rows = _run_tasks(tasks, workers=workers, t0=t0)
    _validate_all_cell_rows(all_rows, expected_shots=shots)
    core_rows = all_rows[: len(core_specs)]
    willow_rows = all_rows[len(core_specs) :]
    total_fail_count = sum(int(row["fail_count"]) for row in all_rows)
    total_fail_horizon_cap_count = sum(int(row["fail_horizon_cap_count"]) for row in all_rows)

    return {
        "report_version": REPORT_SCHEMA_VERSION,
        "qt_ltc_version": _qt_ltc_version(),
        "pyproject_version": _pyproject_version(),
        "mode": "smoke" if smoke else "full",
        "seed": seed,
        "shot_offset": shot_offset,
        "shots_per_cell": shots,
        "core_cell_count": len(core_rows),
        "optional_willow_cell_count": len(willow_rows),
        "total_replay_cells": len(all_rows),
        "total_fail_count": total_fail_count,
        "total_fail_horizon_cap_count": total_fail_horizon_cap_count,
        "static_v5_row_count": len(static_v5_rows),
        "refill_supported_in_v1": False,
        "manifest_sha256": manifest_sha256,
        "source_doi": source_doi,
        "external_immutability_precondition": (
            EXTERNAL_IMMUTABILITY_PRECONDITION if willow_dir is not None else None
        ),
        "dataset_metadata": dataset_metadata,
        "v1_observability_limitations": list(_V1_OBSERVABILITY_LIMITATIONS),
        "static_v5_rows": static_v5_rows,
        "cells": core_rows,
        "optional_willow_contrast_cells": willow_rows,
    }


def _fmt_stat(val: int | float | None, digits: int = 1) -> str:
    return "-" if val is None else f"{float(val):.{digits}f}"


def render_markdown_report(report: Mapping[str, Any]) -> str:
    """Render deterministic Markdown summary tables directly from a Track 2C JSON report."""
    precondition_md = (
        str(report["external_immutability_precondition"])
        if report["external_immutability_precondition"] is not None
        else "None (CI all-zero control mode)."
    )
    lines: list[str] = [
        "# Track 2C Cross-Modality Stress Study Report",
        "",
        f"- **Report version:** `{report['report_version']}`",
        f"- **qt-ltc version (metadata / pyproject):** `{report['qt_ltc_version']}` / `{report['pyproject_version']}`",
        f"- **Mode:** `{report['mode']}`",
        f"- **Seed / Shots / Offset:** `seed={report['seed']}`, `shots_per_cell={report['shots_per_cell']}`, `shot_offset={report['shot_offset']}`",
        f"- **Cell counts:** `core_cell_count={report['core_cell_count']}`, `optional_willow_cell_count={report['optional_willow_cell_count']}`, `total_replay_cells={report['total_replay_cells']}`, `static_v5_row_count={report['static_v5_row_count']}`",
        (
            f"- **Empirical failure totals:** `total_fail_count={report['total_fail_count']}`, "
            f"`total_fail_horizon_cap_count={report['total_fail_horizon_cap_count']}` "
            "(CLI exits `0` once report writes succeed so empirical failures are preserved; "
            "sign-off automation must verify both totals equal `0`.)"
        ),
        f"- **`refill_supported_in_v1`:** `{report['refill_supported_in_v1']}`",
        f"- **Manifest SHA-256:** `{report['manifest_sha256']}`",
        f"- **Source DOI:** `{report['source_doi']}`",
        f"- **External immutability precondition:** {precondition_md}",
        (
            "- **Traceability note:** `raw_mlir_sha256` identifies the unmodified source fixture "
            "(shared across rewritten `multicomp` mutations); `effective_raw_mlir_sha256` hashes "
            "the canonicalized pre-admission module after rewrite, and `stamped_mlir_sha256` "
            "hashes the admitted stamped MLIR artifact."
        ),
        "",
        "## v1.0 Observability Limitations",
        "",
    ]
    for item in cast(Sequence[str], report["v1_observability_limitations"]):
        lines.append(f"- {item}")

    lines.extend(
        [
            "",
            "## Dataset Metadata",
            "",
            "| Dataset | Loaded Shots | Rounds | Code Distance | Detectors | Provenance |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for label, entry in sorted(
        cast(Mapping[str, Mapping[str, Any]], report["dataset_metadata"]).items()
    ):
        lines.append(
            f"| `{label}` | {entry['loaded_shots']} | {entry['num_rounds']} | "
            f"{entry['code_distance']} | {entry['num_detectors']} | `{entry['dataset_provenance']}` |"
        )

    lines.extend(
        [
            "",
            "## Static `V5` Seam-Error Admission Matrix (`static_v5_rows`)",
            "",
            "| Circuit | d | Seam `error_cost` | `eps_max` | Admitted | `eps_wc` | `eps_slack` | Summary Diagnostics | Candidate-Trace Diagnostics |",
            "|---|---:|---:|---:|---|---:|---:|---|---|",
        ]
    )
    for row in cast(Sequence[Mapping[str, Any]], report["static_v5_rows"]):
        wc_s = "-" if row["eps_wc"] is None else f"{float(row['eps_wc']):.6f}"
        sl_s = "-" if row["eps_slack"] is None else f"{float(row['eps_slack']):.6f}"
        diags = ", ".join(cast(Sequence[str], row["diagnostic_codes"])) or "-"
        trace_diags = ", ".join(cast(Sequence[str], row["candidate_trace_diagnostic_codes"])) or "-"
        lines.append(
            f"| `{row['circuit']}` | {row['distance']} | {float(row['seam_error_cost']):g} | "
            f"{float(row['eps_max']):.2f} | `{row['admitted']}` | {wc_s} | {sl_s} | {diags} | "
            f"{trace_diags} |"
        )

    def _append_cell_table(title: str, rows: Sequence[Mapping[str, Any]]) -> None:
        lines.extend(["", f"## {title}", ""])
        if not rows:
            lines.append("Not executed.")
            return
        lines.extend(
            [
                "| Part | Circuit | Dataset | Modality | eps_max | err | Regime | Profile | Pass | Deg | Aborted | Abort HR | Abort TO | T1 | Wait all/p/a p50 | TotCyc all/p/a p50 | `d_buf_margin_ns` | `eps_rem` min/mean |",
                "|---|---|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|---|",
            ]
        )
        for row in rows:
            err_s = "-" if row["seam_error_cost"] is None else f"{float(row['seam_error_cost']):g}"
            wt = cast(Mapping[str, Mapping[str, int | float | None]], row["wait_cyc"])
            tc = cast(Mapping[str, Mapping[str, int | float | None]], row["total_cycles"])
            er = cast(Mapping[str, float], row["eps_remaining_final"])
            lines.append(
                f"| {row['part']} | `{row['circuit']}` | `{row['dataset']}` | "
                f"`{row['hardware_modality']}` | {float(row['eps_max']):.2f} | {err_s} | "
                f"`{row['regime']}` | `{row['profile_name']}` | {row['pass_count']} | "
                f"{row['degraded_final_count']} | {row['aborted_count']} | "
                f"{row['abort_headroom_count']} | {row['abort_cultivation_timeout_count']} | "
                f"{row['tier1_incidents_total']} | "
                f"{_fmt_stat(wt['all']['p50'])}/{_fmt_stat(wt['passed']['p50'])}/{_fmt_stat(wt['aborted']['p50'])} | "
                f"{_fmt_stat(tc['all']['p50'])}/{_fmt_stat(tc['passed']['p50'])}/{_fmt_stat(tc['aborted']['p50'])} | "
                f"{row['d_buf_margin_ns']} | {er['min']:.6f}/{er['mean']:.6f} |"
            )

    _append_cell_table(
        "Core Replay Grid (`cells`)", cast(Sequence[Mapping[str, Any]], report["cells"])
    )
    _append_cell_table(
        "Optional Willow `d=7` Contrast Cells (`optional_willow_contrast_cells`)",
        cast(Sequence[Mapping[str, Any]], report["optional_willow_contrast_cells"]),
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
            "Track 2C standalone cross-modality stress study harness "
            "(58 core cells across Parts A-C + 120 static V5 rows + optional +6 Willow contrast)."
        ),
        epilog=(
            "Exit status policy: exits 0 once report.json and report.md are written cleanly, "
            "even when empirical cells record fail_count > 0. Sign-off automation must check "
            "total_fail_count == 0 and total_fail_horizon_cap_count == 0 in report.json or stdout."
        ),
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
        default=1000,
        help="Shots replayed per cell (default: 1000)",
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
        "--smoke",
        action="store_true",
        help="Run compact fast smoke subset covering Parts A-C and static V5 rows",
    )
    parser.add_argument(
        "--willow-dir",
        type=Path,
        default=None,
        help="Optional external Willow directory to append +6 Part C real-hardware contrast cells",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help=f"Path to external manifest JSON (default: {DEFAULT_MANIFEST_PATH})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.shots < 1 or args.shots > MAX_SHOTS:
        sys.stderr.write(f"error: --shots must be in [1, {MAX_SHOTS}], got {args.shots}\n")
        return 2
    if args.shot_offset < 0:
        sys.stderr.write(f"error: --shot-offset must be >= 0, got {args.shot_offset}\n")
        return 2
    if args.workers < 1 or args.workers > MAX_WORKERS:
        sys.stderr.write(f"error: --workers must be in [1, {MAX_WORKERS}], got {args.workers}\n")
        return 2

    t0 = time.monotonic()
    try:
        report = run_track2c_study(
            shots=args.shots,
            shot_offset=args.shot_offset,
            seed=args.seed,
            workers=args.workers,
            smoke=args.smoke,
            willow_dir=args.willow_dir,
            manifest_path=args.manifest,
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
        f"TRACK2C_OK mode={report['mode']} shots={report['shots_per_cell']} "
        f"core_cells={report['core_cell_count']} "
        f"willow_cells={report['optional_willow_cell_count']} "
        f"static_v5_rows={report['static_v5_row_count']} "
        f"fail_count={report['total_fail_count']} "
        f"horizon_cap_count={report['total_fail_horizon_cap_count']} "
        f"elapsed_s={elapsed_s}\n"
    )
    return 0


__all__ = [
    "CONTROL_DATASET_PROVENANCE",
    "DEFAULT_MANIFEST_PATH",
    "EXPECTED_D7_DETECTORS",
    "EXPECTED_D7_DETECTOR_ROUNDS",
    "EXPECTED_EXTERNAL_DATASET_NAME",
    "EXPECTED_EXTERNAL_DISTANCE",
    "EXPECTED_EXTERNAL_PROVENANCE",
    "EXPECTED_EXTERNAL_ROUNDS",
    "EXTERNAL_DOI",
    "EXTERNAL_IMMUTABILITY_PRECONDITION",
    "EXTERNAL_SYNDROME_PROVENANCE",
    "MAX_SHOTS",
    "MAX_WORKERS",
    "REPORT_SCHEMA_VERSION",
    "REQUIRED_WILLOW_CONTRAST_PATHS",
    "STATIC_V5_BENCHMARKS",
    "STATIC_V5_EPS_GRID",
    "STATIC_V5_SEAM_ERRORS",
    "ExternalManifestError",
    "ManifestFileEntry",
    "VerifiedManifest",
    "build_core_cell_specs",
    "build_static_v5_rows",
    "build_willow_contrast_specs",
    "load_external_manifest",
    "main",
    "render_markdown_report",
    "run_track2c_study",
    "validate_required_external_manifest",
    "verify_external_manifest",
]


if __name__ == "__main__":
    raise SystemExit(main())
