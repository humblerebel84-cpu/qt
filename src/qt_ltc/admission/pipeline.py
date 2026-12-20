from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal

from qt_ltc.admission.witness import StampedArtifactBundle
from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError
from qt_ltc.core.jcs_hash import JsonValue, sha256_jcs
from qt_ltc.core.model import (
    ArtifactScope,
    CleanDecodeRow,
    MlirModule,
    ProfileFingerprint,
    StallMode,
    TemplateEntry,
)

_MAX_SAFE_INT = 9007199254740991


def _is_valid_lut_sym(sym: object) -> bool:
    if not isinstance(sym, str) or not sym:
        return False
    first = sym[0]
    if not (("A" <= first <= "Z") or ("a" <= first <= "z") or first == "_"):
        return False
    for ch in sym[1:]:
        if not (
            ("A" <= ch <= "Z") or ("a" <= ch <= "z") or ("0" <= ch <= "9") or ch in ("_", ".", "$")
        ):
            return False
    return True


def _is_sha256_digest(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 71 or not value.startswith("sha256:"):
        return False
    return all(ch in "0123456789abcdef" for ch in value[7:])


def _is_safe_int(val: object, *, min_value: int = 0) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and min_value <= val <= _MAX_SAFE_INT


def _finite_real(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _admit_validation_error(
    message: str,
    *,
    location: str,
    expected: str | None = None,
    actual: str | None = None,
) -> LtcError:
    return LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "ADMIT",
        message,
        location=location,
        expected=expected,
        actual=actual,
    )


def _require_safe_int(
    value: object,
    *,
    field: str,
    location: str,
    min_value: int = 0,
    max_value: int = _MAX_SAFE_INT,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < min_value
        or value > max_value
    ):
        if max_value == _MAX_SAFE_INT:
            expected = f"int in [{min_value}, {_MAX_SAFE_INT}]"
        else:
            expected = f"int in [{min_value}, {max_value}]"
        raise _admit_validation_error(
            f"{field} must be an integer within [{min_value}, {max_value}]",
            location=location,
            expected=expected,
            actual=repr(value),
        )
    return value


def _require_finite_float(
    value: object,
    *,
    field: str,
    location: str,
) -> float:
    fval = _finite_real(value)
    if fval is None:
        raise _admit_validation_error(
            f"{field} must be a finite number",
            location=location,
            expected="finite number",
            actual=repr(value),
        )
    return fval


def _require_nonempty_str(value: object, *, field: str, location: str) -> str:
    if not isinstance(value, str) or not value:
        raise _admit_validation_error(
            f"{field} must be a non-empty string",
            location=location,
            expected="non-empty string",
            actual=repr(value),
        )
    return value


def _validate_probability_field(
    value: object,
    *,
    field: str,
    location: str,
    lower_bound: float = 0.0,
    lower_inclusive: bool = True,
    upper_bound: float = 1.0,
) -> float:
    fval = _finite_real(value)
    lower_ok = fval is not None and (fval >= lower_bound if lower_inclusive else fval > lower_bound)
    if fval is None or not lower_ok or fval > upper_bound:
        if lower_inclusive:
            range_desc = f"{lower_bound} <= {field} <= {upper_bound}"
        else:
            range_desc = f"{lower_bound} < {field} <= {upper_bound}"
        raise _admit_validation_error(
            f"{field} must satisfy {range_desc}",
            location=location,
            expected=range_desc,
            actual=repr(value),
        )
    return fval


def _validate_profile_fields(profile: object, *, location: str) -> ProfileFingerprint:
    if not isinstance(profile, ProfileFingerprint):
        raise _admit_validation_error(
            f"Profile must be ProfileFingerprint, got {type(profile).__name__}",
            location=location,
            expected="ProfileFingerprint",
            actual=type(profile).__name__,
        )
    if not _is_sha256_digest(profile.profile_hash):
        raise _admit_validation_error(
            f"Invalid profile_hash {profile.profile_hash!r}",
            location=f"{location}.profile_hash",
            expected="^sha256:[0-9a-f]{64}$",
            actual=repr(profile.profile_hash),
        )
    _require_nonempty_str(profile.machine, field="profile.machine", location=f"{location}.machine")
    _require_safe_int(
        profile.d,
        field="profile.d",
        location=f"{location}.d",
        min_value=3,
    )
    _require_nonempty_str(profile.ctrl_fw, field="profile.ctrl_fw", location=f"{location}.ctrl_fw")
    _require_nonempty_str(profile.dec_fw, field="profile.dec_fw", location=f"{location}.dec_fw")
    _validate_probability_field(
        profile.p_phys,
        field="profile.p_phys",
        location=f"{location}.p_phys",
        lower_bound=0.0,
        lower_inclusive=False,
    )
    _require_safe_int(
        profile.tau_se_ns,
        field="profile.tau_se_ns",
        location=f"{location}.tau_se_ns",
        min_value=1,
    )
    _require_safe_int(
        profile.t_io_ns,
        field="profile.t_io_ns",
        location=f"{location}.t_io_ns",
        min_value=0,
    )
    _require_safe_int(
        profile.t_dec0_ns,
        field="profile.t_dec0_ns",
        location=f"{location}.t_dec0_ns",
        min_value=0,
    )
    _require_safe_int(
        profile.D_hw_max_cyc,
        field="profile.D_hw_max_cyc",
        location=f"{location}.D_hw_max_cyc",
        min_value=1,
    )
    lambda_fault = _require_finite_float(
        profile.lambda_fault_per_cyc,
        field="profile.lambda_fault_per_cyc",
        location=f"{location}.lambda_fault_per_cyc",
    )
    if lambda_fault < 0.0:
        raise _admit_validation_error(
            "profile.lambda_fault_per_cyc must be finite and >= 0",
            location=f"{location}.lambda_fault_per_cyc",
            expected="finite >= 0",
            actual=repr(profile.lambda_fault_per_cyc),
        )
    _require_safe_int(
        profile.n_detect_cyc,
        field="profile.n_detect_cyc",
        location=f"{location}.n_detect_cyc",
        min_value=0,
    )
    _require_safe_int(
        profile.t_solve_wc_ns,
        field="profile.t_solve_wc_ns",
        location=f"{location}.t_solve_wc_ns",
        min_value=0,
    )

    barrier_obj: object = profile.barrier_set
    if not isinstance(barrier_obj, tuple) or len(barrier_obj) == 0:
        raise _admit_validation_error(
            "profile.barrier_set must be a non-empty tuple of unique strings",
            location=f"{location}.barrier_set",
            expected="non-empty tuple[str, ...]",
            actual=repr(barrier_obj),
        )
    seen_barriers: set[str] = set()
    for idx, barrier in enumerate(barrier_obj):
        if not isinstance(barrier, str) or not barrier:
            raise _admit_validation_error(
                "profile.barrier_set entries must be non-empty strings",
                location=f"{location}.barrier_set[{idx}]",
                expected="non-empty string",
                actual=repr(barrier),
            )
        if barrier in seen_barriers:
            raise _admit_validation_error(
                f"Duplicate barrier_set entry {barrier!r}",
                location=f"{location}.barrier_set[{idx}]",
                expected="unique strings",
                actual=repr(barrier),
            )
        seen_barriers.add(barrier)

    table_obj: object = profile.t_dec_table
    if not isinstance(table_obj, tuple) or len(table_obj) == 0:
        raise _admit_validation_error(
            "profile.t_dec_table must be a non-empty tuple of CleanDecodeRow",
            location=f"{location}.t_dec_table",
            expected="non-empty tuple[CleanDecodeRow, ...]",
            actual=repr(table_obj),
        )
    for idx, row in enumerate(table_obj):
        row_loc = f"{location}.t_dec_table[{idx}]"
        if not isinstance(row, CleanDecodeRow):
            raise _admit_validation_error(
                "profile.t_dec_table rows must be CleanDecodeRow",
                location=row_loc,
                expected="CleanDecodeRow",
                actual=type(row).__name__,
            )
        _require_safe_int(
            row.d_clean,
            field="t_dec_table.d_clean",
            location=f"{row_loc}.d_clean",
            min_value=3,
        )
        _require_safe_int(
            row.w_cut_clean,
            field="t_dec_table.w_cut_clean",
            location=f"{row_loc}.w_cut_clean",
            min_value=1,
        )
        _require_safe_int(
            row.t_dec_ns,
            field="t_dec_table.t_dec_ns",
            location=f"{row_loc}.t_dec_ns",
            min_value=0,
        )
    return profile


def _validate_template_entries(
    entries: object,
    *,
    location: str,
) -> tuple[TemplateEntry, ...]:
    entries_obj: object = entries
    if not isinstance(entries_obj, tuple) or len(entries_obj) == 0:
        raise _admit_validation_error(
            "template_lut must be a non-empty tuple of TemplateEntry",
            location=location,
            expected="non-empty tuple[TemplateEntry, ...]",
            actual=repr(entries_obj),
        )
    for idx, entry in enumerate(entries_obj):
        entry_loc = f"{location}[{idx}]"
        if not isinstance(entry, TemplateEntry):
            raise _admit_validation_error(
                "template_lut entries must be TemplateEntry",
                location=entry_loc,
                expected="TemplateEntry",
                actual=type(entry).__name__,
            )
        _require_safe_int(
            entry.id,
            field="template.id",
            location=f"{entry_loc}.id",
            min_value=0,
        )
        _require_nonempty_str(
            entry.kind,
            field="template.kind",
            location=f"{entry_loc}.kind",
        )
        _require_safe_int(
            entry.d_eff,
            field="template.d_eff",
            location=f"{entry_loc}.d_eff",
            min_value=3,
        )
        _require_safe_int(
            entry.w_cut,
            field="template.w_cut",
            location=f"{entry_loc}.w_cut",
            min_value=1,
        )
        _validate_probability_field(
            entry.p_cyc,
            field="template.p_cyc",
            location=f"{entry_loc}.p_cyc",
            lower_bound=0.0,
            lower_inclusive=False,
        )
        _validate_probability_field(
            entry.d_eps_drop,
            field="template.d_eps_drop",
            location=f"{entry_loc}.d_eps_drop",
            lower_bound=0.0,
            lower_inclusive=True,
        )
        _require_safe_int(
            entry.t_dec_ns,
            field="template.t_dec_ns",
            location=f"{entry_loc}.t_dec_ns",
            min_value=0,
        )
    return entries_obj


def _required_d_buf_cyc(profile: ProfileFingerprint, entries: tuple[TemplateEntry, ...]) -> int:
    return max(
        (profile.t_io_ns + profile.t_dec0_ns + entry.t_dec_ns + profile.tau_se_ns - 1)
        // profile.tau_se_ns
        for entry in entries
    )


def _validate_required_d_buf_domain(
    profile: ProfileFingerprint,
    entries: tuple[TemplateEntry, ...],
    *,
    location: str,
) -> int:
    required = _required_d_buf_cyc(profile, entries)
    if required < 1 or required > _MAX_SAFE_INT:
        raise _admit_validation_error(
            "Required D_buf_cyc must be within [1, 9007199254740991]",
            location=location,
            expected=f"1 <= D_buf_cyc <= {_MAX_SAFE_INT}",
            actual=str(required),
        )
    return required


def _utf8_sort_key(value: str) -> bytes:
    return value.encode("utf-8")


def _profile_to_canonical_dict(profile: ProfileFingerprint) -> dict[str, JsonValue]:
    sorted_barriers = sorted(profile.barrier_set, key=_utf8_sort_key)
    barriers: list[JsonValue] = list(sorted_barriers)
    table_rows: list[JsonValue] = [
        [row.d_clean, row.w_cut_clean, row.t_dec_ns]
        for row in sorted(profile.t_dec_table, key=lambda row: row.d_clean)
    ]
    return {
        "profile_hash": profile.profile_hash,
        "machine": profile.machine,
        "d": profile.d,
        "ctrl_fw": profile.ctrl_fw,
        "dec_fw": profile.dec_fw,
        "p_phys": profile.p_phys,
        "tau_se_ns": profile.tau_se_ns,
        "t_io_ns": profile.t_io_ns,
        "t_dec0_ns": profile.t_dec0_ns,
        "D_hw_max_cyc": profile.D_hw_max_cyc,
        "lambda_fault_per_cyc": profile.lambda_fault_per_cyc,
        "n_detect_cyc": profile.n_detect_cyc,
        "t_solve_wc_ns": profile.t_solve_wc_ns,
        "barrier_set": barriers,
        "t_dec_table": table_rows,
    }


def _template_to_canonical_dict(entry: TemplateEntry) -> dict[str, JsonValue]:
    return {
        "id": entry.id,
        "kind": entry.kind,
        "d_eff": entry.d_eff,
        "w_cut": entry.w_cut,
        "p_cyc": entry.p_cyc,
        "d_eps_drop": entry.d_eps_drop,
        "t_dec_ns": entry.t_dec_ns,
    }


@dataclass(frozen=True, slots=True)
class EnvelopeSynthResult:
    """Typed result contract for Pass 1 (`ltc-envelope-synth`)."""

    required_d_buf_cyc: int | None
    resid_tmpl_id: int | None
    p_cyc_resid: float | None
    diagnostics: tuple[Diagnostic, ...]

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0


@dataclass(frozen=True, slots=True)
class QsinkScheduleResult:
    """Typed result contract for Pass 2 (`ltc-qsink-schedule`)."""

    scheduled_module: MlirModule | None
    moved_ops: int
    max_sink_distance_cyc: int
    diagnostics: tuple[Diagnostic, ...]

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0


@dataclass(frozen=True, slots=True)
class StallModelValidation:
    """Structural validation result for a declared stall model."""

    mode: StallMode
    plugin_id: str
    diagnostics: tuple[Diagnostic, ...]

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0


@dataclass(frozen=True, slots=True)
class StallEvaluationResult:
    """Pure-scalar deterministic/stochastic stall evaluation result.

    Correlated-queue plugin handlers must explicitly set ``soundness_certified=True``
    and return a finite ``pr_any_timeout`` upper bound in ``[0, 1]``.
    """

    mode: StallMode
    k_merges: int
    wait_hazard_det: float | None
    pr_any_timeout: float | None
    t_expire_cyc: int | None
    diagnostics: tuple[Diagnostic, ...]
    soundness_certified: bool = False

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0


@dataclass(frozen=True, slots=True)
class HazardVerifyResult:
    """Typed contract boundary for Pass 3 (`ltc-hazard-verify`, M4b).

    Note: ``stamped_module`` carries updated ``admitted`` metrics and ``eps_suffix``
    attributes, while retaining the prior ``admitted.witness_hash`` until
    ``assemble_and_stamp_artifacts()`` signs the final witness bundle.
    """

    H_max_cyc: int | None
    spec_cap_cyc: int | None
    T_prog_cyc: int | None
    eps_wc: float | None
    eps_slack: float | None
    program_eps_suffix_entry: float | None
    diagnostics: tuple[Diagnostic, ...]
    k_merges: int | None = None
    required_pool: int | None = None
    max_merge_end_cyc: int | None = None
    D_buf_cyc: int | None = None
    M_max: int | None = None
    eps_event: float | None = None
    eps_fault_events: float | None = None
    eps_tail_overflow: float | None = None
    stamped_module: MlirModule | None = None

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    """Single hardware profile and defect-template LUT entry in host ``profile_catalog[d]``."""

    profile: ProfileFingerprint
    template_lut: tuple[TemplateEntry, ...]
    template_lut_sym: str


def _validate_catalog_entry(entry: object, *, location: str) -> CatalogEntry:
    if not isinstance(entry, CatalogEntry):
        raise _admit_validation_error(
            f"Profile catalog entry must be CatalogEntry, got {type(entry).__name__}",
            location=location,
            expected="CatalogEntry",
            actual=type(entry).__name__,
        )
    prof_obj: object = entry.profile
    if not isinstance(prof_obj, ProfileFingerprint):
        raise _admit_validation_error(
            f"Catalog entry profile must be ProfileFingerprint, got {type(prof_obj).__name__}",
            location=f"{location}.profile",
            expected="ProfileFingerprint",
            actual=type(prof_obj).__name__,
        )
    _validate_profile_fields(entry.profile, location=f"{location}.profile")
    if not _is_valid_lut_sym(entry.template_lut_sym):
        raise _admit_validation_error(
            f"Invalid template_lut_sym {entry.template_lut_sym!r} in catalog entry",
            location=f"{location}.template_lut_sym",
            expected="^[A-Za-z_][A-Za-z0-9_.$]*$",
            actual=repr(entry.template_lut_sym),
        )
    template_lut = _validate_template_entries(
        entry.template_lut,
        location=f"{location}.template_lut",
    )
    _validate_required_d_buf_domain(
        entry.profile,
        template_lut,
        location=f"{location}.template_lut",
    )
    return entry


@dataclass(frozen=True, slots=True)
class ProfileCatalog:
    """Validated host-side distance-indexed hardware profile and template-LUT catalog."""

    entries_by_d: Mapping[int, CatalogEntry]

    def __post_init__(self) -> None:
        raw_map: object = self.entries_by_d
        if not isinstance(raw_map, Mapping):
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "ADMIT",
                "ProfileCatalog.entries_by_d must be a mapping",
                location="profile_catalog",
            )
        if not raw_map:
            raise LtcError.create(
                ErrorCode.ADMIT_PROFILE_CATALOG_MISSING,
                "ADMIT",
                "Profile catalog must not be empty",
                location="profile_catalog",
                expected="non-empty catalog",
                actual="empty",
            )
        validated: dict[int, CatalogEntry] = {}
        seen_hashes: dict[str, int] = {}
        for key, raw_entry in raw_map.items():
            if not _is_safe_int(key, min_value=3):
                raise _admit_validation_error(
                    f"Catalog key {key!r} must be a safe integer >= 3",
                    location="profile_catalog",
                    expected="int in [3, 9007199254740991]",
                    actual=repr(key),
                )
            entry = _validate_catalog_entry(raw_entry, location=f"profile_catalog[{key}]")
            if key != entry.profile.d:
                raise LtcError.create(
                    ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
                    "ADMIT",
                    f"Catalog key d={key} conflicts with entry.profile.d={entry.profile.d}",
                    location=f"profile_catalog[{key}]",
                    expected=str(key),
                    actual=str(entry.profile.d),
                )
            if entry.profile.d in validated:
                raise LtcError.create(
                    ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
                    "ADMIT",
                    f"Duplicate profile.d={entry.profile.d} in host-side profile catalog",
                    location=f"profile_catalog[{entry.profile.d}]",
                    actual=str(entry.profile.d),
                )
            prev_d = seen_hashes.get(entry.profile.profile_hash)
            if prev_d is not None:
                raise LtcError.create(
                    ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
                    "ADMIT",
                    (
                        f"Duplicate profile_hash {entry.profile.profile_hash!r} in profile catalog "
                        f"(d={prev_d} and d={entry.profile.d})"
                    ),
                    location=f"profile_catalog[{entry.profile.d}].profile_hash",
                    actual=entry.profile.profile_hash,
                )
            seen_hashes[entry.profile.profile_hash] = entry.profile.d
            validated[entry.profile.d] = entry
        ordered = {d: validated[d] for d in sorted(validated)}
        object.__setattr__(self, "entries_by_d", MappingProxyType(ordered))

    def __contains__(self, d: object) -> bool:
        return isinstance(d, int) and not isinstance(d, bool) and d in self.entries_by_d

    def __getitem__(self, d: int) -> CatalogEntry:
        return self.entries_by_d[d]

    def __len__(self) -> int:
        return len(self.entries_by_d)

    def get(self, d: int) -> CatalogEntry | None:
        return self.entries_by_d.get(d)


def build_profile_catalog(
    catalog: ProfileCatalog | Mapping[int, CatalogEntry] | Sequence[CatalogEntry],
) -> ProfileCatalog:
    """Construct and validate a ``ProfileCatalog`` from a mapping or sequence."""
    raw_catalog: object = catalog
    if isinstance(raw_catalog, ProfileCatalog):
        return raw_catalog
    if isinstance(raw_catalog, Mapping):
        return ProfileCatalog(entries_by_d=raw_catalog)
    if isinstance(raw_catalog, Sequence) and not isinstance(raw_catalog, (str, bytes, bytearray)):
        seq_catalog = list(raw_catalog)
        if not seq_catalog:
            raise LtcError.create(
                ErrorCode.ADMIT_PROFILE_CATALOG_MISSING,
                "ADMIT",
                "Profile catalog must not be empty",
                location="profile_catalog",
                expected="non-empty catalog",
                actual="empty",
            )
        by_d: dict[int, CatalogEntry] = {}
        seen_hashes: dict[str, int] = {}
        for idx, raw_entry in enumerate(seq_catalog):
            entry = _validate_catalog_entry(raw_entry, location=f"profile_catalog[{idx}]")
            if entry.profile.d in by_d:
                raise LtcError.create(
                    ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
                    "ADMIT",
                    f"Duplicate profile.d={entry.profile.d} in host-side profile catalog",
                    location=f"profile_catalog[{idx}].profile.d",
                    actual=str(entry.profile.d),
                )
            prev_d = seen_hashes.get(entry.profile.profile_hash)
            if prev_d is not None:
                raise LtcError.create(
                    ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
                    "ADMIT",
                    (
                        f"Duplicate profile_hash {entry.profile.profile_hash!r} in profile catalog "
                        f"(d={prev_d} and d={entry.profile.d})"
                    ),
                    location=f"profile_catalog[{idx}].profile.profile_hash",
                    actual=entry.profile.profile_hash,
                )
            seen_hashes[entry.profile.profile_hash] = entry.profile.d
            by_d[entry.profile.d] = entry
        return ProfileCatalog(entries_by_d=by_d)
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "ADMIT",
        f"Unsupported catalog container type {type(catalog).__name__}",
        location="profile_catalog",
        expected="ProfileCatalog | Mapping[int, CatalogEntry] | Sequence[CatalogEntry]",
        actual=type(catalog).__name__,
    )


def compute_profile_catalog_hash(catalog: ProfileCatalog) -> str:
    """Compute canonical ``inputs.profile_catalog_hash`` via RFC 8785 JCS + SHA-256."""
    preimage: dict[str, JsonValue] = {
        str(d): {
            "profile": _profile_to_canonical_dict(entry.profile),
            "template_lut": [
                _template_to_canonical_dict(t)
                for t in sorted(entry.template_lut, key=lambda t: t.id)
            ],
            "template_lut_sym": entry.template_lut_sym,
        }
        for d, entry in sorted(catalog.entries_by_d.items())
    }
    return sha256_jcs(preimage)


@dataclass(frozen=True, slots=True)
class CandidateTraceEntry:
    """Single `(d, pool)` candidate record in `witness.candidates_trace`."""

    d: int
    pool: int
    stage: Literal["catalog", "envelope", "qsink", "hazard", "stall"]
    status: Literal["ADMIT_CANDIDATE", "REJECT"]
    D_buf_cyc: int | None = None
    eps_wc: float | None = None
    eps_slack: float | None = None
    wait_hazard_det: float | None = None
    pr_any_timeout: float | None = None
    reason: str | None = None

    def to_dict(self) -> dict[str, JsonValue]:
        out: dict[str, JsonValue] = {
            "d": self.d,
            "pool": self.pool,
            "stage": self.stage,
            "status": self.status,
        }
        if self.D_buf_cyc is not None:
            out["D_buf_cyc"] = self.D_buf_cyc
        if self.eps_wc is not None:
            out["eps_wc"] = self.eps_wc
        if self.eps_slack is not None:
            out["eps_slack"] = self.eps_slack
        if self.wait_hazard_det is not None:
            out["wait_hazard_det"] = self.wait_hazard_det
        if self.pr_any_timeout is not None:
            out["pr_any_timeout"] = self.pr_any_timeout
        if self.reason is not None:
            out["reason"] = self.reason
        return out


@dataclass(frozen=True, slots=True)
class AdmissionGateResult:
    """Typed result contract for the unified admission gate (`run_admission_gate`)."""

    verdict: Literal["ADMIT", "REJECT"]
    artifact_scope: ArtifactScope
    witness: Mapping[str, JsonValue]
    stamped_bundle: StampedArtifactBundle | None
    selected_d: int | None
    selected_pool: int | None
    selected_objective_value: float | None
    candidates_trace: tuple[CandidateTraceEntry, ...]
    diagnostics: tuple[Diagnostic, ...]

    @property
    def passed(self) -> bool:
        return self.verdict == "ADMIT"
