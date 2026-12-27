from __future__ import annotations

import json
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import ProfileFingerprint, TemplateEntry
from qt_ltc.sim.simulator import (
    _build_planned_ops,
    _normalize_stress_events,
    _validate_seam_configuration,
    simulate,
)
from qt_ltc.sim.types import (
    CultivationModel,
    ScheduledStressEvent,
    SimConfig,
    SimEvent,
    VerdictLateEvent,
    VerdictOntimeEvent,
)
from qt_ltc.verifier.engine import validate_sim_audit_log_schema, verify_artifacts

type TailDistribution = Literal["pareto", "lognormal"]

_META_KEYS = frozenset(
    {
        "dataset_name",
        "provenance",
        "code_distance",
        "num_rounds",
        "num_detectors",
        "detector_rounds",
        "source_doi",
    }
)
_LATENCY_KEYS = frozenset(
    {
        "p_tail",
        "tail_dist",
        "tail_scale_ns",
        "tail_alpha",
        "tail_sigma",
        "weight_slope",
        "w_nominal",
        "warmup_shots",
        "warmup_scale_ns",
    }
)
_ALLOWED_TAIL_DISTS = frozenset({"pareto", "lognormal"})


def _require_plain_int(value: object, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a plain integer, got {type(value).__name__}")
    if value < -MAX_SAFE_INT or value > MAX_SAFE_INT:
        raise ValueError(f"{name} must lie within I-JSON integer bounds, got {value}")
    return value


def _require_finite_number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite numeric value, got {type(value).__name__}")
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} overflows IEEE-754 binary64 float") from exc
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return fval


def _require_non_empty_str(value: object, *, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True, slots=True)
class ZenodoDatasetMeta:
    dataset_name: str
    provenance: str
    code_distance: int
    num_rounds: int
    num_detectors: int
    detector_rounds: tuple[int, ...] | None = None
    source_doi: str | None = None

    def __post_init__(self) -> None:
        _require_non_empty_str(self.dataset_name, name="dataset_name")
        _require_non_empty_str(self.provenance, name="provenance")
        d = _require_plain_int(self.code_distance, name="code_distance")
        if d < 3:
            raise ValueError(f"code_distance must be >= 3, got {d}")
        r = _require_plain_int(self.num_rounds, name="num_rounds")
        if r < 1:
            raise ValueError(f"num_rounds must be >= 1, got {r}")
        ndet = _require_plain_int(self.num_detectors, name="num_detectors")
        if ndet < 1:
            raise ValueError(f"num_detectors must be >= 1, got {ndet}")
        if self.detector_rounds is not None:
            if not isinstance(self.detector_rounds, tuple):
                raise ValueError("detector_rounds must be a tuple of ints or None")
            if len(self.detector_rounds) != ndet:
                raise ValueError(
                    f"detector_rounds length ({len(self.detector_rounds)}) "
                    f"must match num_detectors ({ndet})"
                )
            for idx, r_idx in enumerate(self.detector_rounds):
                rv = _require_plain_int(r_idx, name=f"detector_rounds[{idx}]")
                if rv < 0 or rv >= r:
                    raise ValueError(f"detector_rounds[{idx}]={rv} out of range [0, {r})")
        elif ndet % r != 0:
            raise ValueError(
                f"num_detectors ({ndet}) must be divisible by num_rounds ({r}) "
                "when detector_rounds mapping is omitted"
            )
        if self.source_doi is not None:
            _require_non_empty_str(self.source_doi, name="source_doi")


@dataclass(frozen=True, slots=True)
class SyndromeShot:
    shot_index: int
    round_weights: tuple[int, ...]

    def __post_init__(self) -> None:
        idx = _require_plain_int(self.shot_index, name="shot_index")
        if idx < 0:
            raise ValueError(f"shot_index must be >= 0, got {idx}")
        if not isinstance(self.round_weights, tuple) or not self.round_weights:
            raise ValueError("round_weights must be a non-empty tuple of non-negative ints")
        for r_idx, w in enumerate(self.round_weights):
            wv = _require_plain_int(w, name=f"round_weights[{r_idx}]")
            if wv < 0:
                raise ValueError(f"round_weights[{r_idx}] must be >= 0, got {wv}")


@dataclass(frozen=True, slots=True)
class HeavyTailLatencyModel:
    p_tail: float
    tail_dist: TailDistribution
    tail_scale_ns: float
    tail_alpha: float | None = None
    tail_sigma: float | None = None
    weight_slope: float = 0.0
    w_nominal: int = 0
    warmup_shots: int = 0
    warmup_scale_ns: float = 0.0

    def __post_init__(self) -> None:
        p = _require_finite_number(self.p_tail, name="p_tail")
        if p < 0.0 or p > 1.0:
            raise ValueError(f"p_tail must be in [0.0, 1.0], got {p}")
        if self.tail_dist not in _ALLOWED_TAIL_DISTS:
            raise ValueError(
                f"tail_dist must be one of {sorted(_ALLOWED_TAIL_DISTS)}, got {self.tail_dist!r}"
            )
        scale = _require_finite_number(self.tail_scale_ns, name="tail_scale_ns")
        if p > 0.0 and scale <= 0.0:
            raise ValueError(f"tail_scale_ns must be > 0.0 when p_tail > 0, got {scale}")
        if scale < 0.0:
            raise ValueError(f"tail_scale_ns must be >= 0.0, got {scale}")
        if self.tail_dist == "pareto":
            if self.tail_alpha is None:
                raise ValueError("tail_alpha is required when tail_dist == 'pareto'")
            alpha = _require_finite_number(self.tail_alpha, name="tail_alpha")
            if alpha <= 0.0:
                raise ValueError(f"tail_alpha must be > 0.0, got {alpha}")
        else:
            if self.tail_sigma is None:
                raise ValueError("tail_sigma is required when tail_dist == 'lognormal'")
            sigma = _require_finite_number(self.tail_sigma, name="tail_sigma")
            if sigma <= 0.0:
                raise ValueError(f"tail_sigma must be > 0.0, got {sigma}")
        slope = _require_finite_number(self.weight_slope, name="weight_slope")
        if slope < 0.0:
            raise ValueError(f"weight_slope must be >= 0.0, got {slope}")
        w_nom = _require_plain_int(self.w_nominal, name="w_nominal")
        if w_nom < 0:
            raise ValueError(f"w_nominal must be >= 0, got {w_nom}")
        warmup_n = _require_plain_int(self.warmup_shots, name="warmup_shots")
        if warmup_n < 0:
            raise ValueError(f"warmup_shots must be >= 0, got {warmup_n}")
        warmup_ns = _require_finite_number(self.warmup_scale_ns, name="warmup_scale_ns")
        if warmup_ns < 0.0:
            raise ValueError(f"warmup_scale_ns must be >= 0.0, got {warmup_ns}")

    def t_base_ns(
        self,
        t_io_ns: int | float,
        t_dec0_ns: int | float,
        t_dec_ns: int | float,
        w: int,
        *,
        shot_index: int | None = None,
    ) -> float:
        io_val = _require_finite_number(t_io_ns, name="t_io_ns")
        dec0_val = _require_finite_number(t_dec0_ns, name="t_dec0_ns")
        dec_val = _require_finite_number(t_dec_ns, name="t_dec_ns")
        if io_val < 0.0 or dec0_val < 0.0 or dec_val < 0.0:
            raise ValueError("t_io_ns, t_dec0_ns, and t_dec_ns must be >= 0")
        w_val = _require_plain_int(w, name="w")
        if w_val < 0:
            raise ValueError(f"w must be >= 0, got {w_val}")
        if shot_index is not None:
            s_idx = _require_plain_int(shot_index, name="shot_index")
            if s_idx < 0:
                raise ValueError(f"shot_index must be >= 0, got {s_idx}")
            warmup = self.warmup_scale_ns if s_idx < self.warmup_shots else 0.0
        else:
            warmup = 0.0
        excess_w = max(0, w_val - self.w_nominal)
        total = (
            float(io_val)
            + float(dec0_val)
            + float(dec_val) * (1.0 + float(self.weight_slope) * float(excess_w))
            + float(warmup)
        )
        if not math.isfinite(total):
            raise ValueError(
                f"Computed t_base_ns overflows IEEE-754 binary64 float (w={w_val}, weight_slope={self.weight_slope})"
            )
        return total

    def _resolve_times(
        self,
        delta: int | Sequence[int] | None,
        *,
        t_io_ns: int | float | None,
        t_dec0_ns: int | float | None,
        t_dec_ns: int | float | None,
        profile: ProfileFingerprint | None,
        template_lut: Sequence[TemplateEntry] | None,
        resid_tmpl_id: int,
    ) -> tuple[float, float, float]:
        if profile is not None or template_lut is not None:
            if profile is None or template_lut is None:
                raise ValueError("profile and template_lut must both be provided together")
            if not template_lut:
                raise ValueError("template_lut must not be empty")
            delta_size = 0 if delta is None else (delta if isinstance(delta, int) else len(delta))
            if delta_size < 0:
                raise ValueError(f"delta size must be >= 0, got {delta_size}")
            if delta_size == 0:
                chosen = next((t for t in template_lut if t.id == resid_tmpl_id), None)
                if chosen is None:
                    chosen = next((t for t in template_lut if t.id == 0), template_lut[0])
            else:
                non_clean = [t for t in template_lut if t.id != 0]
                pool = non_clean if non_clean else list(template_lut)
                chosen = max(pool, key=lambda entry: (entry.t_dec_ns, entry.id))
            return float(profile.t_io_ns), float(profile.t_dec0_ns), float(chosen.t_dec_ns)
        if t_io_ns is None or t_dec0_ns is None or t_dec_ns is None:
            raise ValueError(
                "Provide either (t_io_ns, t_dec0_ns, t_dec_ns) or (profile, template_lut)"
            )
        return (
            _require_finite_number(t_io_ns, name="t_io_ns"),
            _require_finite_number(t_dec0_ns, name="t_dec0_ns"),
            _require_finite_number(t_dec_ns, name="t_dec_ns"),
        )

    def survival_prob(
        self,
        t_ns: float,
        delta: int | Sequence[int] | None = None,
        w: int = 0,
        *,
        t_io_ns: int | float | None = None,
        t_dec0_ns: int | float | None = None,
        t_dec_ns: int | float | None = None,
        profile: ProfileFingerprint | None = None,
        template_lut: Sequence[TemplateEntry] | None = None,
        resid_tmpl_id: int = 0,
        shot_index: int | None = None,
    ) -> float:
        """Exact closed-form survival function S(t | delta, w) = P(T > t_ns | delta, w)."""
        t_val = _require_finite_number(t_ns, name="t_ns")
        io_val, dec0_val, dec_val = self._resolve_times(
            delta,
            t_io_ns=t_io_ns,
            t_dec0_ns=t_dec0_ns,
            t_dec_ns=t_dec_ns,
            profile=profile,
            template_lut=template_lut,
            resid_tmpl_id=resid_tmpl_id,
        )
        base = self.t_base_ns(io_val, dec0_val, dec_val, w, shot_index=shot_index)
        if t_val < base:
            return 1.0
        if self.p_tail == 0.0:
            return 0.0
        if t_val == base:
            return float(self.p_tail)
        excess = t_val - base
        if self.tail_dist == "pareto":
            assert self.tail_alpha is not None
            sf_tail = math.exp(-float(self.tail_alpha) * math.log1p(excess / self.tail_scale_ns))
        else:
            assert self.tail_sigma is not None
            z = math.log(excess / self.tail_scale_ns) / (float(self.tail_sigma) * math.sqrt(2.0))
            sf_tail = 0.5 * math.erfc(z)
        prob = float(self.p_tail) * sf_tail
        return min(1.0, max(0.0, prob))

    def sample_latency_ns(
        self,
        rng: random.Random,
        *,
        t_io_ns: int | float,
        t_dec0_ns: int | float,
        t_dec_ns: int | float,
        w: int,
        shot_index: int | None = None,
    ) -> float:
        base = self.t_base_ns(t_io_ns, t_dec0_ns, t_dec_ns, w, shot_index=shot_index)
        if self.p_tail == 0.0 or rng.random() >= self.p_tail:
            return base
        if self.tail_dist == "pareto":
            assert self.tail_alpha is not None
            u = max(1e-15, 1.0 - rng.random())
            try:
                tail_ns = float(self.tail_scale_ns) * (u ** (-1.0 / float(self.tail_alpha)) - 1.0)
            except OverflowError:
                tail_ns = 1e18
            total = base + tail_ns
            return total if math.isfinite(total) else base + 1e18
        assert self.tail_sigma is not None
        u1 = max(1e-15, 1.0 - rng.random())
        u2 = rng.random()
        z = math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
        try:
            tail_ns = float(self.tail_scale_ns) * math.exp(float(self.tail_sigma) * z)
        except OverflowError:
            tail_ns = 1e18
        total = base + tail_ns
        return total if math.isfinite(total) else base + 1e18

    @classmethod
    def from_dict(cls, raw: Mapping[str, object]) -> HeavyTailLatencyModel:
        if not isinstance(raw, Mapping):
            raise ValueError("Latency model JSON must be an object")
        unknown = sorted(set(raw.keys()) - _LATENCY_KEYS)
        if unknown:
            raise ValueError(f"Unknown key(s) in latency model: {unknown!r}")
        for req in ("p_tail", "tail_dist", "tail_scale_ns"):
            if req not in raw:
                raise ValueError(f"Missing required field {req!r} in latency model")
        tail_dist_raw = raw["tail_dist"]
        if not isinstance(tail_dist_raw, str) or tail_dist_raw not in _ALLOWED_TAIL_DISTS:
            raise ValueError(f"Invalid tail_dist {tail_dist_raw!r}")
        tail_dist = cast(TailDistribution, tail_dist_raw)
        tail_alpha = (
            _require_finite_number(raw["tail_alpha"], name="tail_alpha")
            if raw.get("tail_alpha") is not None
            else None
        )
        tail_sigma = (
            _require_finite_number(raw["tail_sigma"], name="tail_sigma")
            if raw.get("tail_sigma") is not None
            else None
        )
        return cls(
            p_tail=_require_finite_number(raw["p_tail"], name="p_tail"),
            tail_dist=tail_dist,
            tail_scale_ns=_require_finite_number(raw["tail_scale_ns"], name="tail_scale_ns"),
            tail_alpha=tail_alpha,
            tail_sigma=tail_sigma,
            weight_slope=_require_finite_number(raw.get("weight_slope", 0.0), name="weight_slope"),
            w_nominal=_require_plain_int(raw.get("w_nominal", 0), name="w_nominal"),
            warmup_shots=_require_plain_int(raw.get("warmup_shots", 0), name="warmup_shots"),
            warmup_scale_ns=_require_finite_number(
                raw.get("warmup_scale_ns", 0.0), name="warmup_scale_ns"
            ),
        )


@dataclass(frozen=True, slots=True)
class ReplaySummary:
    dataset_name: str
    provenance: str
    shots_replayed: int
    shots_passed: int
    shots_aborted: int
    shots_invariant_violation: int
    tier_incident_totals: dict[str, int]
    latency_summary_ns: dict[str, float | int]
    audit_logs: tuple[Mapping[str, JsonValue], ...]

    def to_dict(self) -> dict[str, JsonValue]:
        return {
            "replay_version": "1.0",
            "dataset_name": self.dataset_name,
            "provenance": self.provenance,
            "shots_replayed": self.shots_replayed,
            "shots_passed": self.shots_passed,
            "shots_aborted": self.shots_aborted,
            "shots_invariant_violation": self.shots_invariant_violation,
            "tier_incident_totals": cast(dict[str, JsonValue], dict(self.tier_incident_totals)),
            "latency_summary_ns": cast(dict[str, JsonValue], dict(self.latency_summary_ns)),
            "audit_logs": [dict(item) for item in self.audit_logs],
        }


def load_latency_model(path: Path | str) -> HeavyTailLatencyModel:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Latency model in {p} must be a JSON object")
    return HeavyTailLatencyModel.from_dict(raw)


def load_zenodo_meta(source: Path | str | Mapping[str, object]) -> ZenodoDatasetMeta:
    if isinstance(source, Mapping):
        raw: Mapping[str, object] = source
    else:
        p = Path(source)
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"Dataset metadata in {p} must be a JSON object")
        raw = loaded
    unknown = sorted(set(raw.keys()) - _META_KEYS)
    if unknown:
        raise ValueError(f"Unknown field(s) in Zenodo dataset metadata: {unknown!r}")
    for req in ("dataset_name", "provenance", "code_distance", "num_rounds", "num_detectors"):
        if req not in raw:
            raise ValueError(f"Missing required metadata field {req!r}")
    det_rounds_raw = raw.get("detector_rounds")
    det_rounds: tuple[int, ...] | None = None
    if det_rounds_raw is not None:
        if not isinstance(det_rounds_raw, (list, tuple)):
            raise ValueError("detector_rounds must be a JSON array of integers or null")
        det_rounds = tuple(
            _require_plain_int(item, name=f"detector_rounds[{idx}]")
            for idx, item in enumerate(det_rounds_raw)
        )
    source_doi_raw = raw.get("source_doi")
    source_doi = (
        _require_non_empty_str(source_doi_raw, name="source_doi")
        if source_doi_raw is not None
        else None
    )
    return ZenodoDatasetMeta(
        dataset_name=_require_non_empty_str(raw["dataset_name"], name="dataset_name"),
        provenance=_require_non_empty_str(raw["provenance"], name="provenance"),
        code_distance=_require_plain_int(raw["code_distance"], name="code_distance"),
        num_rounds=_require_plain_int(raw["num_rounds"], name="num_rounds"),
        num_detectors=_require_plain_int(raw["num_detectors"], name="num_detectors"),
        detector_rounds=det_rounds,
        source_doi=source_doi,
    )


def load_b8_shots(
    b8_path: Path | str,
    meta: ZenodoDatasetMeta,
    *,
    shot_offset: int = 0,
    max_shots: int | None = None,
) -> tuple[SyndromeShot, ...]:
    offset = _require_plain_int(shot_offset, name="shot_offset")
    if offset < 0:
        raise ValueError(f"shot_offset must be >= 0, got {offset}")
    if max_shots is not None:
        limit = _require_plain_int(max_shots, name="max_shots")
        if limit < 1:
            raise ValueError(f"max_shots must be >= 1, got {limit}")
    else:
        limit = None

    raw = Path(b8_path).read_bytes()
    if not raw:
        raise ValueError(f".b8 dataset file {b8_path} is empty")
    bytes_per_shot = (meta.num_detectors + 7) // 8
    if len(raw) % bytes_per_shot != 0:
        raise ValueError(
            f"Truncated or misaligned .b8 file {b8_path}: "
            f"{len(raw)} bytes is not divisible by bytes_per_shot={bytes_per_shot}"
        )
    total_shots = len(raw) // bytes_per_shot
    if offset >= total_shots:
        raise ValueError(
            f"shot_offset ({offset}) >= total available shots ({total_shots}) in {b8_path}"
        )
    end_shot = total_shots if limit is None else min(total_shots, offset + limit)

    num_rounds = meta.num_rounds
    num_detectors = meta.num_detectors
    if meta.detector_rounds is not None:
        det_to_round = meta.detector_rounds
    else:
        per_round = num_detectors // num_rounds
        det_to_round = tuple(idx // per_round for idx in range(num_detectors))

    shots: list[SyndromeShot] = []
    for s_idx in range(offset, end_shot):
        start_byte = s_idx * bytes_per_shot
        shot_slice = raw[start_byte : start_byte + bytes_per_shot]
        weights = [0] * num_rounds
        for det_idx in range(num_detectors):
            if (shot_slice[det_idx >> 3] >> (det_idx & 7)) & 1:
                weights[det_to_round[det_idx]] += 1
        shots.append(SyndromeShot(shot_index=s_idx, round_weights=tuple(weights)))
    return tuple(shots)


def load_json_weight_shots(
    path: Path | str,
    *,
    shot_offset: int = 0,
    max_shots: int | None = None,
) -> tuple[ZenodoDatasetMeta, tuple[SyndromeShot, ...]]:
    offset = _require_plain_int(shot_offset, name="shot_offset")
    if offset < 0:
        raise ValueError(f"shot_offset must be >= 0, got {offset}")
    if max_shots is not None:
        limit = _require_plain_int(max_shots, name="max_shots")
        if limit < 1:
            raise ValueError(f"max_shots must be >= 1, got {limit}")
    else:
        limit = None

    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError(f"Weight trace file {p} is empty")

    all_shots: list[SyndromeShot] = []
    meta: ZenodoDatasetMeta | None = None

    try:
        parsed_whole = json.loads(text)
    except json.JSONDecodeError:
        parsed_whole = None

    if isinstance(parsed_whole, dict) and "shots" in parsed_whole:
        raw_shots = parsed_whole["shots"]
        if not isinstance(raw_shots, list) or not raw_shots:
            raise ValueError(f"Weight trace JSON {p} must contain a non-empty 'shots' list")
        num_rounds = _require_plain_int(parsed_whole.get("num_rounds", -1), name="num_rounds")
        raw_det = parsed_whole.get("num_detectors", num_rounds)
        meta = ZenodoDatasetMeta(
            dataset_name=_require_non_empty_str(
                parsed_whole.get("dataset_name", ""), name="dataset_name"
            ),
            provenance=_require_non_empty_str(
                parsed_whole.get("provenance", ""), name="provenance"
            ),
            code_distance=_require_plain_int(
                parsed_whole.get("code_distance", -1), name="code_distance"
            ),
            num_rounds=num_rounds,
            num_detectors=_require_plain_int(raw_det, name="num_detectors"),
            source_doi=(
                _require_non_empty_str(parsed_whole["source_doi"], name="source_doi")
                if parsed_whole.get("source_doi") is not None
                else None
            ),
        )
        for s_idx, item in enumerate(raw_shots):
            if not isinstance(item, list) or len(item) != num_rounds:
                raise ValueError(f"Shot {s_idx} in {p} must have length num_rounds={num_rounds}")
            weights = tuple(
                _require_plain_int(w, name=f"shots[{s_idx}][{r_idx}]")
                for r_idx, w in enumerate(item)
            )
            all_shots.append(SyndromeShot(shot_index=s_idx, round_weights=weights))
    else:
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            raise ValueError(f"Weight trace JSONL file {p} contains no records")
        expected_rounds: int | None = None
        dataset_name = p.stem or "jsonl_weights"
        provenance = "synthetic_zenodo_schema_sample"
        code_distance = 3
        source_doi: str | None = None
        shot_counter = 0
        for line_no, line in enumerate(lines, start=1):
            rec = json.loads(line)
            if not isinstance(rec, dict):
                raise ValueError(f"JSONL line {line_no} in {p} must be a JSON object")
            if rec.get("type") == "meta" or ("shots" not in rec and "weights" not in rec):
                meta_payload = {k: v for k, v in rec.items() if k != "type"}
                if "num_rounds" in meta_payload and "num_detectors" not in meta_payload:
                    meta_payload["num_detectors"] = meta_payload["num_rounds"]
                meta = load_zenodo_meta(meta_payload)
                expected_rounds = meta.num_rounds
                continue
            if "dataset_name" in rec and line_no == 1:
                dataset_name = _require_non_empty_str(rec["dataset_name"], name="dataset_name")
            if "provenance" in rec and line_no == 1:
                provenance = _require_non_empty_str(rec["provenance"], name="provenance")
            if "code_distance" in rec and line_no == 1:
                code_distance = _require_plain_int(rec["code_distance"], name="code_distance")
            if "source_doi" in rec and rec["source_doi"] is not None and line_no == 1:
                source_doi = _require_non_empty_str(rec["source_doi"], name="source_doi")
            raw_w = rec.get("weights")
            if not isinstance(raw_w, list) or not raw_w:
                raise ValueError(f"JSONL line {line_no} in {p} must have non-empty 'weights' list")
            if expected_rounds is None:
                expected_rounds = len(raw_w)
            elif len(raw_w) != expected_rounds:
                raise ValueError(
                    f"JSONL line {line_no} in {p} has {len(raw_w)} rounds, expected {expected_rounds}"
                )
            shot_idx = (
                _require_plain_int(rec["shot_index"], name=f"line[{line_no}].shot_index")
                if "shot_index" in rec
                else shot_counter
            )
            shot_counter += 1
            weights = tuple(
                _require_plain_int(w, name=f"line[{line_no}].weights[{r_idx}]")
                for r_idx, w in enumerate(raw_w)
            )
            all_shots.append(SyndromeShot(shot_index=shot_idx, round_weights=weights))
        if not all_shots:
            raise ValueError(f"Weight trace JSONL file {p} contains zero shots")
        if meta is None:
            assert expected_rounds is not None
            meta = ZenodoDatasetMeta(
                dataset_name=dataset_name,
                provenance=provenance,
                code_distance=code_distance,
                num_rounds=expected_rounds,
                num_detectors=expected_rounds,
                source_doi=source_doi,
            )

    if offset >= len(all_shots):
        raise ValueError(
            f"shot_offset ({offset}) >= total available shots ({len(all_shots)}) in {p}"
        )
    end_shot = len(all_shots) if limit is None else min(len(all_shots), offset + limit)
    return meta, tuple(all_shots[offset:end_shot])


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


def _latency_summary(samples: Sequence[float]) -> dict[str, float | int]:
    if not samples:
        return {"count": 0, "min": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    ordered = sorted(samples)
    return {
        "count": len(ordered),
        "min": float(ordered[0]),
        "p50": _percentile(ordered, 0.50),
        "p95": _percentile(ordered, 0.95),
        "p99": _percentile(ordered, 0.99),
        "max": float(ordered[-1]),
    }


def _extract_admitted_witness(witness_text: str) -> Mapping[str, object]:
    try:
        raw = json.loads(witness_text)
    except json.JSONDecodeError as exc:
        raise LtcError.create(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            "WITNESS_SCHEMA",
            f"Invalid witness JSON in replay input: {exc}",
        ) from exc
    if not isinstance(raw, dict):
        raise LtcError.create(
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            "WITNESS_SCHEMA",
            "Witness JSON top-level value must be an object",
        )
    if raw.get("verdict") != "ADMIT":
        raise LtcError.create(
            ErrorCode.WITNESS_POSTCONDITION_FAILED,
            "ADMISSION_WITNESS",
            f"Replay requires an ADMIT witness bundle, got verdict={raw.get('verdict')!r}",
            expected="ADMIT",
            actual=repr(raw.get("verdict")),
        )
    return cast(Mapping[str, object], raw)


def replay_zenodo_slice(
    mlir_text: str,
    witness_text: str,
    shots: Sequence[SyndromeShot],
    latency_model: HeavyTailLatencyModel,
    *,
    dataset_name: str = "inline",
    provenance: str = "synthetic_zenodo_schema_sample",
    qir_text: str | None = None,
    config: SimConfig | None = None,
    seed: int = 0,
    max_cycles: int | None = None,
    cultivation_model: CultivationModel | None = None,
    base_stress_events: Sequence[ScheduledStressEvent | tuple[int, SimEvent]] = (),
) -> ReplaySummary:
    """Replay syndrome weight shots through qt_ltc.sim under a heavy-tail latency model."""
    if cultivation_model is not None and not isinstance(cultivation_model, CultivationModel):
        raise TypeError("cultivation_model must be a CultivationModel or None")
    _require_non_empty_str(dataset_name, name="dataset_name")
    _require_non_empty_str(provenance, name="provenance")
    seed_val = _require_plain_int(seed, name="seed")
    if max_cycles is not None:
        mc_val = _require_plain_int(max_cycles, name="max_cycles")
        if mc_val < 0:
            raise ValueError(f"max_cycles must be >= 0, got {mc_val}")
        if cultivation_model is not None and mc_val > MAX_SAFE_INT:
            raise ValueError(
                f"max_cycles must be in [0, {MAX_SAFE_INT}] when cultivation_model is active"
            )
    if not shots:
        raise ValueError("shots sequence must be non-empty")

    _extract_admitted_witness(witness_text)
    verification = verify_artifacts(mlir_text, witness_text=witness_text, qir_text=qir_text)
    if not verification.passed:
        first = verification.diagnostics[0]
        raise LtcError(first, extra_diagnostics=verification.diagnostics[1:])

    module = parse_mlir(mlir_text)
    _validate_seam_configuration(module)
    resid_tmpl = next(
        (entry for entry in module.template_lut if entry.id == module.resid_tmpl_id),
        None,
    )
    if resid_tmpl is None:
        raise LtcError.create(
            ErrorCode.V2_UNKNOWN_RESID_TMPL,
            "V2",
            f"Unknown residual template id {module.resid_tmpl_id} in MLIR module",
        )

    sim_cfg = config if config is not None else SimConfig(seed=seed_val)
    tau_se_ns = float(module.profile.tau_se_ns)
    d_buf_cyc = module.admitted.D_buf_cyc
    planned_ops = _build_planned_ops(module, sim_cfg, max_cycles=max_cycles)
    planned_horizon = sum(op.latency_cyc for op in planned_ops)
    component_ids = tuple(sorted({op.component_id for op in planned_ops} or {0}))
    planned_component_set = frozenset(component_ids)
    # All components initialize on resid_tmpl at entry (identical initial d_eps_drop/p_cyc),
    # so the initial conservative tie-break resolves deterministically to the lowest component_id
    # while runtime max(p_cyc) cycle ownership and DEGRADED propagation remain global in _SimRuntime.
    replay_owner_cid = min(component_ids)
    normalized_base = _normalize_stress_events(base_stress_events)
    for base_item in normalized_base:
        comp_obj: object = getattr(base_item.event, "component_id", None)
        if comp_obj is None:
            continue
        if isinstance(comp_obj, bool) or not isinstance(comp_obj, int):
            raise ValueError(
                f"base_stress_events component_id must be a plain integer, got {comp_obj!r}"
            )
        if comp_obj not in planned_component_set:
            raise ValueError(
                f"base_stress_events targets undeclared component_id={comp_obj}; "
                f"admitted planned components={sorted(planned_component_set)}"
            )

    shots_passed = 0
    shots_aborted = 0
    shots_invariant_violation = 0
    tier_totals = {"tier1": 0, "tier2": 0, "tier3": 0, "tier4": 0}
    all_latencies_ns: list[float] = []
    audit_logs: list[Mapping[str, JsonValue]] = []

    for shot in shots:
        shot_seed = (seed_val ^ ((shot.shot_index + 1) * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
        rng = random.Random(shot_seed)
        round_events: list[ScheduledStressEvent | tuple[int, SimEvent]] = list(normalized_base)
        for cycle_idx, weight in enumerate(shot.round_weights):
            t_total_ns = latency_model.sample_latency_ns(
                rng,
                t_io_ns=module.profile.t_io_ns,
                t_dec0_ns=module.profile.t_dec0_ns,
                t_dec_ns=resid_tmpl.t_dec_ns,
                w=weight,
                shot_index=shot.shot_index,
            )
            if not math.isfinite(t_total_ns):
                raise ValueError(
                    f"Sampled latency for shot {shot.shot_index} cycle {cycle_idx} is non-finite"
                )
            all_latencies_ns.append(t_total_ns)
            lat_cycles = math.ceil(t_total_ns / tau_se_ns)
            if lat_cycles > d_buf_cyc or weight > resid_tmpl.w_cut:
                round_events.append(
                    (
                        cycle_idx,
                        VerdictLateEvent(
                            cycle=cycle_idx,
                            component_id=replay_owner_cid,
                            delta=(),
                            w=weight,
                        ),
                    )
                )
            elif cycle_idx >= planned_horizon:
                round_events.append(
                    (
                        cycle_idx,
                        VerdictOntimeEvent(
                            cycle=cycle_idx,
                            component_id=replay_owner_cid,
                            delta=(),
                            w=weight,
                        ),
                    )
                )

        sim_result = simulate(
            mlir_text,
            witness_text,
            qir_text=qir_text,
            config=sim_cfg,
            stress_events=round_events,
            max_cycles=max_cycles,
            cultivation_model=cultivation_model,
            shot_index=shot.shot_index,
            _replay_min_cycles=len(shot.round_weights),
        )
        audit = sim_result.to_audit_log()
        schema_diag: Diagnostic | None = validate_sim_audit_log_schema(audit)
        if schema_diag is not None:
            raise LtcError(schema_diag)
        audit_logs.append(audit)

        summary_obj = cast(Mapping[str, int], audit["summary"])
        tier_totals["tier1"] += int(summary_obj["tier1_incidents"])
        tier_totals["tier2"] += int(summary_obj["tier2_incidents"])
        tier_totals["tier3"] += int(summary_obj["tier3_incidents"])
        tier_totals["tier4"] += int(summary_obj["tier4_incidents"])

        if sim_result.verdict == "PASS":
            shots_passed += 1
        elif sim_result.verdict == "ABORTED":
            shots_aborted += 1
        else:
            shots_invariant_violation += 1

    return ReplaySummary(
        dataset_name=dataset_name,
        provenance=provenance,
        shots_replayed=len(shots),
        shots_passed=shots_passed,
        shots_aborted=shots_aborted,
        shots_invariant_violation=shots_invariant_violation,
        tier_incident_totals=tier_totals,
        latency_summary_ns=_latency_summary(all_latencies_ns),
        audit_logs=tuple(audit_logs),
    )
