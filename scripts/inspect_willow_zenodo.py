#!/usr/bin/env python3
"""Read-only inspector for Google Willow Zenodo .stim and .b8 files.

Checks detector-to-round mapping, .b8 byte alignment, trailing padding bits,
per-round syndrome-weight distributions, and compatibility with qt-ltc's
ZenodoDatasetMeta / load_b8_shots contract. Never writes any files to disk.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, slots=True)
class StimInspection:
    num_qubits: int
    num_measurements: int
    num_detectors: int
    num_observables: int
    coord_dims: tuple[int, ...]
    axis_ranges: dict[int, tuple[float, float, int]]
    time_coord_index: int
    raw_time_values: tuple[float, ...]
    num_rounds: int
    detector_rounds: tuple[int, ...]
    detectors_per_round: tuple[int, ...]
    uniform_rounds: bool


@dataclass(frozen=True, slots=True)
class B8Inspection:
    file_size_bytes: int
    bytes_per_shot: int
    size_divisible: bool
    total_shots_in_file: int
    inspected_shots: int
    shot_offset: int
    nonzero_padding_bits: int
    mean_detection_fraction: float
    shot_weight_quantiles: dict[str, int]
    round_weight_quantiles: dict[str, int]
    per_round_mean_weight: tuple[float, ...]
    per_round_max_weight: tuple[int, ...]
    top_burst_shots: tuple[tuple[int, int, int], ...]  # (shot_idx, total_w, max_round_w)


def _nearest_rank_quantiles(values: list[int]) -> dict[str, int]:
    if not values:
        return {"min": 0, "p50": 0, "p95": 0, "p99": 0, "max": 0}
    ordered = sorted(values)
    n = len(ordered)

    def _q(p: float) -> int:
        idx = min(n - 1, max(0, math.ceil(p * n) - 1))
        return ordered[idx]

    return {
        "min": ordered[0],
        "p50": _q(0.50),
        "p95": _q(0.95),
        "p99": _q(0.99),
        "max": ordered[-1],
    }


def inspect_stim(stim_path: Path, time_coord_index: int) -> StimInspection:
    if time_coord_index < 0:
        raise ValueError(f"time_coord_index must be >= 0, got {time_coord_index}")

    try:
        import stim
    except ImportError as exc:
        raise RuntimeError(
            "The 'stim' package is required to inspect .stim files "
            "(run with your qt-ltc venv or pass --num-detectors without --stim)."
        ) from exc

    circuit = stim.Circuit.from_file(str(stim_path))
    num_detectors = int(circuit.num_detectors)
    if num_detectors <= 0:
        raise ValueError(f"Circuit has no detectors: num_detectors={num_detectors}")

    coords_map = circuit.get_detector_coordinates()
    dims_set: set[int] = set()
    axis_values: dict[int, list[float]] = {}
    time_vals_per_det: list[float] = []

    for det_idx in range(num_detectors):
        coords = coords_map.get(det_idx, [])
        dims_set.add(len(coords))
        for axis, val in enumerate(coords):
            axis_values.setdefault(axis, []).append(float(val))
        if time_coord_index >= len(coords):
            raise ValueError(
                f"Detector {det_idx} has only {len(coords)} coordinates {coords!r}; "
                f"cannot read --time-coord-index {time_coord_index}."
            )
        t_val = float(coords[time_coord_index])
        if not math.isfinite(t_val):
            raise ValueError(f"Detector {det_idx} has non-finite time coordinate {t_val!r}")
        time_vals_per_det.append(t_val)

    raw_time_values = tuple(sorted(set(time_vals_per_det)))
    time_to_round = {t: r for r, t in enumerate(raw_time_values)}
    detector_rounds = tuple(time_to_round[t] for t in time_vals_per_det)

    round_counts = Counter(detector_rounds)
    num_rounds = len(raw_time_values)
    detectors_per_round = tuple(round_counts[r] for r in range(num_rounds))
    uniform_rounds = len(set(detectors_per_round)) == 1

    axis_ranges = {
        axis: (min(vals), max(vals), len(set(vals))) for axis, vals in sorted(axis_values.items())
    }

    return StimInspection(
        num_qubits=int(circuit.num_qubits),
        num_measurements=int(circuit.num_measurements),
        num_detectors=num_detectors,
        num_observables=int(circuit.num_observables),
        coord_dims=tuple(sorted(dims_set)),
        axis_ranges=axis_ranges,
        time_coord_index=time_coord_index,
        raw_time_values=raw_time_values,
        num_rounds=num_rounds,
        detector_rounds=detector_rounds,
        detectors_per_round=detectors_per_round,
        uniform_rounds=uniform_rounds,
    )


def inspect_b8(
    b8_path: Path,
    num_detectors: int,
    num_rounds: int,
    detector_rounds: tuple[int, ...] | None,
    shot_offset: int,
    max_shots: int,
) -> B8Inspection:
    if num_detectors <= 0:
        raise ValueError(f"num_detectors must be positive, got {num_detectors}")
    if num_rounds <= 0:
        raise ValueError(f"num_rounds must be positive, got {num_rounds}")
    if shot_offset < 0:
        raise ValueError(f"shot_offset must be >= 0, got {shot_offset}")
    if max_shots < 0:
        raise ValueError(f"max_shots must be >= 0 (0 means all shots), got {max_shots}")

    if detector_rounds is None:
        if num_detectors % num_rounds != 0:
            raise ValueError(
                f"num_detectors ({num_detectors}) is not divisible by num_rounds ({num_rounds}) "
                "and no detector_rounds mapping was provided."
            )
        dets_per_round = num_detectors // num_rounds
        effective_rounds = tuple(i // dets_per_round for i in range(num_detectors))
    else:
        if len(detector_rounds) != num_detectors:
            raise ValueError(
                f"detector_rounds length ({len(detector_rounds)}) != num_detectors ({num_detectors})"
            )
        effective_rounds = detector_rounds

    file_size = b8_path.stat().st_size
    bytes_per_shot = (num_detectors + 7) // 8
    size_divisible = file_size > 0 and (file_size % bytes_per_shot == 0)
    total_shots = file_size // bytes_per_shot if bytes_per_shot > 0 else 0

    if not size_divisible:
        return B8Inspection(
            file_size_bytes=file_size,
            bytes_per_shot=bytes_per_shot,
            size_divisible=False,
            total_shots_in_file=total_shots,
            inspected_shots=0,
            shot_offset=shot_offset,
            nonzero_padding_bits=0,
            mean_detection_fraction=0.0,
            shot_weight_quantiles=_nearest_rank_quantiles([]),
            round_weight_quantiles=_nearest_rank_quantiles([]),
            per_round_mean_weight=tuple(0.0 for _ in range(num_rounds)),
            per_round_max_weight=tuple(0 for _ in range(num_rounds)),
            top_burst_shots=(),
        )

    if shot_offset >= total_shots:
        raise ValueError(f"shot_offset ({shot_offset}) >= total_shots_in_file ({total_shots})")

    available = total_shots - shot_offset
    shots_to_read = available if max_shots == 0 else min(available, max_shots)

    nonzero_padding_bits = 0
    total_events = 0
    shot_weights: list[int] = []
    all_round_weights: list[int] = []
    per_round_sum = [0] * num_rounds
    per_round_max = [0] * num_rounds
    burst_candidates: list[tuple[int, int, int]] = []

    with b8_path.open("rb") as fh:
        fh.seek(shot_offset * bytes_per_shot)
        for rel_idx in range(shots_to_read):
            raw = fh.read(bytes_per_shot)
            if len(raw) != bytes_per_shot:
                raise RuntimeError("Unexpected short read while streaming .b8 file")

            round_w = [0] * num_rounds
            shot_w = 0

            # LSB-first bit unpacking matching Stim's b8 format and qt_ltc.sim.zenodo_replay
            for byte_idx, byte_val in enumerate(raw):
                while byte_val:
                    lsb = byte_val & -byte_val
                    bit_offset = lsb.bit_length() - 1
                    det_idx = (byte_idx << 3) + bit_offset
                    if det_idx >= num_detectors:
                        nonzero_padding_bits += 1
                    else:
                        r = effective_rounds[det_idx]
                        round_w[r] += 1
                        shot_w += 1
                    byte_val ^= lsb

            total_events += shot_w
            shot_weights.append(shot_w)
            all_round_weights.extend(round_w)
            max_r_w = 0
            for r, w in enumerate(round_w):
                per_round_sum[r] += w
                if w > per_round_max[r]:
                    per_round_max[r] = w
                if w > max_r_w:
                    max_r_w = w
            burst_candidates.append((shot_offset + rel_idx, shot_w, max_r_w))

    burst_candidates.sort(key=lambda item: (item[2], item[1], -item[0]), reverse=True)
    denom = shots_to_read * num_detectors
    mean_det_frac = (total_events / denom) if denom > 0 else 0.0

    return B8Inspection(
        file_size_bytes=file_size,
        bytes_per_shot=bytes_per_shot,
        size_divisible=True,
        total_shots_in_file=total_shots,
        inspected_shots=shots_to_read,
        shot_offset=shot_offset,
        nonzero_padding_bits=nonzero_padding_bits,
        mean_detection_fraction=mean_det_frac,
        shot_weight_quantiles=_nearest_rank_quantiles(shot_weights),
        round_weight_quantiles=_nearest_rank_quantiles(all_round_weights),
        per_round_mean_weight=tuple(s / shots_to_read for s in per_round_sum),
        per_round_max_weight=tuple(per_round_max),
        top_burst_shots=tuple(burst_candidates[:5]),
    )


def inspect_obs_b8(
    obs_path: Path,
    num_observables: int,
    shot_offset: int,
    max_shots: int,
) -> tuple[int, int, float]:
    bytes_per_shot = (num_observables + 7) // 8
    file_size = obs_path.stat().st_size
    if bytes_per_shot == 0 or file_size == 0 or file_size % bytes_per_shot != 0:
        raise ValueError(
            f"obs_flips .b8 size ({file_size}) is not divisible by bytes_per_shot ({bytes_per_shot})"
        )
    total_shots = file_size // bytes_per_shot
    available = max(0, total_shots - shot_offset)
    shots_to_read = available if max_shots == 0 else min(available, max_shots)

    flipped_shots = 0
    mask = (1 << num_observables) - 1
    with obs_path.open("rb") as fh:
        fh.seek(shot_offset * bytes_per_shot)
        for _ in range(shots_to_read):
            raw = fh.read(bytes_per_shot)
            val = int.from_bytes(raw, "little") & mask
            if val != 0:
                flipped_shots += 1

    rate = (flipped_shots / shots_to_read) if shots_to_read > 0 else 0.0
    return total_shots, flipped_shots, rate


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only inspector for Google Willow Zenodo .stim and .b8 files "
            "(checks qt-ltc ZenodoDatasetMeta compatibility)."
        )
    )
    parser.add_argument("--stim", type=Path, help="Path to .stim circuit file")
    parser.add_argument("--b8", type=Path, help="Path to detection_events.b8 file")
    parser.add_argument(
        "--obs-b8",
        type=Path,
        help="Optional path to obs_flips_actual.b8 file",
    )
    parser.add_argument(
        "--time-coord-index",
        type=int,
        default=2,
        help="Detector coordinate axis representing round/time (default: 2 for (x, y, t))",
    )
    parser.add_argument(
        "--num-detectors",
        type=int,
        help="Override/manual detector count (only needed if --stim is omitted)",
    )
    parser.add_argument(
        "--num-rounds",
        type=int,
        help="Override/manual round count (only needed if --stim is omitted)",
    )
    parser.add_argument(
        "--shot-offset",
        type=int,
        default=0,
        help="First shot index to inspect in .b8 (default: 0)",
    )
    parser.add_argument(
        "--max-shots",
        type=int,
        default=1000,
        help="Maximum shots to stream from .b8; 0 reads all shots (default: 1000)",
    )
    parser.add_argument(
        "--emit-meta-json",
        action="store_true",
        help="Print a qt-ltc ZenodoDatasetMeta JSON preview to stdout (read-only)",
    )
    parser.add_argument("--dataset-name", default="willow_zenodo_slice")
    parser.add_argument("--code-distance", type=int, default=5)
    parser.add_argument("--source-doi", default="10.5281/zenodo.13273331")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.stim is None and args.b8 is None:
        print("Error: supply at least --stim or --b8.", file=sys.stderr)
        return 2

    stim_info: StimInspection | None = None
    if args.stim is not None:
        if not args.stim.is_file():
            print(f"Error: .stim file not found: {args.stim}", file=sys.stderr)
            return 2
        stim_info = inspect_stim(args.stim, args.time_coord_index)

    num_detectors = stim_info.num_detectors if stim_info is not None else args.num_detectors
    num_rounds = stim_info.num_rounds if stim_info is not None else args.num_rounds
    detector_rounds = stim_info.detector_rounds if stim_info is not None else None

    b8_info: B8Inspection | None = None
    if args.b8 is not None:
        if not args.b8.is_file():
            print(f"Error: .b8 file not found: {args.b8}", file=sys.stderr)
            return 2
        if num_detectors is None or num_rounds is None:
            print(
                "Error: --b8 requires either --stim or both --num-detectors and --num-rounds.",
                file=sys.stderr,
            )
            return 2
        b8_info = inspect_b8(
            args.b8,
            num_detectors=num_detectors,
            num_rounds=num_rounds,
            detector_rounds=detector_rounds,
            shot_offset=args.shot_offset,
            max_shots=args.max_shots,
        )

    if args.emit_meta_json:
        if num_detectors is None or num_rounds is None:
            print(
                "Error: cannot build meta preview without detector/round counts.", file=sys.stderr
            )
            return 2
        meta_preview: dict[str, Any] = {
            "dataset_name": args.dataset_name,
            "provenance": "google_willow_zenodo_real_hardware",
            "code_distance": args.code_distance,
            "num_rounds": num_rounds,
            "num_detectors": num_detectors,
            "source_doi": args.source_doi,
        }
        if detector_rounds is not None:
            meta_preview["detector_rounds"] = list(detector_rounds)
        print(json.dumps(meta_preview, indent=2))
        return 0

    if stim_info is not None:
        print("=== STIM CIRCUIT INSPECTION ===")
        print(f"File:                {args.stim}")
        print(f"Qubits:              {stim_info.num_qubits}")
        print(f"Measurements:        {stim_info.num_measurements}")
        print(f"Detectors:           {stim_info.num_detectors}")
        print(f"Observables:         {stim_info.num_observables}")
        print(f"Coord dimensions:    {stim_info.coord_dims}")
        for axis, (lo, hi, uniq) in stim_info.axis_ranges.items():
            tag = "  <-- selected time axis" if axis == stim_info.time_coord_index else ""
            print(f"  Axis {axis}:            min={lo:g}, max={hi:g}, unique={uniq}{tag}")
        print(f"Derived rounds:      {stim_info.num_rounds}")
        print(f"Detectors / round:   {stim_info.detectors_per_round}")
        print(
            f"Uniform round split: {stim_info.uniform_rounds} "
            f"(num_detectors % num_rounds == {stim_info.num_detectors % stim_info.num_rounds})"
        )
        if not stim_info.uniform_rounds or (stim_info.num_detectors % stim_info.num_rounds != 0):
            print(
                "qt-ltc note:         Boundary rounds differ from bulk rounds -> "
                "explicit 'detector_rounds' MUST be included in .meta.json."
            )
        else:
            print(
                "qt-ltc note:         Even detector count per round -> "
                "explicit 'detector_rounds' is still recommended to lock round ordering."
            )
        print()

    if b8_info is not None:
        print("=== B8 DETECTION-EVENTS INSPECTION ===")
        print(f"File:                {args.b8}")
        print(f"File size (bytes):   {b8_info.file_size_bytes:,}")
        print(f"Bytes per shot:      {b8_info.bytes_per_shot}")
        print(f"Exact divisibility:  {b8_info.size_divisible}")
        if not b8_info.size_divisible:
            rem = b8_info.file_size_bytes % b8_info.bytes_per_shot
            print(
                f"qt-ltc COMPAT FAIL:  file_size % bytes_per_shot == {rem} "
                "(zenodo_replay.load_b8_shots will fail closed)."
            )
            return 1
        print(f"Total shots in file: {b8_info.total_shots_in_file:,}")
        print(
            f"Inspected range:     [{b8_info.shot_offset}, "
            f"{b8_info.shot_offset + b8_info.inspected_shots}) "
            f"({b8_info.inspected_shots:,} shots)"
        )
        print(f"Non-zero pad bits:   {b8_info.nonzero_padding_bits}")
        print(f"Mean det fire rate:  {b8_info.mean_detection_fraction:.5f}")
        print(f"Shot total weight:   {b8_info.shot_weight_quantiles}")
        print(f"Round weight dist:   {b8_info.round_weight_quantiles}")
        rounded_means = [round(m, 2) for m in b8_info.per_round_mean_weight]
        print(f"Per-round mean w:    {rounded_means}")
        print(f"Per-round max w:     {list(b8_info.per_round_max_weight)}")
        print("Top 5 burst shots (shot_idx, total_w, max_round_w):")
        for shot_idx, total_w, max_rw in b8_info.top_burst_shots:
            print(f"  shot {shot_idx}: total_w={total_w}, max_round_w={max_rw}")
        print()

    if args.obs_b8 is not None:
        if not args.obs_b8.is_file():
            print(f"Error: obs .b8 file not found: {args.obs_b8}", file=sys.stderr)
            return 2
        n_obs = stim_info.num_observables if stim_info is not None else 1
        tot_obs, flips, rate = inspect_obs_b8(args.obs_b8, n_obs, args.shot_offset, args.max_shots)
        print("=== OBSERVABLE FLIPS (.b8) ===")
        print(f"File:                {args.obs_b8}")
        print(f"Total shots in file: {tot_obs:,}")
        print(f"Flipped shots:       {flips:,} ({rate:.4%})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
