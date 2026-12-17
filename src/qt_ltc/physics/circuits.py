from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import stim

from qt_ltc.core.errors import ErrorCode, LtcError

StabilizerBasis = Literal["X", "Z"]
TemplateKind = Literal["clean", "bulk_1_data", "edge_1_data", "corner_1_data"]

_X_STEP_OFFSETS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_Z_STEP_OFFSETS: tuple[tuple[int, int], ...] = ((-1, -1), (1, -1), (-1, 1), (1, 1))


@dataclass(frozen=True, slots=True)
class SI1000NoiseParams:
    """Explicit SI1000-style circuit-level noise parameters anchored to p_phys."""

    p_phys: float
    after_clifford_depolarization: float
    before_round_data_depolarization: float
    before_measure_flip_probability: float
    after_reset_flip_probability: float

    @classmethod
    def from_p_phys(cls, p_phys: float) -> SI1000NoiseParams:
        if p_phys < 0.0 or p_phys > 1.0:
            raise LtcError.create(
                ErrorCode.V2_INVALID_P_CYC,
                "PHYSICS_NOISE",
                f"p_phys must satisfy 0.0 <= p_phys <= 1.0, got {p_phys}",
                actual=str(p_phys),
            )
        return cls(
            p_phys=p_phys,
            after_clifford_depolarization=p_phys,
            before_round_data_depolarization=p_phys,
            before_measure_flip_probability=p_phys,
            after_reset_flip_probability=p_phys,
        )


@dataclass(frozen=True, slots=True)
class StabilizerSpec:
    """Single stabilizer plaquette with fixed 4-step CX schedule."""

    key: str
    ancilla: int
    coord: tuple[float, float]
    basis: StabilizerBasis
    step_qubits: tuple[int | None, int | None, int | None, int | None]

    @property
    def active_data(self) -> tuple[int, ...]:
        return tuple(q for q in self.step_qubits if q is not None)


@dataclass(frozen=True, slots=True)
class BellMergeGroup:
    """Two-ancilla cat-state measurement measuring X_a * X_b without disturbing Z_int."""

    key: str
    primary_ancilla: int
    helper_ancilla: int
    coord: tuple[float, float]
    helper_coord: tuple[float, float]
    basis: StabilizerBasis
    primary_steps: tuple[int | None, int | None, int | None, int | None]
    helper_steps: tuple[int | None, int | None, int | None, int | None]

    @property
    def merged_data(self) -> tuple[int, ...]:
        p_set = {q for q in self.primary_steps if q is not None}
        h_set = {q for q in self.helper_steps if q is not None}
        return tuple(sorted(p_set ^ h_set))


@dataclass(frozen=True, slots=True)
class GaugePair:
    """Pair of same-basis weight-3 stabilizers merged via Auger alternating-gauge rounds."""

    basis: StabilizerBasis
    first: StabilizerSpec
    second: StabilizerSpec
    mid_coord: tuple[float, float]

    @property
    def merged_data(self) -> tuple[int, ...]:
        return tuple(sorted(set(self.first.active_data) ^ set(self.second.active_data)))


@dataclass(frozen=True, slots=True)
class RotatedPatchSpec:
    """Deterministic rotated surface-code Z-memory lattice specification."""

    distance: int
    data_qubits: dict[tuple[int, int], int]
    qubit_coords: dict[int, tuple[float, float]]
    steady_stabilizers: tuple[StabilizerSpec, ...]
    gauge_z_pair: GaugePair | None
    gauge_x_pair: GaugePair | None
    bell_merge_groups: tuple[BellMergeGroup, ...]
    logical_z_qubits: tuple[int, ...]


def build_clean_patch_spec(distance: int) -> RotatedPatchSpec:
    """Build deterministic rotated surface-code lattice coordinates and stabilizers."""
    if distance < 3 or distance % 2 == 0:
        raise LtcError.create(
            ErrorCode.V2_DEFF_BELOW_FLOOR,
            "PHYSICS_LATTICE",
            f"Rotated surface code distance must be an odd integer >= 3, got {distance}",
            actual=str(distance),
        )

    data_qubits: dict[tuple[int, int], int] = {}
    qubit_coords: dict[int, tuple[float, float]] = {}
    next_id = 0

    for r in range(distance):
        for c in range(distance):
            data_qubits[(r, c)] = next_id
            qubit_coords[next_id] = (float(2 * c + 1), float(2 * r + 1))
            next_id += 1

    stabilizers: list[StabilizerSpec] = []

    def add_plaquette(
        key: str,
        center_r2: int,
        center_c2: int,
        basis: StabilizerBasis,
    ) -> None:
        nonlocal next_id
        anc = next_id
        next_id += 1
        coord = (float(center_c2), float(center_r2))
        qubit_coords[anc] = coord
        offsets = _X_STEP_OFFSETS if basis == "X" else _Z_STEP_OFFSETS
        steps: list[int | None] = []
        for dr, dc in offsets:
            rr = (center_r2 + dr - 1) // 2
            cc = (center_c2 + dc - 1) // 2
            steps.append(data_qubits.get((rr, cc)))
        stabilizers.append(
            StabilizerSpec(
                key=key,
                ancilla=anc,
                coord=coord,
                basis=basis,
                step_qubits=(steps[0], steps[1], steps[2], steps[3]),
            )
        )

    # Interior plaquettes centered at even (2*(c+1), 2*(r+1))
    for r in range(distance - 1):
        for c in range(distance - 1):
            basis: StabilizerBasis = "X" if (r + c) % 2 == 0 else "Z"
            add_plaquette(f"int_{basis}_{r}_{c}", 2 * (r + 1), 2 * (c + 1), basis)

    # Top X boundary (center_r2 = 0, c odd -> center_c2 = 2*(c+1))
    for c in range(1, distance - 1, 2):
        add_plaquette(f"top_X_{c}", 0, 2 * (c + 1), "X")

    # Bottom X boundary (center_r2 = 2*distance, c even -> center_c2 = 2*(c+1))
    for c in range(0, distance - 1, 2):
        add_plaquette(f"bot_X_{c}", 2 * distance, 2 * (c + 1), "X")

    # Left Z boundary (center_c2 = 0, r even -> center_r2 = 2*(r+1))
    for r in range(0, distance - 1, 2):
        add_plaquette(f"left_Z_{r}", 2 * (r + 1), 0, "Z")

    # Right Z boundary (center_c2 = 2*distance, r odd -> center_r2 = 2*(r+1))
    for r in range(1, distance - 1, 2):
        add_plaquette(f"right_Z_{r}", 2 * (r + 1), 2 * distance, "Z")

    # Bottom row forms a clean Z_L string unaffected by top-row / interior dropouts
    logical_z = tuple(data_qubits[(distance - 1, c)] for c in range(distance))

    return RotatedPatchSpec(
        distance=distance,
        data_qubits=data_qubits,
        qubit_coords=qubit_coords,
        steady_stabilizers=tuple(stabilizers),
        gauge_z_pair=None,
        gauge_x_pair=None,
        bell_merge_groups=(),
        logical_z_qubits=logical_z,
    )


def _append_reset_with_noise(
    circuit: stim.Circuit,
    z_qubits: list[int],
    x_qubits: list[int],
    noise: SI1000NoiseParams,
) -> None:
    if z_qubits:
        circuit.append("R", z_qubits)
        if noise.after_reset_flip_probability > 0.0:
            circuit.append("X_ERROR", z_qubits, noise.after_reset_flip_probability)
    if x_qubits:
        circuit.append("RX", x_qubits)
        if noise.after_reset_flip_probability > 0.0:
            circuit.append("Z_ERROR", x_qubits, noise.after_reset_flip_probability)


def _append_measure_with_noise(
    circuit: stim.Circuit,
    z_qubits: list[int],
    x_qubits: list[int],
    noise: SI1000NoiseParams,
    rec_offset: int,
) -> tuple[dict[int, int], int]:
    """Emit pre-measurement flip noise and measurements; return absolute record indices."""
    rec_map: dict[int, int] = {}
    if z_qubits:
        if noise.before_measure_flip_probability > 0.0:
            circuit.append("X_ERROR", z_qubits, noise.before_measure_flip_probability)
        circuit.append("M", z_qubits)
        for q in z_qubits:
            rec_map[q] = rec_offset
            rec_offset += 1
    if x_qubits:
        if noise.before_measure_flip_probability > 0.0:
            circuit.append("Z_ERROR", x_qubits, noise.before_measure_flip_probability)
        circuit.append("MX", x_qubits)
        for q in x_qubits:
            rec_map[q] = rec_offset
            rec_offset += 1
    return rec_map, rec_offset


def _emit_cx_pairs(
    circuit: stim.Circuit,
    pairs: list[tuple[int, int]],
    active_qubits: list[int],
    noise: SI1000NoiseParams,
) -> None:
    if pairs:
        flat: list[int] = []
        busy: set[int] = set()
        for ctrl, targ in pairs:
            flat.extend((ctrl, targ))
            busy.add(ctrl)
            busy.add(targ)
        circuit.append("CX", flat)
        if noise.after_clifford_depolarization > 0.0:
            circuit.append("DEPOLARIZE2", flat, noise.after_clifford_depolarization)
        idle = [q for q in active_qubits if q not in busy]
        if idle and noise.after_clifford_depolarization > 0.0:
            circuit.append("DEPOLARIZE1", idle, 0.1 * noise.after_clifford_depolarization)


def emit_memory_z_circuit(
    spec: RotatedPatchSpec,
    *,
    rounds: int,
    p_phys: float,
    noise_override: SI1000NoiseParams | None = None,
) -> stim.Circuit:
    """Compile a RotatedPatchSpec into a noisy Stim Z-memory circuit with time-tagged DETECTORS."""
    if rounds < 2:
        raise LtcError.create(
            ErrorCode.V2_INVALID_WCUT,
            "PHYSICS_CIRCUIT",
            f"rounds must be >= 2 for full interior QEC cycle sampling, got {rounds}",
            actual=str(rounds),
        )

    noise = noise_override if noise_override is not None else SI1000NoiseParams.from_p_phys(p_phys)
    circuit = stim.Circuit()

    for q_id, (x_coord, y_coord) in sorted(spec.qubit_coords.items()):
        circuit.append("QUBIT_COORDS", [q_id], [x_coord, y_coord])

    all_data = sorted(spec.data_qubits.values())
    steady_z = [s for s in spec.steady_stabilizers if s.basis == "Z"]

    all_ancillas: list[int] = [s.ancilla for s in spec.steady_stabilizers]
    if spec.gauge_z_pair is not None:
        all_ancillas.extend((spec.gauge_z_pair.first.ancilla, spec.gauge_z_pair.second.ancilla))
    if spec.gauge_x_pair is not None:
        all_ancillas.extend((spec.gauge_x_pair.first.ancilla, spec.gauge_x_pair.second.ancilla))
    for bg in spec.bell_merge_groups:
        all_ancillas.extend((bg.primary_ancilla, bg.helper_ancilla))
    all_ancillas.sort()
    all_active_qubits = sorted([*all_data, *all_ancillas])

    # Initialize data qubits in |0>
    _append_reset_with_noise(circuit, all_data, [], noise)
    circuit.append("TICK")

    rec_total = 0
    steady_prev_rec: dict[str, int] = {}
    bell_prev_rec: dict[str, int] = {}
    gauge_z_history: list[tuple[int, int, int]] = []  # (round_idx, rec1, rec2)
    gauge_x_history: list[tuple[int, int, int]] = []  # (round_idx, rec1, rec2)

    for round_idx in range(rounds):
        if round_idx > 0 and noise.before_round_data_depolarization > 0.0:
            circuit.append("DEPOLARIZE1", all_data, noise.before_round_data_depolarization)

        # Select active stabilizers and ancillas for this cycle
        active_specs: list[StabilizerSpec] = list(spec.steady_stabilizers)
        paused_ancillas: list[int] = []
        if spec.gauge_z_pair is not None:
            if round_idx % 2 == 0:
                active_specs.extend((spec.gauge_z_pair.first, spec.gauge_z_pair.second))
            else:
                paused_ancillas.extend(
                    (spec.gauge_z_pair.first.ancilla, spec.gauge_z_pair.second.ancilla)
                )
        if spec.gauge_x_pair is not None:
            if round_idx % 2 == 1:
                active_specs.extend((spec.gauge_x_pair.first, spec.gauge_x_pair.second))
            else:
                paused_ancillas.extend(
                    (spec.gauge_x_pair.first.ancilla, spec.gauge_x_pair.second.ancilla)
                )

        reset_z = [s.ancilla for s in active_specs if s.basis == "Z"]
        reset_x = [s.ancilla for s in active_specs if s.basis == "X"]
        for bg in spec.bell_merge_groups:
            if bg.basis == "X":
                reset_x.append(bg.primary_ancilla)
                reset_z.append(bg.helper_ancilla)
            else:
                reset_z.append(bg.primary_ancilla)
                reset_x.append(bg.helper_ancilla)

        _append_reset_with_noise(circuit, reset_z, reset_x, noise)
        if paused_ancillas and noise.before_round_data_depolarization > 0.0:
            circuit.append("DEPOLARIZE1", paused_ancillas, noise.before_round_data_depolarization)
        circuit.append("TICK")

        # Bell-state prep for edge merged stabilizers
        if spec.bell_merge_groups:
            prep_pairs = [
                (bg.primary_ancilla, bg.helper_ancilla)
                if bg.basis == "X"
                else (bg.helper_ancilla, bg.primary_ancilla)
                for bg in spec.bell_merge_groups
            ]
            _emit_cx_pairs(circuit, prep_pairs, all_active_qubits, noise)
            circuit.append("TICK")

        # 4-tick CX schedule for active steady & alternating-gauge stabilizers
        for step in range(4):
            step_pairs: list[tuple[int, int]] = []
            for st in active_specs:
                dq = st.step_qubits[step]
                if dq is None:
                    continue
                if st.basis == "X":
                    step_pairs.append((st.ancilla, dq))
                else:
                    step_pairs.append((dq, st.ancilla))
            _emit_cx_pairs(circuit, step_pairs, all_active_qubits, noise)
            circuit.append("TICK")

        # Bell-merged boundary stabilizer CXs execute sequentially after steady CX steps
        # so all shared-edge opposite-basis stabilizers complete consistently before/after.
        if spec.bell_merge_groups:
            for step in range(4):
                bg_pairs: list[tuple[int, int]] = []
                for bg in spec.bell_merge_groups:
                    dq_p = bg.primary_steps[step]
                    dq_h = bg.helper_steps[step]
                    if dq_p is not None:
                        bg_pairs.append(
                            (bg.primary_ancilla, dq_p)
                            if bg.basis == "X"
                            else (dq_p, bg.primary_ancilla)
                        )
                    if dq_h is not None:
                        bg_pairs.append(
                            (bg.helper_ancilla, dq_h)
                            if bg.basis == "X"
                            else (dq_h, bg.helper_ancilla)
                        )
                if bg_pairs:
                    _emit_cx_pairs(circuit, bg_pairs, all_active_qubits, noise)
                    circuit.append("TICK")

        # Bell-state uncompute for edge merged stabilizers
        if spec.bell_merge_groups:
            uncomp_pairs = [
                (bg.primary_ancilla, bg.helper_ancilla)
                if bg.basis == "X"
                else (bg.helper_ancilla, bg.primary_ancilla)
                for bg in spec.bell_merge_groups
            ]
            _emit_cx_pairs(circuit, uncomp_pairs, all_active_qubits, noise)
            circuit.append("TICK")

        meas_z = [s.ancilla for s in active_specs if s.basis == "Z"]
        meas_x = [s.ancilla for s in active_specs if s.basis == "X"]
        for bg in spec.bell_merge_groups:
            if bg.basis == "X":
                meas_x.append(bg.primary_ancilla)
                meas_z.append(bg.helper_ancilla)
            else:
                meas_z.append(bg.primary_ancilla)
                meas_x.append(bg.helper_ancilla)

        round_recs, rec_total = _append_measure_with_noise(
            circuit, meas_z, meas_x, noise, rec_total
        )

        def _rec(abs_idx: int, total: int = rec_total) -> stim.GateTarget:
            return stim.target_rec(abs_idx - total)

        # Steady stabilizer detectors
        for st in spec.steady_stabilizers:
            cur_r = round_recs[st.ancilla]
            prev_r = steady_prev_rec.get(st.key)
            if round_idx == 0:
                if st.basis == "Z":
                    circuit.append("DETECTOR", [_rec(cur_r)], [st.coord[0], st.coord[1], 0.0])
            elif prev_r is not None:
                circuit.append(
                    "DETECTOR",
                    [_rec(cur_r), _rec(prev_r)],
                    [st.coord[0], st.coord[1], float(round_idx)],
                )
            steady_prev_rec[st.key] = cur_r

        # Bell-merged edge stabilizers + helper flag detector
        for bg in spec.bell_merge_groups:
            cur_p = round_recs[bg.primary_ancilla]
            cur_h = round_recs[bg.helper_ancilla]
            circuit.append(
                "DETECTOR",
                [_rec(cur_h)],
                [bg.helper_coord[0], bg.helper_coord[1], float(round_idx)],
            )
            prev_p = bell_prev_rec.get(bg.key)
            if bg.basis == "Z":
                if round_idx == 0:
                    circuit.append(
                        "DETECTOR", [_rec(cur_p)], [bg.coord[0], bg.coord[1], float(round_idx)]
                    )
                elif prev_p is not None:
                    circuit.append(
                        "DETECTOR",
                        [_rec(cur_p), _rec(prev_p)],
                        [bg.coord[0], bg.coord[1], float(round_idx)],
                    )
            elif round_idx > 0 and prev_p is not None:
                circuit.append(
                    "DETECTOR",
                    [_rec(cur_p), _rec(prev_p)],
                    [bg.coord[0], bg.coord[1], float(round_idx)],
                )
            bell_prev_rec[bg.key] = cur_p

        # Alternating-gauge super-stabilizer detectors (bulk_1_data)
        if spec.gauge_z_pair is not None and round_idx % 2 == 0:
            r1 = round_recs[spec.gauge_z_pair.first.ancilla]
            r2 = round_recs[spec.gauge_z_pair.second.ancilla]
            if round_idx == 0:
                circuit.append(
                    "DETECTOR",
                    [_rec(r1)],
                    [spec.gauge_z_pair.first.coord[0], spec.gauge_z_pair.first.coord[1], 0.0],
                )
                circuit.append(
                    "DETECTOR",
                    [_rec(r2)],
                    [spec.gauge_z_pair.second.coord[0], spec.gauge_z_pair.second.coord[1], 0.0],
                )
            else:
                _, pr1, pr2 = gauge_z_history[-1]
                circuit.append(
                    "DETECTOR",
                    [_rec(r1), _rec(r2), _rec(pr1), _rec(pr2)],
                    [
                        spec.gauge_z_pair.mid_coord[0],
                        spec.gauge_z_pair.mid_coord[1],
                        float(round_idx),
                    ],
                )
            gauge_z_history.append((round_idx, r1, r2))

        if spec.gauge_x_pair is not None and round_idx % 2 == 1:
            r1 = round_recs[spec.gauge_x_pair.first.ancilla]
            r2 = round_recs[spec.gauge_x_pair.second.ancilla]
            if gauge_x_history:
                _, pr1, pr2 = gauge_x_history[-1]
                circuit.append(
                    "DETECTOR",
                    [_rec(r1), _rec(r2), _rec(pr1), _rec(pr2)],
                    [
                        spec.gauge_x_pair.mid_coord[0],
                        spec.gauge_x_pair.mid_coord[1],
                        float(round_idx),
                    ],
                )
            gauge_x_history.append((round_idx, r1, r2))

        circuit.append("TICK")

    # Final Z-basis data measurement at t = rounds
    data_recs, rec_total = _append_measure_with_noise(circuit, all_data, [], noise, rec_total)

    def _final_rec(abs_idx: int) -> stim.GateTarget:
        return stim.target_rec(abs_idx - rec_total)

    for st in steady_z:
        prev_r = steady_prev_rec[st.key]
        targets = [_final_rec(data_recs[dq]) for dq in st.active_data]
        targets.append(_final_rec(prev_r))
        circuit.append("DETECTOR", targets, [st.coord[0], st.coord[1], float(rounds)])

    for bg in spec.bell_merge_groups:
        if bg.basis == "Z":
            prev_p = bell_prev_rec[bg.key]
            targets = [_final_rec(data_recs[dq]) for dq in bg.merged_data]
            targets.append(_final_rec(prev_p))
            circuit.append("DETECTOR", targets, [bg.coord[0], bg.coord[1], float(rounds)])

    if spec.gauge_z_pair is not None and gauge_z_history:
        _, pr1, pr2 = gauge_z_history[-1]
        targets = [_final_rec(data_recs[dq]) for dq in spec.gauge_z_pair.merged_data]
        targets.extend((_final_rec(pr1), _final_rec(pr2)))
        circuit.append(
            "DETECTOR",
            targets,
            [spec.gauge_z_pair.mid_coord[0], spec.gauge_z_pair.mid_coord[1], float(rounds)],
        )

    obs_targets = [_final_rec(data_recs[dq]) for dq in spec.logical_z_qubits]
    circuit.append("OBSERVABLE_INCLUDE", obs_targets, 0)
    return circuit


def build_clean_memory_z_circuit(
    distance: int,
    *,
    rounds: int,
    p_phys: float,
    noise_override: SI1000NoiseParams | None = None,
) -> stim.Circuit:
    """Build a clean rotated surface-code Z-memory circuit with SI1000 circuit noise."""
    spec = build_clean_patch_spec(distance)
    return emit_memory_z_circuit(
        spec,
        rounds=rounds,
        p_phys=p_phys,
        noise_override=noise_override,
    )
