from __future__ import annotations

from dataclasses import replace

import stim

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.physics.circuits import (
    BellMergeGroup,
    GaugePair,
    RotatedPatchSpec,
    SI1000NoiseParams,
    StabilizerBasis,
    StabilizerSpec,
    TemplateKind,
    build_clean_patch_spec,
    emit_memory_z_circuit,
)


def _strip_qubit(st: StabilizerSpec, dropped_qid: int) -> StabilizerSpec:
    new_steps = tuple(None if q == dropped_qid else q for q in st.step_qubits)
    return replace(st, step_qubits=(new_steps[0], new_steps[1], new_steps[2], new_steps[3]))


def rewrite_patch_with_single_data_dropout(
    base_spec: RotatedPatchSpec,
    *,
    drop_coord: tuple[int, int],
    mode: TemplateKind,
) -> RotatedPatchSpec:
    """Rewrite a RotatedPatchSpec around a faulty data qubit without raw DEM editing."""
    if mode == "clean":
        return base_spec

    if drop_coord not in base_spec.data_qubits:
        raise LtcError.create(
            ErrorCode.V2_UNKNOWN_RESID_TMPL,
            "PHYSICS_DROPOUT",
            f"Dropout coordinate {drop_coord} does not exist in d={base_spec.distance} patch",
            actual=str(drop_coord),
        )

    dropped_qid = base_spec.data_qubits[drop_coord]
    remaining_data = {k: v for k, v in base_spec.data_qubits.items() if k != drop_coord}
    remaining_coords = {q: c for q, c in base_spec.qubit_coords.items() if q != dropped_qid}

    touching_z: list[StabilizerSpec] = []
    touching_x: list[StabilizerSpec] = []
    unaffected: list[StabilizerSpec] = []

    for st in base_spec.steady_stabilizers:
        if dropped_qid in st.active_data:
            truncated = _strip_qubit(st, dropped_qid)
            if st.basis == "Z":
                touching_z.append(truncated)
            else:
                touching_x.append(truncated)
        else:
            unaffected.append(st)

    if mode == "bulk_1_data":
        if len(touching_z) != 2 or len(touching_x) != 2:
            raise LtcError.create(
                ErrorCode.V2_INVALID_RESID_TMPL,
                "PHYSICS_DROPOUT",
                f"Coordinate {drop_coord} is not an interior bulk data qubit",
            )
        mid_z = (
            0.5 * (touching_z[0].coord[0] + touching_z[1].coord[0]),
            0.5 * (touching_z[0].coord[1] + touching_z[1].coord[1]),
        )
        mid_x = (
            0.5 * (touching_x[0].coord[0] + touching_x[1].coord[0]),
            0.5 * (touching_x[0].coord[1] + touching_x[1].coord[1]),
        )
        return RotatedPatchSpec(
            distance=base_spec.distance,
            data_qubits=remaining_data,
            qubit_coords=remaining_coords,
            steady_stabilizers=tuple(unaffected),
            gauge_z_pair=GaugePair(
                basis="Z",
                first=touching_z[0],
                second=touching_z[1],
                mid_coord=mid_z,
            ),
            gauge_x_pair=GaugePair(
                basis="X",
                first=touching_x[0],
                second=touching_x[1],
                mid_coord=mid_x,
            ),
            bell_merge_groups=(),
            logical_z_qubits=base_spec.logical_z_qubits,
        )

    if mode == "corner_1_data":
        # Top-left corner (0, 0) touches 1 boundary Z weight-2 stabilizer (dropped)
        # and 1 interior X stabilizer (shrunk to weight 3).
        if len(touching_z) != 1 or len(touching_x) != 1:
            raise LtcError.create(
                ErrorCode.V2_INVALID_RESID_TMPL,
                "PHYSICS_DROPOUT",
                f"Coordinate {drop_coord} is not a corner data qubit touching 1 Z + 1 X stabilizer",
            )
        dropped_anc = touching_z[0].ancilla
        corner_coords = {q: c for q, c in remaining_coords.items() if q != dropped_anc}
        return RotatedPatchSpec(
            distance=base_spec.distance,
            data_qubits=remaining_data,
            qubit_coords=corner_coords,
            steady_stabilizers=tuple([*unaffected, touching_x[0]]),
            gauge_z_pair=None,
            gauge_x_pair=None,
            bell_merge_groups=(),
            logical_z_qubits=base_spec.logical_z_qubits,
        )

    if mode == "edge_1_data":
        # Non-corner edge data qubit touches either 2 Z + 1 X (Z boundary) or 2 X + 1 Z (X boundary).
        # Merge the 2 same-basis gauges via Bell-ancilla uncomputation so the opposite basis commutes.
        if len(touching_z) == 2 and len(touching_x) == 1:
            p_st, h_st = touching_z[0], touching_z[1]
            keep_st = touching_x[0]
            merge_basis: StabilizerBasis = "Z"
        elif len(touching_x) == 2 and len(touching_z) == 1:
            p_st, h_st = touching_x[0], touching_x[1]
            keep_st = touching_z[0]
            merge_basis = "X"
        else:
            raise LtcError.create(
                ErrorCode.V2_INVALID_RESID_TMPL,
                "PHYSICS_DROPOUT",
                f"Coordinate {drop_coord} is not a non-corner boundary edge data qubit",
            )
        mid_coord = (
            0.5 * (p_st.coord[0] + h_st.coord[0]),
            0.5 * (p_st.coord[1] + h_st.coord[1]),
        )
        bell_group = BellMergeGroup(
            key=f"edge_{merge_basis}_merged",
            primary_ancilla=p_st.ancilla,
            helper_ancilla=h_st.ancilla,
            coord=mid_coord,
            helper_coord=h_st.coord,
            basis=merge_basis,
            primary_steps=p_st.step_qubits,
            helper_steps=h_st.step_qubits,
        )
        return RotatedPatchSpec(
            distance=base_spec.distance,
            data_qubits=remaining_data,
            qubit_coords=remaining_coords,
            steady_stabilizers=tuple([*unaffected, keep_st]),
            gauge_z_pair=None,
            gauge_x_pair=None,
            bell_merge_groups=(bell_group,),
            logical_z_qubits=base_spec.logical_z_qubits,
        )

    raise LtcError.create(
        ErrorCode.V2_UNKNOWN_RESID_TMPL,
        "PHYSICS_DROPOUT",
        f"Unsupported template kind {mode!r}",
        actual=mode,
    )


def default_dropout_coord(distance: int, kind: TemplateKind) -> tuple[int, int] | None:
    """Return canonical representative (r, c) data-qubit coordinate for each template class."""
    if kind == "clean":
        return None
    if kind == "bulk_1_data":
        mid = distance // 2
        return (mid, mid)
    if kind == "edge_1_data":
        # Left Z-boundary edge qubit (1, 0): drops d_eff to d - 1 in Z-memory
        return (1, 0)
    if kind == "corner_1_data":
        return (0, 0)
    raise LtcError.create(
        ErrorCode.V2_UNKNOWN_RESID_TMPL,
        "PHYSICS_DROPOUT",
        f"Unsupported template kind {kind!r}",
        actual=kind,
    )


def build_template_circuit(
    distance: int,
    kind: TemplateKind,
    *,
    rounds: int,
    p_phys: float,
    noise_override: SI1000NoiseParams | None = None,
) -> stim.Circuit:
    """Build Stim circuit for clean or canonical single-dropout rotated surface-code template."""
    base_spec = build_clean_patch_spec(distance)
    coord = default_dropout_coord(distance, kind)
    rewritten = (
        base_spec
        if coord is None
        else rewrite_patch_with_single_data_dropout(base_spec, drop_coord=coord, mode=kind)
    )
    return emit_memory_z_circuit(
        rewritten,
        rounds=rounds,
        p_phys=p_phys,
        noise_override=noise_override,
    )
