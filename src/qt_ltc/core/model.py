from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

type BranchClass = Literal["pauli_deferred", "clifford_sinkable", "hard_barrier"]
type FaultClass = Literal["ancilla", "coupler", "data"]
type RerouteMode = Literal["relocate_clean", "deform_in_place"]
type StallMode = Literal["prefill", "timeout", "correlated_queue_plugin"]
type SeamMode = Literal["full_batch", "refill"]
type ArtifactScope = Literal["mlir_only", "mlir_and_qir"]
type SweepObjective = Literal["min_eps_wc", "min_t_prog", "min_t_prog_x_eps_wc"]


@dataclass(frozen=True, slots=True)
class CleanDecodeRow:
    d_clean: int
    w_cut_clean: int
    t_dec_ns: int


@dataclass(frozen=True, slots=True)
class ProfileFingerprint:
    profile_hash: str
    machine: str
    d: int
    ctrl_fw: str
    dec_fw: str
    p_phys: float
    tau_se_ns: int
    t_io_ns: int
    t_dec0_ns: int
    D_hw_max_cyc: int
    lambda_fault_per_cyc: float
    n_detect_cyc: int
    t_solve_wc_ns: int
    barrier_set: tuple[str, ...]
    t_dec_table: tuple[CleanDecodeRow, ...]


@dataclass(frozen=True, slots=True)
class DefectEnvelope:
    k_max: int
    k_resid: int
    c_max: int
    classes: tuple[FaultClass, ...]
    reroute_mode: RerouteMode
    template_scope: Literal["bulk_edge_corner"]


@dataclass(frozen=True, slots=True)
class ErrorBudget:
    eps_max: float
    alpha_cut: float
    beta_fault: float
    sweep_objective: SweepObjective
    sweep_candidates: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class RendezvousPolicy:
    select: Literal["oldest_direct", "freshest_direct"]
    batch_commit: Literal["full_seam_batch", "refill_seam_batch"]
    distill_trigger: Literal["async_below_watermark"]
    watermark_pairs: int
    f0_nominal: float
    f_cross: float
    f_discard: float
    tau_coh_us: float
    decay_model: Literal["depolarizing_0.25"]
    link_rate_hz: float


@dataclass(frozen=True, slots=True)
class StallModel:
    mode: StallMode
    W_max_cyc: int | None
    gamma_timeout: float | None
    gamma_stall: float | None
    plugin_id: str
    contention_group: str


@dataclass(frozen=True, slots=True)
class TemplateEntry:
    id: int
    kind: str
    d_eff: int
    w_cut: int
    p_cyc: float
    d_eps_drop: float
    t_dec_ns: int


@dataclass(frozen=True, slots=True)
class AdmittedContract:
    profile_hash: str
    admitted_d: int
    admitted_pool: int
    D_buf_cyc: int
    H_max_cyc: int
    spec_cap_cyc: int
    T_prog_cyc: int
    M_max: int
    eps_wc: float
    eps_slack: float
    template_lut_sym: str
    witness_hash: str


@dataclass(frozen=True, slots=True)
class LqubitType:
    family: Literal["rotated_surface", "q412"]
    d: int
    orient: Literal["xz", "zx", "iso"]


@dataclass(frozen=True, slots=True)
class FactorySlotType:
    kind: Literal["magic_t", "magic_ccz"]
    phase: Literal["isolated", "merge_committed", "entangled"]


@dataclass(frozen=True, slots=True)
class SeamBatchType:
    d_s: int
    mode: SeamMode
    batch_size: int


type LtcType = LqubitType | FactorySlotType | SeamBatchType | Literal["i1", "i32", "i64", "f64"]

type AttrScalar = str | int | float | bool | None
type AttrValue = AttrScalar | tuple[AttrValue, ...] | tuple[tuple[str, AttrValue], ...]


@dataclass(frozen=True, slots=True)
class MlirOp:
    op_name: str
    results: tuple[tuple[str, LtcType], ...]
    operands: tuple[str, ...]
    attrs: tuple[tuple[str, AttrValue], ...]
    regions: tuple[MlirRegion, ...] = ()
    successors: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MlirBlock:
    label: str
    args: tuple[tuple[str, LtcType], ...]
    ops: tuple[MlirOp, ...]


@dataclass(frozen=True, slots=True)
class MlirRegion:
    blocks: tuple[MlirBlock, ...]


@dataclass(frozen=True, slots=True)
class MlirFunc:
    sym_name: str
    params: tuple[tuple[str, LtcType], ...]
    result_types: tuple[LtcType, ...]
    body: MlirRegion


@dataclass(frozen=True, slots=True)
class MlirModule:
    ltc_version: str
    schedule_verified: bool
    active_patches: int
    resid_tmpl_id: int
    profile: ProfileFingerprint
    envelope: DefectEnvelope
    budget: ErrorBudget
    policy: RendezvousPolicy
    stall_model: StallModel
    admitted: AdmittedContract
    template_lut_sym: str
    template_lut: tuple[TemplateEntry, ...]
    functions: tuple[MlirFunc, ...]
