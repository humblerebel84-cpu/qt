from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import (
    BranchClass,
    DefectEnvelope,
    ErrorBudget,
    ProfileFingerprint,
    RendezvousPolicy,
    StallModel,
    TemplateEntry,
)

type FrontendErrorCode = Literal[
    "FRONTEND_PARSE_ERROR",
    "FRONTEND_UNSUPPORTED_QASM",
    "FRONTEND_SCHEMA_ERROR",
    "FRONTEND_VALIDATION_ERROR",
]


class FrontendError(ValueError):
    """Structured error raised by the Step 3 PBC/OpenQASM 2 frontend."""

    def __init__(
        self,
        code: FrontendErrorCode,
        message: str,
        *,
        location: str | None = None,
    ) -> None:
        self.code: FrontendErrorCode = code
        self.reason: str = message
        self.location: str | None = location
        full = f"[{code}] {location}: {message}" if location is not None else f"[{code}] {message}"
        super().__init__(full)


@dataclass(frozen=True, slots=True)
class QasmRegDecl:
    kind: Literal["qreg", "creg"]
    name: str
    size: int
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class QasmGateStmt:
    gate: str
    qubits: tuple[tuple[str, int], ...]
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class QasmMeasureStmt:
    qreg: str
    qidx: int
    creg: str
    cidx: int
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class QasmBarrierStmt:
    targets: tuple[tuple[str, int | None], ...]
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class QasmIfStmt:
    creg: str
    value: int
    gate: str
    qreg: str
    qidx: int
    line: int
    col: int


type QasmStatement = QasmRegDecl | QasmGateStmt | QasmMeasureStmt | QasmBarrierStmt | QasmIfStmt


@dataclass(frozen=True, slots=True)
class QasmProgram:
    version: str
    includes: tuple[str, ...]
    qregs: dict[str, int]
    cregs: dict[str, int]
    statements: tuple[QasmStatement, ...]


@dataclass(frozen=True, slots=True)
class EpochBarrier:
    op_index: int
    component_id: int
    epoch_id: int


@dataclass(frozen=True, slots=True)
class PbcCodeConvertOp:
    op: Literal["code_convert"]
    qubit: int
    src_d: int
    dst_d: int
    branch_class: BranchClass
    dst_orient: Literal["xz", "zx", "iso"] = "zx"
    max_sink_cyc: int | None = None


@dataclass(frozen=True, slots=True)
class PbcPatchRotateOp:
    op: Literal["patch_rotate"]
    qubit: int
    branch_class: BranchClass
    max_sink_cyc: int | None = None


@dataclass(frozen=True, slots=True)
class PbcRemoteSeamMergeOp:
    op: Literal["remote_seam_merge"]
    control_qubit: int
    target_qubit: int
    branch_class: BranchClass
    seam_d: int | None = None
    max_sink_cyc: int | None = None


@dataclass(frozen=True, slots=True)
class PbcTInjectOp:
    op: Literal["t_inject"]
    qubit: int
    branch_class: BranchClass
    result_cbit: int | None = None
    max_sink_cyc: int | None = None


@dataclass(frozen=True, slots=True)
class PbcCondCliffordOp:
    op: Literal["cond_clifford"]
    qubit: int
    gate: str
    branch_class: BranchClass
    cond_source: Literal["last_t_inject", "cbit"] = "last_t_inject"
    cbit: int | None = None
    max_sink_cyc: int | None = None


type PbcOp = (
    PbcCodeConvertOp | PbcPatchRotateOp | PbcRemoteSeamMergeOp | PbcTInjectOp | PbcCondCliffordOp
)


@dataclass(frozen=True, slots=True)
class PbcCircuit:
    schema_version: Literal["pbc_circuit_v1"]
    circuit_name: str
    num_qubits: int
    num_cbits: int
    qubit_components: tuple[int, ...]
    ops: tuple[PbcOp, ...]
    epoch_barriers: tuple[EpochBarrier, ...] = ()
    source_provenance: Literal["pbc_direct", "qasm2_lowered"] = "pbc_direct"


@dataclass(frozen=True, slots=True)
class OpCost:
    latency_cyc: int
    error_cost: float


@dataclass(frozen=True, slots=True)
class EpochDefaults:
    open_window_delta: tuple[int, ...]
    open_window_w: int
    open_window_d_eps_drop: float
    open_window_depth_cyc: int


@dataclass(frozen=True, slots=True)
class HardwareMap:
    schema_version: Literal["hardware_map_v1"]
    provenance: Literal["synthetic", "willow_calibrated"]
    target_distance: int
    seam_d: int
    lqubit_family: Literal["rotated_surface", "q412"]
    lqubit_orient: Literal["xz", "zx", "iso"]
    factory_kind: Literal["magic_t", "magic_ccz"]
    active_patches: int
    resid_tmpl_id: int
    num_components: int
    envelope: DefectEnvelope
    op_costs: dict[str, OpCost]
    epoch_defaults: EpochDefaults
    raw_catalog: dict[str, JsonValue] | list[JsonValue]
    raw_budget: dict[str, JsonValue]
    raw_policy: dict[str, JsonValue]
    raw_stall_model: dict[str, JsonValue]
    target_profile: ProfileFingerprint
    target_template_lut_sym: str
    target_template_lut: tuple[TemplateEntry, ...]
    budget: ErrorBudget
    policy: RendezvousPolicy
    stall_model: StallModel


@dataclass(frozen=True, slots=True)
class CompileArtifacts:
    raw_mlir_text: str
    pbc_dict: dict[str, JsonValue]
    pbc_json_text: str
    stress_trace_dict: dict[str, JsonValue]
    stress_trace_json_text: str
    catalog_json_text: str
    budget_json_text: str
    policy_json_text: str
    stall_json_text: str
    manifest_dict: dict[str, JsonValue]
    manifest_json_text: str
