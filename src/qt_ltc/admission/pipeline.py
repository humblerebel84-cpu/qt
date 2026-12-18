from __future__ import annotations

from dataclasses import dataclass

from qt_ltc.core.errors import Diagnostic
from qt_ltc.core.model import MlirModule, StallMode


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
    """Pure-scalar deterministic/stochastic stall evaluation result."""

    mode: StallMode
    k_merges: int
    wait_hazard_det: float | None
    pr_any_timeout: float | None
    t_expire_cyc: int | None
    diagnostics: tuple[Diagnostic, ...]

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
