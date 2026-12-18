from __future__ import annotations

from dataclasses import dataclass

from qt_ltc.core.errors import Diagnostic
from qt_ltc.core.model import StallMode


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
    """Typed contract boundary for Pass 3 (`ltc-hazard-verify`, M4b)."""

    H_max_cyc: int
    spec_cap_cyc: int
    T_prog_cyc: int
    eps_wc: float
    eps_slack: float
    program_eps_suffix_entry: float
    diagnostics: tuple[Diagnostic, ...]

    @property
    def passed(self) -> bool:
        return len(self.diagnostics) == 0
