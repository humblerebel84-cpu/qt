# System Architecture (`qt-ltc` v1.0)

This document defines the package layout, import boundaries, canonical AST/IR data structures, inter-pass interfaces, and normative diagnostic error codes for `qt_ltc` (`qt-ltc`). All rules defer to `docs/SPEC_LTC_V1.md` and `docs/DECISIONS.md`.

---

## 1. Package Layout and Strict Dependency Boundaries

```text
src/qt_ltc/
├── __init__.py
├── core/                  # Pure deterministic kernel: ASTs, parsers, canonicalizers, JCS
│   ├── errors.py          # Diagnostic dataclass and normative ErrorCode enum
│   ├── model.py           # Frozen dataclasses for contracts, MLIR AST, and witness bundles
│   ├── jcs_hash.py        # RFC 8785 JCS serializer (jcs>=0.3.0), I-JSON int guard, SHA-256
│   ├── hexfloat.py        # IEEE-754 binary64 lowercase hex serializer/parser
│   ├── mlir_lexer.py      # Token stream for ltc v1.0 MLIR subset
│   ├── mlir_parser.py     # Recursive-descent MLIR parser (no regex)
│   └── mlir_printer.py    # mlir_generic_canonical_ssa_v1 serializer (RPO + region-index)
├── verifier/              # Pure V1-V10c invariant engine
│   ├── engine.py          # Orchestrates V1-V10c over MLIR, QIR projection, and witness
│   ├── checks_static.py   # V1-V9 deterministic contract and typing invariants
│   └── checks_witness.py  # V10a, V10b, V10c hash and 11-field parity checks
├── qir/                   # Isolated LLVM/QIR layer (llvmlite emit + text parser)
│   ├── model.py           # Frozen dataclasses for QIR projection AST
│   ├── emitter.py         # llvmlite 0.50.0 emitter (12-slot !qir.ltc.admitted + !ltc.* tags)
│   ├── bitcode_bridge.py  # llvmlite.binding parse_bitcode/parse_assembly + verify()
│   ├── llvm_lexer.py      # Token stream for textual LLVM IR
│   ├── llvm_parser.py     # Recursive-descent LLVM IR text parser
│   └── projector.py       # Default-deny qir_ltc_projection_jcs_v1 validator & JSON builder
├── physics/               # Isolated Stim + PyMatching characterization worker
│   ├── circuits.py        # Rotated surface-code Stim generator with SI1000 noise
│   ├── dropouts.py        # Circuit-level super-stabilizer rewriter (bulk/edge/corner)
│   └── lut_synth.py       # Decomposed DEM, d_eff search, PyMatching p_cyc/w_cut -> LUT
├── admission/             # Three-pass analyser, (d, pool) sweep, and witness builder
│   ├── pass_envelope.py   # Pass 1: ltc-envelope-synth (template LUT + D_buf_cyc)
│   ├── pass_qsink.py      # Pass 2: ltc-qsink-schedule (hard-capped by D_buf_cyc)
│   ├── pass_hazard.py     # Pass 3: ltc-hazard-verify (post-sink H_max + backward eps_suffix)
│   ├── stall_models.py    # prefill, timeout, and correlated_queue_plugin registry
│   ├── gate.py            # Non-monotonic (d, pool) sweep over host-side profile_catalog[d]
│   └── witness.py         # Acyclic 5-step dual-hash witness assembly and stamping
├── sim/                   # Milestone 5a-5c (implemented): discrete-event runtime supervisor & Zenodo replay
│   ├── types.py           # [M5a] Frozen slots dataclasses, event payload union, SimConfig
│   ├── scheduler.py       # [M5a] Deterministic heapq scheduler ordered by (cycle, priority, seq)
│   ├── fsm.py             # [M5a] Pure-functional transition(state, event, context): 4-tier causal escalation, REROUTING, monotonic D_buf shrink
│   ├── fence.py           # [M5a] Physical-cycle epoch write fence aligned to logical boundaries
│   ├── buffer.py          # [M5a] Async direct->distill->discard pool + full-batch commit guard
│   ├── simulator.py       # [M5a] simulate() driver: verify, CFG walk, event loop, schema-validated audit-log emission
│   └── zenodo_replay.py   # [M5c] Pure-stdlib Willow/Sycamore .b8 & JSONL replay adapter + HeavyTailLatencyModel
└── cli/                   # User-facing CLIs (`qt-ltc`, `qir-canonical`)
    ├── main.py            # `qt-ltc` subcommands: verify, synth-lut, admit, sim (all implemented)
    └── qir_canonical.py   # [M5d] Standalone `qir-canonical` CLI (.ll/.bc -> JCS + SHA-256)
```

### Mandatory Import Matrix

Enforced in CI via unit tests inspecting `sys.modules` and static AST imports:

| Subpackage | Allowed Internal Imports | Allowed Third-Party Libraries | Forbidden Imports |
| :--- | :--- | :--- | :--- |
| `core/` | None (leaf package) | `jcs` | `stim`, `pymatching`, `llvmlite`, `numpy`, `scipy` |
| `verifier/` | `core/` | `jsonschema` | `stim`, `pymatching`, `llvmlite`, `physics/`, `admission/`, `sim/` |
| `qir/` | `core/` | `llvmlite` (isolated to `emitter.py`, `bitcode_bridge.py`) | `stim`, `pymatching`, `admission/`, `sim/` |
| `physics/` | `core/` | `stim`, `pymatching`, `numpy`, `scipy` | `llvmlite`, `qir/`, `verifier/` |
| `admission/` | `core/`, `verifier/`, `qir/`, `physics/` | `scipy`, `numpy` | `sim/` |
| `sim/` | `core/`, `verifier/` | None (standard library only) | `stim`, `pymatching`, `llvmlite`, `qir/`, `physics/`, `admission/`, `numpy`, `scipy` |
| `cli/` | All subpackages | Standard library (`argparse`, `pathlib`) | None |

**Rust Migration Boundary (ADR-002):** `core/` and `verifier/` depend solely on Python's standard library, `jcs`, and `jsonschema`, exchanging UTF-8 `.mlir`, `.ll`, and `.json` files. Replacing the CLI verification core with a Rust binary requires zero changes to `physics/`, `schemas/`, or `tests/fixtures/`.

---

## 2. End-to-End Pipeline Data Flows

1. **Verification Flow (`qt-ltc verify`):**
   - Inputs: `--ir <file.mlir>`, `--witness <file.witness.json>`, optional `--qir <file.ll|file.bc>`.
   - If `--qir` is `.bc`, `qir.bitcode_bridge` normalizes bitcode to textual `.ll` via `llvmlite.binding` and runs LLVM `verify()`.
   - `core.mlir_parser` parses MLIR into `MlirModule`; `qir.llvm_parser` + `qir.projector` validate the default-deny allowlist and build `QirProjection`.
   - `verifier.engine` executes `V1`–`V10c` and emits a structured JSON report and exit code (`0` = `PASS`, `1` = `FAIL`, `2` = CLI/I/O usage error).
2. **LUT Synthesis Flow (`qt-ltc synth-lut`):**
   - Inputs: `--profile <profile.json>`, optional `--templates`, `--rounds`, `--shots`, `--alpha-cut`, and `--seed`; output via `--out <lut.json>`.
   - `physics.circuits` builds the clean SI1000 surface-code circuit; `physics.dropouts` rewrites the circuit for canonical `bulk`/`edge`/`corner` dropouts up to `k_max`; `physics.lut_synth` calls `detector_error_model(decompose_errors=True)`, computes `d_eff`, samples `w` for `w_cut(alpha_cut)`, decodes with `pymatching`, and writes a schema-validated `template_lut` JSON artifact.
3. **Admission Gate Flow (`qt-ltc admit`):**
   - Inputs: post-lowering `ltc v1.0` MLIR circuit DAG (`--circuit <dag.mlir>`), host-side `profile_catalog[d]`, `envelope`, `budget`, `policy`, `stall_model` (Stim defect-envelope template LUTs are synthesized separately via `qt-ltc synth-lut` and supplied in `profile_catalog[d]`).
   - For each `(d, pool_size)` in `budget.sweep_candidates`, `admission.gate` looks up `d` in `profile_catalog` (recording `stage = "catalog"` on miss) and executes Pass 1 (`ltc-envelope-synth`), Pass 2 (`ltc-qsink-schedule` hard-capped by `D_buf_cyc` and `barrier_set`), Pass 3 (`ltc-hazard-verify`), and `admission.stall_models.evaluate_stall_model()`. All stall evaluation results (builtin and custom handlers across `prefill`, `timeout`, and `correlated_queue_plugin`) fail closed via `validate_stall_evaluation_result()` unless mode/count, finite bounds, certification, and policy/threshold checks hold.
   - `inputs.profile_catalog_hash` is computed deterministically via `sha256_jcs` over `{str(d): {"profile": <canonical profile dict with sorted barrier_set and d_clean-sorted t_dec_table>, "template_lut": <id-sorted canonical lut list>, "template_lut_sym": <sym>}}`.
   - Over all passing candidates, `admission.gate` selects the winner using the deterministic tie-break tuple `(objective_value, d, pool_size, D_buf_cyc, profile_hash)`, executes the 5-step acyclic witness assembly (`verified_ir_hash` -> `verified_qir_hash` -> `witness_hash` -> stamp MLIR & QIR), records all three passes (`ltc-envelope-synth`, `ltc-qsink-schedule`, `ltc-hazard-verify`) in `witness.passes`, runs `verifier.engine` on its own outputs as a hard post-condition, and returns `AdmissionGateResult`. The `qt-ltc admit` CLI accepts a distance-keyed `profile_catalog` JSON plus `budget`/`policy`/`stall` JSON overrides and writes stamped `{stem}.mlir`, `{stem}.ll`/`.bc` (unless `mlir_only`), and `{stem}.witness.json` under `--out-dir`.
4. **Supervisor Simulation Flow (`qt-ltc sim`):**
   - Inputs: verified contract bundle + Stim/Zenodo syndrome stream + parameterized heavy-tail latency model `S(t | delta, w)`.
   - `sim.fsm`, `sim.fence`, and `sim.buffer` advance cycle-by-cycle and emit a Tier 1–4 incident and budget audit log.

---

## 3. Canonical Dataclasses and AST Contracts

All contract and AST models in `src/qt_ltc/core/model.py` and `src/qt_ltc/qir/model.py` are immutable (`@dataclass(frozen=True, slots=True)`) and typed for `mypy --strict`.

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, TypeAlias

# --- Contract Value Types (src/qt_ltc/core/model.py) ---

BranchClass: TypeAlias = Literal["pauli_deferred", "clifford_sinkable", "hard_barrier"]
FaultClass: TypeAlias = Literal["ancilla", "coupler", "data"]
RerouteMode: TypeAlias = Literal["relocate_clean", "deform_in_place"]
StallMode: TypeAlias = Literal["prefill", "timeout", "correlated_queue_plugin"]
SeamMode: TypeAlias = Literal["full_batch", "refill"]
ArtifactScope: TypeAlias = Literal["mlir_only", "mlir_and_qir"]
SweepObjective: TypeAlias = Literal["min_eps_wc", "min_t_prog", "min_t_prog_x_eps_wc"]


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


# --- MLIR Subset AST (src/qt_ltc/core/model.py) ---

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


LtcType: TypeAlias = LqubitType | FactorySlotType | SeamBatchType | Literal["i1", "i32", "i64", "f64"]


@dataclass(frozen=True, slots=True)
class MlirOp:
    op_name: str                                    # e.g., "ltc.t_inject", "func.return"
    results: tuple[tuple[str, LtcType], ...]        # (ssa_name, type)
    operands: tuple[str, ...]
    attrs: tuple[tuple[str, object], ...]           # sorted lexicographically by key
    regions: tuple[MlirRegion, ...] = ()            # traversed strictly in index order 0, 1, ...
    successors: tuple[str, ...] = ()                # fixed edge order per SPEC Section 9.1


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
    profile: ProfileFingerprint
    envelope: DefectEnvelope
    budget: ErrorBudget
    policy: RendezvousPolicy
    stall_model: StallModel
    admitted: AdmittedContract
    template_lut_sym: str
    template_lut: tuple[TemplateEntry, ...]
    functions: tuple[MlirFunc, ...]


# --- QIR Projection AST (src/qt_ltc/qir/model.py) ---

@dataclass(frozen=True, slots=True)
class QirLtcTag:
    branch: tuple[str | int, ...]
    cyc: int
    suffix: float
    comp: int


@dataclass(frozen=True, slots=True)
class QirInstruction:
    op: str
    args: tuple[str, ...]
    attrs: dict[str, object] | None
    res: str | None
    ltc: QirLtcTag | None


@dataclass(frozen=True, slots=True)
class QirBlock:
    id: int
    ops: tuple[QirInstruction, ...]


@dataclass(frozen=True, slots=True)
class QirFunc:
    name: str
    params: tuple[str, ...]
    blocks: tuple[QirBlock, ...]


@dataclass(frozen=True, slots=True)
class QirProjection:
    projection_version: Literal["qir_ltc_projection_jcs_v1"]
    module_metadata: dict[str, object]
    functions: tuple[QirFunc, ...]


# --- Verification Diagnostics (src/qt_ltc/core/errors.py) ---

@dataclass(frozen=True, slots=True)
class Diagnostic:
    code: str                # Normative ErrorCode string (Section 4)
    invariant: str           # e.g., "V3", "V10c", "QIR_ALLOWLIST", "PARSE"
    message: str
    location: str | None = None
    expected: str | None = None
    actual: str | None = None


@dataclass(frozen=True, slots=True)
class VerificationResult:
    passed: bool
    diagnostics: tuple[Diagnostic, ...]
    computed_ir_hash: str | None = None
    computed_qir_hash: str | None = None
    computed_witness_hash: str | None = None
```

---

## 4. Normative Diagnostic Error Code Registry

Every test assertion and CLI rejection **MUST** match the exact codes below. Codes are grouped by subsystem and invariant.

### 4.1 Parsing, Schema, and Serialization Codes

| Code | Subsystem | Trigger Condition |
| :--- | :--- | :--- |
| `PARSE_MLIR_SYNTAX` | `core/mlir_parser`, `qir/emitter`, `verifier` | Malformed token, unbalanced delimiter, unsupported MLIR syntax, or missing/invalid required `ltc.*` lowering attribute / malformed branch shape |
| `PARSE_MLIR_NON_SYMBOL_TOP_OP` | `core/mlir_parser` | Top-level op inside `builtin.module` lacks a symbol name |
| `PARSE_LLVM_SYNTAX` | `qir/llvm_parser` | Malformed textual LLVM IR or `llvmlite.binding` verification failure |
| `SCHEMA_VALIDATION_FAILED` | `verifier/engine` | Input JSON fails `schemas/*.schema.json` validation |
| `JCS_UNSAFE_INTEGER` | `core/jcs_hash` | JSON integer outside I-JSON exact-double range `[-2^53 + 1, 2^53 - 1]` |
| `VERSION_UNSUPPORTED` | `verifier/engine` | `ltc.version != "1.0"` or `projection_version != "qir_ltc_projection_jcs_v1"` |
| `CLI_IO_ERROR` | `cli/main` | Unreadable file path, OS I/O failure, or invalid UTF-8 input text |

### 4.2 Verifier Invariant Codes (`V1`–`V10c` and `ltc.*` Typing)

| Code | Invariant | Trigger Condition |
| :--- | :--- | :--- |
| `LTC_OP_ARITY_MISMATCH` | `TYPING` | `ltc.*` op, `func.return`, branch arguments, entry block args, or `cf.switch` successor count has wrong operand/result/argument count |
| `LTC_OP_TYPE_MISMATCH` | `TYPING` | `ltc.*` op, `func.return`, `cf.cond_br` condition, entry block arg, or branch argument type mismatches the exact MLIR type contract (structural for `lqubit`/`factory_slot`/`seam_batch`; scalar for `i1`/`i32`/`i64`/`f64`) |
| `LTC_INVALID_GATE` | `TYPING` | `ltc.cond_clifford` gate outside `{"I","X","Y","Z","H","S","Sdg","SX","SXdg"}` |
| `LTC_CFG_MALFORMED` | `CFG` | Empty function/region, duplicate block labels, missing/early terminator, or duplicate/out-of-range `cf.switch` case value |
| `LTC_UNDEFINED_SSA` | `TYPING` | Reference to undefined or non-dominating SSA operand in verifier or QIR emitter |
| `LTC_UNDEFINED_BLOCK` | `CFG` | Branch or switch targets a block label absent from enclosing region |
| `LTC_DUPLICATE_SSA` | `TYPING` | Duplicate or shadowed SSA value definition within the same function scope (including nested regions) |
| `V1_PROFILE_HASH_MISMATCH` | `V1` | `admitted.profile_hash != profile.profile_hash` (or QIR `admitted[0] != profile[0]`) |
| `V1_DISTANCE_MISMATCH` | `V1` | `admitted.admitted_d != profile.d` (or QIR `admitted[1] != profile[1]`) |
| `V1_INVALID_K_RESID` | `V1` | `k_resid < 0` or `k_resid > k_max` |
| `V1_EMPTY_FAULT_CLASSES` | `V1` | `len(envelope.classes) == 0` or contains class outside `{"ancilla", "coupler", "data"}` |
| `V1_INVALID_ACTIVE_PATCHES` | `V1` | `ltc.active_patches <= 0` |
| `V2_DEFF_BELOW_FLOOR` | `V2` | Any template has `d_eff < max(3, min(t_dec_table.d_clean))` |
| `V2_INVALID_WCUT` | `V2` | Any template has `w_cut <= 0` |
| `V2_TDEC_BELOW_BASELINE` | `V2` | `tmpl.t_dec_ns < baseline_t_dec(floor_tabulated(tmpl.d_eff))` |
| `V2_DUPLICATE_TEMPLATE_ID` | `V2` | Duplicate `id` inside `template_lut` or `!qir.ltc.lut` |
| `V2_UNKNOWN_RESID_TMPL` | `V2` | `ltc.resid_tmpl_id` is not present in `template_lut` |
| `V2_INVALID_RESID_TMPL` | `V2` | `resid_tmpl_id` violates `k_resid == 0` clean (`id=0`, `d_eff==d`, `kind=="clean"`) or `k_resid > 0` degraded (`id!=0`, `d_eff<d`, `kind!="clean"`) rule |
| `V2_INVALID_P_CYC` | `V2` | Any template has non-finite or out-of-domain `p_cyc` (`<= 0.0` or `> 1.0`) |
| `V2_INVALID_D_EPS_DROP` | `V2` | Any template has non-finite or out-of-domain `d_eps_drop` (`< 0.0` or `> 1.0`) |
| `V3_DBUF_UNDERPROVISIONED` | `V3` | `D_buf_cyc < max_tmpl ceil((t_io_ns + t_dec0_ns + tmpl.t_dec_ns) / tau_se_ns)` |
| `V3_DBUF_EXCEEDS_HW_MAX` | `V3` | `D_buf_cyc > D_hw_max_cyc` |
| `V4_SPECCAP_MISMATCH` | `V4` | `spec_cap_cyc != min(D_buf_cyc, H_max_cyc)` |
| `V4_SINK_EXCEEDS_SPECCAP` | `V4` | Any `ltc.cond_clifford` op has `max_sink_cyc > spec_cap_cyc` |
| `V5_BUDGET_NOT_CONSERVED` | `V5` | `abs((eps_wc + eps_slack) - eps_max) > 1e-12` |
| `V5_NEGATIVE_SLACK` | `V5` | `eps_slack < 0.0` |
| `V6_SCHEDULE_UNVERIFIED` | `V6` | `ltc.schedule_verified != true` or an op is missing `eps_suffix` |
| `V6_SUFFIX_NON_MONOTONE` | `V6` | For DAG edge `u -> v`, `eps_suffix[u] < op_hazard(u, k_resid) + eps_suffix[v] - 1e-15` |
| `V3_DBUF_TOO_SMALL` | `admission/pass_hazard` | Candidate `d_buf_cyc < envelope_result.required_d_buf_cyc` (Pass 3 candidate override below required buffer depth) |
| `V5_BUDGET_EXCEEDED` | `admission/pass_hazard` | Synthesized `eps_slack = budget.eps_max - eps_wc < 0.0` |
| `V7_PATCH_TYPE_MISMATCH` | `V7` | `ltc.remote_seam_merge` operands differ in `family`, `d`, or `orient` |
| `V7_SEAM_BATCH_TOO_SMALL` | `V7` | `batch_size < seam_d * (2*seam_d - 1)` (`full_batch`) or `< 2*seam_d - 1` (`refill`) |
| `V8_SLOT_LINEARITY_VIOLATION` | `V8` | Any `!ltc.factory_slot` or `!ltc.seam_batch` SSA value has use-count `> 1` |
| `V9_PREFILL_POOL_INSUFFICIENT` | `V9` | `mode == "prefill"` and `admitted_pool < K * B(d_s)` |
| `V9_PREFILL_TTL_EXCEEDED` | `V9` | `mode == "prefill"` and `last_merge_cyc + last_merge_seam_d > T_expire_cyc` |
| `V9_TIMEOUT_GAMMA_MISSING` | `V9` | `mode == "timeout"` and `gamma_timeout is None` |
| `V9_TIMEOUT_WMAX_MISSING` | `V9` | `mode == "timeout"` and `W_max_cyc is None` or `W_max_cyc <= 0` |
| `V9_TIMEOUT_HAZARD_EXCEEDS_SLACK` | `V9` | `mode == "timeout"` and deterministic wait hazard `K * W_max_cyc * r_cyc_resid_wc > eps_slack`, or timeout tail probability `pr_any_timeout > gamma_timeout` |
| `V9_PLUGIN_GAMMA_MISSING` | `V9` | `mode == "correlated_queue_plugin"` and `gamma_stall is None` |
| `V9_STALL_CONTEXT_MISSING` | `V9` | Required stall-model evaluator or prefill TTL context is omitted (`stall_model`, `policy`, `profile`, positive `k_merges`/`required_pool`/`max_merge_end_cyc`, or `tau_se_ns`) |
| `V9_STALL_CONTEXT_INVALID` | `V9` | Stall context has wrong type, or a non-finite/out-of-domain value (`gamma_timeout`/`gamma_stall`/`W_max_cyc`/`tau_se_ns`/`profile.d`/`policy.watermark_pairs`/`admitted_pool`/`r_cyc_resid`/`eps_slack`/`pr_any_timeout`), including probabilities above `1` or correlated plugin bounds exceeding `gamma_stall` |
| `V10A_WITNESS_HASH_MISMATCH` | `V10a` | `admitted.witness_hash` (MLIR or QIR slot 11) `!= sha256(jcs(witness \ {"witness_hash"}))` |
| `V10B_IR_HASH_MISMATCH` | `V10b` | `witness.verified_ir_hash != sha256(canonical_mlir(witness_hash=""))` |
| `V10B_QIR_HASH_MISMATCH` | `V10b` | `witness.verified_qir_hash != sha256(jcs(qir_projection(admitted[11]="")))` |
| `V10B_SCOPE_MISMATCH` | `V10b` | QIR verification requested on `artifact_scope == "mlir_only"` or `verified_qir_hash is None` |
| `V10C_FIELD_DRIFT` | `V10c` | Any of the 11 paired non-hash fields differs between `#ltc.admitted_contract` / `!qir.ltc.admitted[0..10]` and `witness.selected` (float tol `1e-15`), or `K_merges` / `r_cyc_resid_wc` / `stall_verdict.passed` / `stall_verdict.soundness_certified` drifts |
| `V10C_FUNCTION_SET_MISMATCH` | `V10c` | Defined function symbol set differs between MLIR module and lowered QIR projection |

**Structural-Defect Suppression Policy (ADR-014, SPEC §8):** When static verification finds any function-level CFG or SSA defect (`LTC_CFG_MALFORMED`, `LTC_UNDEFINED_BLOCK`, `LTC_DUPLICATE_SSA`, `LTC_UNDEFINED_SSA`), only CFG/SSA-dependent hazard and timeline evaluations (`V6` op/DAG-edge suffix walk, `V9` `prefill` TTL accumulation, and `V9` `timeout` wait-hazard ceiling) are suppressed for that verification pass. Module-level configuration checks (`V1`–`V5`, `V6` `ltc.schedule_verified == true`, `V9` stall-context presence/type/domain checks for `gamma_timeout`, `gamma_stall`, `W_max_cyc`, and prefill `profile.tau_se_ns`, and `V9` `prefill` `admitted_pool`) plus `V7`–`V8` continue to execute unconditionally.

> **v0.2 caveat:** `_check_v6`'s `1e-15` suffix-monotonicity tolerance is absolute rather than relative. It should be revisited if `p_cyc` drops below `~1e-11` in practice.

### 4.3 Default-Deny QIR Projection Codes (`qir/projector.py`)

| Code | Trigger Condition |
| :--- | :--- |
| `QIR_MISSING_METADATA` | Required `!qir.ltc.*` named metadata node missing or `!qir.ltc.admitted` arity `!= 12` |
| `QIR_PROHIBITED_TYPE` | Unlisted type (struct, array, vector, scalable vector, `half`, `bfloat`, `fp128`, `token`) or multi-result MLIR function rejected at verification/lowering |
| `QIR_VOID_NON_RETURN` | `void` appears as parameter or SSA value type |
| `QIR_NONZERO_ADDRSPACE` | Pointer carries `addrspace(N)` with `N != 0` |
| `QIR_PROHIBITED_CONSTANT` | `undef`, `poison`, or `zeroinitializer` encountered |
| `QIR_PROHIBITED_GLOBAL` | Module contains any global variable, alias, `ifunc`, `module asm`, inline `asm`, or `llvm.used` |
| `QIR_PROHIBITED_OPCODE` | Unlisted opcode (`getelementptr`, `frem`, `atomicrmw`, `cmpxchg`, `fence`, `unreachable`, `freeze`, `invoke`, `landingpad`, `resume`, `indirectbr`, `callbr`, `ptrtoint`, `inttoptr`, `bitcast`, `addrspacecast`, etc.) |
| `QIR_INDIRECT_CALL` | `call` target is an SSA pointer (`%fptr`) or varargs signature |
| `QIR_VOLATILE_OR_ATOMIC_MEM` | `load` or `store` carries `volatile` or any atomic memory ordering |
| `QIR_PROHIBITED_ATTR` | Call or parameter carries attribute outside the 10-item strip allowlist (`musttail`, `notail`, `byval`, `inalloca`, `sret`, `preallocated`, `byref`, `align N`, `captures(...)`, etc.) |
| `QIR_PROHIBITED_POISON_FLAG` | Instruction carries `exact`, `disjoint`, `samesign`, or `nneg` |
| `QIR_PROHIBITED_FASTMATH` | Float instruction carries any of `fast`, `nnan`, `ninf`, `nsz`, `arcp`, `contract`, `afn`, `reassoc` |
| `QIR_UNLOWERABLE_OP` | MLIR op outside closed regionless allowlist (`scf.if`, `scf.yield`, `scf.for`, `scf.while`, custom ops), region-carrying allowlisted op, duplicate function symbol, branch to entry block, or unsupported lowering / malformed CFG / branch mismatch rejected at MLIR parse, verification, or `qir/emitter`; lower structured control flow with `--convert-scf-to-cf` before `qt-ltc verify` |
| `QIR_INVALID_CALLEE` | Callee name contains whitespace/control chars or unlisted `__quantum__ltc__*` symbol |

### 4.4 Admission Gate and Supervisor Codes

| Code | Subsystem | Trigger Condition |
| :--- | :--- | :--- |
| `WITNESS_POSTCONDITION_FAILED` | `admission/witness` | Witness template `verdict != "ADMIT"` or stamped bundle fails `verify_artifacts()` |
| `UNREGISTERED_STALL_PLUGIN` | `admission/stall_models` | Stall mode invoked with an unregistered/mode-incompatible `plugin_id` or a registered plugin lacking a callable handler (fail-closed) |
| `STALL_PLUGIN_ERROR` | `admission/stall_models` | Invalid/uncertified results, handler exceptions, incompatible handler signatures, wrong result modes, or runtime errors from custom `correlated_queue_plugin`, `timeout`, or `prefill` plugin handlers (wrapped as fail-closed diagnostic) |
| `ADMIT_PROFILE_CATALOG_MISSING` | `admission/gate` | Candidate distance `d` in `sweep_candidates` not present in host-side `profile_catalog[d]` |
| `ADMIT_PROFILE_CATALOG_CONFLICT` | `admission/gate` | Duplicate `profile_hash` entries, duplicate `profile.d` entries, or mapping key `!= entry.profile.d` in a host-side profile catalog (fail-closed rejection at admission) |
| `ADMIT_UNBOUNDED_CFG_CYCLE` | `admission/pass_hazard` | Syntactically valid CFG containing a reachable cycle with unbounded timing/hazard (distinct from `LTC_CFG_MALFORMED`, which covers malformed CFG structure) |
| `ADMIT_NO_FEASIBLE_CANDIDATE` | `admission/gate` | All `(d, pool)` candidates rejected across catalog, envelope, qsink, hazard, or stall stages |
| `SIM_TIER1_AFTER_COMMIT` | `sim/fsm` | Assertion guard: Tier-1 discard attempted on slot in `MERGE_COMMITTED` or `ENTANGLED` |
| `SIM_EPOCH_FENCE_UNALIGNED` | `sim/fence` | Assertion guard: AWG write committed outside a logical-round boundary |
| `SIM_EPOCH_UNAUTHORIZED_COMMIT` | `sim/simulator` | Assertion guard: aligned external/spoofed `EpochCommitEvent` attempted to bypass active `EpochFence` |
| `SIM_SEAM_STARVATION` | `sim/buffer` | Assertion guard: committed seam batch expired mid-merge |
| `SIM_UNSUPPORTED_SEAM_MODE` | `sim/buffer`, `sim/simulator` | Typed `mode = "refill"` seam batch or refill commit policy invoked on the v1.0 runtime simulator (fails closed as unsupported) |
| `SIM_PAIR_BELOW_DISCARD` | `sim/buffer`, `sim/simulator` | Informational effect only (not a guard violation): a heralded pair with non-finite fidelity, `F_0 <= 0.25`, `F_0 > 1.0`, or `F_0 <= F_discard` is dropped at herald time and counted in `summary.pairs_dropped_below_discard` |

### 4.5 Supervisor Scheduler, Branch Policy, and Expedient Distillation

- **Scheduler ordering:** `sim/scheduler.py` uses a binary heap keyed by `(cycle, priority, seq)`; priorities are `0` (verdicts, reroute/reset complete), `1` (defects, profile mismatch), `2` (epoch request/commit), `3` (herald/buffer tick, merge commit/tick), `4` (wait timeout). `pop_batch_at_cycle(cycle)` drains the full deterministic batch for one cycle.
- **CFG branch policy:** `SimConfig.branch_policy` is `"worst_case"` (default; maximize accumulated hazard over reachable paths with deterministic tie-breaks) or `"seeded"` (deterministic seeded branch selection independent of `PYTHONHASHSEED`).
- **Expedient distillation:** `SimConfig.distillation_ratio` defaults to `5` (EXPEDIENT v1.0 model: five `HERALDED_DISTILL` pairs produce one `HERALDED_DIRECT` pair at `F' = 1 - (1 - F_0)/4`), gated by `ready_count() < watermark_pairs` inside asynchronous `buffer_tick()` only.
- **Norms for guard assertions:** `SIM_TIER1_AFTER_COMMIT`, `SIM_EPOCH_FENCE_UNALIGNED`, `SIM_EPOCH_UNAUTHORIZED_COMMIT`, and `SIM_SEAM_STARVATION` are assertion guards surfaced in `audit.guard_violations`; `SIM_PAIR_BELOW_DISCARD` is informational only and **MUST NOT** populate `guard_violations`.