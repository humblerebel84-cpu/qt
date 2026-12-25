# Architecture Decision Records (`qt-ltc`)

All decisions below are **LOCKED** for `ltc` v1.0. Coding agents must treat these as hard constraints rather than refactoring targets.

---

## ADR-001: Repository Folder vs. Package Naming
- **Status:** Locked
- **Decision:** Keep the local workspace directory `qt/`, but name the installable Python package `qt_ltc` and CLI executable `qt-ltc`.
- **Rationale:** The bare name `qt` collides with Qt GUI bindings on PyPI and common system paths. Locking the distinct package name upfront avoids a repository-wide import rename before publication.

---

## ADR-002: Pure Python 3.12–3.14 Stack for Milestones M0–M5 with Clean Rust Migration Boundary
- **Status:** Locked
- **Decision:** Implement Milestones M0–M5 in strictly typed Python 3.12–3.14 (verified on host Python 3.14.4; `mypy --strict`, `ruff`, `pytest`) using pre-built Windows wheels (`stim==1.16.0`, `pymatching==2.4.0`, `llvmlite==0.50.0`, `jcs==0.3.0`). Enforce strict module isolation so `core/` and `verifier/` have zero dependency on scientific or LLVM libraries.
- **Rationale:** All physics and LLVM emission dependencies ship native Windows wheels for Python 3.12–3.14 (verified on host Python 3.14.4), giving the fastest path to an end-to-end working vertical slice without FFI boilerplate. Keeping `core/` and `verifier/` pure and communicating across file/JSON boundaries allows porting the verifier and admission CLI to a standalone Rust binary later with zero schema changes.

---

## ADR-003: Physical QEC Cycles (`_cyc`) and Nanoseconds (`_ns`) as the Sole Time Units
- **Status:** Locked
- **Decision:** Every stored timing attribute in MLIR, QIR, and witness JSON uses physical QEC cycles (`latency_cyc`, `D_buf_cyc`, `H_max_cyc`, `spec_cap_cyc`, `max_sink_cyc`, `W_max_cyc`, `T_prog_cyc`) or nanoseconds (`tau_se_ns`, `t_io_ns`, `t_dec0_ns`, `t_dec_ns`, `t_solve_wc_ns`). Logical rounds are never stored as attributes.
- **Rationale:** Mixing logical rounds and physical QEC cycles causes factor-of-`d` bugs across code conversions (`d_comm` to `d_comp`), epoch write-fence deadlines, and remote seam merges (`remote_seam_merge` runs `seam_d` physical cycles consuming `2*seam_d - 1` pairs per cycle, totaling `seam_d * (2*seam_d - 1)` pairs).

---

## ADR-004: Default-Deny QIR Projection (`qir_ltc_projection_jcs_v1`) Over Raw Bitcode Hashing
- **Status:** Locked
- **Decision:** Never hash raw LLVM `.bc` bitcode or `llvm-dis` text. Project the lowered QIR module into a canonical JSON structure (`module_metadata` + RPO CFG + 5-key `{op, args, attrs, res, ltc}` instructions) enforced by a closed default-deny allowlist, then hash via RFC 8785 JCS + SHA-256.
- **Key Allowlist/Rejection Rules:**
  - **Types:** `i1, i8, i16, i32, i64, f64, ptr` (`addrspace(0)` only, normalized to `"ptr"`); `void` is return-only. All aggregates, vectors, non-zero address spaces, and module globals are rejected.
  - **Constants:** `undef`, `poison`, and `zeroinitializer` are rejected (timing and branch-horizon soundness requirement).
  - **Opcodes:** Direct named non-varargs `call`, `alloca`/`load`/`store` (non-volatile, non-atomic), core integer/float ALU, `icmp`/`fcmp`/`select`, scalar casts (`zext`, `sext`, `trunc`, `sitofp`, `uitofp`, `fptosi`, `fptoui`), `phi`, `br`, `br_cond`, `switch`, `ret`. `getelementptr`, `frem`, indirect calls, atomics, exceptions, `unreachable`, and `freeze` are rejected.
  - **`frem` exclusion:** Excluded intentionally because lowering to target `libm fmod` breaks static WCET bounds.
  - **Call/param attributes:** Closed 10-item strip allowlist (`signext`, `zeroext`, `noundef`, `nonnull`, `readonly`, `nocapture`, `nofree`, `nosync`, `willreturn`, `tail`) assuming a single fixed `__quantum__ltc__*` runtime ABI. All unlisted attributes (`musttail`, `notail`, `byval`, `inalloca`, `sret`, `preallocated`, `byref`, `align N`, LLVM 21+ `captures(...)`) are rejected. (`align N` is documented as a safe future one-line strip extension.)
  - **Instruction flags:** Strip `nsw`/`nuw` (post-optimization refinement strip assuming strict wrapping execution downstream). Reject all 8 fast-math flags (`fast`, `nnan`, `ninf`, `nsz`, `arcp`, `contract`, `afn`, `reassoc`) and all other poison flags (`exact`, `disjoint`, `samesign`, `nneg`). Strict IEEE-754 emission is mandatory for `fcmp` determinism.
  - **Debug & optimizer stripping:** Strip `source_filename`, `target datalayout/triple`, `!dbg`, LLVM 19+ `DbgRecord`, `llvm.dbg.*`, `llvm.lifetime.*`, `llvm.assume`, `llvm.experimental.noalias.*`, and `llvm.ident` before SSA numbering.
- **Rationale:** Raw bitcode diverges across LLVM versions (17/18/19/22), use-list order, and metadata numbering, while metadata-only hashing misses instruction/barrier mutations. Default-deny ages safely against future LLVM opcodes and attributes.

---

## ADR-005: `llvmlite` 0.50.0 Is Emit-and-Validate Only; Parsing Uses Recursive-Descent Over Textual IR
- **Status:** Locked
- **Decision:** Use `llvmlite.ir` solely to construct QIR LLVM IR with named metadata (`!qir.ltc.*`) and instruction metadata (`!ltc.*`), and use `llvmlite.binding.parse_assembly()` / `parse_bitcode()` strictly for LLVM syntax verification and normalizing incoming `.bc` files into textual `.ll`. Extract `qir_ltc_projection_jcs_v1` using our own recursive-descent LLVM IR text parser.
- **Rationale:** `llvmlite.binding` (`ModuleRef`/`ValueRef`) does not expose named metadata tables or per-instruction metadata attachments, and PyQIR does not expose arbitrary instruction metadata. Bridging `.bc` to text via `llvmlite.binding` and parsing with a deterministic recursive-descent parser works natively on Windows with zero C++ compilation.

---

## ADR-006: Acyclic Dual-Hash Witness Chain and 12-Slot QIR Symmetry (`V10a/b/c`)
- **Status:** Locked
- **Decision:** Eliminate the witness/IR hash cycle via the 5-step sequence:
  1. Hash pre-stamp MLIR (`witness_hash = ""`) -> `verified_ir_hash`.
  2. Hash QIR projection (`admitted[11] = ""`) -> `verified_qir_hash` (`null` when `artifact_scope == "mlir_only"`).
  3. Assemble witness JSON containing both hashes (omitting `witness_hash`).
  4. Hash canonical witness JSON -> `witness_hash`.
  5. Stamp `witness_hash` into witness JSON, `#ltc.admitted_contract.witness_hash`, and `!qir.ltc.admitted[11]`.
  Enforce `V10a` (witness self-hash), `V10b` (pre-stamp IR and QIR projection hashes with blank `""` literal), and `V10c` (field-by-field equality across all 11 non-hash fields of `#ltc.admitted_contract` and the symmetric 12-slot `!qir.ltc.admitted` tuple, float tolerance `<= 1e-15`).
- **Rationale:** Preserves attribute arity before and after stamping, allows QIR runtimes to validate witnesses without an MLIR parser, and catches schema-drift bugs that hashes alone cannot detect.

---

## ADR-007: RFC 8785 JCS Canonicalization via `jcs >= 0.3.0`
- **Status:** Locked
- **Decision:** Use `jcs` (`>=0.3.0`) for all RFC 8785 JCS byte serialization (`witness_hash` and `qir_ltc_projection_jcs_v1`), with all JSON integers constrained within the I-JSON exact-double safe range `[-2^53 + 1, 2^53 - 1]`.
- **Rationale:** `jcs 0.3.0` raises `ValueError` instead of silently rounding integers above `2^53 - 1`, preventing hash collisions between distinct large integers. All `ltc` v1.0 integer fields (including `T_prog_cyc` up to multi-year QEC runs at `1e6` cycles/sec) sit orders of magnitude below `2^53 - 1` (`~9.0e15`).

---

## ADR-008: Custom Canonical Serializer for `mlir_generic_canonical_ssa_v1`
- **Status:** Locked
- **Decision:** Implement a dedicated canonical printer for `mlir_generic_canonical_ssa_v1` that outputs generic op syntax, expands all attribute/type aliases inline, strips locations and root `builtin.module` `sym_name`, sorts top-level symbol ops by `(sym_name, op_name)` and dictionary keys lexicographically, traverses CFG blocks in fixed-successor RPO (`[true, false]`, ascending switch cases) and nested regions in region-index order (`0, 1, ...`), and formats every `f64` attribute as lowercase IEEE-754 hex (`0x` + 16 hex digits).
- **Rationale:** Standard MLIR `--mlir-print-op-generic` does not force IEEE-754 hex-float formatting or canonical RPO/top-level ordering across toolchains.

---

## ADR-009: Circuit-Level Dropout Injection in Stim with SI1000 Noise
- **Status:** Locked
- **Decision:** Characterize defect templates (`clean`, `bulk`, `edge`, `corner` up to `k_max`) by rewriting the rotated surface-code **Stim circuit** (disabling faulty data/ancilla/coupler elements and constructing merged super-stabilizer schedules under SI1000 circuit noise including idle depolarization), then extracting a graphlike DEM via `circuit.detector_error_model(decompose_errors=True)`.
- **Rationale:** Manually deleting DEM edges does not model super-stabilizer physics and injects undecomposed hyperedges that PyMatching rejects.

---

## ADR-010: Separate Physics Measurement From Hardware Latency Curves
- **Status:** Locked
- **Decision:** Use Stim + PyMatching strictly to compute `d_eff`, logical cycle error rate `p_cyc(delta)`, syndrome-weight distributions `P(w | delta, p_phys)`, and `w_cut`. Source decoder latency models (`t_io_ns`, `t_dec0_ns`, piecewise `t_dec_table`, and survival functions `S(t | delta, w)`) from parameterized hardware profiles (such as the SKYTALE `d=3,5,7,9` dataset) rather than CPU `decode_batch()` timing.
- **Rationale:** PyMatching v2 Sparse Blossom runs sub-microsecond per round on CPU up to `d=17`, and CPU execution contains neither FPGA packetization floors (`~4.1 us`) nor QECi transport latency.

---

## ADR-011: Stall-Model Isolation and Explicit Open-Research Quarantine
- **Status:** Locked
- **Decision:** Ship `ltc` v1.0 with two checkable stall modes: `prefill` (deterministic `W_i = 0`, checking spatial pool capacity and TTL `last_merge_cyc + last_merge_seam_d <= T_expire_cyc`) and `timeout` (deterministic wait-hazard ceiling `K * W_max_cyc * r_cyc_wc <= eps_slack` plus admission-side `gamma_timeout` estimator). Quarantine the open correlated aging-pool queueing bound (G1 + G4) behind `mode = "correlated_queue_plugin"`.
- **Rationale:** Independent Chernoff bounds underestimate correlated tail risk on a shared heralding link with depolarizing `direct -> distill -> discard` aging. Isolating G1 + G4 behind a named plugin interface keeps v1.0 mathematically honest.

---

## ADR-012: Thin Vertical Slice Before Broad Ingestion Adapters
- **Status:** Locked
- **Decision:** Build the first end-to-end executable pipeline around Stim surface-code circuits + hardware profile JSON -> `template_lut` -> admission sweep -> `ltc` MLIR/QIR + verified witness bundle, before adding Qiskit, OpenQASM 3, or Slurm/QRMI adapters.
- **Rationale:** Zero external tools currently emit `ltc` IR. Proving the full pipeline from a real Stim circuit to a verified witness eliminates the cold-start gap and validates every contract layer together.

---

## ADR-013: Explicit Residual Hazard Binding (`ltc.active_patches` / `ltc.resid_tmpl_id`) and Closed 9-Gate Clifford ABI
- **Status:** Locked
- **Decision:** Require explicit module attributes `ltc.active_patches : i32` (`> 0`) and `ltc.resid_tmpl_id : i32` on every `ltc` v1.0 MLIR module (and record `selected.resid_tmpl_id` in the witness) so the verifier derives residual cycle hazard deterministically as `r_cyc_resid = active_patches * template_lut[resid_tmpl_id].p_cyc` without back-solving from `eps_suffix` or trusting unverified witness fields. Enforce unique template `id` values across `template_lut` and `!qir.ltc.lut`, enforce physical domain bounds (`0.0 < p_cyc <= 1.0`, `0.0 <= d_eps_drop <= 1.0`, `t_dec_ns >= 0`), and bind `resid_tmpl_id` to `k_resid`: when `k_resid == 0`, require `resid_tmpl_id == 0`, `entry.d_eff == profile.d`, and `entry.kind == "clean"`; when `k_resid > 0`, require `resid_tmpl_id != 0`, `entry.d_eff < profile.d`, and `entry.kind != "clean"`. Enforce a closed 9-gate allowlist `{"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg"}` for `ltc.cond_clifford` and `__quantum__ltc__cond_{i,x,y,z,h,s,sdg,sx,sxdg}` across MLIR validation, QIR lowering, and QIR projection.
- **Rationale:** Deriving `r_cyc_resid` by subtracting `error_cost` from `eps_suffix` creates a circular check where mutually inconsistent IR mutations cancel out, duplicate `id` entries risk silent last-wins LUT masking, unconstrained `resid_tmpl_id` could substitute an under-degraded template when `k_resid > 0`, and an open string-interpolated callee surface risks injecting arbitrary unverified `__quantum__ltc__*` symbols into QIR.

---

## ADR-014: Scoped Structural-Defect Suppression for Downstream CFG/SSA Hazard Checks
- **Status:** Locked
- **Decision:** When static verification detects any function-level CFG or SSA defect (`LTC_CFG_MALFORMED`, `LTC_UNDEFINED_BLOCK`, `LTC_DUPLICATE_SSA`, `LTC_UNDEFINED_SSA`), suppress only CFG/SSA-dependent hazard and timeline checks (`V6` operation/DAG-edge `eps_suffix` monotonicity walk, `V9` `prefill` TTL accumulation check, and `V9` `timeout` wait-hazard ceiling) within that pass. Keep all module-level configuration checks (`V1`–`V5`, `V6` `ltc.schedule_verified == true`, `V9` `gamma_timeout` / `gamma_stall` non-null checks, and `V9` `prefill` `admitted_pool` check) and local typing/linearity checks (`V7`–`V8`) unconditionally active.
- **Rationale:** Suppressing CFG/SSA-dependent suffix and timeline arithmetic prevents spurious `V6_SUFFIX_NON_MONOTONE` or `V9_*` failures caused by broken edges or duplicate SSA names, without hiding independent module-level configuration errors behind an unrelated function defect.

---

## ADR-015: Milestone 3 Physics LUT Synthesis Rules (`qt-ltc synth-lut`)
- **Status:** Locked
- **Decision:** Lock the following physics-to-contract rules for `src/qt_ltc/physics/` and `schemas/template_lut.schema.json`:
  1. **Template ID reservation:** `id = 0` is strictly reserved for the undeformed clean patch (`kind = "clean"`, `d_eff = profile.d`). Deformed templates receive unique sequential IDs `id >= 1` (`bulk_1_data`, `edge_1_data`, `corner_1_data`, `bulk_1_ancilla`, `edge_1_coupl`, etc.) with `d_eff < profile.d`.
  2. **Per-cycle `p_cyc` estimator (Wilson 95% upper bound) *(Amended by ADR-016)*:** Sample `N` shots over `rounds` QEC cycles using Stim SI1000 circuit noise and PyMatching v2. Compute the Wilson score upper confidence endpoint `P_L_upper` (`z = 1.959963984540054`, the two-sided 95% / one-sided 97.5% normal quantile) on total logical failure count `k / N`, then convert to per-physical-QEC-cycle hazard *(superseded by ADR-016 mod-2 conversion)* via `p_cyc = 1.0 - (1.0 - P_L_upper) ** (1.0 / rounds)`. This guarantees `0.0 < p_cyc <= 1.0` even when `k = 0`, satisfying `V2_INVALID_P_CYC` conservatively for `V5`.
     - *Shot-count note:* Wilson upper bounds scale as `z^2 / N` at `k = 0` (e.g., `P_L_upper ≈ 3.84e-4` at `N = 10^4`). At `eps_max = 1e-2` and `active_patches = 50`, achieving `p_cyc` bounds below `~1e-7` requires `N >= 10^6` shots. `qt-ltc synth-lut` reports the shot count and raw failure count in CLI metadata/stderr diagnostics so downstream `qt-ltc admit` users know when to tighten `--shots`; increasing `--shots` is the sole lever.
  3. **Per-cycle syndrome weight `w_cut`:** Group detector indices by time coordinate `t` from `circuit.get_detector_coordinates()` and compute per-cycle firing weights across all interior full QEC cycles (`0 < t < max_t`). Flatten all `(shot x interior_cycle)` observations into a single 1D empirical distribution `w_flat`, and set `w_cut = int(ceil(quantile(w_flat, 1.0 - alpha_cut)))`. If all sampled cycles have `w = 0`, clamp to `w_cut = 1` and emit a diagnostic warning, guaranteeing `w_cut >= 1` (`V2_INVALID_WCUT`).
  4. **Late-verdict / tail hazard `d_eps_drop` *(Amended by ADR-016)*:** Measure conditional failure risk when the strong decoder drops a verdict or `w > w_cut` using the Wilson upper bound (`z = 1.959963984540054`) on observed `w > w_cut` tail events *(superseded by ADR-016 per-trigger semantics)* when at least 100 tail events occur; when fewer than 100 tail events occur, fall back conservatively to `min(0.5, wilson_ucb(k_raw_fail, shots))` per ADR-016.
  5. **Hardware-anchored `t_dec_ns`:** `profile.t_dec_table` **MUST** include an exact row at `d_clean = profile.d`; if absent, `qt-ltc synth-lut` exits with `CLI_IO_ERROR` (no top-end extrapolation). Using `t_dec_clean(d)` and `w_cut_clean(d)` from that row, compute `t_dec_ns = max(baseline_t_dec(floor_tabulated(d_eff)), ceil(t_dec_clean(d) * max(1.0, w_cut / w_cut_clean(d))))`. Never use PyMatching CPU wall-clock time (`ADR-010`).
  6. **Distance floor guard:** Refuse to emit a `V2`-compliant LUT entry if `d_eff < max(3, min(profile.t_dec_table.d_clean))` (e.g., `d = 3` bulk data dropout yields `d_eff = 2 < 3`).
  7. **Hardware-only LUT scope & symbol normalization:** `template_lut.schema.json` stores single-patch hardware characterization (`template_lut_sym` + `template_lut`), omits program-level `active_patches` (an MLIR/`admit` input), and requires `template_lut_sym` to be a bare symbol matching `^[A-Za-z_][A-Za-z0-9_.$]*$` (matching `AdmittedContract.template_lut_sym`). When `template_lut_sym` is omitted, `synthesize_template_lut` derives `lut_<sanitized_machine>_d<d>` by mapping characters outside `[A-Za-z0-9_.$]` in `profile.machine` to `_` (falling back to `"machine"` if empty after trimming); explicit `template_lut_sym` values are validated strictly against the pattern after stripping any optional leading `@`. Downstream `k_resid == 0` contracts require `clean` (`id = 0`), and semantic cross-entry constraints that JSON Schema cannot express directly (`unique id` values across entries, profile-dependent `V2` distance floor `d_eff >= max(3, min(profile.t_dec_table.d_clean))`) are enforced by `synthesize_template_lut` and `V2`. `template_lut_sym` is a human-readable symbol, not an identity key. Hardware identity is bound to `profile_hash`. Duplicate `profile_hash` entries in a profile catalog are rejected at admission.
- **Rationale:** Keeps synthesized LUT artifacts physically monotonic under dropouts, conservatively sound under zero-failure Monte Carlo samples, input-agnostic across future producers, and guaranteed to pass `V2`/`V3` without weakening verifier bounds.

---

## ADR-016: Mod-2 Per-Cycle Hazard Conversion and Per-Trigger `d_eps_drop` Semantics (Amends ADR-015(2) and ADR-015(4))
- **Status:** Locked
- **Decision:** Amend `ADR-015(2)` and `ADR-015(4)` for `src/qt_ltc/physics/lut_synth.py` and downstream empirical hardware calibrations:
  1. **Mod-2 `per_cycle_hazard(p_total, rounds)` (`ADR-015(2)` amendment):** Reject non-finite values, `p_total < 0.0`, or `p_total > 1.0` (alongside non-plain-int/non-positive `rounds`) with structured `LtcError(ErrorCode.CLI_IO_ERROR)`. Define the piecewise binary-parity per-cycle conversion as:
     - `p_total <= 0.0` $\to$ `0.0` (preserving `max(1e-300, ...)` at `p_cyc` emission sites so `V2_INVALID_P_CYC` passes conservatively),
     - `0.0 < p_total < 0.5` $\to$ `0.5 * (1.0 - (1.0 - 2.0 * p_total) ** (1.0 / rounds))`,
     - `p_total >= 0.5` $\to$ `0.5` (continuous at `0.5-`, matching complete logical parity randomization and remaining fail-closed for all admitted budgets `eps_max < 0.5`).
  2. **Per-trigger `d_eps_drop` semantics (`ADR-015(4)` amendment):** Remove `per_cycle_hazard(..., rounds)` scaling from `d_eps_drop`. Because runtime supervisor transitions (`fsm.py`, `fence.py`, `zenodo_replay.py`) debit `d_eps_drop` once per late/overweight trigger event (`w > w_cut` or timed-out epoch window), and empirical Google Willow hardware diagnostics (`track2_clustering_and_estimators.json`, `50,000` shots each at `d=5,7`, `R=30`) establish that `99.84%–100%` of exceedance triggers occur as isolated single-round (`run_length = 1`) spikes capturing any local `[t-1, t, t+1]` correlated spillover once per burst event:
     - When `n_tail >= 100` (and for empirical hardware calibration with `n_burst >= 100`), set `d_eps_drop = min(0.5, wilson_ucb(k_tail_fail, n_tail))` (`z = 1.959963984540054`), a conservative Wilson 95% upper confidence bound on observed shot-level tail-conditioned failure risk, which dominates the single-burst per-round excess under the single-round mod-2 model (`E_burst >= p_burst >= p_burst - p_clean` for `p_burst <= 0.5`) and preserves monotonicity under compound multi-burst debits.
  3. **Fail-closed `< 100` tail fallback policy:** When `n_tail < 100`, set `d_eps_drop = min(0.5, wilson_ucb(k_raw_fail, shots))` with `used_tail_fallback = True` retained in `TemplateSynthesisStats`. At `alpha_cut = 1e-5` and `rounds = 30`, reaching `n_tail >= 100` (~`2.9e-4` tail probability per shot) requires roughly `~3.5e5` shots; routine `10k–50k`-shot synthetic `qt-ltc synth-lut` runs invoke this fail-closed ceiling (`~0.5`) by design until higher shot budgets or empirical hardware traces supply `n_tail >= 100`.
- **Rationale:** Matches physical Z/X observable parity accumulation over `rounds` QEC cycles, eliminates unphysical `1 / rounds` under-debiting on per-trigger `d_eps_drop`, preserves continuity and fail-closed safety at complete parity randomization (`p = 0.5`), and keeps low-tail-count synthetic runs explicitly sound.

---

## ADR-017 — Dynamic Drain Horizon and Live-Component Idle-Window Semantics (Locked 2026-12-23)

- **Status:** Locked (amends runtime scheduler behavior; no change to `ADR-015`/`ADR-016`, static verifier formulas, or witness schemas).
- **Related Specs & Code:** `docs/SPEC_LTC_V1.md` (`:90-92`, `:111`, `:162`), `docs/ROADMAP.md` (`:124-127`), `src/qt_ltc/sim/simulator.py`, `src/qt_ltc/sim/types.py`, `tests/unit/test_v011_live_suffix.py`.

### Context

Two pre-existing `SimScheduler` / `_SimRuntime` limitations surfaced during Track 1 verification (`docs/ROADMAP.md:124-127`):

1. **Global planned-horizon truncation:** `_schedule_auto_events` stops emitting `VerdictOntimeEvent` at `cycle < planned_end_cycle` and `run()` declares completion at `cycle + 1 >= nominal_horizon`. A queued operation delayed by `FENCED`, `REROUTING`, or `RESETTING` stalls past `planned_end_cycle` stops receiving auto verdict events and can exit with verdict `PASS` while holding nonzero trailing `eps_suffix` (incomplete work).
2. **Unbounded pre-start and post-retirement idle debits:** `_schedule_auto_events` emits auto `VerdictOntimeEvent` debits for every component in `RUNNING`, `DEGRADED`, or `FENCED` across the entire global horizon (`cycle < planned_end_cycle`), charging cycle hazard before a component's first op starts and after its last op completes.

At the same time, `docs/SPEC_LTC_V1.md:111` and `:162` explicitly specify that `VERDICT_ONTIME` is a single debit covering both active and idle QEC cycles (defining idle stash headroom at `:90-92` as `floor((eps_remaining - eps_suffix) / sum p_cyc)`). Stopping idle debits during inter-op gaps would contradict that normative model and erase barrier/wait-cycle overhead on compiled FTQC workloads.

### Decision

1. **Dynamic Drain Horizon With Deterministic Fail-Closed Cap**
   - `planned_end_cycle` remains the nominal schedule baseline (sum of planned op latencies).
   - While any non-`ABORTED` component still has outstanding work—defined as unstarted planned ops, queued ops/events, or an active op reserve with `completed == False`—`_SimRuntime` continues advancing cycles and emitting auto `VerdictOntimeEvent` ticks for live, non-`ABORTED` components.
   - Once every non-`ABORTED` component has zero unstarted ops, zero queued ops, and no incomplete active op, the run terminates cleanly without spinning forward to consume stress events scheduled after all program work has retired.
   - **Hard cap:** If an explicit `max_cycles` argument is provided, it is the absolute cycle cap. Otherwise `_SimRuntime` computes a deterministic finite upper bound from `planned_end_cycle`, latest scheduled stress/external event cycle, remaining planned/queued op latencies, and epoch/window/recovery margin (no wall-clock or nondeterministic inputs).
   - **Fail-closed exhaustion:** Reaching the hard cap while any non-`ABORTED` component still has outstanding work (or before an active trace replay floor finishes) never returns `PASS`. The run terminates with `truncated = True` and verdict `FAIL`, recording structured audit metadata identifying horizon-cap exhaustion (`HORIZON_CAP_EXCEEDED`, including `replay_floor`, `trace_incomplete`, and per-component `incomplete_components` counts/remaining suffix). When `truncated = True`, `to_audit_log()` emits the optional `truncated` and `horizon_cap_exceeded` fields (validated by `schemas/sim_audit_log.schema.json`, including `replay_floor` and `trace_incomplete` for replay-floor-only truncation) alongside `HORIZON_CAP_EXCEEDED:...` effect records, while non-truncated runs omit both optional fields for backward compatibility.

2. **Live-Component Idle-Window Debit**
   - A component's **live allocation window** begins when its first planned operation actually executes in `_execute_op_start` (including when drained from a queue—not at cycle `0` and not while waiting in a queue before its first op starts).
   - While live and not `ABORTED`, the component receives auto `VerdictOntimeEvent` debits in states `RUNNING`, `DEGRADED`, and `FENCED`—covering both active execution cycles and idle QEC wait cycles between ops or inside `FENCED` stalls, consistent with `docs/SPEC_LTC_V1.md:111,162`.
   - **Zero-latency boundaries:** If a component's first op has `latency_cyc == 0` and additional planned or queued ops follow, the component enters the live window and remains live through the gap until its last planned op completes. If a component's only planned op has `latency_cyc == 0`, it enters and retires in the same step with zero subsequent idle auto debits. A component with zero planned ops never enters the live window and incurs no auto debits.
   - **Retirement / abort boundary:** Once a component's last planned op completes (zero unstarted, zero queued, active op `completed == True`) or the component transitions to `ABORTED`, it exits the live window permanently and receives no further auto `VerdictOntimeEvent` debits.
   - **Pause states unchanged:** Existing `REROUTING` and `RESETTING` behavior is preserved (`_schedule_auto_events` does not emit auto ontime debits during those states, live reserve `elapsed_cyc` does not decay, and `_handle_reroute_complete` continues charging `eps_reroute_hazard` on completion).
   - **Live-window scope vs. external trace replay:** Live-window gating governs **auto-scheduled** `VerdictOntimeEvent` ticks (`_schedule_auto_events`), whereas externally injected replay traces (`zenodo_replay.py`, passing `_replay_min_cycles`) intentionally apply explicit post-horizon verdicts across the full trace window as a separate trace-attribution mode (matching `tests/unit/test_m5c_replay_cli.py`).
   - **Idle budget consumption consequence:** Nominal inter-op idle gaps are not included in static `V6` `eps_suffix` (`checks_static.py:1870-1936`); live idle cycles therefore consume runtime `eps_slack` and abort deterministically via `HEADROOM_EXHAUSTED` if `eps_remaining - eps_suffix` is exhausted.

3. **Explicit Scope Boundary — Cross-Component Budgeting Deferred to `ADR-018`**
   - `ADR-017` does **not** alter `checks_static.py`, witness/QIR schemas, `lut_synth.py`, or `ComponentState.eps_remaining = eps_max` initialization.
   - Reconciling the static verifier's single module-global `eps_max` and global backward DAG `eps_suffix` with the simulator's independent per-component `eps_remaining` pools is explicitly deferred to **ADR-018** (which depends on `ADR-017`'s horizon and liveness guarantees).
   - Until `ADR-018` lands, multi-component simulations validate scheduler lifecycle, queuing, and liveness invariants only; authoritative program-level error-budget bounds remain scoped to single-component modules.

### Consequences

- Queued operations delayed past `planned_end_cycle` drain to completion when headroom suffices, ending with `eps_suffix == 0.0`, or abort/fail closed via `HEADROOM_EXHAUSTED` / `HORIZON_CAP_EXCEEDED` instead of silently returning `PASS`.
- Multi-component schedules no longer over-debit unstarted or already-retired components, while faithfully charging live components during inter-op and `FENCED` waits.
- `tests/unit/test_v011_live_suffix.py:507-562` (which pinned the old pre-start debit and horizon-truncation `PASS` behaviors) is updated to assert the `ADR-017` lifecycle rules.

---

## ADR-018 — Module-Global Shared Runtime Budget, Program-Wide Suffix Frontier, Single Physical-Cycle Debit, and Module-Fatal Tier-4 Abort (Locked 2026-12-24)

**Status:** Locked (reconciles runtime multi-component accounting with the static module-global `ltc` v1.0 contract; no changes to `checks_static.py`, `witness_bundle.schema.json`, `qir/`, or `ADR-015`/`ADR-016`/`ADR-017`).
**Related Specs & Code:** `docs/SPEC_LTC_V1.md` (`:90-92`, `:111`, `:142`, `:162`), `docs/DECISIONS.md` (`ADR-017`), `src/qt_ltc/sim/{simulator.py,fsm.py,types.py,zenodo_replay.py}`, `schemas/sim_audit_log.schema.json`, `tests/unit/{test_m5c_replay_cli.py,test_v011_live_suffix.py,test_v020_adr017_scheduler.py,test_v020_adr018_budget.py}`.

### Context

The static `ltc` v1.0 compiler pipeline (`checks_static.py`, `pass_hazard.py`, `gate.py`, `witness_bundle.schema.json`, and the 12-slot `!qir.ltc.admitted` tuple) models error budget (`ltc.eps_max`), active patch count (`ltc.active_patches`), and backward DAG reserve (`eps_suffix`) strictly as module-global scalars under a single program failure bound $P_{\text{fail}} \le \varepsilon_{\max}$.

Prior to `ADR-018`, `_SimRuntime` violated this contract on multi-component modules in four ways:
1. `_initial_component()` cloned `eps_max` independently onto every `ComponentState`, granting $C \cdot \varepsilon_{\max}$ total runtime capacity so two components could each consume $0.6\,\varepsilon_{\max}$ and still return `PASS`.
2. Each component maintained a local `eps_suffix` instead of a single program-wide reserve matching the static DAG frontier.
3. `_schedule_auto_events()` and `replay_zenodo_slice()` emitted per-component `VerdictOntimeEvent` / `VerdictLateEvent` records on every cycle, charging $K \cdot \text{active\_patches} \cdot p_{\text{cyc}}$ when $K$ components were concurrently live (and duplicating single-hardware-trace replay bursts $C$ times).
4. A Tier-4 abort on one component stopped only that component while surviving components continued executing and draining budget.

### Decision (Option A — Module-Global Shared Runtime Budget)

#### 1. Shared Budget Pool Synchronization & Watermark Propagation
- `_SimRuntime` owns a single module-global `shared_eps_remaining` initialized to `module.budget.eps_max`, a single `shared_eps_suffix`, and a running `accumulated_hazards` counter initialized to `0.0`.
- **Mandatory sync boundary:** `_SimRuntime` synchronizes `state.eps_remaining = shared_eps_remaining` and `state.eps_suffix = shared_eps_suffix` before every state-mutating transition and writes back the updated pool immediately afterward across **all** transition paths:
  1. `_apply_component_event()` invoking `fsm.transition(state, event, context)`,
  2. `_execute_op_start()` (including its `HEADROOM_EXHAUSTED` check and `op.error_cost` debit),
  3. `_drain_queue()` (queued op/event releases), and
  4. `_advance_post_cycle_reserves()` and `_sync_component_lifecycle()`.
- **Debit conservation:** After every transition where `pre_eps = shared_eps_remaining` drops to `post_eps = updated_state.eps_remaining`, `_SimRuntime` records `delta = max(0.0, pre_eps - post_eps)`, sets `shared_eps_remaining = post_eps`, and adds `delta` to `accumulated_hazards` (including clamped abort debits). At run end, `eps_remaining_final == shared_eps_remaining`, every entry in `final_component_states[]` carries the synchronized `shared_eps_remaining`, truncation metadata (`_collect_horizon_cap_metadata()`) reads synchronized shared values, and `accumulated_hazards == max(0.0, eps_max - eps_remaining_final)` within floating-point tolerance (`1e-12`).
- **Watermark propagation:** Whenever a shared debit leaves the module non-aborted and `shared_eps_remaining <= admitted.eps_wc`, every live component currently in `"RUNNING"` immediately transitions to `"DEGRADED"` (components paused in `"FENCED"`, `"REROUTING"`, or `"RESETTING"` retain their active state and observe the synchronized `shared_eps_remaining` upon exit). When a previously unstarted component starts its first op while `shared_eps_remaining <= admitted.eps_wc`, it enters `"DEGRADED"` immediately upon start.

#### 2. Program-Wide `shared_eps_suffix` Frontier Algorithm
Let `planned = [op_0, ..., op_{N-1}]` be the ordered operations along the selected CFG execution path, with static per-op hazard $h_i = L_i \cdot r_{\text{cyc,resid}} + e_i$ (where $L_i = \text{op}_i.\text{latency\_cyc}$, $e_i = \text{op}_i.\text{error\_cost}$, and $r_{\text{cyc,resid}} = \text{active\_patches} \cdot p_{\text{cyc,resid}}$) and static downstream tail $D_i = \max(0.0,\ \text{op}_i.\text{eps\_suffix} - h_i)$.

Because ops are dispatched from `planned` strictly in index order $0, 1, \dots, N-1$, at any simulation instant every index $i \in \{0, \dots, N-1\}$ is in exactly one of four states: `UNSTARTED`, `QUEUED`, `ACTIVE` (with integer cycles elapsed $0 \le \text{elapsed}_i < L_i$ after $e_i$ was stripped on start), or `COMPLETED`. Let $U = \{i \mid \text{op}_i \text{ is UNSTARTED}\}$. Define the frontier index $f = \min(U)$ if $U \neq \emptyset$, else $f = N$ (so all $i < f$ are dispatched and all $i \ge f$ are `UNSTARTED`).

Define the unstarted tail reserve $T(f)$:
- If $N = 0$: $T(0) = 0.0$.
- If $f = 0$ and $N > 0$: $T(0) = \text{entry\_suffix}$ (`op_0.eps_suffix`).
- If $0 < f < N$:
  - If `op_{f-1}` is `ACTIVE` or `QUEUED` (execution has not yet exited `op_{f-1}`'s block into `op_f`'s CFG branch): $T(f) = \max(\text{op}_f.\text{eps\_suffix},\ D_{f-1})$.
  - If `op_{f-1}` is `COMPLETED` (the CFG branch to `op_f` has been resolved): $T(f) = \text{op}_f.\text{eps\_suffix}$.
- If $f = N$ (all planned ops dispatched):
  - If `op_{N-1}` is `ACTIVE` or `QUEUED`: $T(N) = D_{N-1}$.
  - If `op_{N-1}` is `COMPLETED`: $T(N) = 0.0$.

The program-wide live reserve is:
$$\text{shared\_eps\_suffix} = \sum_{i \in \text{ACTIVE}} \max(0,\ L_i - \text{elapsed}_i)\, r_{\text{cyc,resid}} \;+\; \sum_{i \in \text{QUEUED}} h_i \;+\; T(f)$$

Invariants guaranteed by construction:
- Disjoint partitioning of $\{0, \dots, f-1\}$ (`ACTIVE`/`QUEUED`/`COMPLETED`) and $\{f, \dots, N-1\}$ ($T(f)$) prevents both double-counting and premature release of worst-case CFG branch reserves on `seeded` fast branches prior to exiting the branching op.
- Reduces identically to Track 1 (`D1`) per-op live suffix decay on single-component linear schedules (including 1-op vs. 31-op equivalence).
- `shared_eps_suffix >= 0.0` at every cycle, and `shared_eps_suffix == 0.0` identically once every planned op is `COMPLETED`.

#### 3. Single Physical-Cycle `active_patches` Debit & Replay Deduplication
- **Eligible live set:** On cycle $t$, let $E_t = \{c \in \text{live\_components} \mid \text{state}[c].\text{state} \in \{\text{"RUNNING"}, \text{"DEGRADED"}, \text{"FENCED"}\}\}$, preserving `ADR-017` liveness and `REROUTING`/`RESETTING` pause semantics.
- **Single auto-cycle debit owner & explicit `VerdictOntimeEvent` single-debit guards:**
  - When $E_t \neq \emptyset$ and no explicit clean (`w <= w_cut`) `VerdictOntimeEvent` targeting an eligible component in $E_t$ is already scheduled for cycle $t$, `_schedule_auto_events()` emits **one** auto `VerdictOntimeEvent` targeting the deterministic cycle-debit owner:
    $$c^* = \arg\max_{c \in E_t} \bigl(\text{state}[c].p_{\text{cyc}},\ -c\bigr)$$
    (highest current `p_cyc`, breaking ties by lowest `component_id`, dynamically reflecting `code_convert` / reroute / reset template changes).
  - Auto `VerdictOntimeEvent` is **not** skipped on cycles with an explicit `VerdictLateEvent`, on cycles with an overweight explicit `VerdictOntimeEvent` (`w > w_cut`, which routes into `fsm._handle_late()`), or when an explicit `VerdictOntimeEvent` targets a paused/non-live/undeclared component (`not in E_t`).
  - At most **one** clean (`w <= w_cut`) `VerdictOntimeEvent` physical-cycle debit executes per cycle $t$:
    1. When an eligible clean explicit `VerdictOntimeEvent` replaces the auto tick (or when auto runs first), it debits `active_patches * max_{c in E_t}(state[c].p_cyc)` once against `shared_eps_remaining`; any subsequent clean `VerdictOntimeEvent` on the same cycle (including drained queue overlaps) is suppressed cleanly (`IGNORED_DUPLICATE_CYCLE_VERDICT`, zero debit).
    2. An explicit clean `VerdictOntimeEvent` targeting a paused component (`REROUTING`/`RESETTING`) queues FIFO normally without suppressing $E_t$'s auto tick.
    3. Direct `simulate()` (and `_SimRuntime.run()`) rejects any component-targeted stress event referencing an undeclared `component_id` (`component_id` absent from `planned`) with `ValueError("... undeclared component_id=<id>...")`, matching `replay_zenodo_slice()` `base_stress_events` validation and preventing phantom component allocation or shared-pool debits (global `HeraldEvent` and `BufferTickEvent` remain allowed). An explicit clean `VerdictOntimeEvent` targeting a non-live/retired declared component while $E_t \neq \emptyset$ is ignored (`IGNORED_NONLIVE_CLEAN_VERDICT`, zero debit).
    4. When $E_t = \emptyset$ (post-horizon trace replay), the first clean explicit `VerdictOntimeEvent` targeting a declared non-aborted component executes once using `max(p_cyc)` across non-aborted declared components (preventing post-horizon undercharging when a peer component rerouted to a higher `p_cyc`).
- **Whole-chip cycle advancement:** On any cycle $t$ where at least one physical verdict debit (`VerdictOntimeEvent` including overweight `w > w_cut` late fallback, or `VerdictLateEvent`) executes (including when both execute on cycle $t$), `_advance_post_cycle_reserves()` advances `elapsed_cyc += 1` (at most once per cycle $t$) for every active incomplete op owned by a component in $E_t$, not solely for $c^*$.
- **Watermark symmetry & same-cycle `seq` ordering:** When `VerdictLateEvent` (or overweight `VerdictOntimeEvent`) triggers `LATE_VERDICT_FALLBACK`, all live components currently in `"RUNNING"` enter `"DEGRADED"` symmetrically. If a subsequent clean `VerdictOntimeEvent` executes while `shared_eps_remaining > admitted.eps_wc` (restoring `"RUNNING"` via `fsm._watermark_state()`), all live `"DEGRADED"` components synchronize back to `"RUNNING"` together with the owner so live component states never drift across peers; once `shared_eps_remaining <= admitted.eps_wc`, all live components remain `"DEGRADED"`. Same-cycle explicit stress events execute in deterministic input order (scheduler `seq`); explicit late events scheduled before explicit clean ontime events therefore match auto-ontime + late ordering. Hazard totals are order-symmetric; final watermark state depends on whether a clean ontime follows the late event above `eps_wc`.
- **Discrete shocks remain additive:** `op.error_cost`, `EpochCommitEvent` reroute hazard, `WaitTimeoutEvent`, and explicit per-component `base_stress_events` injections remain additive debits against `shared_eps_remaining`.
- **Replay deduplication (`zenodo_replay.py`):** `replay_zenodo_slice()` emits **one** physical-round `VerdictLateEvent` or post-horizon `VerdictOntimeEvent` per trace round (never `len(component_ids)` duplicates), routed deterministically to `min(component_ids)` (since all components initialize on the same `resid_tmpl` at entry, while runtime `max(p_cyc)` cycle ownership and post-horizon `max(p_cyc)` / `DEGRADED` propagation remain module-global in `_SimRuntime`). Explicit `base_stress_events` keep independent per-component validation and additive injection semantics.

#### 4. Module-Fatal Tier-4 Abort Scope, Precedence, & Final State Representation
- **Immediate module-fatal halt:** Any Tier-4 abort (`state.state == "ABORTED"`) triggered on any component—from `_execute_op_start()` (`HEADROOM_EXHAUSTED`), `_drain_queue()`, `_apply_component_event()` (`_handle_ontime`, `_handle_late`, `_handle_wait_timeout`, `DEFECT_OUT_OF_ENVELOPE`, `PROFILE_MISMATCH_SLOWER`, reroute/fence Tier-4 paths), or `EpochCommitEvent`—halts the entire module immediately on that cycle.
- **Post-abort state & provenance:**
  - The triggering component's original Tier-4 `Incident` (carrying causing `component_id`, trigger code, and debit) is preserved verbatim.
  - All other components in `components` are synchronized to `shared_eps_remaining` and marked `state = "ABORTED"` in the final result (with a deterministic `MODULE_FATAL_ABORT:trigger_comp=<cid>,target_comp=<target>,cycle=<t>` effect record when other components were forced to abort).
  - `live_components` is cleared immediately, no subsequent auto events or later cycles execute, and `total_cycles` records the abort cycle count (matching single-component abort semantics).
- **Verdict precedence in `build_result()`:**
  1. `"FAIL"` if `guard_violations` is non-empty OR `truncated` is `True`.
  2. `"ABORTED"` if module-fatal Tier-4 abort occurred (and neither guard violations nor truncation occurred). A clean Tier-4 abort prior to hitting `max_cycles` / `_replay_min_cycles` is **not** marked `truncated` and returns `"ABORTED"`.
  3. `"PASS"` otherwise.

### Scope & Deferral
- Option B (partitioned per-component `eps_max[c]`, `active_patches[c]`, and multi-slot witness/QIR schemas) remains deferred to a future `ltc` v2.0 schema bump if multi-tenant spatially disjoint QPU scheduling is introduced.

---

## ADR-019 — Phase B Stress-Trace Transport (`ltc_stress_trace_v1`), Multi-Component Five-Op Fixture Contract, and Frontend Lowering Interface (Locked 2026-12-24)

**Status:** Locked (Step 2 implements the stress-trace transport, CLI flag, and multi-component five-op fixture suite; Step 3 implements the frontend against this locked contract on a separate branch after Step 2 merges).
**Related Specs & Code:** `docs/DECISIONS.md` (`ADR-017`, `ADR-018`), `src/qt_ltc/cli/main.py`, `src/qt_ltc/verifier/engine.py`, `src/qt_ltc/sim/types.py`, `src/qt_ltc/core/mlir_printer.py`, `schemas/sim_stress_trace.schema.json`.

### Context

With `ADR-017` (dynamic drain horizon and live-component idle-window semantics) and `ADR-018` (module-global shared runtime budget, program-wide suffix frontier, single physical-cycle `active_patches` debit, and module-fatal Tier-4 abort) merged on `main` (`a50e3da`), the runtime supervisor is ready for compiled multi-component FTQC workloads.

Two contract gaps remain before building an OpenQASM 2 / PBC frontend:
1. **No persisted stress-trace transport or CLI hook:** `qt-ltc sim` (`src/qt_ltc/cli/main.py`) supports standalone and `--replay` execution, but accepts no JSON stress-event input. Because feed-forward barriers (`FENCED` / `EpochRequestEvent` / `OpenWindow` / `EpochCommitEvent`) are driven by external stress streams rather than measurement outcomes inside the simulator, a schema-validated trace format and `--stress-events` CLI path are required for end-to-end toolchain execution.
2. **Incomplete multi-component fixture coverage:** `tests/fixtures/valid/distributed_t_gadget_tail.mlir` covers all five LTC ops, `k_resid=1`, nonzero `error_cost`, and `full_batch` seams, but only for a single component (`component_id=0`) under `stall.mode="timeout"`. Multi-component, five-op, `prefill`-mode fixtures admitted from raw unstamped MLIR must be frozen first as the acceptance oracle for the frontend.

### Decision

#### 1. Stress-Trace JSON Schema (`ltc_stress_trace_v1`) & Layering
- **Schema file:** `schemas/sim_stress_trace.schema.json` (JSON Schema Draft 2020-12, `additionalProperties: false`) defines a versioned top-level object:
  - `schema_version`: constant `"ltc_stress_trace_v1"`,
  - `events`: ordered array of strictly discriminated event records (`oneOf` keyed by `event_type`) covering all **14** stress-accepted `SimEvent` classes in `src/qt_ltc/sim/types.py`:
    1. `VerdictOntimeEvent` (`cycle`, `component_id`, `delta`, `w`)
    2. `VerdictLateEvent` (`cycle`, `component_id`, `delta`, `w`)
    3. `DefectEvent` (`cycle`, `component_id`, `delta_new`, `fault_class` in `"ancilla"|"coupler"|"data"`, `cluster_size`, `slot_phase` nullable, `slot_id` nullable, `confined_to_ancilla`, `separable`)
    4. `HeadroomExhaustedEvent` (`cycle`, `component_id`)
    5. `EpochRequestEvent` (`cycle`, `component_id`, `epoch_id`, `open_windows`)
    6. `EpochCommitEvent` (`cycle`, `component_id`, `epoch_id`, `tier2_debit`, `timed_out_windows`)
    7. `ProfileMismatchEvent` (`cycle`, `component_id`, `faster`, `new_profile_hash`, `new_D_buf_cyc`, `oldest_open_window_depth`, `latency_regressed`)
    8. `WaitTimeoutEvent` (`cycle`, `component_id`, `reason`, `confined`)
    9. `RerouteCompleteEvent` (`cycle`, `component_id`)
    10. `ResetCompleteEvent` (`cycle`, `component_id`)
    11. `Tier1DiscardEvent` (`cycle`, `component_id`, `slot_id`, `phase` in `"ISOLATED"|"MERGE_COMMITTED"|"ENTANGLED"`)
    12. `CommitSeamEvent` (`cycle`, `seam_d`, `component_id`)
    13. `HeraldEvent` (`cycle`, `f0`, `slot_id` nullable) — global event, no `component_id`
    14. `BufferTickEvent` (`cycle`) — global event, no `component_id`
- **Nested & scalar constraints:**
  - `OpenWindow` (`window_id`, `issued_depth`, plus optional defaulted `delta = []`, `w = 0`, `d_eps_drop = 0.0`, `additionalProperties: false`) is used for both `EpochRequestEvent.open_windows` and `EpochCommitEvent.timed_out_windows`.
  - Each event record has exactly one canonical `cycle` field (integer `>= 0`; no duplicate outer/inner cycle wrapper).
  - Non-negative integer bounds (`>= 0`, `<= 9007199254740991`) on `cycle`, `component_id`, `epoch_id`, `window_id`, `issued_depth`, `oldest_open_window_depth`, `w`, and array elements of `delta` and `delta_new`; positive integer bounds (`>= 1`, `<= 9007199254740991`) on `seam_d`, `new_D_buf_cyc`, `cluster_size`; non-negative finite floats (`>= 0.0`) on `tier2_debit`, `d_eps_drop`, and `f0`; booleans are strictly rejected for integer and number fields; non-finite JSON constants (`NaN`, `Infinity`, `-Infinity`) and Python non-finite floats are rejected at parse and validation time.
  - Optional fields on events with dataclass defaults (`DefectEvent`, `EpochRequestEvent`, `EpochCommitEvent`, `ProfileMismatchEvent`, `WaitTimeoutEvent` including `reason=""` for the immediate `FENCED` processing path, `CommitSeamEvent`, `HeraldEvent`, and `OpenWindow`) match the exact dataclass defaults in `src/qt_ltc/sim/types.py`.
- **Module layering & `sim/` isolation:**
  - `src/qt_ltc/sim/` remains pure stdlib with its exact file set intact (`tests/unit/test_m5a_sim_core.py:2798-2867`). No new files and no `jsonschema` imports are added inside `src/qt_ltc/sim/`.
  - `src/qt_ltc/verifier/engine.py` adds `validate_stress_trace_schema(mapping)` using the existing `_validate_with_schema` (`Draft202012Validator`) helper plus an iterative Python non-finite float guard, and exports it from `qt_ltc.verifier` (zero `sim` imports in `verifier/engine.py`).
  - `src/qt_ltc/cli/` owns JSON loading, JSON parse-constant rejection (`NaN`, `Infinity`, `-Infinity`), `validate_stress_trace_schema()` enforcement, and deterministic conversion to typed `SimEvent` dataclasses. Specifically, Draft 2020-12 JSON Schema validation (`validate_stress_trace_schema`) is paired with strict Python `int` (non-`bool`, non-`float`), finite binary64 float, and nesting-depth enforcement in the CLI stress-trace loader (`src/qt_ltc/cli/stress_trace.py`). `_validate_stress_event()` / `_normalize_stress_events()` (`simulator.py:464-624`) and `_validate_stress_component_ids()` (`ADR-018`) remain the final semantic validation layer. Note: `EpochRequestEvent` auto-schedules authoritative AWG-aligned `EpochCommitEvent`s inside the runtime (`simulator.py:1190-1219`), whereas unauthorized explicit `EpochCommitEvent`s in stress traces fail the `EpochFence` guard (`SIM_EPOCH_UNAUTHORIZED_COMMIT`), and trace events scheduled beyond final module quiescence are not reached once simulation terminates (`simulator.py:1507-1587`).

#### 2. `qt-ltc sim --stress-events <json>` CLI Contract
- Add optional `--stress-events <path>` to `qt-ltc sim` (`src/qt_ltc/cli/main.py`), included in file-existence checks alongside `--ir`, `--witness`, `--replay`, `--replay-meta`, and `--latency-model`.
- Load, schema-validate, and convert `--stress-events` before branching:
  - **Standalone mode (`--replay` omitted):** pass converted events as `stress_events=...` to `simulate(...)`. Preserve existing rejection of `--replay-meta`, non-default `--shots`, or non-zero `--shot-offset` without `--replay`.
  - **Replay mode (`--replay` provided):** pass converted events as `base_stress_events=...` to `replay_zenodo_slice(...)`.
- Missing files, malformed JSON, schema violations, and `ADR-018` undeclared `component_id` `ValueError`s fail closed with deterministic non-zero CLI exit codes via `_emit_io_error` (no partial audit output).

#### 3. Step 2 Fixture Suite Contract (`feat/v020-step2-fixtures`)
- Hand-authored, unstamped raw multi-component MLIR fixtures (zero external benchmark licensing dependencies) exercising patterns that Step 3 will emit:
  - At least two declared `component_id`s (`0`, `1`) with interleaved ops across all five LTC ops (`ltc.code_convert`, `ltc.patch_rotate`, `ltc.remote_seam_merge`, `ltc.t_inject`, `ltc.cond_clifford`) and acyclic CFG terminators.
  - `k_resid = 1` (`resid_tmpl_id >= 1`, `d_eff < d`), nonzero `error_cost` on `t_inject` and `remote_seam_merge`, `full_batch` seam batches (`batch_size >= seam_d * (2 * seam_d - 1)`), and `stall.mode = "prefill"` satisfying `V9` (`admitted_pool >= K * B(d_s)` and `last_merge_cyc + last_merge_seam_d <= T_expire_cyc`).
  - Explicit end-to-end raw-admission proof: round-tripping an unstamped multi-component five-op module through `parse_mlir` -> `canonicalize_mlir(..., blank_witness_hash=True)` -> `qt-ltc admit` -> `qt-ltc verify` -> `qir-canonical` (`.ll`/`.bc` hash parity) -> `qt-ltc sim --stress-events`.
  - Paired static `ltc_stress_trace_v1` JSON traces covering: nominal multi-component pass (shared pool sync, single physical-cycle `max(p_cyc)` owner, `eps_suffix == 0.0`), overlapping `EpochRequestEvent`/`OpenWindow`/`EpochCommitEvent` + `FENCED` queued-op drain past `planned_end_cycle`, module-fatal Tier-4 abort (`HEADROOM_EXHAUSTED` and `DEFECT_OUT_OF_ENVELOPE`), and explicit `--max-cycles` truncation (`HORIZON_CAP_EXCEEDED`).
  - Static frozen golden expectations stored on disk (never derived at test runtime from the functions under test), paired with negative mutations asserting exact `V1`–`V10c`, stress-schema, and CLI undeclared-component failure codes.

#### 4. Step 3 Frontend Interface Contract (`feat/v020-step3-frontend`, Deferred Until Step 2 Merges)
- **Location & isolation:** Implemented outside `src/qt_ltc/sim/` (e.g., `src/qt_ltc/frontend/`) using Python stdlib only (no new third-party dependencies without an ADR).
- **Inputs:**
  1. Primary: `pbc_circuit_v1` JSON (unrolled layered Pauli-Based Computation / Clifford+T schedule with explicit `component_id` assignments, seam/factory annotations, and measurement feed-forward barriers).
  2. Wrapper: Constrained OpenQASM 2 Clifford+T subset parsed by a dedicated recursive-descent lexer/parser (never regex-based IR parsing), failing closed on unsupported gates or cyclic control flow and lowering deterministically to `pbc_circuit_v1`.
  3. Hardware mapping config (`hardware_map_v1` JSON): reuses catalog/budget/policy/stall structures with explicit unit-suffixed parameters (`d`, `active_patches`, per-op `latency_cyc`, per-op `error_cost`, `D_buf_cyc`, `eps_max`, `k_resid`, template LUT reference) and a mandatory provenance tag (`willow_calibrated` vs. `synthetic`).
- **Emission:** Constructs typed `MlirModule` AST nodes and emits unstamped raw LTC MLIR strictly via `canonicalize_mlir(module, blank_witness_hash=True)` (`src/qt_ltc/core/mlir_printer.py:371`) over the closed five-op set (`full_batch` seams, acyclic CFG), paired with a schema-valid `ltc_stress_trace_v1` JSON trace.
- **Initial benchmarks:** Small unrolled `QFT`, `ripple-carry adder`, and `Trotterized Ising` circuits verified end-to-end through `frontend -> admit -> verify -> qir-canonical -> sim --stress-events`.

### Consequences

- Step 2 establishes a machine-checked JSON stress-trace transport, CLI execution path, and frozen multi-component five-op golden suite before any frontend parser code is written.
- `src/qt_ltc/sim/` stays pure stdlib and unchanged in file layout, and `ltc` v1.0 verifier/witness/QIR wire formats remain backward-compatible.

---

## ADR-020 — Phase B Step 3 Frontend Contract (`pbc_circuit_v1`, Constrained OpenQASM 2 Clifford+T Subset, `hardware_map_v1`, and `qt-ltc compile`) (Locked 2026-12-25)

**Status:** Locked (implements Step 3 of `ADR-019` on `feat/v020-step3-frontend` against `main` `9fbf2df`; zero changes to `src/qt_ltc/sim/`, `checks_static.py`, `witness_bundle.schema.json`, `qir_projection.schema.json`, or `sim_audit_log.schema.json`).
**Related Specs & Code:** `docs/DECISIONS.md` (`ADR-017`, `ADR-018`, `ADR-019`), `src/qt_ltc/core/{model.py,mlir_printer.py,constants.py}`, `src/qt_ltc/verifier/engine.py`, `src/qt_ltc/cli/{main.py,stress_trace.py}`, `src/qt_ltc/frontend/`, `schemas/{pbc_circuit,hardware_map}.schema.json`.

### Context

With `ADR-019` Step 2 (`9fbf2df`) merged, `qt-ltc` provides a schema-validated JSON stress-trace transport (`ltc_stress_trace_v1`), `qt-ltc sim --stress-events`, and a frozen multi-component five-op `prefill` baseline. Step 3 adds a pure-stdlib compiler frontend outside `src/qt_ltc/sim/` that lowers algorithmic Clifford+T / Pauli-Based Computation circuits and an explicit hardware mapping into canonical unstamped `ltc` MLIR and paired `ltc_stress_trace_v1` JSON traces for end-to-end admission, verification, QIR canonicalization, and simulation.

### Decision

#### 1. Package Boundary, Schemas, & Validators
- **Package placement:** Implement the frontend in `src/qt_ltc/frontend/` (added to `[tool.setuptools] packages` in `pyproject.toml`), using Python stdlib only. `src/qt_ltc/sim/` remains untouched and pure stdlib.
- **New JSON Schemas (Draft 2020-12, `additionalProperties: false`):**
  - `schemas/pbc_circuit.schema.json` (`schema_version: "pbc_circuit_v1"`): unrolled acyclic ordered operation list over the closed five-op LTC surface (`code_convert`, `patch_rotate`, `remote_seam_merge`, `t_inject`, `cond_clifford`), carrying `circuit_name`, `num_qubits >= 1`, `num_cbits >= 0`, `qubit_components` (explicit `qubit_index -> component_id >= 0` mapping), ordered `ops` (explicit target/control qubits, optional `gate` in the 9-gate `ALLOWED_CLIFFORD_GATES`, optional `src_d`/`dst_d`/`seam_d`, `branch_class`, optional `max_sink_cyc`), and optional `epoch_barriers` (declarative classical feed-forward rendezvous requests emitted into the paired stress trace).
  - `schemas/hardware_map.schema.json` (`schema_version: "hardware_map_v1"`): explicit unit-suffixed hardware/cost configuration carrying:
    - `provenance` in `{"synthetic", "willow_calibrated"}` (mandatory; checked-in uncalibrated configs must use `"synthetic"`),
    - `target_distance` (`d >= 3`, matching the catalog entry to satisfy `gate.py` type consistency), `seam_d` (`>= 3` and equal to `target_distance`), `lqubit_family` (`"rotated_surface" | "q412"`), `lqubit_orient` (`"xz" | "zx" | "iso"`), `factory_kind` (`"magic_t" | "magic_ccz"`), `active_patches >= 1`, `resid_tmpl_id >= 0`, `num_components >= 1`, `envelope` (matching `#ltc.envelope`),
    - `op_costs`: explicit `latency_cyc` (`int >= 0`) and `error_cost` (finite `float >= 0.0`) per LTC op class (`code_convert`, `patch_rotate`, `remote_seam_merge`, `t_inject`, `cond_clifford`),
    - `epoch_defaults`: `open_window_delta`, `open_window_w`, `open_window_d_eps_drop`, `open_window_depth_cyc` used when emitting paired `EpochRequestEvent` entries,
    - `catalog`, `budget`, `policy`, and `stall_model` payloads matching the exact shapes consumed by `qt-ltc admit` (`_parse_catalog`, `_parse_budget`, `_parse_policy`, `_parse_stall`) with zero duplicate schema definitions.
- **Schema validators (`src/qt_ltc/verifier/engine.py`):** Add `validate_pbc_circuit_schema()` and `validate_hardware_map_schema()` using `_validate_with_schema` and iterative `_find_nonfinite_float_path()`, exported from `qt_ltc.verifier` with zero `sim` imports. The frontend loaders enforce strict Python `int` (non-`bool`, non-`float`), finite binary64 floats, and `RecursionError` -> `FrontendError` depth protection matching `stress_trace.py`.

#### 2. Constrained OpenQASM 2 Clifford+T Parser & Deterministic Lowering
- **Dedicated lexer + recursive-descent parser (`src/qt_ltc/frontend/qasm2.py`):** Character-by-character tokenizer and recursive-descent parser with exact `line:col` diagnostics. Zero `re` / regex-based IR parsing.
- **Lexical & size bounds:** Strict ASCII-only identifiers (`[A-Za-z_][A-Za-z0-9_]*`), ASCII digits, integer literals capped at `MAX_QASM_INT_DIGITS = 16` and `MAX_SAFE_INT = 9007199254740991` (rejected in lexer with `FRONTEND_PARSE_ERROR`), and `qreg`/`creg` sizes bounded to `1 <= size <= MAX_QASM_REGISTER_SIZE` (`4096`, rejected with `FRONTEND_VALIDATION_ERROR`).
- **Supported subset (strictly acyclic, unrolled):**
  - Required header: `OPENQASM 2.0;`
  - Optional `include "qelib1.inc";` (any other `include` rejected fail-closed)
  - `//` line comments
  - Declarations: `qreg <ident>[<N>];`, `creg <ident>[<N>];` (`1 <= N <= 4096`, unique ASCII names)
  - Zero-parameter Clifford+T gates: `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg`, `cx` (distinct control/target required on `cx`, all indices in bounds)
  - Classical feed-forward: `if (<creg> == 1) <single_qubit_clifford> <qreg>[i];` strictly restricted to 1-bit `creg` (`size == 1`), positive single-bit equality `== 1`, and gates mapping to `ALLOWED_CLIFFORD_GATES` (`{"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg"}`).
- **Fail-closed rejections:** Wrong/missing `OPENQASM` version, parametric gates (`rx`, `ry`, `rz`, `u1`/`u2`/`u3`, `p`, `crz`), custom `gate` definitions, `opaque`, `reset`, `measure` and `barrier` (rejected explicitly with `FRONTEND_UNSUPPORTED_QASM` because the closed 5-op `ltc` v1.0 dialect has no `ltc.measure` or `ltc.barrier` op; declare external control bits via 1-bit `creg` inputs and use `t`/`tdg` for magic-state `t_inject` measurement feed-forward), multi-bit `creg` equality in `if`, inverted/non-1 equality (`if (c == 0)` or `value != 1`), non-Clifford gate under `if`, non-ASCII identifiers, out-of-range indices, duplicate register names, self-targeted `cx q[i], q[i]`, or trailing garbage tokens raise `FrontendError` (CLI non-zero exit).
- **Deterministic QASM 2 -> `pbc_circuit_v1` lowering:**
  - `t` / `tdg`: lowers to `t_inject` (using a dedicated linear `factory_slot`) followed by conditional `cond_clifford` (`S` for `t`, `Sdg` for `tdg`, driven by the `t_inject` `i1` measurement result).
  - `cx q[c], q[t]`: lowers to `remote_seam_merge` between control and target logical qubits (using a dedicated linear `full_batch` `seam_batch` with `batch_size = seam_d * (2 * seam_d - 1)`).
  - Unconditioned `h`, `s`, `sdg`, `sx`, `sxdg`, `x`, `y`, `z`, `id`: lowers to `patch_rotate` (explicitly preserving deterministic op order and per-qubit `component_id` attribution; Pauli ops tagged `branch_class="pauli_deferred"`, Clifford ops tagged `branch_class="clifford_sinkable"` with `max_sink_cyc` per mapping policy).
  - `if (<creg> == 1) <clifford> q[i]`: lowers to `cond_clifford` (`branch_class="hard_barrier"`, `cond_source="cbit"`, reading the single external `i1` bit of `<creg>`) and records an `epoch_barrier` entry so the paired `ltc_stress_trace_v1` emits a deterministic `EpochRequestEvent` at the planned start cycle.
  - Multi-component assignment: deterministic contiguous block partition across `min(num_components, num_qubits)`, ensuring multi-qubit benchmarks span `component_id`s `0..C-1` reproducibly.

#### 3. AST-Backed MLIR Emission & `qt-ltc compile` CLI
- **Structured AST emission (`src/qt_ltc/frontend/lowering.py`):** Builds typed `MlirModule` / `MlirFunc` / `MlirBlock` / `MlirOp` nodes (`src/qt_ltc/core/model.py`) with:
  - `lower_qasm2_to_pbc()` and `compile_pbc_to_ltc()` enforce full semantic validation on direct Python API inputs as well as CLI/file inputs (never relying on parser or JSON loader preconditions alone),
  - emitted `pbc_dict` validated against `schemas/pbc_circuit.schema.json` before returning/writing artifacts,
  - `hw_map.seam_d == hw_map.target_distance` enforced in `validate_hardware_map_schema()`, loader, and lowering,
  - `code_convert.src_d == cur_ty.d` chain validation against the live qubit distance before emitting `ltc.code_convert` (and live `dst_d`/`dst_orient` propagation to downstream ops),
  - `t_inject.result_cbit` SSA binding: pre-scans ops in execution order so external `%c_j : i1` function parameters are created only for bits read by `cond_source="cbit"` *prior* to any `t_inject` write; `t_inject(result_cbit=j)` updates `cbit_ssa[j]` to its `%tbit_*` `i1` SSA result so downstream `cond_source="cbit"` consumes the produced bit directly,
  - void return convention verified in Phase 1 (`func.func (...) -> ()` with `result_types=()`, entry block `^bb0` args mirroring `func.params`, and 0-operand `func.return` terminator, passing `admit`, `verify` `.ll`/`.bc`, `qir-canonical --strip-witness-hash`, and `sim` cleanly without artificial multi-qubit collapse),
  - one distinct `%fac_k : !ltc.factory_slot<...>` parameter per `t_inject` and one distinct `%batch_m : !ltc.seam_batch<..., mode="full_batch", batch_size=seam_d*(2*seam_d-1)>` parameter per `remote_seam_merge` (`V8` linearity),
  - placeholder `("eps_suffix", 0.0)` on every raw `ltc.*` op,
  - unstamped placeholder `admitted` fields (`D_buf_cyc`, `H_max_cyc`, `spec_cap_cyc`, `admitted_pool`, `eps_wc=0.0`, `eps_slack=0.0`, `witness_hash=""`) and `schedule_verified = False` in `<stem>_raw.mlir`; these placeholders are overwritten by `qt-ltc admit` and must not be treated as admitted metrics,
  - canonical text emitted strictly via `canonicalize_mlir(module, blank_witness_hash=True)` (`src/qt_ltc/core/mlir_printer.py:371`).
- **Paired stress trace emission:** Generates a deterministic `ltc_stress_trace_v1` JSON payload validated via `validate_stress_trace_schema()` (empty `events` if no `epoch_barriers`, or deterministic `EpochRequestEvent` records at planned start cycles).
- **CLI subcommand (`qt-ltc compile`):**
  - Arguments: mutually exclusive `--pbc <json>` or `--qasm <qasm>`, required `--hw-map <json>`, required `--out-dir <dir>`, optional `--json`.
  - Error taxonomy: surfaces `FRONTEND_PARSE_ERROR`, `FRONTEND_UNSUPPORTED_QASM`, `FRONTEND_VALIDATION_ERROR`, and `FRONTEND_SCHEMA_ERROR` directly in structured error output (exit 2), reserving `CLI_IO_ERROR` for genuine I/O, OS, UTF-8, and JSON-decode failures.
  - Outputs in `--out-dir`: `<stem>_raw.mlir`, `<stem>.pbc.json`, `<stem>_stress_trace.json`, `<stem>_catalog.json`, `<stem>_budget.json`, `<stem>_policy.json`, `<stem>_stall.json`, and `<stem>_manifest.json` (carrying `provenance`, `source_provenance`, `target_distance`, `default_seam_d`, `effective_seam_ds`, SHA-256 hashes, op counts, component list, `required_pool`, and `planned_total_latency_cyc`).
  - Downstream execution works directly through the unmodified frozen toolchain: `qt-ltc admit` -> `qt-ltc verify` -> `qir-canonical` -> `qt-ltc sim --stress-events`.

#### 4. Initial Unrolled Algorithmic Benchmark Suite
- Checked-in benchmarks under `tests/fixtures/step3_benchmarks/` (all hand-authored, `"provenance": "synthetic"`):
  1. Unrolled 3-qubit `QFT` (`qft_3q.qasm`),
  2. Unrolled 4-qubit `ripple-carry adder` (`adder_4q.qasm`),
  3. Unrolled 3-qubit `Trotterized Ising` (`ising_3q.qasm`),
  4. Direct `pbc_circuit_v1` multi-component five-op benchmark (`pbc_five_op.json`, exercising `code_convert` alongside the other four ops).
- Frozen static expectations stored in `golden_expected.json` covering compile -> admit -> verify -> `qir-canonical` (`.ll`/`.bc` parity) -> `sim --stress-events`.
