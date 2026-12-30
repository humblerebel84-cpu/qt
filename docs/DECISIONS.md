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

---

## ADR-021 — Track 2A: Magic-State Cultivation Post-Selection & Retry Stress Model (Accepted / Implemented 2026-12-27)

**Status:** Accepted / Implemented (Track 2A — `tests/unit/test_v030_adr021_cultivation.py`, 11 tests); branched from `main` `714f12942afc980b0b236031a488bc137b612500` (PR `#18`, originally locked against `v0.2.1` `2a903f51225fced94642ecac048c0ff2e9ce2960`).
**Related Specs & Code:** `docs/DECISIONS.md` (`ADR-017`, `ADR-018`, `ADR-019`, `ADR-020`), `src/qt_ltc/core/jcs_hash.py` (`:11`), `src/qt_ltc/sim/__init__.py` (`:1-169`), `src/qt_ltc/sim/types.py` (`:34`, `:228`, `:248`, `:256`, `:353-449`), `src/qt_ltc/sim/buffer.py` (`:194-204`), `src/qt_ltc/sim/fsm.py` (`:156-212`, `:553-566`, `:736-767`), `src/qt_ltc/sim/simulator.py` (`:570-618`, `:711-713`, `:727`, `:813-818`, `:820`, `:923`, `:1130-1141`, `:1253-1272`, `:1319-1383`, `:1414-1435`, `:1437-1443`, `:1445-1465`, `:1492`, `:1525`, `:1568-1587`, `:1665-1670`, `:1724`, `:1754-1764`), `src/qt_ltc/sim/zenodo_replay.py` (`:146-193`, `:701-714`, `:745`, `:778-830`, `:838`), `src/qt_ltc/cli/main.py` (`:392`, `:1541`, `:1574`, `:1635`, `:1685`, `:1713`, `:1781`, `:1816`), `schemas/sim_audit_log.schema.json` (`:7`, `:108-110`, `:188-193`, `:210`, `:248-283`, `:363-380`, `:472-473`), `tests/unit/test_m5a_sim_core.py` (`:2798-2867`).

### Context

On `main` (`2a903f5`, tag `v0.2.1`), the discrete-event runtime supervisor models remote entanglement communication buffers (`HeraldEvent`, `BufferTickEvent`, `CommitSeamEvent`), single-debit cycle hazards (`VerdictOntimeEvent`), late-verdict fallbacks (`VerdictLateEvent`), and epoch write fences (`EpochRequestEvent`, `EpochCommitEvent`), but provides no model for local magic-state cultivation post-selection and retry latency on `ltc.t_inject`:

- `planned_start_cycles` (`src/qt_ltc/sim/simulator.py:711-713`) is computed statically from the prefix sum of `op.latency_cyc`, and `_schedule_cycle_cycle()` (`:1437-1443`) launches `ltc.t_inject` identically to every other op.
- `Tier1DiscardEvent` (`src/qt_ltc/sim/types.py:248`, `src/qt_ltc/sim/fsm.py:553-566`) logs `TIER1_SLOT_ROTATED` (`debit=0.0`, `ROTATE_SLOT:{slot_id}`) without delaying `ltc.t_inject` or tracking factory slots.
- `HeraldEvent` (`src/qt_ltc/sim/types.py:256`) feeds `BufferManager` remote entanglement pairs only and does not represent local magic-state factory attempts.

Track 2A adds an opt-in, deterministic, pure-stdlib cultivation post-selection and retry stress model to `qt_ltc.sim` and `qt-ltc sim` while preserving all 8 existing `ltc` v1.0 JSON schemas, the 8-file `src/qt_ltc/sim/` AST isolation lock (`tests/unit/test_m5a_sim_core.py:2798-2867`), and byte-identical `v0.2.1` behavior when disabled.

### Decision

#### 1. Model Schema, Resource Bounds, Constructor Validation, & Module Placement
- Place the frozen `CultivationModel` dataclass and strict `load_cultivation_model()` loader in `src/qt_ltc/sim/types.py` and re-export both (plus the bound constants below) in `src/qt_ltc/sim/__init__.py` (`__all__`). This preserves the exact 8-file AST lock in `tests/unit/test_m5a_sim_core.py:2798-2867`. Note the intentional placement distinction: `HeavyTailLatencyModel` lives in `src/qt_ltc/sim/zenodo_replay.py:146` because it applies only to syndrome replay, whereas `CultivationModel` applies to both single-shot `simulate()` (`src/qt_ltc/sim/simulator.py:1754`) and `replay_zenodo_slice()` (`src/qt_ltc/sim/zenodo_replay.py:701`).
- Define explicit deterministic resource ceilings (per-field **and** aggregate) to prevent untrusted JSON or programmatic inputs from triggering unbounded per-wave trial loops, excessive audit output, or `safeNonNegInt` horizon overflow (`schemas/sim_audit_log.schema.json:472-473`):
  - `MAX_PARALLEL_FACTORIES: int = 1_024`,
  - `MAX_ATTEMPT_CYC: int = 1_000_000`,
  - `MAX_INITIAL_READY_STATES: int = 1_000_000`,
  - `MAX_CULTIVATION_WAIT_CYC: int = 1_000_000`,
  - `MAX_CULTIVATION_DISCARDS_PER_OP: int = 100_000` (static aggregate cap checked when `max_wait_cyc is not None`: `max_waves_per_op * parallel_factories <= MAX_CULTIVATION_DISCARDS_PER_OP`, where `max_waves_per_op = 1` when `max_wait_cyc == 0`, else `1 + ((max_wait_cyc - 1) // attempt_cyc)`),
  - `MAX_CULTIVATION_DISCARDS_PER_RUN: int = 250_000` (runtime aggregate cap per `simulate()` invocation — covering `max_wait_cyc is None` and multi-op modules: before evaluating a wave that may emit up to `parallel_factories` discards, fail closed with `ValueError("Cultivation discard count exceeds MAX_CULTIVATION_DISCARDS_PER_RUN")` if `cultivation_discards_emitted + parallel_factories > MAX_CULTIVATION_DISCARDS_PER_RUN`).
  - Note: in multi-shot `replay_zenodo_slice()`, each shot is a separate `simulate()` invocation bounded by `MAX_CULTIVATION_DISCARDS_PER_RUN`, so total replay discards remain bounded by `len(shots) * MAX_CULTIVATION_DISCARDS_PER_RUN`.
- Exact allowed JSON keys and field domains for `CultivationModel` (reject non-object top-level JSON, deeply nested JSON raising `RecursionError`, unknown keys, missing required keys, `bool` for all numeric fields, non-finite floats / non-standard JSON constants, non-integers, integers outside the specified bounds or RFC 8785 I-JSON `[0, MAX_SAFE_INT]` bounds where `MAX_SAFE_INT = 9_007_199_254_740_991` per `src/qt_ltc/core/jcs_hash.py:11`):
  - `p_accept: float` in `(0.0, 1.0]` (required),
  - `attempt_cyc: int` in `[1, MAX_ATTEMPT_CYC]` (required),
  - `parallel_factories: int` in `[1, MAX_PARALLEL_FACTORIES]` (optional, default `1`),
  - `initial_ready_states: int` in `[0, MAX_INITIAL_READY_STATES]` (optional, default `0`),
  - `max_wait_cyc: int | None` (`None` or plain `int` in `[0, MAX_CULTIVATION_WAIT_CYC]`, optional, default `None`).
- **Direct constructor validation:** Enforce the exact same strict type, finiteness, and domain checks inside `CultivationModel.__post_init__()` (raising `ValueError` on invalid input), matching the `HeavyTailLatencyModel.__post_init__()` precedent (`src/qt_ltc/sim/zenodo_replay.py:157-193`), so programmatic callers cannot bypass `load_cultivation_model()`.
- **Disabled vs. `p_accept == 1.0` semantics:**
  - When `cultivation_model is None`: run zero cultivation logic and produce byte-identical audit logs and digests to `v0.2.1`.
  - When an active `CultivationModel` has `p_accept == 1.0`:
    - If `initial_ready_states > 0` for the gated op, ready-state consumption takes precedence **before** wave `0` (Decision 7): no wave executes, `0` RNG draws occur, `0` discards (`0`, **not** `k - 1`) are emitted, and `CULTIVATION_READY_CONSUMED:...` is emitted (not `CULTIVATION_ACCEPTED:...`).
    - If `initial_ready_states == 0`, wave `0` short-circuits RNG draws (`0` draws, `0` failed attempts, `0` active wait cycles), emits `k - 1` unselected-slot discards if `parallel_factories > 1` (for factories `f = 1..k-1`, selecting `f* = 0`), and emits `CULTIVATION_ACCEPTED:...` with `wave=0`, `factory=0`, `wait_cyc=0`.
    - **Timing-preservation scope:** Exact timing, hazard, and verdict preservation relative to disabled `v0.2.1` holds **only** when `parallel_factories == 1` **and** the target component is immediately dispatchable (`state in ("RUNNING", "DEGRADED")` with an empty `self.queues[cid]`) on the gate-open cycle. If the target component is `FENCED`, `REROUTING`, or `RESETTING`, or has a non-empty queue, unified pre-launch cursor gating intentionally diverges from disabled `v0.2.1` by holding `op_cursor` (delaying later planned ops) instead of queuing `ltc.t_inject` via `_apply_op_start()` (`src/qt_ltc/sim/simulator.py:1414-1435`).

#### 2. Scheduling — Unified Pre-Launch Cursor Gating, Launch Equation, & `schedule_shift_cyc`
- Gate **every** `ltc.t_inject` at `op_cursor` **before** `_apply_op_start()` (`src/qt_ltc/sim/simulator.py:1414`), regardless of component state (no hybrid cursor-stall / queue-hold split).
- No `ltc.t_inject` is ever placed into `self.queues[cid]` before or after the cultivation gate, so `_drain_queue()` (`src/qt_ltc/sim/simulator.py:923`) requires no cultivation barrier.
- **Exact effective launch equation:** Replace the strict equality check `planned_start_cycles[op_cursor] != cycle` (`src/qt_ltc/sim/simulator.py:1439`) with:
  ```python
  planned_start_cycles[op_cursor] + schedule_shift_cyc == cycle
  ```
  where `schedule_shift_cyc` starts at `0` for every `_SimRuntime` instance (and resets per shot in replay).
- **Single evaluation site & post-acceptance dispatch timing:**
  - Cultivation gating and dispatch release for `planned[op_cursor]` are evaluated **solely** at cycle start inside `_schedule_cycle_cycle()` (strictly before `_schedule_auto_events()` and scheduled stress events on cycle `c`).
  - Wave evaluation continues while the target component is in `RUNNING`, `DEGRADED`, or `FENCED`; it pauses in `REROUTING` and `RESETTING`.
  - If the component is in `REROUTING` or `RESETTING` on the cycle the gate opens, Wave `0` is deferred until the first non-paused cycle with active wait `w = 0`.
  - After acceptance (or `initial_ready_states` consumption), stop the cultivation timer immediately and keep `op_cursor` gated until the target component is in `RUNNING` or `DEGRADED` and `self.queues[cid]` is empty, then dispatch normally via `_apply_op_start()`. Waiting for `FENCED`, `REROUTING`, `RESETTING`, or earlier queued ops to clear after acceptance is ordinary runtime waiting and **MUST NOT** trigger `CULTIVATION_WAIT_TIMEOUT`.
  - **Same-cycle release boundary:** Because `op_cursor` is evaluated strictly at cycle start rather than mid-cycle inside `_drain_queue()` (`src/qt_ltc/sim/simulator.py:1130-1141`), if a same-cycle stress event (`RerouteCompleteEvent`, `ResetCompleteEvent`, or authorized `EpochCommitEvent`) releases component `cid` during cycle `c`, the held `ltc.t_inject` dispatches at cycle start of **`c + 1`**. This intentional 1-cycle boundary keeps a single deterministic evaluation site and exact `schedule_shift_cyc` arithmetic.
- **Exact `schedule_shift_cyc` increment rule:**
  - At cycle start on cycle `c`, when `planned_start_cycles[op_cursor] + schedule_shift_cyc == cycle` and `planned[op_cursor]` is an `ltc.t_inject` gated by cultivation:
    - If `planned[op_cursor]` **does not dispatch** at cycle `c` (still waiting for acceptance, paused in `REROUTING`/`RESETTING`, or waiting post-acceptance for `RUNNING`/`DEGRADED` + empty queue), increment `schedule_shift_cyc += 1` at the end of cycle-start gating for cycle `c` (so the gate re-evaluates at `c + 1`).
    - On the cycle `c` when `planned[op_cursor]` **actually dispatches** via `_apply_op_start()`, do **not** increment `schedule_shift_cyc`.
  - *Worked example:* With `op_0` at `planned_start_cycles[0] = 0` (`attempt_cyc = 2`) and `op_1` at `planned_start_cycles[1] = 5` on an immediately dispatchable component: wave `0` fails at `c = 0` (`schedule_shift_cyc` -> `1`), `c = 1` waits (`schedule_shift_cyc` -> `2`), wave `1` passes and dispatches at `c = 2` (`0 + 2 == 2`, `schedule_shift_cyc` stays `2`), and `op_1` launches at `5 + 2 == 7`.
- **Global shift scope:** One cultivation wait globally delays subsequent planned launches in index order (preserving contiguous dispatch and exact `ADR-018` `shared_eps_suffix` computation in `_compute_shared_eps_suffix()` at `src/qt_ltc/sim/simulator.py:727`), while already-active ops and physical-cycle stress/replay events continue unshifted.

#### 3. Liveness & `ADR-018` Single-Debit Hazard Accounting
- Strictly reuse `ADR-018`'s eligible-live single-debit owner (`_schedule_auto_events()` at `src/qt_ltc/sim/simulator.py:1445-1465` and `_eligible_live_components()` at `:813-818`, emitting one `VerdictOntimeEvent` handled by `_handle_ontime()` at `src/qt_ltc/sim/fsm.py:156-212`, charging `active_patches * max(p_cyc)` across eligible `started_components` in `RUNNING`, `DEGRADED`, or `FENCED`). Perform zero manual cultivation wait hazard debits.
- Explicit accounting across all three component states:
  1. Waiting component is unstarted and no other component is eligible live: `0.0` baseline hazard is charged.
  2. Waiting component is unstarted while another component is eligible live: the global auto-cycle debit still executes at `active_patches * max(p_cyc)` and debits the shared budget pool.
  3. Waiting component is in `REROUTING` or `RESETTING`: its cultivation timer pauses while other eligible live components continue charging the global pool normally.

#### 4. Retry `error_cost` & Physical Discard Accounting
- `op.error_cost` is debited exactly once per logical `ltc.t_inject` inside `_execute_op_start()` (`src/qt_ltc/sim/simulator.py:1319-1383`) after acceptance; failed cultivation attempts never re-debit `error_cost`.
- Every unselected or failed physical factory slot emits `Tier1DiscardEvent(cycle=cycle, component_id=cid, slot_id=slot_id, phase="ISOLATED")` (`src/qt_ltc/sim/types.py:248`), handled by `_handle_tier1_discard()` (`src/qt_ltc/sim/fsm.py:553-566`) as a Tier-1 `TIER1_SLOT_ROTATED` incident (`debit=0.0`, effect `ROTATE_SLOT:{slot_id}`).
- Accepted v1.0 detail limitation: `TIER1_SLOT_ROTATED` (`src/qt_ltc/sim/fsm.py:553-566`) does not distinguish a failed trial from an unselected surplus passing trial; both are audited identically as physical `ISOLATED` slot rotations (`debit=0.0`, `ROTATE_SLOT:{slot_id}`).

#### 5. Wave Schedule, Same-Cycle Ordering, & Timeout Boundary
- **Same-cycle ordering:** Evaluate the cultivation gate at **cycle start**, strictly before `_schedule_auto_events()` and scheduled stress events on that cycle. Within a wave evaluation for wave `r`, emit all discarded-factory `Tier1DiscardEvent` (`TIER1_SLOT_ROTATED` + `ROTATE_SLOT:{slot_id}`) records in ascending factory order `f` **first**, then emit `CULTIVATION_ACCEPTED:...` (on success) or `CULTIVATION_WAIT_TIMEOUT` (on wave-`0` timeout when `max_wait_cyc == 0`). This makes ordering among cultivation discards, acceptance/timeout, `HEADROOM_EXHAUSTED`, and same-cycle `DefectEvent` / `EpochCommitEvent` deterministic.
- **Active wait schedule:**
  - Active wait counter `w` starts at `0` when the gate opens and increments by `1` only on non-paused cycles (`RUNNING`, `DEGRADED`, and `FENCED` count; `REROUTING` and `RESETTING` do not).
  - On gate open (first non-paused cycle, `w = 0`): check `initial_ready_states` first; if empty, evaluate wave `0` at `w = 0`. If wave `0` fails and `max_wait_cyc == 0`, trigger `CULTIVATION_WAIT_TIMEOUT` immediately at `w = 0`.
  - On each subsequent non-paused cycle (`w += 1`):
    - If `max_wait_cyc is not None and w >= max_wait_cyc`: trigger `CULTIVATION_WAIT_TIMEOUT` immediately without evaluating another wave (half-open active wait window `[0, max_wait_cyc)`).
    - Else if `w % attempt_cyc == 0`: evaluate wave `r = w // attempt_cyc`.
  - Acceptance stops the cultivation timer immediately.
- **Module-fatal timeout abort & verdict precedence:** Route `CULTIVATION_WAIT_TIMEOUT` through the `ADR-018` module-fatal abort path (`_trigger_module_fatal_abort()` at `src/qt_ltc/sim/simulator.py:820`): record the triggering Tier-4 incident (`tier=4`, `kind="CULTIVATION_WAIT_TIMEOUT"`, `debit=0.0`), emit `MODULE_FATAL_ABORT` effects for all other components, and halt immediately. Per existing verdict precedence (`src/qt_ltc/sim/simulator.py:1665-1670`), final verdict is **`ABORTED`** on clean, non-truncated runs (no `guard_violations` and `truncated == False`); if `guard_violations` is non-empty or `truncated` is `True`, final verdict is **`FAIL`**. Do **not** reuse `WaitTimeoutEvent` (`src/qt_ltc/sim/types.py:228`).

#### 6. Outstanding Work Liveness
- Under unified cursor gating, the gated `ltc.t_inject` remains `UNSTARTED` (`op_cursor < len(planned_ops)`), keeping `_has_outstanding_work()` (`src/qt_ltc/sim/simulator.py:1253-1272`) true via `unstarted_ops_by_comp`; add an explicit cultivation-pending check as defense-in-depth so simulation cannot terminate prematurely with `PASS`.

#### 7. Parallel Factories, Unbanked Surplus Discards, `initial_ready_states`, & Slot-ID Namespacing
- `initial_ready_states` is a **per-`simulate()`-invocation, module-global pool** (resetting to `cultivation_model.initial_ready_states` on every `simulate()` call, including every individual shot in `replay_zenodo_slice()`, which instantiates a fresh runtime per shot at `src/qt_ltc/sim/zenodo_replay.py:778-830`). It is consumed in ascending global `op_index` order before wave `0`. Consuming a ready state launches at active wait `0`, executes `0` waves, draws `0` RNG, emits `0` discards, emits `CULTIVATION_READY_CONSUMED:...`, and is never refilled by surplus passing factories.
- Each evaluated wave `r` executes `k = parallel_factories` independent Bernoulli trials in index order `f = 0..k-1`.
- If `m >= 1` trials pass, select the lowest-index passing factory `f*`; surplus passing states remain unbanked (no cross-op magic-state memory or decay model in `ltc` v1.0).
- Emit `Tier1DiscardEvent(phase="ISOLATED")` for every unselected factory: `k` discards on a failed wave (`m = 0`), and `k - 1` discards on a successful wave (`m >= 1`, covering both failed attempts and unselected surplus passes so no physical discard goes unaudited).
- **Slot-ID counter scope, reset, & namespace policy:** Maintain **one** module-wide cultivation `slot_id` counter initialized to `0` per `_SimRuntime` / `simulate()` invocation (never reset per `ltc.t_inject` op, and automatically reset to `0` for every shot in `replay_zenodo_slice()`, which creates a fresh runtime per shot at `src/qt_ltc/sim/zenodo_replay.py:778-830`). Assign IDs monotonically (`0, 1, 2, ...`) in `(op_index, wave, f)` discard order. In `ltc` v1.0, cultivation factory slot IDs, `BufferManager` auto-allocated comm-buffer slot IDs (`src/qt_ltc/sim/buffer.py:194-204`), and externally injected `Tier1DiscardEvent` / `HeraldEvent` IDs (`src/qt_ltc/sim/types.py:248-259`, `src/qt_ltc/sim/simulator.py:570-618`) are **intentionally separate logical namespaces** sharing the non-negative integer domain (`ROTATE_SLOT:{slot_id}` is not globally unique across event classes; cross-namespace disjoint allocation is deferred to the `ltc` v2.0 RFC).
- `HeraldEvent` (`src/qt_ltc/sim/types.py:256`) remains strictly reserved for `BufferManager` remote entanglement pairs and **MUST NOT** be overloaded for cultivation.

#### 8. Determinism, Persistent Per-Op RNG, & Replay API Extension
- `simulate()` (`src/qt_ltc/sim/simulator.py:1754-1764`) is the **sole** cultivation seed-derivation source:
  - Keep `config: SimConfig = _DEFAULT_SIM_CONFIG` non-optional (`config=None` is unsupported in `simulate()`; callers must pass a `SimConfig` or omit it to use the default `SimConfig(seed=0)`).
  - Add optional keyword parameters `cultivation_model: CultivationModel | None = None` and `shot_index: int = 0` (`shot_index` validated as plain `int`, not `bool`, `>= 0` and `<= MAX_SAFE_INT`; non-`None` `cultivation_model` validated as `isinstance(..., CultivationModel)`, raising `TypeError` otherwise).
  - `effective_seed = config.seed`.
- **One persistent RNG per `ltc.t_inject` op:**
  - When the gate first evaluates waves for an op (i.e., `initial_ready_states` is empty and `p_accept < 1.0`), derive `seed_int = int.from_bytes(hashlib.sha256(f"qt-ltc:cultivation:v1:{effective_seed}:{shot_index}:{op_index}".encode("ascii")).digest()[:8], "big")` and instantiate **one** `random.Random(seed_int)` instance persisted across **all** waves evaluated for that op (do **not** re-seed per wave).
  - Draw sequentially `f = 0..k-1` per wave using `rng.random() < p_accept` (short-circuited with `0` RNG draws when `p_accept == 1.0`).
- **`replay_zenodo_slice()` API extension (`src/qt_ltc/sim/zenodo_replay.py:701-714`):**
  - Add optional keyword parameter `cultivation_model: CultivationModel | None = None`.
  - Validate programmatic callers: if `cultivation_model is not None and not isinstance(cultivation_model, CultivationModel)`, raise `TypeError` before replaying any shot.
  - Reuse the existing `sim_cfg = config if config is not None else SimConfig(seed=seed_val)` fallback (`:745`) and forward `cultivation_model=cultivation_model, shot_index=shot.shot_index` into `simulate()` (`:822-830`). `replay_zenodo_slice()` does not compute a cultivation seed independently.
- **Replay seed split:** When an explicit `config` satisfies `config.seed != seed`, `simulate()` uses `config.seed` for branch policy and cultivation, while `replay_zenodo_slice()` uses `seed` for `HeavyTailLatencyModel` sampling (`:779`), preserving backward compatibility with existing callers while keeping RNG streams strictly isolated.

#### 9. CLI & Replay Wiring
- Add optional `--cultivation-model <json>` to `qt-ltc sim` (`src/qt_ltc/cli/main.py`, alongside `--latency-model` at `:392`), wired into **both** single-shot `simulate()` (`:1685`) and `--replay` (`replay_zenodo_slice()` at `:1781`).
- Include `--cultivation-model` in the path-existence check loop (`src/qt_ltc/cli/main.py:1574`) and catch `(OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, OverflowError, RecursionError)` (matching the `RecursionError` guard in `--stress-events` at `src/qt_ltc/cli/main.py:1665-1673`) to emit `CLI_IO_ERROR` with exit code `2` (matching `--latency-model` at `:1635`). `load_cultivation_model()` likewise catches `RecursionError` and converts it to `ValueError`.
- **Exit-code semantics:** Preserve existing CLI behavior:
  - Single-shot `qt-ltc sim` (`src/qt_ltc/cli/main.py:1713`) returns `0` for `PASS` or `ABORTED` (including `CULTIVATION_WAIT_TIMEOUT`) and `1` for `FAIL` (guard violation or truncation).
  - Replay `qt-ltc sim --replay` (`src/qt_ltc/cli/main.py:1816`) returns `0` whenever `shots_invariant_violation == 0` (so cultivation-timeout shots increment `shots_aborted` and return `0`), and `1` if any shot ends in `FAIL`.

#### 10. Frozen Schema Policy, Exact Effect/Detail Formats, & Reproducibility Note
- Zero changes to any of the 8 existing JSON schemas, including `schemas/sim_audit_log.schema.json` (`additionalProperties: false` at `:7`, `input` at `:108-110`, `summary` at `:188-193`, `incidents` at `:248-283`, `effects` at `:363-380`, `sim_version = "1.0"`).
- Exact emitted record containers, string formats, field definitions, and emission cycles:
  - `CULTIVATION_READY_CONSUMED:op={op_index}:remaining={remaining_ready}` — **`SimEffectRecord`** (`effects[]` at `schemas/sim_audit_log.schema.json:363-380`, **not** an `Incident`; no tier-counter increment), with `cycle=cycle`, `component_id=op.component_id`. `op_index` is the global zero-based index into `self.planned`; `remaining_ready` is the pool count **after** decrement (`>= 0`). Emitted on the cycle the gate consumes a ready state before wave `0`.
  - `CULTIVATION_ACCEPTED:op={op_index}:wave={wave_idx}:factory={selected_factory}:wait_cyc={active_wait_cyc}` — **`SimEffectRecord`** (`effects[]` at `schemas/sim_audit_log.schema.json:363-380`, **not** an `Incident`; no tier-counter increment), with `cycle=cycle`, `component_id=op.component_id`. `op_index` is the global zero-based index into `self.planned`; `wave_idx` is the zero-based wave index (`0, 1, ...`); `selected_factory` is `f*`; `active_wait_cyc` is `w` (non-paused cycles only; `0` if wave `0` accepts on gate open). Emitted on the exact wave-acceptance cycle (including while `FENCED`, before post-acceptance dispatch wait), immediately after that wave's discard records.
  - `TIER1_SLOT_ROTATED` **`Incident`** (`incidents[]`, `tier=1`, `kind="TIER1_SLOT_ROTATED"`, `component_id=op.component_id`, `debit=0.0`, incrementing `summary.tier1_incidents` and `tier_incident_totals["tier1"]`) + `ROTATE_SLOT:{slot_id}` **`SimEffectRecord`** (`effects[]`, `cycle=cycle`, `component_id=op.component_id`) — emitted in ascending `f` order on the wave evaluation cycle for each discarded or unselected factory.
  - `CULTIVATION_WAIT_TIMEOUT` **`Incident`** (`incidents[]`, `tier=4`, `kind="CULTIVATION_WAIT_TIMEOUT"`, `component_id=op.component_id`, `debit=0.0`, incrementing `summary.tier4_incidents` and `tier_incident_totals["tier4"]`, `detail=f"op={op_index};active_wait_cyc={active_wait_cyc};max_wait_cyc={max_wait_cyc};waves={waves_evaluated}"`) — `active_wait_cyc` is the value at timeout detection (`0` when wave `0` fails and `max_wait_cyc == 0`; equal to `max_wait_cyc` once `w += 1` hits `w >= max_wait_cyc`); `waves_evaluated` counts all executed wave evaluations for this op (both failed waves and any accepting wave, excluding deferred paused cycles and ready-state consumption). Emitted on the timeout cycle via `ADR-018` module-fatal abort (after wave-`0` discards when `max_wait_cyc == 0`), alongside `MODULE_FATAL_ABORT:...` `SimEffectRecord` entries for forced-aborted peers.
- Accounting and reproducibility notes:
  - Tier-1 cultivation discards increment existing `summary.tier1_incidents` (`schemas/sim_audit_log.schema.json:193,210`) and `tier_incident_totals["tier1"]` (`src/qt_ltc/sim/zenodo_replay.py:838`).
  - Because `schemas/sim_audit_log.schema.json` `input` is frozen (`additionalProperties: false` at `:110`), `CultivationModel` parameters are not embedded in the audit log (only its incident/effect traces appear); this is an accepted v1.0 reproducibility limitation until a versioned schema update.

#### 11. Horizon Cap, Unbounded Tails, Scope Limits, & Validation Matrix
- When `max_cycles is None` (default horizon computation at `src/qt_ltc/sim/simulator.py:1525`) and `cultivation_model is not None`, add deterministic margin `n_t_inject_ops * max_wait_cyc` when `max_wait_cyc` is non-`None` (where `n_t_inject_ops` is the count of `ltc.t_inject` operations in **`self.planned`**, the selected CFG execution path produced by `_build_planned_ops()`, excluding unselected/unreachable branches). Compute `default_limit` in arbitrary-precision Python `int` and fail closed with `ValueError("Computed simulation horizon exceeds MAX_SAFE_INT")` if `default_limit > MAX_SAFE_INT` for **every** active cultivation default horizon (including `max_wait_cyc is None`, protecting `safeNonNegInt` in `schemas/sim_audit_log.schema.json:472-473`). When a caller passes an explicit `max_cycles` with `cultivation_model is not None`, validate it as a plain non-`bool` `int` in `[0, MAX_SAFE_INT]`: `default_limit` is not computed, the default-horizon overflow check does not apply, and explicit `max_cycles` overrides the default horizon and may intentionally truncate before `CULTIVATION_WAIT_TIMEOUT` (yielding `FAIL` / `HORIZON_CAP_EXCEEDED`). When `cultivation_model is None`, preserve existing `simulate()` / `_SimRuntime.run()` validation (any non-negative non-`bool` `int`, with no `MAX_SAFE_INT` ceiling; `src/qt_ltc/sim/simulator.py:1527-1528,1766-1769`) so disabled `v0.2.1` behavior remains strictly unchanged.
- When `max_wait_cyc is None`, retain the existing default horizon margin (`+ 1024` at `:1525`, subject to the active-cultivation `default_limit <= MAX_SAFE_INT` guard above). If a retry wave succeeds within the default horizon, the gate dispatches `ltc.t_inject` and the run proceeds normally (returning `PASS` on clean completion via `src/qt_ltc/sim/simulator.py:1568-1587,1666-1670`); only **if no wave is accepted first** does an unbounded retry terminate as `ABORTED` (`HEADROOM_EXHAUSTED`, if live-component baseline hazards exhaust `shared_eps_remaining` first) or `FAIL` (`HORIZON_CAP_EXCEEDED`, if no budget abort occurs before the horizon cap).
- Scope limits:
  - `_build_planned_ops()` (`src/qt_ltc/sim/simulator.py:1724`) selects CFG branches statically; runtime `%m_bit` outcomes do not steer `cf.cond_br`.
  - External `--replay` and `--stress-events` timestamps remain physical-cycle anchored while `schedule_shift_cyc` shifts later planned launches.
- Required implementation validation matrix (all must pass when Track 2A implementation lands):
  1. **Disabled byte-parity:** `cultivation_model=None` yields byte-identical audit logs and digests to `v0.2.1` and preserves existing `max_cycles` acceptance (including `max_cycles > MAX_SAFE_INT`, matching `src/qt_ltc/sim/simulator.py:1527-1528,1766-1769`).
  2. **`p_accept == 1.0` single vs. multi-factory & ready-state precedence:** `0` RNG draws, `0` failed attempts, `0` active wait cycles; exact timing/hazard/verdict preservation for `parallel_factories == 1` **when immediately dispatchable (`RUNNING`/`DEGRADED`, empty queue)**; documented cursor-hold divergence when `FENCED`/`REROUTING`/`RESETTING` or queue non-empty; `k - 1` discards for `parallel_factories > 1` with `initial_ready_states == 0`; `0` discards and `CULTIVATION_READY_CONSUMED:...` (not `CULTIVATION_ACCEPTED:...`) when `p_accept == 1.0` and `initial_ready_states > 0`.
  3. **Hand-verified positive goldens:** explicit seeded retry and `initial_ready_states` consumption traces verifying `planned_start_cycles[idx] + schedule_shift_cyc == cycle`, global `op_index`, `remaining`, `wave_idx`, `factory`, `active_wait_cyc`, `slot_id`s, and debits.
  4. **Lifecycle/pause & same-cycle release matrix:** first-op unstarted (alone -> `0.0` hazard), other-component-live while waiting (global debit runs), already-started waiting op, `FENCED` wave evaluation + post-acceptance dispatch hold (no false timeout), `REROUTING` pause (including deferred Wave `0`), `RESETTING` pause, and same-cycle stress-event release dispatching at `c + 1` with `schedule_shift_cyc` incremented on `c` only.
  5. **Single-debit conservation & exhaustion:** `error_cost` debited once per logical `ltc.t_inject`, zero manual cultivation hazard debits, `accumulated_hazards == max(0.0, eps_max - eps_remaining_final)` within `1e-12`, and `HEADROOM_EXHAUSTED` abort when baseline hazard exhausts headroom.
  6. **Timeout boundaries, module-fatal abort, & verdict precedence:** `max_wait_cyc == 0` immediate timeout on failed wave `0` (`active_wait_cyc=0`, `waves=1`), half-open `[0, max_wait_cyc)` boundary with no extra wave at `w == max_wait_cyc` (`active_wait_cyc=max_wait_cyc`), exact `CULTIVATION_WAIT_TIMEOUT` detail string, `MODULE_FATAL_ABORT` effects on peer components, verdict `ABORTED` on clean non-truncated runs, and verdict `FAIL` when combined with `guard_violations` or `truncated=True`.
  7. **Pending-work liveness, horizon cap, & unbounded success/failure:** `_has_outstanding_work()` + explicit cultivation-pending check prevent premature `PASS`; default horizon includes `n_t_inject_ops * max_wait_cyc` and rejects overflow `> MAX_SAFE_INT`; explicit `--max-cycles` truncation yields `FAIL` / `HORIZON_CAP_EXCEEDED`; `max_wait_cyc=None` covers all three outcomes (successful retry `PASS`, `HEADROOM_EXHAUSTED` `ABORTED`, and `HORIZON_CAP_EXCEEDED` `FAIL`).
  8. **Parallel factories, unbanked surplus, & slot-ID counter scope:** `k` discards on failed wave (`m = 0`), `k - 1` discards on passing wave (`m >= 1`), lowest-index `f*` selection, discard emission order strictly before `CULTIVATION_ACCEPTED` / timeout, both `CULTIVATION_READY_CONSUMED` and `CULTIVATION_ACCEPTED` verified in `effects[]` (not `incidents[]`, zero tier increment), one module-wide `slot_id` counter starting at `0` per `simulate()` (continuing monotonically across multiple `ltc.t_inject` ops in `(op_index, wave, f)` order, resetting to `0` per replay shot), and unbanked surplus (never refilling `initial_ready_states`).
  9. **Determinism, persistent multi-wave RNG, per-shot reset, & seed split:** single persistent `random.Random` per op across multiple waves (verifying wave `1` does not repeat wave `0` draws), `initial_ready_states` resetting per `simulate()` / per replay shot, single-shot vs. replay seed parity for matching `(config.seed, shot_index, op_index)`, cross-`PYTHONHASHSEED` determinism, and explicit `config.seed != seed` isolation (latency stream uses `seed`, cultivation/branch streams use `config.seed`).
  10. **Schema validation across outcomes:** every `PASS`, `ABORTED`, and `FAIL` (truncated or guard-violation) audit log validates against `schemas/sim_audit_log.schema.json`.
  11. **CLI wiring, exit codes, & I/O errors:** `--cultivation-model` validated in both single-shot and `--replay` modes; missing/unreadable/invalid-UTF-8 files, deeply nested JSON (`RecursionError`), non-object JSON, malformed JSON, unknown keys, missing required keys, wrong-type/`null`/string/list fields, `bool` values, non-finite floats, `MAX_SAFE_INT + 1`, per-field bound overflow, aggregate `MAX_CULTIVATION_DISCARDS_PER_OP` overflow, and runtime aggregate-cap `ValueError` (`MAX_CULTIVATION_DISCARDS_PER_RUN`, propagated via `src/qt_ltc/cli/main.py:1819-1825`) fail closed with `CLI_IO_ERROR` and exit code `2`; replay timeout shots increment `shots_aborted` and return exit code `0` (`FAIL` returns `1`).
  12. **Direct constructor, runtime aggregate cap, & API negative mutations:** `CultivationModel.__post_init__` rejects invalid `p_accept` (`0.0`, `< 0`, `> 1`, `NaN`, `bool`), invalid `attempt_cyc` (`0`, negative, `bool`, `> MAX_ATTEMPT_CYC`), invalid `parallel_factories` (`0`, `bool`, `> MAX_PARALLEL_FACTORIES`), invalid `initial_ready_states` (`-1`, `bool`, `> MAX_INITIAL_READY_STATES`), invalid `max_wait_cyc` (`-1`, `bool`, `> MAX_CULTIVATION_WAIT_CYC`), exact per-op aggregate boundary (`max_waves_per_op * parallel_factories == MAX_CULTIVATION_DISCARDS_PER_OP` accepted and `+1` rejected), exact per-run runtime aggregate boundary (`cultivation_discards_emitted + parallel_factories == MAX_CULTIVATION_DISCARDS_PER_RUN` accepted and `+1` rejected), invalid `shot_index` (`-1`, `bool`, `> MAX_SAFE_INT`), wrong type passed to `simulate(..., cultivation_model=...)` or `replay_zenodo_slice(..., cultivation_model=...)`, explicit `max_cycles` boundary when `cultivation_model is not None` (`MAX_SAFE_INT` accepted bypassing default-horizon overflow check; `MAX_SAFE_INT + 1` rejected with `ValueError`, while `MAX_SAFE_INT + 1` remains accepted when `cultivation_model is None`), and post-acceptance `FENCED` wait confirming no false `CULTIVATION_WAIT_TIMEOUT`.

### Consequences

- Track 2A introduces cultivation retry stress modeling strictly as an opt-in runtime capability over existing `ltc` v1.0 artifacts, with zero changes to compiler IR, witness/QIR hashes, or any of the 8 frozen JSON schemas.
- `src/qt_ltc/sim/` preserves its exact 8-file pure-stdlib isolation boundary, and `ADR-018` global budget and `shared_eps_suffix` frontier invariants remain exact.
- Accepted v1.0 limitations (`CultivationModel` parameters absent from frozen `sim_audit_log.schema.json` `input`, `TIER1_SLOT_ROTATED` not separating failed vs. unselected surplus discards, cultivation-local vs. buffer-local `slot_id` namespaces, unbanked surplus passing states, and static CFG branch choice) are tracked explicitly for future versioned schema evolution (`ltc` v2.0 RFC).

---

## ADR-022 — Track 2B: Constrained OpenQASM 3.0 Frontend (Accepted / Implemented 2026-12-28)

**Status:** Accepted / Implemented (Track 2B — `tests/unit/test_v030_adr022_qasm3.py`, 143 collected tests); branched from `main` `0fcdd22d01e836628085432fa3bcad929892c5f4` (PR `#20`, originally locked against `9c92b5ac668abaeb7cefde772c96bbad82fd9e23`).
**Related Specs & Code:** `docs/DECISIONS.md` (`ADR-019`, `ADR-020`, `ADR-021`), `src/qt_ltc/core/constants.py`, `src/qt_ltc/core/jcs_hash.py`, `src/qt_ltc/frontend/{__init__.py,types.py,qasm2.py,qasm3.py,loaders.py,lowering.py}`, `src/qt_ltc/cli/main.py`, `schemas/pbc_circuit.schema.json`, `tests/unit/{test_v020_step3_frontend.py,test_v030_adr022_qasm3.py}`.

### Context

On `main` (`9c92b5a`), `qt-ltc compile` accepts `pbc_circuit_v1` JSON (`--pbc`) and the constrained OpenQASM 2.0 Clifford+T subset (`--qasm`, `ADR-020`). OpenQASM 3.0 source files are rejected by `qasm2.py:252-263` (`OPENQASM 3.0;` -> `FRONTEND_UNSUPPORTED_QASM`), and users authoring circuits with OpenQASM 3.0 declarations (`qubit`, `bit`, `stdgates.inc`, `/* ... */` comments, and single-level `if (...) { ... }` blocks) cannot compile directly through the toolchain.

Track 2B adds a constrained, acyclic, pure-stdlib OpenQASM 3.0 frontend (`1A + 2A + 3A` design lock) that reuses the frozen `pbc_circuit_v1` lowering pipeline, preserves all 8 JSON schemas untouched, keeps `--qasm` strictly scoped to OpenQASM 2.0, and fails closed on unsupported dynamic-circuit constructs whose semantics cannot be represented soundly in `ltc` v1.0.

### Decision

#### 1. Module Layout, Architecture Lock (Option 3A — 6-File Frontend Lock), & Public API Contract
- Add a dedicated pure-stdlib module `src/qt_ltc/frontend/qasm3.py` implementing a character-by-character lexer and recursive-descent parser with exact `line:col` diagnostics, zero `re` imports, and zero third-party dependencies.
- Export the public OpenQASM 3.0 API from `src/qt_ltc/frontend/__init__.py` (`parse_qasm3`, `lower_qasm3_to_pbc`, `load_qasm3_file`, `compile_qasm3_to_ltc`, the QASM 3 AST dataclasses below, and all `MAX_QASM3_*` resource-cap constants) and wire it into `src/qt_ltc/cli/main.py` (`compile_qasm3_to_ltc()` implemented in `src/qt_ltc/frontend/lowering.py` alongside `compile_qasm2_to_ltc()`).
- Explicitly authorize updating the frontend file-set lock in `tests/unit/test_v020_step3_frontend.py:60-63` from 5 files to 6 files: `{"__init__.py", "loaders.py", "lowering.py", "qasm2.py", "qasm3.py", "types.py"}`.
- Extend the zero-`re` AST assertions in `tests/unit/test_v020_step3_frontend.py:83-84,96-97` to check `qasm3.py` as well as `qasm2.py`, and add a `NotImplementedError` AST check alongside the existing pure-stdlib, banned-external, banned-`qt_ltc.sim`, LF-only, and no-`TODO`/`FIXME`/`pass`/`...` checks across all 6 files.
- **QASM 3 AST dataclasses (frozen, `slots=True`, defined in `src/qt_ltc/frontend/qasm3.py`):**
  - `Qasm3RegDecl(kind: Literal["qubit", "bit"], name: str, is_array: bool, size: int, line: int, col: int)` (`size == 1` for scalar declarations; `1 <= size <= MAX_QASM3_REGISTER_SIZE` for array declarations).
  - `Qasm3QubitRef(name: str, index: int | None, line: int, col: int)` (`index is None` strictly for scalar `qubit` references).
  - `Qasm3BitRef(name: str, index: int | None, line: int, col: int)` (`index is None` strictly for scalar `bit` references).
  - `Qasm3GateStmt(gate: str, qubits: tuple[Qasm3QubitRef, ...], line: int, col: int)`.
  - `Qasm3IfStmt(bit_ref: Qasm3BitRef, predicate_literal: Literal["1", "true"], body: tuple[Qasm3GateStmt, ...], is_block: bool, line: int, col: int)`.
  - `type Qasm3Statement = Qasm3RegDecl | Qasm3GateStmt | Qasm3IfStmt`.
  - `Qasm3Program(version: Literal["3", "3.0"], include: str | None, qubits: dict[str, tuple[bool, int]], bits: dict[str, tuple[bool, int]], statements: tuple[Qasm3Statement, ...])` (each mapping entry stores `(is_array, size)` matching its `Qasm3RegDecl`).
- **Exact public function signatures & return types:**
  - `parse_qasm3(text: str) -> Qasm3Program` (`qasm3.py`).
  - `load_qasm3_file(path: Path | str) -> Qasm3Program` (`qasm3.py`; reads at most `MAX_QASM3_BYTES + 1` raw bytes before UTF-8 decoding, then calls `parse_qasm3()`).
  - `lower_qasm3_to_pbc(program: Qasm3Program, *, circuit_name: str, num_components: int = 2, default_max_sink_cyc: int = 9) -> tuple[PbcCircuit, dict[str, JsonValue]]` (`qasm3.py`; re-validates direct AST inputs via `_validate_qasm3_program()` and omits `"source_provenance"` from the returned `dict`).
  - `compile_pbc_to_ltc(circuit: PbcCircuit, hw_map: HardwareMap, *, manifest_source_provenance: Literal["qasm3_lowered"] | None = None) -> CompileArtifacts` (`lowering.py`; rejects any non-`None` value other than `"qasm3_lowered"` with `FrontendError("FRONTEND_VALIDATION_ERROR", ...)`).
  - `compile_qasm3_to_ltc(qasm_text: str, hw_map: HardwareMap, *, circuit_name: str, default_max_sink_cyc: int = 9) -> CompileArtifacts` (`lowering.py`, mirroring `compile_qasm2_to_ltc()` at `lowering.py:455-470`: calls `parse_qasm3(qasm_text)` -> `lower_qasm3_to_pbc(prog, circuit_name=circuit_name, num_components=hw_map.num_components, default_max_sink_cyc=default_max_sink_cyc)` -> `compile_pbc_to_ltc(circuit, hw_map, manifest_source_provenance="qasm3_lowered")`).

#### 2. Frozen Schema & Provenance Preservation (Option 1A — Zero Touch on All 8 Schemas)
- Keep all 8 schemas in `schemas/` unchanged, including `schemas/pbc_circuit.schema.json:52-58`, where `source_provenance` is optional and its enum stays `["pbc_direct", "qasm2_lowered"]`. Keep `PbcCircuit.source_provenance` typed `Literal["pbc_direct", "qasm2_lowered"]` (`src/qt_ltc/frontend/types.py:152`).
- **In-memory `PbcCircuit.source_provenance` placeholder & direct-call behavior:** Because `PbcCircuit.source_provenance` cannot hold `"qasm3_lowered"` under the frozen v1.0 schema, `lower_qasm3_to_pbc()` sets the in-memory `PbcCircuit.source_provenance` field to placeholder `"pbc_direct"` (matching `parse_pbc_circuit_mapping()`'s omitted-key default at `loaders.py:409-412`), while **omitting** `"source_provenance"` from the returned `dict`. A direct caller passing that `PbcCircuit` to `compile_pbc_to_ltc(circuit, hw_map)` without `manifest_source_provenance="qasm3_lowered"` therefore receives `"source_provenance": "pbc_direct"` (identical to reloading `<stem>.pbc.json`); callers requiring QASM 3 manifest provenance must call `compile_qasm3_to_ltc()` or pass `manifest_source_provenance="qasm3_lowered"`.
- **Round-trip trap mitigation:** `compile_pbc_to_ltc()` (`src/qt_ltc/frontend/lowering.py:63-66`) serializes `circuit` via `_pbc_to_json_dict(circuit)` and re-validates via `parse_pbc_circuit_mapping()`, which defaults an omitted `"source_provenance"` to `"pbc_direct"` (`src/qt_ltc/frontend/loaders.py:409-412`), and then re-serializes `pbc_dict` at `src/qt_ltc/frontend/lowering.py:414-415`.
  - When `manifest_source_provenance is None` (default), existing `--pbc` and `--qasm` behavior is preserved verbatim (`pbc_dict` retains `"source_provenance"` and `compile_manifest_v1` records `circuit.source_provenance`).
  - When `manifest_source_provenance == "qasm3_lowered"`, `compile_pbc_to_ltc()` omits `"source_provenance"` from both the internal validation dict (`:65-66`) and the emitted `pbc_dict` / `pbc_json_text` / `pbc_json_sha256` (`:414-415,435`), while writing `"source_provenance": "qasm3_lowered"` to `CompileArtifacts.manifest_dict` (`compile_manifest_v1`, `:422-426`) and CLI `--json` stdout (`src/qt_ltc/cli/main.py:1982`).
  - Any other non-`None` value passed to `manifest_source_provenance` raises `FrontendError("FRONTEND_VALIDATION_ERROR", ...)`.
- **Reload caveat:** Reloading a QASM 3-emitted `<stem>.pbc.json` later via `qt-ltc compile --pbc` defaults `source_provenance` to `"pbc_direct"` because `"source_provenance"` is intentionally omitted under the frozen v1.0 schema.

#### 3. CLI Surface, Bounded File Read, & Error Contract (Option 2A — Explicit `--qasm3 <path>`)
- Extend `qt-ltc compile`'s mutually exclusive required input group (`src/qt_ltc/cli/main.py:471-483`) from `--pbc | --qasm` to `--pbc | --qasm | --qasm3`.
- Keep `--qasm` strictly scoped to OpenQASM 2.0, preserving existing `OPENQASM 3.0;` rejection (`src/qt_ltc/frontend/qasm2.py:252-263,619-625` and `tests/unit/test_v020_step3_frontend.py:288`).
- Add `("--qasm3", qasm3_path)` to the path-existence check loop (`src/qt_ltc/cli/main.py:1880-1884`).
- **Mandatory bounded read in CLI `--qasm3` dispatch (`main.py:1894-1902`):** `_run_compile()` **MUST** call `load_qasm3_file(qasm3_path)` followed by `lower_qasm3_to_pbc(prog, circuit_name=stem, num_components=hw_map.num_components)` and `compile_pbc_to_ltc(circuit, hw_map, manifest_source_provenance="qasm3_lowered")` (with `stem = qasm3_path.stem`). It **MUST NOT** call `_read_text_safe()` (`main.py:68-78`, which calls unbounded `_read_bytes_safe()` at `main.py:56-65`).
- **Byte-cap vs. UTF-8 error precedence:** `load_qasm3_file()` reads at most `MAX_QASM3_BYTES + 1` bytes in binary mode (`"rb"`) and checks `len(raw_bytes) > MAX_QASM3_BYTES` **before** calling `raw_bytes.decode("utf-8")`. Oversized files therefore deterministically return `FRONTEND_PARSE_ERROR` (exit `2`) even if bytes beyond `MAX_QASM3_BYTES` are invalid UTF-8; files `<= MAX_QASM3_BYTES` containing invalid UTF-8 (or hitting `OSError`) wrap the underlying exception in `FrontendError("FRONTEND_PARSE_ERROR", ..., location=str(path))` with `__cause__` preserved so `main.py:1906-1912` maps them to `CLI_IO_ERROR` (exit `2`).
- Reuse the exact existing error codes and exit code `2` mapping (`src/qt_ltc/cli/main.py:183-210,1903-1934`): missing file/`OSError`/`UnicodeDecodeError` -> `CLI_IO_ERROR`; syntax/lexical/cap errors -> `FRONTEND_PARSE_ERROR`; unsupported QASM 3 features -> `FRONTEND_UNSUPPORTED_QASM`; schema errors -> `FRONTEND_SCHEMA_ERROR`; semantic/index/register-size/empty-program/duplicate/undeclared/type-mismatch errors -> `FRONTEND_VALIDATION_ERROR` (all exit `2`).

#### 4. Supported OpenQASM 3.0 Grammar Subset & Direct-API AST Validation
- **Header:** Required first statement `OPENQASM 3;` or `OPENQASM 3.0;`. Missing or malformed header -> `FRONTEND_PARSE_ERROR`. Any other numeric version (including `2.0`, `3.1`, `1.0`) -> `FRONTEND_UNSUPPORTED_QASM`.
- **Include:** Optional `include "stdgates.inc";`, permitted at most once and immediately after the `OPENQASM` header. **Precedence rule:** check position and duplicate count **first** (duplicate `include` or `include` after any declaration/statement -> `FRONTEND_PARSE_ERROR` regardless of filename), then check filename (`!= "stdgates.inc"` -> `FRONTEND_UNSUPPORTED_QASM`). This is intentionally stricter than `qasm2.py:284-295`, which only checks `inc_tok.value != "qelib1.inc"`.
- **Comments:** `// ...` line comments and non-nested `/* ... */` block comments (terminating at the first `*/`). Unterminated `/*` -> `FRONTEND_PARSE_ERROR`.
- **Declarations (top-level only, before use, never inside `if { ... }`):**
  - Scalar and array declarations: `qubit <ident>;`, `qubit[<N>] <ident>;`, `bit <ident>;`, `bit[<M>] <ident>;`.
  - Identifiers match ASCII `[A-Za-z_][A-Za-z0-9_]*` and must be unique across a single combined qubit-and-bit namespace (duplicate -> `FRONTEND_VALIDATION_ERROR`, matching `qasm2.py:316-321` and `test_v020_step3_frontend.py:304-305`).
  - **Reserved-word set (rejected as register identifiers with `FRONTEND_PARSE_ERROR`):** `OPENQASM`, `include`, `qubit`, `bit`, `qreg`, `creg`, `if`, `else`, `for`, `while`, `switch`, `case`, `default`, `break`, `continue`, `return`, `def`, `gate`, `defcal`, `cal`, `extern`, `measure`, `reset`, `barrier`, `delay`, `stretch`, `duration`, `box`, `input`, `output`, `const`, `let`, `int`, `uint`, `float`, `angle`, `bool`, `complex`, `array`, `ctrl`, `negctrl`, `inv`, `pow`, `true`, `false`, plus the 12 supported gate names `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg`, `cx`.
  - `1 <= N, M <= MAX_QASM3_REGISTER_SIZE` (`4096`); `total_qubits >= 1` required (`FRONTEND_VALIDATION_ERROR`).
  - Legacy `qreg` and `creg` declarations are rejected in QASM 3 mode (`FRONTEND_UNSUPPORTED_QASM`).
- **Operand & Indexing Rules:**
  - Scalar `qubit q;` referenced strictly as `q` (indexing `q[0]` -> `FRONTEND_VALIDATION_ERROR`).
  - Array `qubit[N] q;` referenced strictly as `q[i]` with `0 <= i < N` (unindexed array broadcast -> `FRONTEND_UNSUPPORTED_QASM`; out-of-bounds index -> `FRONTEND_VALIDATION_ERROR`).
  - Scalar `bit c;` referenced strictly as `c` (indexing `c[0]` -> `FRONTEND_VALIDATION_ERROR`).
  - Array `bit[M] c;` referenced strictly as `c[i]` with `0 <= i < M` (unindexed array reference in `if (...)` -> `FRONTEND_UNSUPPORTED_QASM`; out-of-bounds index -> `FRONTEND_VALIDATION_ERROR`).
- **Gates:**
  - Single-qubit gates: `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `sx`, `sxdg` (1 qubit operand). Note: `sxdg` is included explicitly as a PBC Clifford alias matching `ADR-020` alongside `stdgates.inc` gates.
  - Two-qubit gate: `cx` (2 distinct qubit operands; identical source/target -> `FRONTEND_VALIDATION_ERROR`).
- **Classical `if` Feed-Forward:**
  - Predicate: strictly `if (<single_bit_ref> == 1)` or `if (<single_bit_ref> == true)`.
  - Body: either a single single-qubit Clifford statement (`id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `sx`, `sxdg`) OR a single-level `{ ... }` block containing `>= 1` single-qubit Clifford statements (empty `{}` -> `FRONTEND_VALIDATION_ERROR`).
- **Non-empty Program Requirement:** Lowering must emit `>= 1` PBC gate op; zero-gate programs raise `FRONTEND_VALIDATION_ERROR` (matching `src/qt_ltc/frontend/qasm2.py:945-949`).
- **Direct-API AST revalidation (`_validate_qasm3_program()`):** Mirroring `_validate_qasm_program()` (`qasm2.py:618-817`) and `ADR-020` (`docs/DECISIONS.md:393`), `lower_qasm3_to_pbc()` MUST revalidate forged/direct Python `Qasm3Program` inputs without relying on `parse_qasm3()`: checking `version in ("3", "3.0")`, `include in (None, "stdgates.inc")`, dict/tuple types, `str` gate names before set/dict membership, separate tuple-vs-arity checks (never calling `len()` on non-tuples), positive plain-int `line`/`col` metadata, ASCII non-reserved unique identifiers, `isinstance(is_array, bool)` and `is_array is False ==> size == 1`, `isinstance(is_block, bool)` and `is_block is False ==> len(body) == 1`, plain non-`bool` integer bounds (`size`, `index`, `num_components >= 1`, `default_max_sink_cyc >= 0`), total qubit/cbit caps, total statement cap (`<= MAX_QASM3_STATEMENTS`), exact key-set and declaration-order equality between `program.qubits`/`program.bits` and the `Qasm3RegDecl` entries in `program.statements` (no extra, missing, or reordered entries), declaration-before-use ordering, no `Qasm3RegDecl` or nested `Qasm3IfStmt` inside `if.body` (`MAX_QASM3_BLOCK_DEPTH = 1`), operand scalar/array rules and type compatibility, explicit gate operand arity (`len(stmt.qubits) == 1` for single-qubit gates, `len(stmt.qubits) == 2` for `cx`), distinct `cx` operands, gate allowlist, `if` predicate literal in `("1", "true")`, non-empty Clifford-only `if.body`, `circuit_name` identifier format, and `>= 1` emitted gate op.

#### 5. Exhaustive Fail-Closed Rejection Table
- **Lexer token coverage for deterministic classification:** In addition to `->`, `==`, `;`, `,`, `[`, `]`, `(`, `)`, `{`, `}`, `:`, identifiers, integers, decimals, and strings, the QASM 3 lexer explicitly tokenizes `=`, `@`, `!`, `!=`, `<`, `<=`, `>`, `>=`, `&&`, `||`, and `-` (for source-level negative indices like `q[-1]` -> `FRONTEND_VALIDATION_ERROR`, rejecting `-0` likewise) so measurement assignment forms, gate modifiers (`ctrl @`, `inv @`, etc.), unsupported slice syntax (`[0:1]`), and unsupported comparison/logical predicates classify deterministically instead of failing early as unexpected-character `FRONTEND_PARSE_ERROR`.
- **Rejected with `FRONTEND_UNSUPPORTED_QASM`:**
  - Measurement syntaxes (`=` tokenized as `EQ`):
    - `c = measure q;` / `c[i] = measure q[j];` (identifier followed by `= measure`),
    - `bit c = measure q;` / `bit[N] c = measure q;` (declaration initializer `= measure`),
    - standalone `measure q;` / `measure q -> c;`.
  - Other unsupported statements/constructs: `reset`, `barrier`, `qreg`, `creg`, `else`, nested `if` inside `{ ... }`, declarations (`qubit`/`bit`) inside `if { ... }`, `for`, `while`, `switch`, `break`, `continue`, `def`, `gate`, `defcal`, `cal`, `extern`, `delay`, `stretch`, `duration`, `box`, `input`, `output`, `const`, `let`.
  - Classical type declarations: `int`, `uint`, `float`, `angle`, `bool`, `complex`.
  - Gate modifiers, parametric calls, and **all non-allowlisted gate/statement identifiers**: `ctrl`, `negctrl`, `inv`, `pow` (including `ctrl @`, `inv @`, etc. via `@` token), any parametric call (`rx(...)`, `ry(...)`, `rz(...)`, `u(...)`, `p(...)`), and any standard or unknown gate identifier outside `{"id","x","y","z","h","s","sdg","t","tdg","sx","sxdg","cx"}` (including `stdgates.inc` gates `cz`, `cy`, `ch`, `swap`, `ccx`, `cswap`, `ecr`, `gphase`, `cp`, `crx`, `cry`, `crz`, `csx`, `cu`, `rxx`, `ryy`, `rzz`, `u1`, `u2`, `u3`, matching `qasm2.py:485-489`).
  - Unsupported `if` bodies/predicates: non-Clifford gates (`t`, `tdg`, `cx`, or any non-allowlisted gate) inside `if`, unindexed array bit reference in `if`, non-`== 1`/`== true` predicates (`== 0`, `== false`, `!=`, `<`, `>`, `<=`, `>=`, `&&`, `||`, `!`, bare `if (c)`), and unindexed array gate broadcasts.
  - Unsupported `OPENQASM` versions (anything other than `3` or `3.0`) and unsupported `include` filenames (anything other than `"stdgates.inc"` when placed legally once after the header).
- **Rejected with `FRONTEND_VALIDATION_ERROR`:**
  - Duplicate register identifier (within `qubit`, within `bit`, or across both namespaces).
  - Undeclared identifier, use before declaration, or declaration/operand type mismatch (`bit` used as gate qubit operand; `qubit` used in `if` condition).
  - Scalar indexing (`q[0]`, `c[0]`), out-of-bounds array index (`i < 0` or `i >= size`), self-targeted `cx`, empty `if {}` block, zero-gate program (`location=None`, matching `qasm2.py:945-949`), register/total qubit/cbit cap violations (Section 7), forged direct-API `Qasm3GateStmt` operand-arity mismatches (`len(qubits) != 1` for single-qubit gates or `len(qubits) != 2` for `cx`), or invalid `circuit_name` / `num_components` / `default_max_sink_cyc` / `manifest_source_provenance`.
- **Rejected with `FRONTEND_PARSE_ERROR`:**
  - Non-`str` input passed directly to `parse_qasm3()`, missing or malformed header, duplicate or post-declaration `include` (checked before include filename), unterminated `/*` block comment or string literal, stray nested `{` inside `{ ... }`, source-level gate operand-arity mismatches (`x q[0], q[1];`, `cx q[0];`, missing operand — matching `qasm2.py:459-466`), stray `=`, `@`, `!`, `<`, `<=`, `>`, `>=`, `&&`, `||`, `:`, `-` outside recognized forms, reserved keyword or supported gate name used as register identifier, malformed index/delimiter/statement syntax, unexpected characters, lone UTF-16 surrogates passed directly to `parse_qasm3()`, or byte/token/statement/int-literal resource-cap violations (Section 7).
- **Why `measure` and `reset` remain rejected in `ltc` v1.0:** `ALLOWED_LTC_OPS` (`src/qt_ltc/core/constants.py:139-147`) contains only the 5 PBC ops (`ltc.code_convert`, `ltc.patch_rotate`, `ltc.remote_seam_merge`, `ltc.t_inject`, `ltc.cond_clifford`); the 4 CFG terminators (`func.return`, `cf.br`, `cf.cond_br`, `cf.switch`) are in `ALLOWED_CFG_TERMINATORS` (`:149-156`), forming `ALLOWED_MLIR_OPS` (`:160`). There is no `ltc.measure` or `ltc.reset`. Lowering `measure` or `reset` to no-ops would silently discard physical latency and error cost, violating timing-contract soundness; both remain deferred to Track 3 / `ltc` v2.0.

#### 6. Deterministic Lowering to `pbc_circuit_v1` & `EpochBarrier` Rules
- Flat qubit indices (`0..total_qubits-1`) and flat cbit indices (`0..total_cbits-1`) are assigned in declaration order.
- Qubit-to-component mapping reuses the contiguous partition helper (`_contiguous_qubit_components(total_qubits, num_components)` from `qasm2.py`).
- Exact gate-to-PBC lowering table (identical to `qasm2.py` / `ADR-020`):
  - `id`, `x`, `y`, `z` -> `patch_rotate(branch_class="pauli_deferred")`,
  - `h`, `s`, `sdg`, `sx`, `sxdg` -> `patch_rotate(branch_class="clifford_sinkable", max_sink_cyc=default_max_sink_cyc)`,
  - `cx` -> `remote_seam_merge(branch_class="hard_barrier")`,
  - `t` -> `t_inject(branch_class="hard_barrier")` + `cond_clifford(cond_source="last_t_inject", gate="S", branch_class="hard_barrier")`,
  - `tdg` -> `t_inject(branch_class="hard_barrier")` + `cond_clifford(cond_source="last_t_inject", gate="Sdg", branch_class="hard_barrier")`.
- **`if` statement & `EpochBarrier` lowering:**
  - Single-statement `if` and `{ ... }` block `if` emit contiguous `cond_clifford(cond_source="cbit", cbit=flat_cbit_idx, gate=..., qubit=flat_qubit_idx, branch_class="hard_barrier")` ops in source statement order.
  - Whereas `qasm2.py:937-943` appends one `EpochBarrier` per single-statement `if` at `op_index=len(ops)`, an OpenQASM 3 `if` statement or `{ ... }` block emits **one `EpochBarrier` anchored at the first emitted `cond_clifford` op for each distinct `component_id` touched by the `if` body**, in order of first component appearance, with monotonically increasing `epoch_id` starting at `1`. This reduces to a single barrier when all ops in an `if` block reside on one component and preserves per-component epoch fencing when a block spans multiple components.
- **Scoped QASM 2 / QASM 3 parity guarantee:** Equivalent gate sequences lower to identical `ops`, `qubit_components`, and byte-identical canonical `<stem>_raw.mlir` (`raw_mlir_sha256`). Identical `epoch_barriers` hold for single-statement `if` ports (including the ported `qft_3q`, `adder_4q`, and `ising_3q` benchmarks, each containing one single-statement `if` per `tests/unit/test_v020_step3_frontend.py:281`). For multi-statement OpenQASM 3 `if (...) { ... }` blocks, `epoch_barriers` intentionally differ from an equivalent sequence of separate single-statement OpenQASM 2 `if` lines because OpenQASM 3 emits one barrier per distinct component in the block rather than one barrier per statement (`qasm2.py:937-943`).

#### 7. Security & Resource Caps (Equality Accepted, `+1` Rejected)
- `MAX_QASM3_BYTES: int = 1_048_576` — 1 MiB UTF-8 byte ceiling. Enforced by reading at most `MAX_QASM3_BYTES + 1` bytes in `load_qasm3_file()` **before** UTF-8 decoding (and checking `len(text.encode("utf-8")) > MAX_QASM3_BYTES` in `parse_qasm3()`, wrapping `UnicodeEncodeError` from direct-API lone surrogates as `FrontendError("FRONTEND_PARSE_ERROR", ...)`). Raises `FRONTEND_PARSE_ERROR`.
- `MAX_QASM3_TOKENS: int = 100_000` — counts non-EOF tokens emitted by `_tokenize()` (whitespace, `//` line comments, and `/* ... */` block comments emit zero tokens and do **not** count). Checked before appending each non-EOF token (`len(tokens) >= MAX_QASM3_TOKENS` -> `FRONTEND_PARSE_ERROR` on token `100_001`).
- `MAX_QASM3_STATEMENTS: int = 16_384` — counts every `Qasm3RegDecl` (`qubit`/`bit` declaration), every top-level `Qasm3GateStmt`, every `Qasm3IfStmt` header (1 per `if`), and every `Qasm3GateStmt` inside an `if` body (excluding the `OPENQASM` header and optional `include "stdgates.inc";`). Exceeding `16_384` raises `FRONTEND_PARSE_ERROR` (enforced in both `_Qasm3Parser` and `_validate_qasm3_program()`).
- `MAX_QASM3_REGISTER_SIZE: int = 4096` — per declaration (`FRONTEND_VALIDATION_ERROR`).
- `MAX_QASM3_TOTAL_QUBITS: int = 4096` — sum across all `qubit` declarations (`FRONTEND_VALIDATION_ERROR`).
- `MAX_QASM3_TOTAL_CBITS: int = 4096` — sum across all `bit` declarations (`FRONTEND_VALIDATION_ERROR`).
- `MAX_QASM3_INT_DIGITS: int = 16` and integer value `<= MAX_SAFE_INT` (`9007199254740991`, `src/qt_ltc/core/jcs_hash.py:11` -> `FRONTEND_PARSE_ERROR`).
- `MAX_QASM3_BLOCK_DEPTH: int = 1` — single-level `if { ... }` only; nested `if` inside `{ ... }` -> `FRONTEND_UNSUPPORTED_QASM`, stray nested `{` inside `{ ... }` -> `FRONTEND_PARSE_ERROR`. Because the parser never recurses into nested blocks, parser `RecursionError` is eliminated structurally.

#### 8. Scope Limits
- Single basic block `^bb0` emission through `pbc_circuit_v1`; no multi-block `cf.cond_br` CFG emission.
- No `measure` or `reset` lowering, no classical expressions/arithmetic, and no dynamic measurement-driven branching.
- All items above remain deferred to Track 3 / `ltc` v2.0.

#### 9. Validation Matrix for Track 2B Implementation
1. **QASM 2 vs. QASM 3 parity:** Ported `qft_3q`, `adder_4q`, and `ising_3q` benchmarks in OpenQASM 3.0 lower to identical `ops`, `epoch_barriers` (single-statement `if`), `qubit_components`, and byte-identical `_raw.mlir` (`raw_mlir_sha256`) as their OpenQASM 2.0 counterparts; multi-statement `if { ... }` block barrier differences vs. separate QASM 2 `if` lines are explicitly asserted.
2. **Grammar & `EpochBarrier` coverage:** Scalar + array `qubit`/`bit` declarations, both `OPENQASM 3;` and `OPENQASM 3.0;`, optional single `include "stdgates.inc";`, `//` and non-nested `/* ... */` comments, single-statement and multi-statement `{ ... }` `if` blocks with `== 1` and `== true`, single-component `if` block (1 barrier) and multi-component `if` block (1 barrier per distinct component in first-appearance order, monotonic `epoch_id`), and `sxdg` alias lowering.
3. **Option 1A provenance invariants:** QASM 3-emitted `<stem>.pbc.json` omits `"source_provenance"` and passes strict `validate_pbc_circuit_schema()`; `compile_manifest_v1` and CLI `--json` stdout report `"source_provenance": "qasm3_lowered"`; reloading `<stem>.pbc.json` via `qt-ltc compile --pbc` defaults `source_provenance` to `"pbc_direct"`; direct `compile_pbc_to_ltc(qasm3_circuit, hw_map)` without `manifest_source_provenance` defaults to `"pbc_direct"`; invalid `manifest_source_provenance` raises `FRONTEND_VALIDATION_ERROR`; `--pbc` and `--qasm` provenance outputs stay unchanged.
4. **Option 2A CLI, bounded read, & end-to-end slice:** `qt-ltc compile --qasm3` invokes `load_qasm3_file()` (not `_read_text_safe()`) and completes `compile --qasm3` -> `admit` -> `verify` -> `sim` (including with `ADR-021` `--cultivation-model`); oversized file with invalid UTF-8 past byte `1_048_576` returns `FRONTEND_PARSE_ERROR` exit `2` (cap-before-decode precedence); valid-size invalid-UTF-8 and missing files return `CLI_IO_ERROR` exit `2`; `--qasm` still rejects `OPENQASM 3.0;`; `--qasm3` rejects `OPENQASM 2.0;`; mutually exclusive `--pbc`/`--qasm`/`--qasm3` combinations fail cleanly.
5. **Option 3A AST isolation:** Updated 6-file `expected_files` lock in `tests/unit/test_v020_step3_frontend.py` + zero-`re` check extended to `qasm3.py` + added `NotImplementedError` AST check alongside existing pure-stdlib, banned-external/banned-`qt_ltc.sim`, LF-only, and no-`TODO`/`FIXME`/`pass`/`...` checks across all 6 files.
6. **Negative mutations, direct-API AST forgery, & exact resource-cap boundaries:** Every rejected construct in Section 5 (including `cz`, `swap`, `ccx`, `gphase`, unknown gate names, `c = measure q;`, `bit c = measure q;`, `measure q;`, `ctrl @`, `inv @`, predicates using `!=`/`<`/`<=`/`>`/`>=`/`&&`/`||`/`!`, source-level arity errors `x q[0], q[1];` / `cx q[0];`, duplicate/undeclared/use-before-decl/type-mismatched identifiers, declarations inside `if { ... }`, scalar indexing, unindexed broadcasts, out-of-bounds indices, reserved/gate-name identifiers, empty `if {}`, zero-gate programs, duplicate/late `include` with unsupported filename precedence, unterminated `/*`, stray bare `=`/`@`/`!`/comparison/logical tokens, lone surrogates passed directly to `parse_qasm3()`, and nested `if` vs. stray nested `{`) asserts its exact `FrontendErrorCode` — asserting exact `line:col` for token/statement-level source errors, and exact code (with `location=None` where applicable, matching `qasm2.py:945-949`) for program-level and direct-API errors. Direct forged `Qasm3Program` AST calls to `lower_qasm3_to_pbc()` verify `_validate_qasm3_program()` rejects non-`bool` `is_array`/`is_block`, scalar `size != 1`, single-statement `len(body) != 1`, extra/missing/reordered `program.qubits`/`program.bits` vs. `Qasm3RegDecl` entries, wrong gate operand arity, and every other Section 4 bypass. Every cap in Section 7 (`MAX_QASM3_BYTES`, `MAX_QASM3_TOKENS` ignoring comments and EOF, `MAX_QASM3_STATEMENTS` including decls/if-headers/body-ops, `MAX_QASM3_REGISTER_SIZE`, `MAX_QASM3_TOTAL_QUBITS`, `MAX_QASM3_TOTAL_CBITS`, `MAX_QASM3_INT_DIGITS`/`MAX_SAFE_INT`, `MAX_QASM3_BLOCK_DEPTH`) verifies equality accepted and `+1` rejected.
7. **Cross-`PYTHONHASHSEED` determinism:** Identical `compile_qasm3_to_ltc()` outputs and SHA-256 digests across distinct `PYTHONHASHSEED` values.

### Consequences

- Track 2B adds constrained OpenQASM 3.0 ingestion (`--qasm3`) with zero changes to all 8 frozen JSON schemas, `src/qt_ltc/sim/`, `src/qt_ltc/verifier/`, `src/qt_ltc/admission/`, or `src/qt_ltc/qir/`.
- `src/qt_ltc/frontend/` expands cleanly from a 5-file to a 6-file pure-stdlib, regex-free AST-isolated boundary.
- QASM 3 `.pbc.json` reload provenance limitation and deferred dynamic-circuit constructs (`measure`, `reset`, `else`, multi-block `cf.cond_br`) are documented explicitly for Track 3 / `ltc` v2.0.

## ADR-023 — `ltc` v2.0 Slice 1: Versioning, Compatibility Dispatch, & Partitioned Multi-Component Contract (Locked 2026-12-30)

**Status:** Locked (design and implementation lock for `ltc` v2.0 Slice 1, RFC `§1` + `§2`; implementation pending across Slices `1A -> 1B -> 1C`); anchored to `main` `5f6bcd75180e7b753527abf0ee465b3228bf711a` / tagged `v0.3.0` (`9fc194386853d5d7d3f1cc8339449188340da5f8`). Zero code or schema files are modified by this ADR.
**Related Specs, Studies & Verified `5f6bcd7` Touchpoints:**
- `docs/RFC_LTC_V2.md` (`§1` `:46`, schema table `:72-88`, CLI opt-in `:92`, mismatch/exit rules `:98-100`, `§2` `:126`, `|C| = 1` reduction `:312-315`, diagnostic/exit map `:345-360`, acceptance matrix `:659-665`, Slice 1 order `:669`).
- `docs/TRACK1_WILLOW_LATENCY_STUDY.md` (`:85-102,135-137`), `docs/TRACK2A_CULTIVATION_STUDY.md` (`:100-112`), `docs/TRACK2C_CROSS_MODALITY_STUDY.md` (`:142,144,205-206`).
- Hardcoded `ltc` v1.0 / watermark / exit-code touchpoints verified on `5f6bcd7`:
  - `src/qt_ltc/core/model.py:169` (`ltc_version: str`)
  - `src/qt_ltc/frontend/lowering.py:371` (`ltc_version="1.0"`)
  - `src/qt_ltc/admission/witness.py:81` (`unsigned_witness["ltc_version"] = "1.0"`)
  - `src/qt_ltc/admission/gate.py:1163,1225` (`"ltc_version": "1.0"`)
  - `src/qt_ltc/verifier/checks_static.py:2484-2491` (`if module.ltc_version != "1.0":`)
  - `src/qt_ltc/verifier/engine.py:150-178` (`validate_sim_audit_log_schema`, `_find_nonfinite_float_path`)
  - `src/qt_ltc/cli/main.py:173-210,220,246,304,360,467,1034,1262-1267,1540-1552,1926-1927,2081-2085`
  - `src/qt_ltc/cli/qir_canonical.py:32,76-88,158,169`
  - `src/qt_ltc/sim/fsm.py:142-154` (`_watermark_state`, `eps_remaining <= context.admitted.eps_wc`; no hardcoded `"1.0"` version literal in `fsm.py`)
  - `src/qt_ltc/sim/simulator.py:1895` (`sim_version="1.0"`)
  - `src/qt_ltc/core/errors.py:14,16-17,51-53,76` (existing `SCHEMA_VALIDATION_FAILED`, `VERSION_UNSUPPORTED`, `CLI_IO_ERROR`, `V5_BUDGET_*`, `V5_NEGATIVE_SLACK`, `V10C_FIELD_DRIFT`)

### Context & Empirical Grounding

The frozen `ltc` v1.0 contract on `main` (`5f6bcd7`, tagged `v0.3.0` at `9fc1943`) models error budgets (`eps_max`), active patches (`active_patches`), and runtime `DEGRADED` watermarks (`eps_remaining <= eps_wc`) strictly as module-global scalars under `ADR-018`. Three merged empirical studies establish the concrete requirements motivating Slice 1:

1. **Track 1 (`docs/TRACK1_WILLOW_LATENCY_STUDY.md:85-102,135-137`):** Module-global `active_patches = num_qubits` (`3` or `4`) multiplication rejects every multi-patch configuration at `eps_max = 0.99` with `V5_BUDGET_EXCEEDED` at both `d=5` and `d=7` (e.g., `qft_3q` `d=7` `active_patches=3` gives `eps_wc = 1.234402`; `adder_4q` `d=7` `active_patches=4` gives `eps_wc = 2.029768`). Under `eps_remaining <= eps_wc`, `adder_4q` `d=7` (`eps_max = 0.99`, `eps_wc = 0.507697`) hits `1,000/1,000` clean-run `DEGRADED` flags on `clean_zero_d7` at `R0_clean_baseline`.
2. **Track 2A (`docs/TRACK2A_CULTIVATION_STUDY.md:100-112`):** Single-stream `ADR-021` cultivation waits compound directly with `eps_slack` and heavy-tail latency excursions (`134` study cells + `1` parity cell × `1,000` shots; `fail_count = 0`).
3. **Track 2C (`docs/TRACK2C_CROSS_MODALITY_STUDY.md:142,144,205-206`):** Across Part B's `120` static `V5` seam-error rows (`83` admitted / `37` rejected, `:144`), all four fixtures (`pbc_five_op`, `ising_3q`, `adder_4q`, `multicomp_five_op_prefill_raw`) report **`1,000 / 1,000` clean-run `DEGRADED` false positives** at `err = 0.05` on `L0_clean` because static `eps_max` sits within `2 × eps_wc` (`:205`). Under `L2_ln_5pct`, all four collapse identically to a **`545` pass (`545` `DEGRADED`) / `455` `HEADROOM_EXHAUSTED` cliff** (`:206`). Part B also confirms `refill_supported_in_v1 = False` (`SIM_UNSUPPORTED_SEAM_MODE`) with `batch_mode = "full_batch"` exclusivity (`:142`), and records a Go verdict for `ltc` v2.0 `D1`–`D6` with zero RFC revisions required before locking Slice 1.

`docs/RFC_LTC_V2.md` (`§1` `:46`, `§2` `:126`, acceptance matrix `:659-665`, Slice 1 scope `:669`) passed final read-only audit and merged on `main` (`3aedf3d`, PR `#24`). This ADR locks the exact Slice 1 schema boundary, CLI version-dispatch/exit-code contract, partitioned multi-component semantics, `|C| = 1` reduction theorem, sub-stage PR split (`1A -> 1B -> 1C`), and acceptance/negative-test matrix.

### Decision

#### 1. Exact Slice 1 Companion Schema Boundary (RFC `§1.2`, `:72-88,669`)

- **Created in Slice 1A (exactly 3 schemas):**
  1. `schemas/hardware_map_v2.schema.json` (`schema_version = "hardware_map_v2"`)
  2. `schemas/witness_bundle_v2.schema.json` (`ltc_version = "2.0"`)
  3. `schemas/qir_projection_v2.schema.json` (`projection_version = "qir_ltc_projection_jcs_v2"`, `module_metadata.version = "2.0"`, `!qir.ltc.admitted_v2` + `!qir.ltc.components`)
- **Reused unchanged from v1.0 (`docs/RFC_LTC_V2.md:79-80`):**
  - `schemas/profile_fingerprint.schema.json` *(unversioned; structurally validated)*
  - `schemas/template_lut.schema.json` *(unversioned; structurally validated)*
- **Frozen and untouched (all 8 existing Draft 2020-12 v1.0 schemas in `schemas/`):**
  - `hardware_map.schema.json`, `pbc_circuit.schema.json`, `profile_fingerprint.schema.json`, `qir_projection.schema.json`, `sim_audit_log.schema.json`, `sim_stress_trace.schema.json`, `template_lut.schema.json`, `witness_bundle.schema.json`.
- **Explicitly deferred (NOT created in Slice 1; `docs/RFC_LTC_V2.md:76,78,84-86`):**
  - `schemas/pbc_circuit_v2.schema.json` (RFC `§3`, Slice 2)
  - `schemas/sim_stress_trace_v2.schema.json` (RFC `§5`, Slice 3)
  - `schemas/sim_audit_log_v2.schema.json` (RFC `§5`, Slice 3)
  - `schemas/study_report_v2.schema.json` *(optional companion, RFC `§5.3`, Slice 3)*
  - `docs/SPEC_LTC_V2.md` *(future consolidated normative companion spec)*

#### 2. Exact CLI Version-Dispatch, Exit-Code Matrix, & Domain Separation (RFC `§1.2`–`§1.4`, `:92,98-100,345-348`)

- **Version flag scope (`--contract-version {1.0,2.0}`, default `"1.0"`):**
  - Added exclusively to the **5** version-gated CLI entry points: `qt-ltc compile` (`src/qt_ltc/cli/main.py:467`), `qt-ltc admit` (`:304`), `qt-ltc verify` (`:220`), `qt-ltc sim` (`:360`), and standalone `qir-canonical` (`src/qt_ltc/cli/qir_canonical.py:32`).
  - **Explicitly excluded:** `qt-ltc synth-lut` (`src/qt_ltc/cli/main.py:246`, `docs/RFC_LTC_V2.md:92`) operates strictly on reused unversioned `profile_fingerprint` and `template_lut` schemas and MUST reject `--contract-version` as an unrecognized argument (`argparse` exit `2`).
  - No implicit header-driven auto-switch into v2.0.
- **Exact marker recognition & fail-closed cross-version mixing:**
  - **v1.0 markers:** `ltc_version = "1.0"`, `projection_version = "qir_ltc_projection_jcs_v1"` or `module_metadata.version = "1.0"`, `sim_version = "1.0"`, `schema_version` in `{"hardware_map_v1", "pbc_circuit_v1", "ltc_stress_trace_v1"}`, MLIR `ltc.version = "1.0"`, LLVM/QIR `!qir.ltc.version = !{!"1.0"}`.
  - **v2.0 markers:** `ltc_version = "2.0"`, `projection_version = "qir_ltc_projection_jcs_v2"` or `module_metadata.version = "2.0"`, `sim_version = "2.0"`, `schema_version` in `{"hardware_map_v2", "pbc_circuit_v2", "ltc_stress_trace_v2", "study_report_v2"}`, MLIR `ltc.version = "2.0"`, LLVM/QIR `!qir.ltc.version = !{!"2.0"}`.
  - Any v2.0 marker under default/`1.0`, any v1.0 marker under `2.0`, or any mixed v1.0/v2.0 artifact set within one invocation fails closed with `VERSION_UNSUPPORTED` (exit `1`).
- **Locked exit-code matrix:**

| Condition | `1.0` Mode (Legacy Preserved) | `2.0` Mode (Uniform Across All 5 Entry Points) |
|---|---|---|
| `VERSION_UNSUPPORTED` | Exit `1` (`verify`, `admit`, `qir-canonical`); legacy `compile`/`sim` config paths unchanged (`src/qt_ltc/cli/main.py:173-210,1540-1552,1926-1927`) | Exit **`1`** (explicitly bypassing `_emit_io_error` on `compile` and `sim`) |
| `SCHEMA_VALIDATION_FAILED` (incl. malformed JSON syntax) | Existing v1.0 behavior preserved verbatim (`verify`, `admit`, `qir-canonical` exit `1`; legacy `compile`/`sim` config adapters exit `2` where `src/qt_ltc/cli/main.py:173-210,1540-1552,1659-1670,1775-1780,1926-1927` route through `_emit_io_error` / `_emit_frontend_error`) | Exit **`1`** (all v2.0 JSON parse/schema failures bypass `_emit_io_error`) |
| `CLI_IO_ERROR` (OS/file-read errors, invalid UTF-8, unreadable non-JSON paths) | Exit **`2`** | Exit **`2`** |
| `argparse` usage errors (e.g., `--contract-version 3.0`, `synth-lut --contract-version 2.0`) | Exit **`2`** (unstructured `argparse` stderr) | Exit **`2`** (unstructured `argparse` stderr) |

- **Cryptographic hash & RNG domain separation (`docs/RFC_LTC_V2.md:103-116`):**
  - `verified_ir_hash`: `sha256(b"qt-ltc:ir:v2\0" + mlir_generic_canonical_ssa_v2(ir, witness_hash=""))`.
  - `verified_qir_hash`: `sha256(b"qt-ltc:qir:v2\0" + jcs(qir_ltc_projection_jcs_v2(qir, witness_hash="")))`.
  - `witness_hash`: `sha256(b"qt-ltc:witness:v2\0" + jcs(witness \ {"witness_hash"}))`.
  - Cultivation RNG seed: `int.from_bytes(sha256(f"qt-ltc:cultivation:v2:{seed}:{shot_index}:{component_id}:{op_index}".encode("ascii")).digest()[:8], "big")`.
  - Replay shot latency RNG seed: `int.from_bytes(sha256(f"qt-ltc:replay_latency:v2:{seed}:{shot_index}:{channel_cid}".encode("ascii")).digest()[:8], "big")` (`channel_cid = min(component_ids)` for single-trace hardware replay).
  - Branching RNG seed (`branch_policy = "seeded"`): `int.from_bytes(sha256(f"qt-ltc:branch:v2:{seed}:{func_sym}:{decision_index}".encode("ascii")).digest()[:8], "big")` (`decision_index` 0-based traversal-order counter for terminators with `len(successors) > 1`).
  - Zero `v1_compat_rng` override flag; zero v2-only fields leak into v1.0 artifacts; running with `--contract-version 1.0` (or omitted) produces byte-identical canonical IR, QIR projections, witness hashes, audit logs, and replay summaries vs. `v0.3.0`.

#### 3. Partitioned Multi-Component Contract (`§2`) & Stage `1 / 2a / 2b` Ordering

- **Canonical MLIR / Witness / QIR multi-slot surfaces:**
  - Unstamped input MLIR carries optional `ltc.budget_defaults_v2` (expanded at admission and **removed** from admitted MLIR) and `ltc.component_inputs_v2` (sorted strictly ascending by `component_id`, plain non-negative non-`bool` integer `0 <= component_id <= MAX_SAFE_INT` matching `docs/RFC_LTC_V2.md:138`, omitted `sync_gaps` defaulting to `[]`). Omitted optional fields (`beta_fault`, `alpha_cut`, `open_window_reserve`, `watermark_policy`, `template_lut_sym`) inherit strictly from `ltc.budget_defaults_v2` at admission; if neither supplies a value, admission fails closed with `V2_WATERMARK_POLICY_INVALID` (for `watermark_policy`) or `V5_COMPONENT_BUDGET_MISSING` (for the other four fields). `open_window_reserve` equals `0.0` only when explicitly provided as `0.0` (`docs/RFC_LTC_V2.md:147,164`).
  - Admitted (stamped) MLIR carries `ltc.version = "2.0"`, `ltc.schedule_verified`, fully materialized `ltc.component_inputs_v2` (**9** fields per entry: `component_id`, `active_patches`, `eps_max`, `beta_fault`, `alpha_cut`, `open_window_reserve`, `watermark_policy`, `template_lut_sym`, `sync_gaps`), 9-slot `ltc.admitted = #ltc.admitted_contract_v2<profile_hash, admitted_d, admitted_pool, D_buf_cyc, H_max_cyc, spec_cap_cyc, T_prog_cyc, K_merges, witness_hash>` (mirrored at `!qir.ltc.admitted_v2`, with `witness_hash` blanked to `""` before hashing), and `ltc.components` / `!qir.ltc.components` (**13** fixed fields per entry: `component_id`, `active_patches`, `eps_max`, `eps_wc`, `eps_slack`, `T_prog_cyc`, `M_max`, `eps_fault_events`, `eps_tail_overflow`, `open_window_reserve`, `R_idle_static`, `watermark_policy` / `!ltc.wm.<component_id>`, `template_lut_sym`).
  - `p_cyc_resid[c] = lut[template_lut_sym[c]][ltc.resid_tmpl_id].p_cyc`; `r_cyc_resid[c] = active_patches[c] * p_cyc_resid[c]`; `T_prog_cyc[c]` is the sum across functions in module order of the longest reachable-path latency over ops with `c ∈ participants_live(op)`, plus `sum(g.len_cyc for g in sync_gaps[c])` (bounded `<= MAX_SAFE_INT`); `R_idle_static[c] = sum(g.len_cyc for g in sync_gaps[c]) * r_cyc_resid[c]`; `R_static[c] = eps_fault_events[c] + eps_tail_overflow[c] + open_window_reserve[c]`; `eps_prog[c]` is the max over functions with non-empty body blocks of `entry_eps_suffix_f[b_entry_f][c]` (default `0.0`); `eps_wc[c] = eps_prog[c] + R_static[c] + R_idle_static[c] <= eps_max[c]`; `eps_slack[c] = eps_max[c] - eps_wc[c] >= 0.0`.
  - Closed `watermark_policy[c]` (`additionalProperties: false`, three modes):
    - `"static_wc_v1_compat"` (no params): `eps_remaining[c] <= eps_wc[c]`.
    - `"slack_fraction"` (`alpha`, finite `0.0 < alpha < 1.0`): `eps_remaining[c] - eps_suffix[c] <= alpha * eps_slack[c]` *(boundary `eps_slack[c] == 0.0`: threshold `0.0` coincides with `HEADROOM_EXHAUSTED`, `docs/RFC_LTC_V2.md:236`)*.
    - `"absolute_margin"` (`margin_eps`, finite `0.0 <= margin_eps <= eps_slack[c]`): `eps_remaining[c] - eps_suffix[c] <= margin_eps` *(boundary `margin_eps == eps_slack[c]`: triggers only when all static reserves are fully consumed, `docs/RFC_LTC_V2.md:237`)*.
  - `#ltc.sync_gap` / JSON `sync_gaps`: half-open `[start_cyc, start_cyc + len_cyc)`, plain integers `0 <= start_cyc <= MAX_SAFE_INT`, `1 <= len_cyc <= MAX_SAFE_INT`, `start_cyc + len_cyc <= MAX_SAFE_INT`, sorted strictly ascending and non-overlapping (`start_cyc_k + len_cyc_k <= start_cyc_{k+1}`).
- **Deterministic verification stage ordering & tolerances (`docs/RFC_LTC_V2.md:251-254,345-360`):**
  1. **Stage 1 (JSON parse, recursive pre-schema finite-float scan, Draft 2020-12 Schema):** malformed JSON syntax, `NaN`/`Infinity`/`-Infinity`, wrong types, unknown `mode`, missing/extra keys, negative/out-of-range `component_id` (`< 0` or `> MAX_SAFE_INT` in `hardware_map_v2`, `witness_bundle_v2`, and `qir_projection_v2`), and witness JSON individual `sync_gap` bounds fail closed with `SCHEMA_VALIDATION_FAILED` (exit `1` in v2.0; never `V5_COMPONENT_BUDGET_MISSING`).
  2. **Stage 2a (Self-contained per-artifact checks):** `V2_WATERMARK_POLICY_INVALID` (missing policy with no default, unknown mode/slot, non-finite values, `alpha ∉ (0, 1)`, `margin_eps < 0.0`, or `margin_eps > eps_slack[c]` on admitted records/at admission) and `V5_SYNC_GAP_INVALID` (`start_cyc + len_cyc > MAX_SAFE_INT`, non-ascending, overlap, `T_prog_cyc[c] > MAX_SAFE_INT`, plus MLIR individual bounds); negative/out-of-range `component_id` (`< 0` or `> MAX_SAFE_INT`) fails closed as `PARSE_MLIR_SYNTAX` (exit `1`) for MLIR attributes (`ltc.component_inputs_v2`, `ltc.components`, per-op `component_id`, and `#ltc.suffix_entry<component_id = ...>` inside per-op `eps_suffix` maps, since `-1 : i64` is syntactically valid MLIR) and `SCHEMA_VALIDATION_FAILED` (exit `1`) for QIR metadata (`!qir.ltc.components`, per-op metadata including `!ltc.suf.<op_idx>`, enforced by running the Stage 1 `qir_projection_v2.schema.json` Draft 2020-12 schema check on the projection extracted from QIR metadata during Stage 2a, matching `src/qt_ltc/verifier/engine.py:357-368`, `src/qt_ltc/cli/qir_canonical.py:152-164`, and `docs/RFC_LTC_V2.md:348`) — never `V5_COMPONENT_BUDGET_MISSING`. Per-op `eps_suffix` (`#ltc.suffix_entry` / `!ltc.suf.<op_idx>`) materialization belongs to **Slice `1B`** (feeding `eps_prog[c]` and Stage 2b `(c)` `V5_DERIVED_RESERVE_MISMATCH`; Slice `2` extends it to dynamic ops and dominance-aware multi-block `V6`), while duplicate, out-of-order, or missing/extra `component_id` entries in those suffix maps fail closed at Stage 2b (`docs/RFC_LTC_V2.md:357-359,418-422`).
  3. **Stage 2b (Cross-field & paired-context checks, strictly in order; emit first failing class):**
     - `(a)` `V10C_COMPONENT_DUPLICATE_ID` (priority 1) -> `V10C_COMPONENT_ORDER_INVALID` (priority 2) -> `V10C_COMPONENT_SET_MISMATCH` (priority 3);
     - `(b)` `V10C_FIELD_DRIFT` on paired input arrays (`ltc.component_inputs_v2` ↔ `inputs.components`) and intra-artifact input-vs-admitted shared fields (`component_id`, `active_patches`, `eps_max`, `open_window_reserve`, `watermark_policy`, `template_lut_sym`);
     - `(c)` `V5_DERIVED_RESERVE_MISMATCH` paired-context recomputation using authoritative MLIR `ltc.component_inputs_v2` / `ltc.components` + stamped per-op `eps_suffix[c]` + schedule + `profile_fingerprint` + `template_lut` (skipped if `(a)` or `(b)` failed): exact integer equality for `K_merges`, `T_prog_cyc[c]`, and `M_max[c]`; float tolerance `<= 1e-12` for `eps_fault_events[c]`, `eps_tail_overflow[c]`, `R_idle_static[c]`, `eps_wc[c]`, and `eps_slack[c]`;
     - `(d)` `V10C_FIELD_DRIFT` on admitted module/component fields across MLIR, QIR, and witness (exact string/int equality; float tolerance `<= 1e-15`).
  - `V5` admission/verifier conservation diagnostics match v1.0 taxonomy per component: `V5_BUDGET_EXCEEDED` (admission gate), `V5_BUDGET_NOT_CONSERVED` (`abs((eps_wc[c] + eps_slack[c]) - eps_max[c]) > 1e-12` or non-finite), `V5_NEGATIVE_SLACK` (`eps_slack[c] < 0.0`), and `V5_COMPONENT_BUDGET_MISSING` (covers a declared `component_id` absent from `ltc.component_inputs_v2` / `ltc.components`, undeclared extra entries, or missing/unmaterialized required fields other than `watermark_policy`, `docs/RFC_LTC_V2.md:353`).
  - Existing `PARSE_MLIR_SYNTAX` (exit `1`, `docs/RFC_LTC_V2.md:349`) rejects malformed MLIR syntax and negative/out-of-range MLIR `component_id` (`< 0` or `> MAX_SAFE_INT`, including `#ltc.suffix_entry<component_id = ...>` inside per-op `eps_suffix` maps materialized in **Slice `1B`**, while duplicate/out-of-order/missing/extra suffix-map entries stay at Stage 2b per `docs/RFC_LTC_V2.md:357-359,418-422`) across `admit`, `verify`, and `sim` (out-of-range QIR metadata `component_id`, including `!ltc.suf.<op_idx>`, emits `SCHEMA_VALIDATION_FAILED`, exit `1`, via the Stage 1 `qir_projection_v2.schema.json` check run on the extracted projection during Stage 2a per `src/qt_ltc/verifier/engine.py:357-368`, `src/qt_ltc/cli/qir_canonical.py:152-164`, and `docs/RFC_LTC_V2.md:348`; neither emits `V5_COMPONENT_BUDGET_MISSING`). Both tightening `ltc.remote_seam_merge` `seam_d` (`[1, MAX_SAFE_INT]`) and present `start_cyc` / `last_merge_cyc` (`[0, MAX_SAFE_INT]`) attribute bounds **and** key-presence preservation of explicit `start_cyc = 0` (`docs/RFC_LTC_V2.md:321,495`) belong to **Slice `2`** (`RFC §4.2`), while Slice `1B` retains v1.0 `extract_merge_scalars()` / `ltc.remote_seam_merge` syntax validation (`src/qt_ltc/verifier/checks_static.py:374-376`).
- **Partitioned runtime single-debit accounting & module-fatal Tier-4 abort (`docs/RFC_LTC_V2.md:267-308`):**
  - Independent `eps_remaining[c]`, `eps_suffix[c]`, and `accumulated_hazards[c]` per `c ∈ C`; `accumulated_hazards[c] = max(0.0, eps_max[c] - eps_remaining_final[c])` (tolerance `<= 1e-12`).
  - On cycle `t`, eligible live set `E_t = {c ∈ live_components | state[c] ∈ {"RUNNING", "DEGRADED", "FENCED"}}`; each `c ∈ E_t` receives at most one clean (`w <= w_cut`) debit `active_patches[c] * state[c].p_cyc` per cycle (duplicate clean events emit `IGNORED_DUPLICATE_CYCLE_VERDICT`, zero debit). Paused components (`REROUTING`/`RESETTING`) queue clean explicit events FIFO without suppressing `E_t`; non-live declared components when `E_t != ∅` emit `IGNORED_NONLIVE_CLEAN_VERDICT`; when `E_t == ∅`, first explicit clean event per `(cycle, c)` executes once on declared non-aborted `c`; undeclared components raise `ValueError`. On any cycle `t` where at least one physical verdict debit (`VerdictOntimeEvent` including overweight `w > w_cut`, or `VerdictLateEvent`) executes, `_advance_post_cycle_reserves()` advances `elapsed_cyc += 1` **at most once per cycle `t`** for every active incomplete op owned by a component in `E_t`, excluding ops recorded in `_ops_started_after_verdict_in_cycle` (`docs/RFC_LTC_V2.md:281`).
  - Disjoint op-cost ownership: single-component `op.error_cost` owned exclusively by `op.component_id`; `ltc.remote_seam_merge` `op.error_cost` owned exclusively by initiator `c_owner = op.component_id` while cycle hazard is deduplicated per distinct `c ∈ participants_live(op)` (`h_i[c]` counts each `(i, c)` pair strictly once). Partitioned suffix frontier over `UNSTARTED`/`QUEUED`/`ACTIVE`/`COMPLETED` (`docs/RFC_LTC_V2.md:283-292`) defines `D_i[c] = max(0.0, op_i.eps_suffix[c] - h_i[c])`, frontier `f = min({i | op_i is UNSTARTED})` (else `N`), and piecewise tail reserve `T_c(f)`: `0.0` if `N == 0`; `op_0.eps_suffix[c]` if `f == 0 and N > 0`; if `0 < f < N`, `max(op_f.eps_suffix[c], D_{f-1}[c])` while `op_{f-1}` is `ACTIVE`/`QUEUED`, else `op_f.eps_suffix[c]`; if `f == N`, `D_{N-1}[c]` while `op_{N-1}` is `ACTIVE`/`QUEUED`, else `0.0`. Component `c`'s live reserve is `eps_suffix[c] = sum_{i ∈ ACTIVE, c ∈ participants_live(i)} max(0, L_i - elapsed_i) * r_cyc_resid[c] + sum_{i ∈ QUEUED} h_i[c] + T_c(f)`.
  - Per-component `HEADROOM_EXHAUSTED` check (`docs/RFC_LTC_V2.md:293`): component `c` triggers `HEADROOM_EXHAUSTED` on cycle `t` if `eps_remaining[c] <= eps_suffix[c]` pre-debit or `eps_remaining[c] - hazard <= eps_suffix[c]` post-debit. `VerdictLateEvent` and overweight (`w > w_cut`) verdicts targeting `c` debit `d_eps_drop[c]` strictly from `eps_remaining[c]`, checking `eps_remaining[c] - d_eps_drop[c] > eps_suffix[c]` before applying (else `HEADROOM_EXHAUSTED` on `c`, `docs/RFC_LTC_V2.md:294`).
  - `docs/RFC_LTC_V2.md:258-295` is incorporated normatively in full for Slice `1C` with respect to component state transitions: component-local `DEGRADED` transitions evaluate `watermark_policy[c]` solely on `c` (no peer broadcast) at (1) every op start (initial and subsequent, after charging `op.error_cost` and updating `eps_suffix[c]`), (2) accepted exit/timeout cases `(i)` authorized aligned `EpochCommitEvent` while `"FENCED"`, `(ii)` accepted `RerouteCompleteEvent` while `"REROUTING"`, `(iii)` accepted `ResetCompleteEvent` while `"RESETTING"`, and `(iv)` non-confined `WaitTimeoutEvent` outside the `"FENCED"` deadline branch (all conditional on not aborting with `HEADROOM_EXHAUSTED` during the event debit; cases `(i)`–`(iii)` transition to `"DEGRADED"` iff predicate holds, else `"RUNNING"`, case `(iv)` retains `state.state` when false), (3) clean `VerdictOntimeEvent` (including auto physical-cycle ticks) entry/restoration on non-paused, non-`"FENCED"`, non-aborted `c`, evaluated post-debit after updating `eps_remaining[c]`/`eps_suffix[c]` (conditional on not aborting with `HEADROOM_EXHAUSTED`), and (4) `VerdictLateEvent` / overweight `w > w_cut` entering `"DEGRADED"` unconditionally when non-paused and non-`"FENCED"`, conditional on not aborting with `HEADROOM_EXHAUSTED` during the `d_eps_drop[c]` debit, and even if `watermark_policy[c]` evaluates false (`docs/RFC_LTC_V2.md:265,294`). Rejected, stale (outside queueing states), unaligned, and queued guards leave state unchanged; `"FENCED"`-deadline `WaitTimeoutEvent` (`reason in ("fence_deadline", "epoch_deadline", "")`) preserves `"FENCED"` and skips watermark evaluation unless `eps_remaining[c] <= eps_suffix[c]` or `compute_n_idle_max_cyc <= 0`, which triggers module-fatal `HEADROOM_EXHAUSTED`. Slice `1C` implements strictly the `RUNNING` / `DEGRADED` / pause / `ABORTED` component state transitions (evaluating `watermark_policy[c]` per `docs/RFC_LTC_V2.md:258-265`) and defers the entire `degraded_trigger` state machine and JSON emission (`cause` enum, pause-state retention, repeated-`DEGRADED` non-overwrite, recovery clear, `LATE_VERDICT_FALLBACK` precedence) to **Slice `3`** (`sim_audit_log_v2`, `docs/RFC_LTC_V2.md:589-598`); `RFC §2.4`'s `degraded_trigger` cross-references (`:263-264`) take effect in Slice `3`.
  - `ADR-021` cultivation waits charge every eligible `c ∈ E_t` strictly against its own `eps_remaining[c]`.
  - **Strictly module-fatal Tier-4 abort (`D2`):** any Tier-4 abort on `c* ∈ C` clears `live_components`, abandons pending fences/commits/queues, preserves triggering `Incident` (`component_id = c*`, debit charged solely to `c*`), transitions every non-`"ABORTED"` peer `c != c*` to `"ABORTED"` with `MODULE_FATAL_ABORT:trigger_comp={c*},target_comp={c},cycle={t}` while retaining each peer's independent `eps_remaining[c]`. Verdict precedence: `FAIL` > `ABORTED` > `PASS`.

#### 4. Exact `|C| = 1` Reduction Theorem (`docs/RFC_LTC_V2.md:310-337,659,665`)

For any singleton declared component set `C = {c_0}` (`c_0` any plain non-negative integer `<= MAX_SAFE_INT`, not restricted to `0`), on an identical `profile_fingerprint`, `template_lut`, `ltc.envelope` (including `k_resid`), `ltc.resid_tmpl_id`, `ltc.policy`, `ltc.stall_model`, and single-component **linear / single-block** operation sequence with `d = v1.admitted_d`, when:
1. `watermark_policy[c_0] = {"mode": "static_wc_v1_compat"}`,
2. `sync_gaps[c_0] = []` (`R_idle_static[c_0] = 0.0`), `open_window_reserve[c_0] = 0.0`, `active_patches[c_0] == v1.active_patches`, `beta_fault[c_0] == v1.beta_fault`, `alpha_cut[c_0] == v1.alpha_cut`, `template_lut_sym[c_0] == v1.template_lut_sym`, `ltc.resid_tmpl_id == v1.resid_tmpl_id`, and `eps_max[c_0] == v1.eps_max` — implying exact equality of `p_cyc_resid`, `r_cyc_resid`, `T_prog_cyc`, `eps_prog`, `M_max`, `eps_event(d)`, `eps_fault_events`, `eps_tail_overflow`, and `R_static` with `v1.*` — and
3. execution uses **deterministic non-RNG paths only** (`branch_policy = "worst_case"`, cultivation disabled, and explicit deterministic event traces with no replay shot-latency RNG),

every static invariant check, hazard debit, suffix frontier, watermark transition (including initial-op-start `DEGRADED`, paused FIFO queuing, and `E_t = ∅` post-horizon debit), Tier-4 abort, and final verdict matches `ADR-018` (`ltc` v1.0) identically (conservation tolerance `<= 1e-12`, `V10c` tolerance `<= 1e-15`).

- **Intentional divergences:** (a) on branching CFGs, static `K_merges`, `required_pool`, and `V9` `prefill` TTL diverge from v1.0 flat `_iter_region_ops()` summation; (b) starting in **Slice `2`** (`RFC §4.2`; Slice `1B` retains v1.0 `extract_merge_scalars()` behavior), on `ltc.remote_seam_merge`, v2.0 preserves explicit `start_cyc = 0` via key presence rather than v1.0's truthy `or` fallback (`src/qt_ltc/verifier/checks_static.py:374-376`).
- **Non-equivalence scope:** `verified_ir_hash`, `verified_qir_hash`, and `witness_hash` always differ from v1.0 due to mandatory `v2` domain-separation prefixes; stochastic RNG paths (seeded branching, `ADR-021` cultivation retries, replay shot-latency RNG) agree statistically in distribution only (`docs/RFC_LTC_V2.md:659,665`).

#### 5. PR-Sized Sub-Stage Decomposition (Zero Placeholders, No Timelines)

1. **Slice 1A — Schemas, Domain Constants, & CLI Version Dispatch:**
   - Add `schemas/hardware_map_v2.schema.json`, `schemas/witness_bundle_v2.schema.json`, and `schemas/qir_projection_v2.schema.json` (complete Draft 2020-12 definitions; zero changes to all 8 v1.0 schemas).
   - Add complete Python schema validators reusing recursive pre-schema finite-float scanning (`_find_nonfinite_float_path` semantics, rejecting `NaN`/`Infinity`/`-Infinity`, booleans, and non-finite JSON constants at parse time).
   - Add version/domain constants (`CONTRACT_VERSIONS`, `qt-ltc:<subsystem>:v2` prefixes, big-endian 64-bit extraction helper) and proposed v2.0 diagnostic codes needed for Slice 1A/1B/1C.
   - Add `--contract-version {1.0,2.0}` (default `"1.0"`) on `compile`, `admit`, `verify`, `sim`, and `qir-canonical`; keep `synth-lut` excluded; enforce fail-closed v1↔v2 marker/artifact cross-mixing (`VERSION_UNSUPPORTED`, exit `1`), uniform v2.0 `SCHEMA_VALIDATION_FAILED` exit `1`, `CLI_IO_ERROR` / `argparse` exit `2`, and preserved legacy v1.0 `compile`/`sim` config-error exit codes.
   - **Transitional Slice 1A-only fail-closed shim (outside permanent RFC `§2.8` triggers at `:345`):** return deterministic fail-closed `VERSION_UNSUPPORTED` (exit `1`) for v2.0 execution stages not yet enabled until Slices `1B`/`1C`. This shim is removed in Slice `1B` (for `compile`/`admit`/`verify`/`qir-canonical`) and Slice `1C` (for `sim`), and does not alter the permanent `VERSION_UNSUPPORTED` definition (version markers / cross-version mixing only). In the same PRs that remove each shim path, the corresponding transitional `VERSION_UNSUPPORTED` assertions in `tests/unit/test_v20_slice1a_schemas_dispatch.py` are updated/replaced with enabled-path assertions (Slice `1B` for `compile`/`admit`/`verify`/`qir-canonical`; Slice `1C` for `sim`) so no mutually contradictory tests persist. Zero stub or placeholder validators; every Slice 1A validator and dispatch rule is complete and tested in Slice 1A.
2. **Slice 1B — Partitioned Static Admission, Verifier, Witness, & QIR v2:**
   - Enable `--contract-version 2.0` on `compile`, `admit`, `verify`, and `qir-canonical`: `ltc.budget_defaults_v2` materialization & removal, `ltc.component_inputs_v2` (9 fields), 9-slot `ltc.admitted` / `!qir.ltc.admitted_v2`, 13-slot `ltc.components` / `!qir.ltc.components`, `!ltc.wm.<component_id>`, `sync_gaps[c]`, `eps_prog[c]`, `R_static[c]`, `R_idle_static[c]`, Stage `1 -> 2a -> 2b` checks, and `mlir_generic_canonical_ssa_v2` / `qir_ltc_projection_jcs_v2` / `witness_bundle_v2` domain-separated hashing.
3. **Slice 1C — Partitioned Runtime Accounting & Parity Oracles:**
   - Enable `--contract-version 2.0` on `sim`: per-component `eps_remaining[c]`, `eps_suffix[c]`, `accumulated_hazards[c]`, single physical-cycle debit on `E_t`, paused FIFO queuing, `E_t == ∅` post-horizon debit, `_ops_started_after_verdict_in_cycle`, component-local `DEGRADED` watermark policies, `ADR-021` cultivation-wait compatibility, module-fatal Tier-4 abort (`MODULE_FATAL_ABORT`), and full RFC `§6` v1.0 byte-parity + `|C| = 1` Track 1/2A/2C equivalence tests.

#### 6. Named Normative Acceptance & Negative-Test Matrix

| Sub-Stage | Required Test Suite | Mandatory Positive & Negative Tests |
|---|---|---|
| **Slice 1A** | `tests/unit/test_v20_slice1a_schemas_dispatch.py` | Complete Draft 2020-12 positive/negative validation for `hardware_map_v2`, `witness_bundle_v2`, and `qir_projection_v2` (incl. negative/out-of-range `component_id` rejection with `SCHEMA_VALIDATION_FAILED`, exit `1`); `NaN`/`Infinity`/`-Infinity` & boolean rejection via recursive pre-schema finite-float scan (`SCHEMA_VALIDATION_FAILED`, exit `1` in v2.0); `qt-ltc synth-lut --contract-version 2.0` rejected (`argparse` exit `2`); unknown `--contract-version 3.0` (`argparse` exit `2`); `CLI_IO_ERROR` exit `2`; `VERSION_UNSUPPORTED` exit `1` across all 5 version-gated entry points for v2.0 markers under `1.0`, v1.0 markers under `2.0`, v1↔v2 cross-artifact mixing, and (Slice 1A-only transitional shim; its assertions in `test_v20_slice1a_schemas_dispatch.py` are replaced in Slice `1B` for `compile`/`admit`/`verify`/`qir-canonical` and in Slice `1C` for `sim`) unenabled v2.0 execution stages; legacy v1.0 `compile`/`sim` config-error exit `2` preservation; v1.0 golden byte parity (`--contract-version 1.0` and omitted) including `ADR-021` disabled-cultivation digest (`sha256:29921aa9177c19f3cb962f8854a0b88069f1c15d8be98a4094c2e50627a99456`); domain-separated hash/RNG helper determinism. |
| **Slice 1B** | `tests/unit/test_v20_slice1b_static_v2.py` | Multi-component (`\|C\| >= 2`) positive goldens across `compile -> admit -> verify -> qir-canonical` with distinct `active_patches[c]`, `eps_max[c]`, `sync_gaps[c]`, `watermark_policy[c]`, and multi-function `eps_prog[c]` (confirming Slice 1A transitional `VERSION_UNSUPPORTED` shim is removed on these 4 entry points, replacing the corresponding Slice `1A` shim assertions in `test_v20_slice1a_schemas_dispatch.py`; Slice `1B` retains v1.0 `extract_merge_scalars()` / `ltc.remote_seam_merge` behavior, with attribute range tightening and `start_cyc = 0` key-presence preservation deferred to Slice `2`); `ltc.budget_defaults_v2` materialization & removal post-admission (omitted optional fields inheriting from defaults vs. failing closed when neither supplies a value: `V2_WATERMARK_POLICY_INVALID` for `watermark_policy`, `V5_COMPONENT_BUDGET_MISSING` for the other 4 fields, and `open_window_reserve` never silently defaulting to `0.0`); Stage `1 -> 2a -> 2b (a -> b -> c -> d)` deterministic ordering tests; exact-code negative mutations for negative/out-of-range `component_id` (MLIR attributes `PARSE_MLIR_SYNTAX`, QIR metadata and JSON `SCHEMA_VALIDATION_FAILED`, exit `1`; never `V5_COMPONENT_BUDGET_MISSING`), missing/extra declared `component_id` (`V5_COMPONENT_BUDGET_MISSING`), `V5_SYNC_GAP_INVALID`, `V2_WATERMARK_POLICY_INVALID`, `V10C_COMPONENT_DUPLICATE_ID`, `V10C_COMPONENT_ORDER_INVALID`, `V10C_COMPONENT_SET_MISMATCH`, `V5_DERIVED_RESERVE_MISMATCH` (exact-int inequality and `1e-12` boundary: `<= 1e-12` accepted, `> 1e-12` rejected), `V5_BUDGET_EXCEEDED`, `V5_BUDGET_NOT_CONSERVED`, `V5_NEGATIVE_SLACK`, and `V10C_FIELD_DRIFT` (`1e-15` boundary); `PARSE_MLIR_SYNTAX` malformed MLIR exit `1`; `qir_ltc_projection_jcs_v2` round-trip (`verified_qir_hash` `.ll` == `.bc`); cross-`PYTHONHASHSEED` determinism; v1.0 golden byte parity. |
| **Slice 1C** | `tests/unit/test_v20_slice1c_runtime_v2.py` | Multi-component single-debit runtime goldens (confirming Slice 1A transitional `VERSION_UNSUPPORTED` shim is removed on `sim`, replacing the corresponding Slice `1A` shim assertion in `test_v20_slice1a_schemas_dispatch.py`; `h_i[c]` deduplication, paused FIFO queuing, `E_t == ∅` post-horizon debit, `_advance_post_cycle_reserves()` once-per-cycle & `_ops_started_after_verdict_in_cycle` exclusion, piecewise `T_c(f)` truth table, pre-/post-debit `HEADROOM_EXHAUSTED`, `VerdictLateEvent` `d_eps_drop[c]` ownership, `ADR-021` waits); clean-run non-`DEGRADED` oracle and exact boundaries (`eps_slack == 0.0`, `margin_eps == eps_slack`) for `slack_fraction` and `absolute_margin` (eliminating Track 2C's `1,000/1,000` false positive at `err = 0.05`); component-local `DEGRADED` state-transition non-broadcast across op starts, accepted exits `(i)`–`(iv)`, clean ticks (post-debit, conditional on not aborting), and `VerdictLateEvent` (unconditional when non-paused and non-`"FENCED"`, conditional on not aborting with `HEADROOM_EXHAUSTED`, even if `watermark_policy[c]` evaluates false; `degraded_trigger` state machine & JSON emission deferred to Slice `3`); rejected/stale/unaligned/queued guards and `"FENCED"`-deadline preserve vs. `HEADROOM_EXHAUSTED` abort; module-fatal Tier-4 abort (`MODULE_FATAL_ABORT`, peer `eps_remaining[c]` preserved, `FAIL > ABORTED > PASS`); undeclared component `ValueError`; exact `\|C\| = 1` reduction equivalence to `ADR-018` across Track 1/2A/2C deterministic non-RNG fixtures (nonzero `c_0`, `static_wc_v1_compat`, `sync_gaps = []`, explicit `open_window_reserve = 0.0`, and `start_cyc` absent or `> 0`); statistical-distribution agreement note for isolated v2.0 RNG streams; cross-`PYTHONHASHSEED` determinism; v1.0 golden byte parity. |

#### 7. Explicit Deferrals

- RFC `§3`–`§4` (first-class `ltc.measure`, `ltc.reset`, `ltc.barrier`, `pbc_circuit_v2`, extended OpenQASM 3.0 lowering with `else`/inverted predicates, multi-block `cf.cond_br`, dynamic CFG execution, `K_merges`/`required_pool` DAG DP, CFG-aware `prefill` TTL, dominance-aware `V6`, and multi-block `qSink`) — Slice 2 ADR.
- RFC `§5` (`sim_audit_log_v2`, `sim_stress_trace_v2`, typed `Tier1` cultivation discard attribution, `preempted_cultivation`, `degraded_trigger`, optional bounded cultivation banking guardrail, and optional `study_report_v2` schema) — Slice 3 ADR.
- Runtime `refill` / `refill_seam_batch` support (`SIM_UNSUPPORTED_SEAM_MODE`), component-isolation / partial-program continuation abort, `v1_compat_rng` overrides, `n_idle_cyc` tick-semantics redefinition, transient `DEGRADED` episode logs, and qLDPC / transversal block-code abstractions.

### Consequences

- Establishes a single, unambiguous, zero-placeholder contract for `ltc` v2.0 Slice 1 (`1A -> 1B -> 1C`) with zero modifications to `v0.3.0` / `ltc` v1.0 code, tests, specs, or all 8 frozen Draft 2020-12 JSON schemas.
- Eliminates Track 1/2C's module-global `active_patches` contention and clean-run `DEGRADED` false positives inside the opt-in v2.0 path while retaining exact deterministic non-RNG `|C| = 1` reduction to `ADR-018`.
- Fixes exact cross-version CLI exit codes (`1` for v2.0 `VERSION_UNSUPPORTED` / `SCHEMA_VALIDATION_FAILED`, `2` for `CLI_IO_ERROR` / `argparse`, legacy v1.0 `compile`/`sim` behavior preserved) and excludes version-agnostic `qt-ltc synth-lut` from `--contract-version`.
- Keeps Slice 2 (`§3`–`§4`), Slice 3 (`§5`), `refill`, component-isolation abort, and qLDPC cleanly isolated behind future ADRs.
