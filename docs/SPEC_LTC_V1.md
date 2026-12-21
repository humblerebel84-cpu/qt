# Logical Timing Contract (`ltc`) Specification — Version 1.0 (Frozen)

- **Status:** Frozen (`ltc.version = "1.0"`)
- **Scope:** Normative contract between fault-tolerant quantum compiler IR (MLIR / QIR), pre-flight admission control, and real-time QEC/control supervisor runtimes.
- **Shippable Stall Modes:** `prefill` (deterministic) and `timeout` (deterministic wait-hazard ceiling + admission-time `gamma_timeout` gate).
- **Quarantined Research Interface:** `correlated_queue_plugin` (G1 + G4 correlated aging-pool queueing bound).

---

## 1. Normative Conventions and Enforcement Boundaries

The key words **MUST**, **MUST NOT**, **REQUIRED**, **SHOULD**, and **MAY** are normative.

Enforcement across the `ltc` v1.0 toolchain is partitioned into three strict boundaries:

1. **IR Verifier (`qt-ltc verify`, Invariants `V1`–`V10c`):** Proves deterministic structural, typing, arithmetic, and cryptographic consistency of MLIR, lowered QIR, and witness artifacts. The verifier **MUST NOT** claim to prove stochastic stall avoidance.
2. **Admission Gate (`qt-ltc admit`):** Executes the three-pass static analyser over a host-side hardware catalog (`profile_catalog[d]`), evaluates deterministic and stochastic stall checks (`gamma_timeout` or `gamma_stall`), selects the optimal `(d, pool)` candidate under a non-monotonic objective, and emits an auditable witness bundle.
3. **Runtime Supervisor:** Validates `profile_hash` and witness bindings at job admission and every calibration epoch transition, enforces causal Tier 1–4 fault escalation, runs physical-cycle epoch write fences, and manages asynchronous `direct -> distill -> discard` entanglement pools.

---

## 2. Units and Time Base

Every stored duration attribute in MLIR, QIR, and JSON schemas **MUST** use either **physical QEC cycles** (`_cyc`) or **nanoseconds** (`_ns`). Logical rounds **MUST NOT** appear as stored schema or IR attributes.

| Quantity | Canonical Unit | Attribute Suffix / Name |
| :--- | :--- | :--- |
| Syndrome extraction period | Nanoseconds | `tau_se_ns` |
| Control/transport, decoder floor, decode time, classical reshape solve | Nanoseconds | `t_io_ns`, `t_dec0_ns`, `t_dec_ns`, `t_solve_wc_ns` |
| Op duration, reconciliation depth, barrier horizon, speculation cap, timeout, program length | Physical QEC cycles | `latency_cyc`, `D_buf_cyc`, `D_hw_max_cyc`, `H_max_cyc`, `spec_cap_cyc`, `max_sink_cyc`, `W_max_cyc`, `T_prog_cyc`, `n_detect_cyc` |
| Communication-qubit coherence time | Microseconds | `tau_coh_us` (policy parameter; converted via `tau_coh_us * 1000 / tau_se_ns` into physical cycles) |
| Remote heralding rate | Hertz (pairs/s) | `link_rate_hz` |
| Logical error hazards & ceilings | Dimensionless hazard | `eps_max`, `eps_wc`, `eps_slack`, `eps_suffix`, `p_cyc`, `d_eps_drop`, `error_cost` |

A logical round on a distance-$d$ surface code spans $d$ physical QEC cycles ($d \cdot \tau_{\text{SE}}$). A distance-$d_s$ lattice-surgery merge (`ltc.remote_seam_merge`) or code conversion (`ltc.code_convert`) executes $d_s$ (or $d_{\text{dst}}$) **physical QEC cycles**.

---

## 3. The Five-Declaration Contract Model

`ltc` v1.0 decomposes the semantics-to-hardware boundary into five declarations plus a program error-budget attachment:

### Declaration 1: Decomposed Dual-Path Timing
Real-time QEC feedback splits throughput (fast on-chip fallback path $\le \tau_{\text{SE}}$) from accuracy (strong external decoder with rolling reconciliation buffer). Loop latency is decomposed into three terms rather than a single scalar:

- Control and QECi transport overhead: `t_io_ns`
- Implementation-mutable decoder pipeline floor: `t_dec0_ns`
- Piecewise distance- and syndrome-weight-dependent decode time: `t_dec(delta, w)` governed by survival function $S(t \mid \delta, w)$ and anchored per defect template at cutoff weight `w_cut`.

Sound hardware reconciliation buffer depth in physical QEC cycles is:

$$D_{\text{buf\_cyc}} = \max_{\tilde{\delta} \in \tilde{\mathcal{D}}} \left\lceil \frac{t_{\text{io\_ns}} + t_{\text{dec0\_ns}} + t_{\text{dec\_ns}}(\tilde{\delta}, w_{\text{cut}}(\tilde{\delta}))}{\tau_{\text{SE\_ns}}} \right\rceil$$

Timing tables are bound to a profile digest (`profile_hash`) covering `(machine, d, ctrl_fw, dec_fw, p_phys)`.

### Declaration 2: Branch Classes and Barrier Semantics
Every scheduled logical operation declares one of three branch classes:

- `pauli_deferred`: Updates tracked in software Pauli frame; commutes through subsequent Cliffords and Pauli-basis measurements whose classical bits do not drive a live conditional branch.
- `clifford_sinkable`: Conditional Clifford feed-forward (e.g., post-$T$ $S/S^\dagger$ correction) reorderable by `ltc-qsink-schedule` up to `max_sink_cyc <= spec_cap_cyc`.
- `hard_barrier`: Terminates Pauli-frame reconciliation reach and compiler sinking regardless of timeout. The hardware profile declares `barrier_set` (normative v1.0 default: `["non_clifford", "reset", "live_cond_meas"]`).

Code conversions between heterogeneous codes (e.g., `q412` to `rotated_surface`) and patch boundary rotations (`xz` <-> `zx`) are first-class typed operations (`ltc.code_convert`, `ltc.patch_rotate`) carrying explicit `(latency_cyc, error_cost)`.

### Declaration 3: Speculation and Reconciliation Reach
Quantum hardware does **not** roll back physical quantum operations. Reconciliation is bounded jointly by:

1. **Verdict acceptance window:** Hardware reconciliation buffer depth `D_buf_cyc` (physical QEC cycles).
2. **Forward-propagation reach:** Clifford-only Pauli-frame history. Verdicts arriving past the cutoff—or syndromes with observed weight $w > w_{\text{cut}}(\tilde{\delta})$—retain the fast-path fallback and incur a Tier-2 hazard debit `d_eps_drop`.
3. **Barrier horizon (`H_max_cyc`):** Maximum cycles between hard barriers in the post-sink DAG. Useful speculation and sinking are capped at `spec_cap_cyc = min(D_buf_cyc, H_max_cyc)`.

### Declaration 4: Calibration and Defect Lifecycle
- **Slow drift (firmware IOC):** Syndrome-driven online calibration updates **MUST** be write-fenced to logical-round boundaries after draining open reconciliation windows (Section 4.4).
- **Discrete faults (TLS / cosmic-ray bursts):** Modeled by fault rate `lambda_fault_per_cyc`, detection latency `n_detect_cyc`, classical reshape solve ceiling `t_solve_wc_ns`, and reroute mode (`relocate_clean` or `deform_in_place`).
- **Admissible Defect Envelope $\mathcal{D}$:** Declared as `(k_max, k_resid, c_max, classes, reroute_mode, template_scope)`:
  - `k_max`: Maximum simultaneous dropouts admissible per patch.
  - `k_resid`: Persistent unrepairable baseline dropouts (`0 <= k_resid <= k_max`). If `k_resid == 0`, residual analysis **MUST** select the clean template (`id = 0`).
  - `c_max`: Maximum connected fault cluster size (graph distance $\le 2$).
  - `classes`: Non-empty subset of `["data", "ancilla", "coupler"]`.
  - `template_scope`: `"bulk_edge_corner"` yielding $O(d^{k_{\max}})$ symmetry-reduced canonical templates in `template_lut`.

### Declaration 5: Program Error Budget, Violation Escalation, and Rendezvous Policy
Shot success follows hazard model $P_{\text{succ}} = e^{-\varepsilon}$ bounded by `eps_max`. Every runtime degradation (late verdict, dropout reroute, reduced $d_{\text{eff}}$, or idle stall) debits `eps_remaining`.

- **Causal Lifecycle for Separable Slots:** Every local magic-state factory slot or remote seam-batch slot tracks causal state `ISOLATED -> MERGE_COMMITTED -> ENTANGLED`.
- **Two Independent Wait Reservoirs:**
  1. **Comm-buffer TTL (`T_expire_cyc`, per buffered pair, static once $F_0$ is heralded):** Under depolarizing decay $F(t) = \frac{1}{4} + (F_0 - \frac{1}{4}) e^{-t/\tau_{\text{coh}}}$,
     $$T_{\text{expire\_cyc}}(s) = \left\lfloor \frac{\tau_{\text{coh\_us}} \cdot 1000}{\tau_{\text{SE\_ns}}} \ln\!\left(\frac{F_0(s) - 0.25}{F_{\text{discard}} - 0.25}\right) \right\rfloor$$
     Aging transitions strictly one-directionally: `HERALDED_DIRECT` ($F \ge F_{\text{cross}}$) -> `HERALDED_DISTILL` ($F_{\text{discard}} < F < F_{\text{cross}}$) -> `EVICTED` ($F \le F_{\text{discard}}$ or $F > 1.0$).
  2. **Compute-side Stall Headroom (`N_idle_max_cyc`, dynamic per entangled component $C$ at DAG node $v$):**
     $$N_{\text{idle,max\_cyc}}(v) = \left\lfloor \frac{\varepsilon_{\text{remaining}} - \varepsilon_{\text{suffix}}[v]}{\sum_{q \in C} p_{\text{cyc}}(\delta_q)} \right\rfloor$$
     where $\varepsilon_{\text{suffix}}[v]$ is the mandatory remaining-circuit hazard reserve and `_handle_wait_timeout` aborts Tier-4 `HEADROOM_EXHAUSTED` whenever `N_idle_max_cyc(v) <= 0`.

---

## 4. Runtime Supervisor Semantics and State Machines

### 4.1 Managed Objects and States

| Object | States | Owned State |
| :--- | :--- | :--- |
| **Entangled Component** | `RUNNING`, `DEGRADED`, `FENCED`, `REROUTING`, `RESETTING`, `ABORTED` | `eps_remaining`, cumulative defect map $\delta$, active $d_{\text{eff}}$, `n_idle_cyc` |
| **Buffer Slot** | `HERALDED_DIRECT`, `HERALDED_DISTILL`, `CONSUMED`, `EVICTED` | $F_0$, arrival cycle $t_0$, `T_expire_cyc`, current regime |
| **Factory / Seam Slot** | `ISOLATED`, `MERGE_COMMITTED`, `ENTANGLED` | Tier-1 eligibility (`state == ISOLATED`) |
| **Calibration Epoch** | `OPEN`, `DRAINING`, `COMMITTED` | `epoch_id`, write fence deadline |

### 4.2 Entangled Component Transition Rules

| Event | Guard | Action | Next State |
| :--- | :--- | :--- | :--- |
| `VERDICT_ONTIME(delta, w)` | `w <= w_cut` and `eps_remaining > eps_suffix[v]` | Debit component cycle hazard $\sum_{q \in C} p_{\text{cyc}}(\delta_q)$ (single-debit: covers both active and idle QEC cycles) | `RUNNING` (or `DEGRADED` if below watermark) |
| `VERDICT_LATE(delta, w)` or `w > w_cut` | `delta in D` and `eps_remaining - d_eps_drop > eps_suffix[v]` | Debit `d_eps_drop(delta, w)`; retain fast-path LUT fallback (Tier 2) | `DEGRADED` |
| `DEFECT(delta_new)` | `delta_next = delta U delta_new in D` | Transition to reroute: run classical reshape solve + $d$-cycle LS deformation; on completion debit `eps_reroute(d)`, set `delta = delta_resid` (`relocate_clean`) or `delta_next` (`deform_in_place`), update `(d_eff, p_cyc, w_cut, t_dec)` from `template_lut` in $O(1)$ | `REROUTING` -> `RUNNING` |
| `DEFECT(delta_new)` | `delta_next not in D` | Escalate Tier 4 | `ABORTED` |
| `HEADROOM_EXHAUSTED` | `eps_remaining <= eps_suffix[v]` | Escalate Tier 4 (suffix reserve hit) | `ABORTED` |
| `EPOCH_REQUEST` | Windows in flight | Halt new reconciliation windows; run physical-cycle write fence | `FENCED` |
| `PROFILE_MISMATCH(slower)` | Live `D_buf` exceeds admitted or latency regresses | Reject admission / Tier 4 abort (recompilation required) | `ABORTED` |
| `PROFILE_MISMATCH(faster)` | Live `profile_hash` strictly faster (`new_D_buf < D_buf`) | Monotonic window retirement: `D_buf_effective = max(new_D_buf, oldest_open_window().issued_depth)` (no stall, no mid-flight truncation) | `RUNNING` |

**Deterministic runtime scheduler and state dispatch (v1.0 supervisor):** The discrete-event simulator orders all pending actions by the total key `(cycle, priority, seq)` where `priority` is a fixed integer: `0` = verdicts, reroute/reset completions; `1` = defects and profile-mismatch events; `2` = calibration epoch requests and commits; `3` = herald/buffer ticks, merge commits and merge ticks; `4` = wait timeouts. `seq` is a monotonically increasing insertion sequence number, so ties are broken deterministically without iterating unordered sets. While a component is `FENCED`, it continues to process on-time/late verdicts, slower profile mismatches, envelope-overflowing defects (immediate Tier-4 abort) and fence-deadline wait timeouts; component-local in-envelope defects, overlapping epoch requests, and new operation or seam-commit issuances (`CommitSeamEvent`) are queued FIFO and drained after the fence commits. When another component already holds the active hardware epoch fence (`fence.state == "DRAINING"`), incoming multi-component `EPOCH_REQUEST`s queue (`EPOCH_REQUEST_QUEUED`) and serialize sequentially once the active epoch commits. `REROUTING` and `RESETTING` queue all incoming events (including planned operation starts and `CommitSeamEvent`) FIFO and drain on completion; `ABORTED` is terminal. Buffer herald/tick events execute asynchronously and never synchronously inside a compute patch `step()`.

**Runtime verification preconditions and CFG execution policy:** Before dispatching cycle `0`, `simulate(mlir_text, witness_json=..., *, qir_text=None, require_witness=False, ...)` runs `verify_artifacts(mlir_text, witness_text=..., qir_text=...)`. Passing `witness_json=None` runs static `V1`–`V9` verification only (`V10a`–`V10c` cryptographic bindings are skipped unless `witness_json` is supplied, while `require_witness=True` fails closed on missing witness). Passing `qir_text` requires `witness_json` (otherwise failing closed with `V10B_SCOPE_MISMATCH`) so `V10b` QIR projection hash parity runs and passes before `audit.input.qir_verified` is set to `true`. During runtime escalation, `Incident.debit` records the actual budget deducted (`min(hazard, max(0.0, eps_remaining))` on `VERDICT_ONTIME` aborts). CFG branches (`cf.cond_br`/`cf.switch`) resolve under `worst_case` (iterative post-order $O(V+E)$ DAG DP or bounded-horizon cyclic unrolling selecting the maximum-hazard path with deterministic tie-breaking) or `seeded` (`PYTHONHASHSEED`-independent LCG branch selection bounded by `max_cycles`). Multi-function modules execute all functions in module order unless `SimConfig.entry_func` selects one target function.

### 4.3 Four-Tier Causally Gated Violation Escalation

```text
escalate(event, slot, component):
  TIER 1: If slot.phase == ISOLATED -> evict physical slot and rotate in fresh physical slot
          behind the same logical handle (retry latency only; zero compute corruption).
  TIER 2: If late verdict or w > w_cut and (eps_remaining - d_eps_drop) > eps_suffix[v]
          -> debit d_eps_drop, retain LUT fallback, continue DEGRADED.
  TIER 3: If fault causal lightcone is confined to uncomputed ancilla or separable sub-routine
          -> transition to RESETTING and reset to last measurement/reset boundary.
  TIER 4: Otherwise (slot.phase in {MERGE_COMMITTED, ENTANGLED}, delta_next not in D,
          or eps_remaining <= eps_suffix[v]) -> ABORT full entangled component.
```

### 4.4 Physical-Cycle Epoch Write Fence

Calibration AWG writes **MUST** drain in physical QEC cycles (`<= D_buf_cyc`) and commit on a logical-round boundary:

```text
on EPOCH_REQUEST(request_cyc):
  epoch.state = DRAINING
  halt_new_reconciliation_windows()
  deadline_cyc = request_cyc + D_buf_cyc
  while windows_in_flight() and now_cyc() < deadline_cyc:
      wait()
  commit_cyc = round_up_to_logical_boundary(now_cyc(), admitted_d)
  for win in windows_still_open():
      debit_tier2(d_eps_drop(win.delta, win.w))
  assert_awg_commit_aligned(commit_cyc, admitted_d)
  commit_awg_update_at(commit_cyc)
  epoch_id += 1
  epoch.state = OPEN
```

A draining epoch accepts no new reconciliation windows. If all windows retire before the deadline, the commit is scheduled at the next logical-round boundary `round_up_to_logical_boundary(now_cyc, admitted_d)`; any window still open at `deadline_cyc = request_cyc + D_buf_cyc` is force-retired with its Tier-2 `d_eps_drop` debit. While `try_complete_epoch()` computes the aligned `EpochCompletion` at drain completion and blocks new `request_epoch()` calls prior to `commit_cyc`, physical AWG commit execution (`commit_scheduled_epoch` and `SimulationResult.epochs_committed`) occurs strictly when `commit_cyc` executes; external or spoofed `EpochCommitEvent`s are rejected as `SIM_EPOCH_UNAUTHORIZED_COMMIT` (if aligned) or `SIM_EPOCH_FENCE_UNALIGNED` (if unaligned). `t_commit_cyc` **MUST** be an exact multiple of `admitted_d` (an unaligned commit fails closed with `SIM_EPOCH_FENCE_UNALIGNED`). On a faster `PROFILE_MISMATCH(faster)`, `D_buf_cyclic` retirement is strictly monotonic: `D_buf_effective = max(new_D_buf, oldest_open_window().issued_depth)` and no in-flight window is truncated; a slower profile or regression aborts Tier 4.

### 4.5 Asynchronous Buffer Manager and Rendezvous Commit Guard

- **Single-debit accounting:** Because QEC cycles continue during idle waits, `VERDICT_ONTIME` already debits memory hazard each cycle. `step()` **MUST NOT** debit memory hazard a second time; it checks `eps_remaining - eps_suffix[v] > 0`.
- **Background distillation:** Distillation runs asynchronously inside `buffer_tick()` only while `ready_count() < watermark_pairs`—never synchronously inside the compute patch's `step()`. Pairs entering `HERALDED_DISTILL` wait for the next asynchronous tick; they do not trigger distillation inline.
- **Full-batch starvation-free commit guard:** For `mode = "full_batch"`, a distance-$d_s$ remote seam merge runs `seam_d` physical QEC cycles consuming `2*seam_d - 1` pairs per cycle, requiring batch size $B(d_s) = d_s(2d_s - 1)$. `step()` commits only when:
  1. `len(ready_direct) >= B(seam_d)`, AND
  2. Every pair in the selected batch survives the full merge duration:
     $$\min_{s \in \text{batch}} \big(T_{\text{expire\_cyc}}(s) - \text{age\_cyc}(s)\big) \ge \text{seam\_d}$$
  Selection order (`oldest_direct` vs. `freshest_direct`) is governed by `#ltc.rendezvous_policy.select`.
- **Heralded-pair discard and informational effect:** A heralded pair with non-finite fidelity, `F_0 <= 0.25`, `F_0 > 1.0`, or `F_0 <= F_discard` is dropped immediately at herald time and recorded as the informational effect `SIM_PAIR_BELOW_DISCARD` (incrementing `summary.pairs_dropped_below_discard`); it is **not** a guard violation and never raises. `T_expire_cyc` is the exact formula $\lfloor(\tau_{\text{coh\_us}}\cdot 1000/\tau_{\text{SE\_ns}})\ln((F_0-0.25)/(F_{\text{discard}}-0.25))\rfloor$ and $t_{\text{cross\_cyc}}=\lfloor(\tau_{\text{coh\_us}}\cdot 1000/\tau_{\text{SE\_ns}})\ln((F_0-0.25)/(F_{\text{cross}}-0.25))\rfloor$ (`0` when already below `F_cross`). Aging is strictly one-directional and irreversible; a pair past `T_expire_cyc` is `EVICTED` and never returns to a live state.
- **Expedient v1.0 distillation model:** Background distillation is gated by `ready_count() < watermark_pairs` and runs only inside asynchronous `buffer_tick()`. For simulation purposes v1.0 uses the fixed expedient `distillation_ratio = 5` (`SimConfig.distillation_ratio`, five `HERALDED_DISTILL` input pairs per one `HERALDED_DIRECT` output at fidelity $F' = 1 - (1 - F_0)/4$; e.g., `0.940 -> 0.985`). This deterministic ratio is an engineering expedient, not a hardware calibration claim, and is configurable only on `SimConfig` (default `5`).
- **Unsupported seam mode:** `mode = "refill"` is typed at V7 but unsupported by the v1.0 runtime supervisor simulator; invoking the buffer/commit path with refill mode fails closed with `SIM_UNSUPPORTED_SEAM_MODE`.
- **Starvation guard:** A committed full-batch merge whose selected pair expires before `commit_cyc + seam_d` triggers the `SIM_SEAM_STARVATION` assertion guard in `check_active_merges()`.

---

## 5. Three-Pass Static Analyser and Admission Gate

### 5.1 Normative Pass Ordering

1. **`ltc-envelope-synth`:** Consumes `#ltc.profile_fingerprint` and `#ltc.defect_envelope`. Builds or loads canonical `template_lut` (`clean`, `bulk`, `edge`, `corner` up to `k_max`) via circuit-level Stim SI1000 dropout rewriting and `detector_error_model(decompose_errors=True)` + MWPM decoding. Computes `D_buf_cyc` and rejects immediately if `D_buf_cyc > D_hw_max_cyc`.
2. **`ltc-qsink-schedule`:** Reorders `clifford_sinkable` ops respecting `barrier_set`, enforcing `D_buf_cyc` as a hard upper bound on sinking distance.
3. **`ltc-hazard-verify`:** Runs strictly on the post-sink DAG:
   - Computes `H_max_cyc` as the maximum reachable-path barrier-delimited horizon in physical QEC cycles (maximum reachable longest path when no barrier exists) and sets `spec_cap_cyc = min(D_buf_cyc, H_max_cyc)`. Mutually exclusive CFG branches use longest-path maxima; unreachable blocks do not contribute.
   - Runs a backward topological DAG pass to populate `eps_suffix[v]` under the declared residual baseline template bound by `ltc.resid_tmpl_id` (`id == 0`, `d_eff == profile.d`, `kind == "clean"` when `k_resid == 0`; non-clean degraded `id != 0`, `d_eff < profile.d`, `kind != "clean"`—e.g., data-qubit residual template `id = 1`—when `k_resid > 0`), and records `resid_tmpl_id` in `witness.selected.resid_tmpl_id`.
   - Accepts unstamped input `ltc.*` ops (pre-existing `eps_suffix` is not required and is overwritten), rejects negative or non-finite `latency_cyc`/`error_cost`, and validates module structure/typing/SSA/gates/V7/V8 before metric synthesis.
   - Computes fault-event count $M_{\max}$ as the smallest integer $k \ge 0$ with Poisson CDF $P(X \le k; \mu) \ge 1 - \beta_{\text{fault}}$ (evaluated via exact log-space survival arithmetic $P(X \ge k + 1; \mu) \le \beta_{\text{fault}}$ in the upper tail so arbitrarily small positive finite $\beta_{\text{fault}} \in (0, 1]$ avoid binary64 `1 - beta_fault` rounding saturation) where $\mu = \lambda_{\text{fault\_per\_cyc}} \cdot T_{\text{prog\_cyc}}$ must satisfy finite $\mu \le 10^7$ (failing closed above $10^7$ with a structured arithmetic diagnostic); per-event reroute hazard $\varepsilon_{\text{event}}(d) = (n_{\text{detect\_cyc}} + \lceil t_{\text{solve\_wc\_ns}} / \tau_{\text{SE\_ns}} \rceil + d) \cdot r_{\text{cyc,resid}}$; and tail-overflow debit $\varepsilon_{\text{tail}} = 2 \cdot \max(0, D_{\text{buf\_cyc}} - n_{\text{detect\_cyc}}) \cdot \alpha_{\text{cut}}$.
   - Sets $\varepsilon_{\text{wc}} = \varepsilon_{\text{suffix}}[v_{\text{entry}}] + M_{\max}\varepsilon_{\text{event}}(d) + \varepsilon_{\text{tail}}$ and $\varepsilon_{\text{slack}} = \varepsilon_{\max} - \varepsilon_{\text{wc}}$.
   - On success, stamps the selected profile/budget, `admitted_contract` metrics, and `ltc.schedule_verified = true` into the returned module. On budget/horizon failure, returns the populated metrics and a `stamped_module` with `ltc.schedule_verified = false` so it cannot verify as a passing schedule.
   - **Invalidation rule:** Any compiler pass mutating instruction order or barriers after `ltc-hazard-verify` **MUST** set `ltc.schedule_verified = false` and strip all `eps_suffix` attributes.

### 5.2 Non-Monotonic `(d, pool)` Sweep and Attribute Ownership

Because $p_{\text{cyc}}$ decreases exponentially in $d$ while $T_{\text{prog\_cyc}}$ grows linearly, $B(d_s)$ grows quadratically, and $t_{\text{dec}}$ grows piecewise against fixed `D_hw_max_cyc`, feasible shot hazard has an interior optimum in $d$. The admission gate consumes an external host-side `profile_catalog[d]` (never embedded inside the IR), evaluates every `[d, pool_size]` pair in `sweep_candidates`, checks `#ltc.stall_model`, and selects the feasible candidate minimizing `sweep_objective` (`"min_eps_wc"`, `"min_t_prog"`, or `"min_t_prog_x_eps_wc"`).

### 5.3 Stall-Model Regimes

| `mode` | Deterministic Check (`V9` + Admission) | Stochastic Admission Check |
| :--- | :--- | :--- |
| `"prefill"` | `admitted_pool >= K * B(d_s)` AND `last_merge_cyc + last_merge_seam_d <= T_expire_cyc` ($W_i = 0$); `T_expire_cyc` requires `tau_se_ns > 0`, `tau_coh_us > 0`, `f0_nominal > 0.25`, `f_discard > 0.25`, all finite | None (purely deterministic) |
| `"timeout"` | `gamma_timeout != none` AND `W_max_cyc != none` AND `W_max_cyc > 0` AND `K * W_max_cyc * r_cyc_resid_wc <= eps_slack` | Admission gate checks frozen v1.0 estimator `pr_any_timeout <= gamma_timeout`, with `pr_any_timeout = (12/35) * (7/200) ** (admitted_pool / (watermark_pairs * (d/9)**2))` for `admitted_pool > 0`, `watermark_pairs > 0`, `d > 0`; missing/degenerate context fails closed with a diagnostic |
| `"correlated_queue_plugin"` | `gamma_stall != none` | Delegates `Pr[sum(r_i * W_i) > eps_slack] <= gamma_stall` to certified external plugin |

Stall evaluation fails closed with structured diagnostics for malformed or missing context: omitted required context emits `V9_STALL_CONTEXT_MISSING`; wrong-typed, non-finite, or out-of-domain context emits `V9_STALL_CONTEXT_INVALID`. Deterministic timeout hazard checks require finite `r_cyc_resid >= 0` and `eps_slack >= 0`; `W_max_cyc` must be a positive integer; `gamma_timeout` and `gamma_stall` must be finite and `> 0`. The stochastic timeout estimator requires explicit `profile` with integer `d > 0`, policy with integer `watermark_pairs > 0`, positive integer `admitted_pool`, and validates any explicit `pr_any_timeout` as a finite probability in `[0, 1]`. Plugin handler exceptions, incompatible signatures, or invalid return objects emit `STALL_PLUGIN_ERROR`.

---

## 6. The `ltc` v1.0 MLIR Dialect

### 6.1 Types

```mlir
!ltc.lqubit<family = "rotated_surface" | "q412", d = <i32>, orient = "xz" | "zx" | "iso">
!ltc.factory_slot<kind = "magic_t" | "magic_ccz", phase = "isolated" | "merge_committed" | "entangled">
!ltc.seam_batch<d_s = <i32>, mode = "full_batch" | "refill", batch_size = <i32>>
```

### 6.2 Closed Clifford Gate Allowlist & Module Residual Binding

- **Closed `ltc.cond_clifford` Gate Allowlist:** Only the 9 single-qubit Clifford gates `{"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg"}` are permitted in `ltc.cond_clifford`. During QIR lowering (`qir/emitter.py`) and default-deny QIR projection (`qir/llvm_parser.py`), the `__quantum__ltc__*` runtime ABI is closed to `code_convert`, `patch_rotate`, `remote_seam_merge`, `t_inject`, and `cond_{i,x,y,z,h,s,sdg,sx,sxdg}`.
- **Non-Circular Residual Hazard Binding:** Every `builtin.module` **MUST** declare integer attributes `ltc.active_patches : i32` (`> 0`) and `ltc.resid_tmpl_id : i32` referencing a unique `id` in `template_lut`, constrained by `k_resid` (and audited against `witness.selected.resid_tmpl_id`):
  - When `k_resid == 0`: `resid_tmpl_id == 0`, `entry.d_eff == profile.d`, and `entry.kind == "clean"`.
  - When `k_resid > 0`: `resid_tmpl_id != 0`, `entry.d_eff < profile.d`, and `entry.kind != "clean"`.
  The static verifier computes the component residual cycle hazard rate directly as:
  $$r_{\text{cyc,resid}} = \text{active\_patches} \cdot \text{template\_lut}[\text{resid\_tmpl\_id}].p_{\text{cyc}}$$
  and cross-checks it against `witness.selected.stall_verdict.r_cyc_resid_wc` (`<= 1e-15`).
- **Function-Wide Unique SSA Namespace:** Every `func.func` enforces a single flat SSA namespace across all parameters, block arguments, operation results, and nested regions; redefining or shadowing an SSA name anywhere within the same function is prohibited (`LTC_DUPLICATE_SSA`).
- **Closed MLIR Op Allowlist and CFG-Lowered Control Flow (v1.0):** Every `ltc` v1.0 MLIR module **MUST** contain only the closed allowlisted regionless operations: `ltc.code_convert`, `ltc.patch_rotate`, `ltc.remote_seam_merge`, `ltc.t_inject`, `ltc.cond_clifford`, and CFG terminators `func.return`, `cf.br`, `cf.cond_br`, `cf.switch`. Structured or region-carrying ops (`scf.if`, `scf.yield`, `scf.for`, `scf.while`), arbitrary custom ops, and regions on allowlisted ops are rejected at both parse time and verification time with `QIR_UNLOWERABLE_OP` (lower structured control flow with `--convert-scf-to-cf` prior to `qt-ltc verify`), ensuring every verified v1.0 MLIR module is directly lowerable to QIR.

### 6.3 Reference Verified IR Example

**Legacy/illustrative arithmetic note:** The witness and `candidates_trace` values in this §6.3 reference bundle are legacy hand-authored full-program examples (not the arithmetic synthesized by applying §5.1 Pass 3 to the 5-op excerpt). Current Pass 3 synthesis uses the §5.1 formulas above; witness assembly re-stamps and re-signs those synthesized metrics rather than reusing these legacy example numbers.

Notes on the example below:
- `profile_catalog[d]` is an external host-side admission input and is never embedded in the module.
- `template_lut` shows 3 representative entries; production LUTs enumerate all $O(d^{k_{\max}})$ canonical bulk, edge, and corner templates up to `k_max`.
- `f0_nominal (0.940) < f_cross (0.962)` reflects a realistic 250 pairs/s link whose raw heralded pairs enter `HERALDED_DISTILL` and are promoted by background distillation before direct seam consumption.

```mlir
#profile = #ltc.profile_fingerprint<
  profile_hash = "sha256:9f84c2e1...",
  machine = "sc_grid_2d",
  d = 9 : i32,
  ctrl_fw = "qblox-2.4.1",
  dec_fw = "deltaflow2-3.1.0",
  p_phys = 1.0e-3 : f64,
  tau_se_ns = 1000 : i64,
  t_io_ns = 1220 : i64,
  t_dec0_ns = 4100 : i64,
  D_hw_max_cyc = 32 : i32,
  lambda_fault_per_cyc = 3.3e-10 : f64,
  n_detect_cyc = 4 : i32,
  t_solve_wc_ns = 3500 : i64,
  barrier_set = ["live_cond_meas", "non_clifford", "reset"],
  t_dec_table = [
    [3,  6,  1672],
    [5, 10,  2602],
    [7, 14,  4652],
    [9, 18,  6566]
  ]
>

#envelope = #ltc.defect_envelope<
  k_max = 3 : i32,
  k_resid = 1 : i32,
  c_max = 2 : i32,
  classes = ["ancilla", "coupler", "data"],
  reroute_mode = "relocate_clean",
  template_scope = "bulk_edge_corner"
>

#budget = #ltc.error_budget<
  eps_max = 1.0e-2 : f64,
  alpha_cut = 1.0e-5 : f64,
  beta_fault = 1.0e-4 : f64,
  sweep_objective = "min_eps_wc",
  sweep_candidates = [
    [7, 150], [7, 300],
    [9, 200], [9, 400],
    [11, 300], [11, 600],
    [13, 400], [13, 800]
  ]
>

#policy = #ltc.rendezvous_policy<
  select = "oldest_direct",
  batch_commit = "full_seam_batch",
  distill_trigger = "async_below_watermark",
  watermark_pairs = 200 : i32,
  f0_nominal = 0.940 : f64,
  f_cross = 0.962 : f64,
  f_discard = 0.850 : f64,
  tau_coh_us = 25000.0 : f64,
  decay_model = "depolarizing_0.25",
  link_rate_hz = 250.0 : f64
>

#stall_model = #ltc.stall_model<
  mode = "timeout",
  W_max_cyc = 900 : i32,
  gamma_timeout = 1.0e-3 : f64,
  gamma_stall = #ltc.none,
  plugin_id = "builtin.timeout_v1",
  contention_group = "link_0"
>

#admitted = #ltc.admitted_contract<
  profile_hash = "sha256:9f84c2e1...",
  admitted_d = 9 : i32,
  admitted_pool = 400 : i32,
  D_buf_cyc = 14 : i32,
  H_max_cyc = 9 : i32,
  spec_cap_cyc = 9 : i32,
  T_prog_cyc = 100000000 : i64,
  M_max = 2 : i32,
  eps_wc = 6.40e-3 : f64,
  eps_slack = 3.60e-3 : f64,
  template_lut_sym = @lut_sc_grid_2d_d9,
  witness_hash = "sha256:4b11a8c0..."
>

module attributes {
  ltc.version = "1.0",
  ltc.schedule_verified = true,
  ltc.active_patches = 50 : i32,
  ltc.resid_tmpl_id = 1 : i32,
  ltc.profile = #profile,
  ltc.envelope = #envelope,
  ltc.budget = #budget,
  ltc.policy = #policy,
  ltc.stall_model = #stall_model,
  ltc.admitted = #admitted
} {
  ltc.template_lut @lut_sc_grid_2d_d9 [
    #ltc.tmpl<id = 0, kind = "clean",        d_eff = 9, w_cut = 18, p_cyc = 1.2e-9, d_eps_drop = 4.0e-6, t_dec_ns = 6566>,
    #ltc.tmpl<id = 1, kind = "bulk_1_data",  d_eff = 8, w_cut = 20, p_cyc = 3.8e-9, d_eps_drop = 1.1e-5, t_dec_ns = 7120>,
    #ltc.tmpl<id = 2, kind = "edge_1_coupl", d_eff = 7, w_cut = 22, p_cyc = 1.2e-8, d_eps_drop = 3.4e-5, t_dec_ns = 7890>
  ]

  // Component 0: 50 active patches, k_resid = 1 -> r_cyc = 50 * 3.8e-9 = 1.9e-7 / cyc
  func.func @distributed_t_gadget_tail(
      %q_comp : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
      %q_comm : !ltc.lqubit<family="q412", d=2, orient="iso">,
      %fac    : !ltc.factory_slot<kind="magic_t", phase="isolated">,
      %batch  : !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
      -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz"> {

    // op_hazard = 9 * 1.9e-7 + 1.4e-6 = 3.11e-6 -> eps_suffix = 7.529e-5
    %q_link = ltc.code_convert %q_comm {
      src_d = 2 : i32, dst_d = 9 : i32,
      latency_cyc = 9 : i32, error_cost = 1.4e-6 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 7.529e-5 : f64
    } : (!ltc.lqubit<family="q412", d=2, orient="iso">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="zx">

    // op_hazard = 27 * 1.9e-7 + 2.1e-7 = 5.34e-6 -> eps_suffix = 7.218e-5
    %q_aligned = ltc.patch_rotate %q_link {
      latency_cyc = 27 : i32, error_cost = 2.1e-7 : f64,
      branch_class = #ltc.branch<"pauli_deferred">,
      component_id = 0 : i32, eps_suffix = 7.218e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="zx">)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    // op_hazard = 9 * 1.9e-7 + 5.0e-5 = 5.171e-5 -> eps_suffix = 6.684e-5
    %q_merged = ltc.remote_seam_merge %q_comp, %q_aligned, %batch {
      seam_d = 9 : i32, latency_cyc = 9 : i32, error_cost = 5.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 6.684e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.seam_batch<d_s=9, mode="full_batch", batch_size=153>)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    // Always causally commits %fac (isolated -> merge_committed -> entangled)
    // op_hazard = 18 * 1.9e-7 + 1.0e-5 = 1.342e-5 -> eps_suffix = 1.513e-5
    %q_t, %m_bit = ltc.t_inject %q_merged, %fac {
      latency_cyc = 18 : i32, error_cost = 1.0e-5 : f64,
      branch_class = #ltc.branch<"hard_barrier">,
      component_id = 0 : i32, eps_suffix = 1.513e-5 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">,
         !ltc.factory_slot<kind="magic_t", phase="isolated">)
     -> (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)

    // op_hazard = 9 * 1.9e-7 + 0.0 = 1.71e-6 -> eps_suffix = 1.71e-6
    %q_out = ltc.cond_clifford "S" %q_t if %m_bit {
      latency_cyc = 9 : i32, error_cost = 0.0 : f64,
      branch_class = #ltc.branch<"clifford_sinkable">,
      max_sink_cyc = 9 : i32,
      component_id = 0 : i32, eps_suffix = 1.71e-6 : f64
    } : (!ltc.lqubit<family="rotated_surface", d=9, orient="xz">, i1)
     -> !ltc.lqubit<family="rotated_surface", d=9, orient="xz">

    return %q_out : !ltc.lqubit<family="rotated_surface", d=9, orient="xz">
  }
}
```

---

## 7. Lowered QIR Logical Profile Metadata (12-Slot Symmetric Tuple)

Lowered QIR modules **MUST** carry all supervisor inputs in named LLVM metadata. `!qir.ltc.admitted` is a strict **12-slot positional mirror** of `#ltc.admitted_contract` (including `profile_hash` at slot `0` and `witness_hash` at slot `11`).

```llvm
!qir.ltc.version  = !{!"1.0"}

; [0] profile_hash, [1] d, [2] tau_se_ns, [3] t_io_ns, [4] t_dec0_ns, [5] D_hw_max_cyc
!qir.ltc.profile  = !{!"sha256:9f84c2e1...", i32 9, i64 1000, i64 1220, i64 4100, i32 32}

; 12-slot exact positional mirror of #ltc.admitted_contract:
; [0] profile_hash, [1] admitted_d, [2] admitted_pool, [3] D_buf_cyc,
; [4] H_max_cyc, [5] spec_cap_cyc, [6] T_prog_cyc, [7] M_max,
; [8] eps_wc, [9] eps_slack, [10] template_lut_sym, [11] witness_hash
!qir.ltc.admitted = !{!"sha256:9f84c2e1...", i32 9, i32 400, i32 14,
                      i32 9, i32 9, i64 100000000, i32 2,
                      double 6.40e-3, double 3.60e-3, !"lut_sc_grid_2d_d9", !"sha256:4b11a8c0..."}

; [0] select, [1] batch_commit, [2] distill_trigger, [3] watermark_pairs, [4] f0_nominal,
; [5] f_cross, [6] f_discard, [7] tau_coh_us, [8] decay_model, [9] link_rate_hz
!qir.ltc.policy   = !{!"oldest_direct", !"full_seam_batch", !"async_below_watermark",
                      i32 200, double 0.940, double 0.962, double 0.850,
                      double 25000.0, !"depolarizing_0.25", double 250.0}

; [0] mode, [1] W_max_cyc, [2] gamma_timeout, [3] gamma_stall, [4] plugin_id, [5] contention_group
!qir.ltc.stall    = !{!"timeout", i32 900, double 1.0e-3, null, !"builtin.timeout_v1", !"link_0"}

; [0] k_max, [1] k_resid, [2] c_max, [3] classes_ref, [4] reroute_mode, [5] template_scope
!qir.ltc.envelope = !{i32 3, i32 1, i32 2, !qir.ltc.classes, !"relocate_clean", !"bulk_edge_corner"}
!qir.ltc.classes  = !{!"ancilla", !"coupler", !"data"}

; Lowered template LUT metadata (id, kind, d_eff, w_cut, p_cyc, d_eps_drop, t_dec_ns)
!qir.ltc.lut      = !{!ltc.tmpl.0, !ltc.tmpl.1, !ltc.tmpl.2}
!ltc.tmpl.0       = !{i32 0, !"clean",        i32 9, i32 18, double 1.2e-9, double 4.0e-6, i64 6566}
!ltc.tmpl.1       = !{i32 1, !"bulk_1_data",  i32 8, i32 20, double 3.8e-9, double 1.1e-5, i64 7120}
!ltc.tmpl.2       = !{i32 2, !"edge_1_coupl", i32 7, i32 22, double 1.2e-8, double 3.4e-5, i64 7890}

; Instruction-level tags on lowered ltc calls (in-place ptr mutation convention):
%m = call i1 @__quantum__ltc__t_inject(ptr %q0, ptr %f0),
       !ltc.branch !{!"hard_barrier"}, !ltc.cyc !{i32 18}, !ltc.suffix !{double 1.513e-5}, !ltc.comp !{i32 0}

call void @__quantum__ltc__cond_s(ptr %q0, i1 %m),
       !ltc.branch !{!"clifford_sinkable", i32 9}, !ltc.cyc !{i32 9}, !ltc.suffix !{double 1.71e-6}, !ltc.comp !{i32 0}
```

---

## 8. Machine-Checkable Verifier Invariants (`V1`–`V10c`)

| ID | Name | Normative Condition |
| :--- | :--- | :--- |
| **V1** | **Profile & Envelope Validity** | `admitted.profile_hash == profile.profile_hash` (QIR: `!qir.ltc.admitted[0] == !qir.ltc.profile[0]`); `admitted.admitted_d == profile.d` (QIR: `[1] == [1]`); `0 <= k_resid <= k_max`; `len(envelope.classes) >= 1`; `ltc.active_patches > 0`. |
| **V2** | **LUT Coverage & Baseline Sanity** | All `template_lut` IDs are unique (`V2_DUPLICATE_TEMPLATE_ID`); `ltc.resid_tmpl_id` exists in `template_lut` and matches `k_resid` (`clean` at `d` for `0`, degraded `id!=0`, `d_eff<d` for `>0`); `min_{tmpl}(tmpl.d_eff) >= max(3, min(t_dec_table.d))`; every `tmpl` has `w_cut > 0`, `0.0 < p_cyc <= 1.0`, `0.0 <= d_eps_drop <= 1.0`, `t_dec_ns >= 0`, and `tmpl.t_dec_ns >= baseline_t_dec(floor_tabulated(tmpl.d_eff))`. *(Note: V2 is a structural sanity check against transcription/impossible values; physical soundness comes from deformed-DEM Monte Carlo characterization.)* |
| **V3** | **Sound Buffer Depth** | `D_buf_cyc >= max_{tmpl in lut} ceil((t_io_ns + t_dec0_ns + tmpl.t_dec_ns) / tau_se_ns)` AND `D_buf_cyc <= D_hw_max_cyc`. |
| **V4** | **Speculation Horizon** | `spec_cap_cyc == min(D_buf_cyc, H_max_cyc)` AND every `cond_clifford.max_sink_cyc <= spec_cap_cyc`. |
| **V5** | **Budget Conservation** | `abs((eps_wc + eps_slack) - eps_max) <= 1e-12` AND `eps_slack >= 0.0`. |
| **V6** | **Suffix Freshness & Monotonicity** | `ltc.schedule_verified == true`; for every DAG edge $u \to v$, `eps_suffix[u] >= op_hazard(u, k_resid) + eps_suffix[v]`. |
| **V7** | **Seam Batch & Orientation Typing** | `remote_seam_merge` patch operands share `(family, d, orient)`; `batch_size >= seam_d * (2 * seam_d - 1)` for `mode = "full_batch"`, or `batch_size >= 2 * seam_d - 1` for `mode = "refill"`. |
| **V8** | **Logical Slot Linearity** | Each `!ltc.factory_slot` and `!ltc.seam_batch` SSA value has use-count $\le 1$. *(Note: Enforces single logical consumption; Tier-1 discard performs physical slot rotation behind the logical handle at runtime.)* |
| **V9** | **Deterministic Stall Guard** | If `mode == "prefill"`: `admitted_pool >= K * B(d_s)` AND `last_merge_cyc + last_merge_seam_d <= T_expire_cyc` (with positive integer `tau_se_ns` and finite valid policy parameters). If `mode == "timeout"`: `gamma_timeout != null/none` AND `gamma_timeout` finite `> 0` AND `W_max_cyc` positive integer AND `r_cyc_resid_wc`/`eps_slack` finite with `>= 0` AND `K * W_max_cyc * r_cyc_resid_wc <= eps_slack`. If `mode == "correlated_queue_plugin"`: `gamma_stall != null/none` AND finite `> 0`. Missing/invalid context fails closed via `V9_STALL_CONTEXT_MISSING`/`V9_STALL_CONTEXT_INVALID` (or the mode-specific `V9_*_MISSING` codes). |
| **V10a** | **Witness Self-Binding** | `admitted.witness_hash == sha256(jcs(witness \ {"witness_hash"}))` checked on `#ltc.admitted_contract.witness_hash` and `!qir.ltc.admitted[11]`. |
| **V10b** | **Pre-Stamp IR & QIR Binding** | `witness.verified_ir_hash == sha256(mlir_generic_canonical_ssa_v1(ir, witness_hash=""))`. When `artifact_scope == "mlir_and_qir"`, `witness.verified_qir_hash == sha256(jcs(qir_ltc_projection_jcs_v1(qir, admitted[11]="")))`. |
| **V10c** | **Field-by-Field Semantic Equality** | All 11 non-hash fields of `#ltc.admitted_contract` and `!qir.ltc.admitted[0..10]` **MUST** equal their paired fields in `witness.selected` (exact match for strings/ints; `abs(a - b) <= 1e-15` for floats). |

### V10c Mandatory 11-Field Parity Map

| QIR Slot | `#ltc.admitted_contract` Field | Witness JSON Path |
| :--- | :--- | :--- |
| `[0]` | `profile_hash` | `selected.profile_hash` |
| `[1]` | `admitted_d` | `selected.admitted_d` |
| `[2]` | `admitted_pool` | `selected.admitted_pool` |
| `[3]` | `D_buf_cyc` | `selected.D_buf_cyc` |
| `[4]` | `H_max_cyc` | `selected.H_max_cyc` |
| `[5]` | `spec_cap_cyc` | `selected.spec_cap_cyc` |
| `[6]` | `T_prog_cyc` | `selected.T_prog_cyc` |
| `[7]` | `M_max` | `selected.M_max` |
| `[8]` | `eps_wc` | `selected.arithmetic.eps_wc` |
| `[9]` | `eps_slack` | `selected.arithmetic.eps_slack` |
| `[10]` | `template_lut_sym` | `selected.template_lut_sym` |

*(Slot `[11]` is `witness_hash`, verified by `V10a`. `witness.selected.template_lut_hash` is non-normative / informational only.)*

### Structural-Defect Suppression Rule (`V6` / `V9`)

When static verification detects any function-level CFG or SSA defect (`LTC_CFG_MALFORMED`, `LTC_UNDEFINED_BLOCK`, `LTC_DUPLICATE_SSA`, `LTC_UNDEFINED_SSA`), downstream CFG/SSA-dependent hazard and timeline evaluations (`V6` per-operation/DAG-edge `eps_suffix` walk, `V9` `prefill` TTL check `max_merge_end_cyc > T_expire_cyc`, and `V9` `timeout` wait-hazard ceiling `K * W_max_cyc * r_cyc_resid > eps_slack`) **MAY BE** suppressed for that pass so malformed graphs or duplicate bindings do not produce spurious arithmetic failures. Module-level configuration invariants—including `V1`–`V5`, `V6` `ltc.schedule_verified == true`, `V9` `gamma_timeout` / `gamma_stall` presence, and `V9` `prefill` `admitted_pool >= required_pool`—together with `V7`–`V8` remain unconditionally enforced.

---

## 9. Canonical Serialization Specifications

### 9.1 MLIR Canonicalizer: `mlir_generic_canonical_ssa_v1`

Two MLIR toolchains produce byte-identical pre-stamp digests if and only if they enforce every rule below:

1. **Generic Form & Inline Aliases:** Print exclusively in MLIR generic operation syntax with all attribute and type aliases expanded inline (`useLocalScope(true)`). No top-level `#alias` or `!alias` definitions.
2. **Strip Locations & Root Symbol:** Strip all `loc(...)` debug annotations and any `sym_name` on the root `builtin.module`.
3. **Top-Level Operation Sorting:** All top-level operations inside `builtin.module` **MUST** carry a symbol name (`ltc.template_lut`, `func.func`, etc.) and **MUST** be sorted lexicographically by `(sym_name, op_name)` UTF-8 byte order. Non-symbol top-level ops are prohibited.
4. **Dictionary & Set Ordering:** Sort all `DictionaryAttr` keys lexicographically by UTF-8 byte order. Sort `t_dec_table` by `d_clean` ascending, `template_lut` entries by `id` ascending, and string sets (`barrier_set`, `classes`) lexicographically.
5. **Mandatory Blank `witness_hash`:** Retain the key inside `#ltc.admitted_contract` as `witness_hash = ""` (never omit the key).
6. **Custom IEEE-754 Hex-Float Serializer:** Format every `f64` attribute as lowercase `0x` plus 16 IEEE-754 hex digits. *(Implementation note: standard `--mlir-print-op-generic` does not force hex floats; conformant toolchains **MUST** use a dedicated `ltc-canonical-print` serializer or `FloatAttr` post-processor.)*
7. **Deterministic CFG RPO and Nested Region Walk:**
   - Within any region, traverse CFG blocks in DFS reverse post-order (RPO) using fixed outgoing edge order: `[true_dest, false_dest]` for conditional branches (`cf.cond_br`), `[default_dest, case_1, ...]` sorted by ascending signed case integer for switches (`cf.switch`), and operand declaration order for all other terminators. Number blocks `^bb0, ^bb1, ...`.
   - All accepted `ltc` v1.0 operations are regionless (see §6.2); region-carrying ops (`scf.if`, `scf.yield`, `scf.for`, `scf.while`, or any nested-region extension) are rejected with `QIR_UNLOWERABLE_OP`. Future region-carrying extensions **MUST** traverse nested regions in MLIR's fixed region-index order (`0, 1, ...`), applying block RPO recursively inside each region.
   - Assign SSA value names `%0, %1, ...` strictly in lexical preorder encounter order across the function-wide unique SSA namespace with all source name hints disabled.
8. **Byte Encoding:** UTF-8, Unix LF (`\n`), zero comments, single trailing newline.

### 9.2 QIR Canonicalizer: `qir_ltc_projection_jcs_v1` (Closed Default-Deny Allowlist)

Raw LLVM bitcode is **NEVER** hashed. Instead, the QIR module is validated against a closed **default-deny** subset and projected into a deterministic JSON document serialized with **RFC 8785 JCS** (requiring JSON integers within exact I-JSON IEEE-754 double precision `[-2^53 + 1, 2^53 - 1]`) and hashed with SHA-256.

#### A. Closed Type, Constant, and Global Allowlist (All Unlisted Constructs REJECTED)
- **Allowed SSA & Parameter Types:** `i1`, `i8`, `i16`, `i32`, `i64`, `f64`, `ptr` (`addrspace(0)` only, normalized to `"ptr"` across LLVM 14 typed pointers and LLVM 17+ opaque pointers; any `addrspace(N)` with $N \ne 0$ is **REJECTED**).
- **Allowed Function Return Types:** Above types plus `void` (`void` is return-only; **REJECTED** as parameter or SSA type).
- **Prohibited Types:** Structs (`{...}`), arrays (`[N x T]`), vectors (`<N x T>`, `<vscale x N x T>`), `half`, `bfloat`, `fp128`, `token`.
- **Allowed Constants:** `"const:<int_ty>:<signed_dec>"`, `"const:f64:0x<16_lowercase_hex>"`, `"const:ptr:null"`. **`undef`, `poison`, and `zeroinitializer` are REJECTED** (timing and branch-horizon soundness requirement).
- **Module Globals:** **NONE.** All globals, aliases, `ifunc`, `module asm`, inline `asm`, `llvm.used`, and `llvm.compiler.used` are **REJECTED**.

#### B. Stripped Pre-Numbering Constructs
Exclude before SSA numbering: `source_filename`, `target datalayout`, `target triple`, `!dbg`, LLVM 19+ `DbgRecord` (`#dbg_value`, `#dbg_declare`), `llvm.dbg.*`, `llvm.lifetime.*`, `llvm.assume`, `llvm.experimental.noalias.*`, and `llvm.ident`.

#### C. Closed Opcode Allowlist & 5-Key Uniform Instruction Schema
Every retained instruction projects to the 5-key JSON object `{"op", "args", "attrs", "res", "ltc"}` *(note: under RFC 8785 JCS, keys serialize alphabetically as `{"args":..., "attrs":..., "ltc":..., "op":..., "res":...}`)*.

| Instruction Family | Allowed Opcodes | `args` | `attrs` | `res` |
| :--- | :--- | :--- | :--- | :--- |
| **Direct Non-Varargs Call** | `call` (`@name` only; indirect `call %fptr` **REJECTED**) | `[arg_0, ...]` | `{"callee": "<name>", "ret_ty": "<ty>"}` | `"%k"` or `null` |
| **Memory (non-volatile, non-atomic)** | `alloca`, `load`, `store` (`volatile`/atomic, `getelementptr`, `atomicrmw`, `cmpxchg`, `fence` **REJECTED**) | `[count]` / `[ptr]` / `[val, ptr]` | `{"ty": "<elem_ty>", "align": <int>}` | `"%k"` or `null` |
| **Integer & Float ALU** | `add`, `sub`, `mul`, `udiv`, `sdiv`, `urem`, `srem`, `shl`, `lshr`, `ashr`, `and`, `or`, `xor`, `fadd`, `fsub`, `fmul`, `fdiv`, `fneg` (`frem` **REJECTED** intentionally: lowers to target `libm fmod`, violating static WCET) | `[lhs, rhs]` (or `[x]` for `fneg`) | `{"ty": "<ty>"}` | `"%k"` |
| **Compare / Select** | `icmp`, `fcmp`, `select` | `[lhs, rhs]` / `[cond, t, f]` | `{"pred": "<pred>", "ty": "<ty>"}` / `{"ty": "<ty>"}` | `"%k"` |
| **Scalar Casts** | `zext`, `sext`, `trunc`, `sitofp`, `uitofp`, `fptosi`, `fptoui` (`ptrtoint`, `inttoptr`, `bitcast`, `addrspacecast` **REJECTED**) | `[src]` | `{"src_ty": "<ty>", "dst_ty": "<ty>"}` | `"%k"` |
| **Phi** | `phi` | `[]` | `{"ty": "<ty>", "in": [[pred_id, val], ...]}` (sorted asc by `pred_id`) | `"%k"` |
| **CFG Terminators** | `br`, `br_cond`, `switch`, `ret` (`unreachable`, `freeze`, `invoke`, `landingpad`, `resume`, `indirectbr`, `callbr` **REJECTED**) | `[]` / `[cond]` / `[val]` / `[] or [val]` | `{"targets":[bb]}` / `{"targets":[t_bb, f_bb]}` / `{"ty":"<ty>","default":bb,"cases":[[int,bb],...]}` / `null` | `null` |

`ltc` is `null` on non-`ltc` instructions and `{"branch": [...], "cyc": <int>, "suffix": <f64>, "comp": <int>}` on lowered `ltc` calls. Every verified `ltc` v1.0 MLIR module contains only the closed regionless op allowlist (the five `ltc.*` ops plus CFG terminators `func.return`, `cf.br`, `cf.cond_br`, `cf.switch`), with structured `scf.*` and arbitrary custom or region-carrying ops rejected upfront (`QIR_UNLOWERABLE_OP`; lower structured control flow with `--convert-scf-to-cf` prior to `qt-ltc verify`), so every verified v1.0 MLIR module lowers directly to QIR; `cf.switch` case integers must be unique and losslessly representable in the selector bitwidth (`{0, 1}` for `i1`; `[-(2^(W-1)), 2^(W-1) - 1]` for `iW`).

#### D. Call Attributes and Instruction Flags (Default-Deny)
- **Call/Parameter Strip Allowlist (10 hints):** `signext`, `zeroext`, `noundef`, `nonnull`, `readonly`, `nocapture`, `nofree`, `nosync`, `willreturn`, `tail`. Stripping `signext`/`zeroext` assumes a single fixed QIR runtime ABI across `__quantum__ltc__*` entry points.
- **Rejected Call/Parameter Attributes:** All unlisted attributes **MUST** be rejected—including `musttail`, `notail`, `byval`, `inalloca`, `sret`, `preallocated`, `byref`, LLVM 21+ `captures(...)`, and `align N` (`align N` is documented as a safe future one-line strip-allowlist extension if QIR frontends emit it routinely).
- **Integer Wrapping Flags:** `nsw` and `nuw` are stripped post-optimization (a refinement strip converting overflow `poison` to defined two's-complement wrap; sound provided no upstream pass exploited out-of-domain overflow assumptions and downstream codegen executes on the stripped IR).
- **Rejected Poison Flags:** `exact`, `disjoint` (`or`), `samesign` (`icmp`, LLVM 19+), `nneg` (`zext`, LLVM 18+).
- **Rejected Fast-Math Flags (Strict IEEE-754 Required):** All eight fast-math flags are **REJECTED**—both value-changing flags (`contract`, `reassoc`, `arcp`, `afn`, `nsz`, `fast`, which alter `fcmp` outcomes) and pure poison-generating flags (`nnan`, `ninf`). Frontends compiling with `-ffast-math` or equivalent **MUST** lower strict IEEE-754 before projection.

#### E. Deterministic Projection Ordering Rules
- `module_metadata.admitted[11]`: forced to `""` before hashing.
- `module_metadata.envelope[3]` (`classes`): lexicographic UTF-8 ascending.
- `module_metadata.template_lut`: integer `id` ascending.
- `functions`: defined function bodies only, sorted lexicographically by `name`.
- `blocks`: unreachable blocks stripped; remaining blocks ordered by DFS RPO from entry using `[true_bb, false_bb]` for `br_cond` and `[default, ascending signed cases...]` for `switch`, numbered `0, 1, ...`.
- `ops`: `phi` instructions grouped first (sorted lexicographically by `(attrs.ty, attrs.in)` if multiple exist), followed by non-`phi` instructions in program order; SSA values renumbered `%0, %1, ...` from function parameters through instructions.

---

## 10. Acyclic Dual-Hash Witness Chain and Bundle Schema

### 10.1 Normative 5-Step Assembly Sequence

```text
Step 1 (Pre-stamp MLIR):   Emit verified ltc MLIR with #ltc.admitted_contract.witness_hash = ""
                           -> mlir_generic_canonical_ssa_v1 -> sha256 -> verified_ir_hash
Step 2 (Pre-stamp QIR):    Lower to QIR LLVM IR with !qir.ltc.admitted[11] = ""
                           -> qir_ltc_projection_jcs_v1 (forcing admitted[11] = "")
                           -> RFC 8785 JCS -> sha256 -> verified_qir_hash
                           (Set verified_qir_hash = null if artifact_scope == "mlir_only")
Step 3 (Assemble Witness): Build witness JSON containing verified_ir_hash and verified_qir_hash,
                           omitting the "witness_hash" key
Step 4 (Compute Digest):   RFC 8785 JCS over Step 3 JSON -> sha256 -> witness_hash
Step 5 (Stamp Outputs):    Insert witness_hash into witness JSON, #ltc.admitted_contract.witness_hash,
                           and !qir.ltc.admitted[11]
```

`artifact_scope == "mlir_only"` **MUST** be rejected by QIR runtimes at job admission.

### 10.2 Reference Witness Bundle (`ltc` v1.0)

```json
{
  "ltc_version": "1.0",
  "verdict": "ADMIT",
  "artifact_scope": "mlir_and_qir",
  "hash_spec": {
    "algorithm": "sha256",
    "witness_canonicalization": "rfc8785_jcs_omit_witness_hash",
    "ir_canonicalization": "mlir_generic_canonical_ssa_v1",
    "qir_canonicalization": "qir_ltc_projection_jcs_v1",
    "blank_witness_hash_literal": ""
  },
  "witness_hash": "sha256:4b11a8c0...",
  "verified_ir_hash": "sha256:81e30a9d...",
  "verified_qir_hash": "sha256:2f9c71e4...",

  "inputs": {
    "profile_hash": "sha256:9f84c2e1...",
    "profile_catalog_hash": "sha256:3c72b104...",
    "envelope": {
      "k_max": 3, "k_resid": 1, "c_max": 2,
      "classes": ["ancilla", "coupler", "data"],
      "reroute_mode": "relocate_clean",
      "template_scope": "bulk_edge_corner"
    },
    "budget": {
      "eps_max": 0.01, "alpha_cut": 1e-05, "beta_fault": 0.0001,
      "sweep_objective": "min_eps_wc",
      "sweep_candidates": [[7,150],[7,300],[9,200],[9,400],[11,300],[11,600],[13,400],[13,800]]
    },
    "policy": {
      "hash": "sha256:7c30e912...",
      "select": "oldest_direct",
      "batch_commit": "full_seam_batch",
      "distill_trigger": "async_below_watermark",
      "watermark_pairs": 200,
      "f0_nominal": 0.94,
      "f_cross": 0.962,
      "f_discard": 0.85,
      "tau_coh_us": 25000.0,
      "decay_model": "depolarizing_0.25",
      "link_rate_hz": 250.0
    },
    "stall_model": {
      "mode": "timeout",
      "W_max_cyc": 900,
      "gamma_timeout": 0.001,
      "gamma_stall": null,
      "plugin_id": "builtin.timeout_v1",
      "contention_group": "link_0"
    }
  },

  "passes": [
    {"name": "ltc-envelope-synth", "dag_hash": "sha256:a10f...", "lut_hash": "sha256:b42c...", "lut_entry_count": 312},
    {"name": "ltc-qsink-schedule", "dag_hash": "sha256:c91d..."},
    {"name": "ltc-hazard-verify",  "dag_hash": "sha256:e54a...", "program_eps_suffix_entry": 0.00618, "tail_excerpt_eps_suffix": 7.529e-05}
  ],

  "selected": {
    "admitted_d": 9,
    "admitted_pool": 400,
    "profile_hash": "sha256:9f84c2e1...",
    "D_buf_cyc": 14,
    "H_max_cyc": 9,
    "spec_cap_cyc": 9,
    "T_prog_cyc": 100000000,
    "M_max": 2,
    "arithmetic": {
      "eps_max": 0.01,
      "program_eps_suffix_entry": 0.00618,
      "eps_fault_events": 2.04e-05,
      "eps_tail_overflow": 0.0001996,
      "eps_wc": 0.0064,
      "eps_slack": 0.0036
    },
    "template_lut_sym": "lut_sc_grid_2d_d9",
    "resid_tmpl_id": 1,
    "template_lut_hash": "sha256:b42c...",
    "stall_verdict": {
      "mode": "timeout",
      "K_merges": 4,
      "W_max_cyc": 900,
      "r_cyc_resid_wc": 1.9e-07,
      "wait_hazard_det": 0.000684,
      "eps_slack": 0.0036,
      "pr_any_timeout": 0.00042,
      "gamma_timeout": 0.001,
      "passed": true
    }
  },

  "candidates_trace": [
    {"d": 7,  "pool": 150, "stage": "hazard",   "status": "REJECT", "eps_wc": 0.0142, "reason": "eps_slack_negative"},
    {"d": 7,  "pool": 300, "stage": "hazard",   "status": "REJECT", "eps_wc": 0.0142, "reason": "eps_slack_negative"},
    {"d": 9,  "pool": 200, "stage": "stall",    "status": "REJECT", "eps_wc": 0.0064, "pr_any_timeout": 0.012, "reason": "gamma_timeout_exceeded"},
    {"d": 9,  "pool": 400, "stage": "stall",    "status": "ADMIT_CANDIDATE", "eps_wc": 0.0064, "D_buf_cyc": 14, "pr_any_timeout": 0.00042},
    {"d": 11, "pool": 300, "stage": "stall",    "status": "REJECT", "eps_wc": 0.0071, "D_buf_cyc": 21, "reason": "gamma_timeout_exceeded"},
    {"d": 11, "pool": 600, "stage": "stall",    "status": "ADMIT_CANDIDATE", "eps_wc": 0.0071, "D_buf_cyc": 21, "pr_any_timeout": 0.00040852326563812444},
    {"d": 13, "pool": 400, "stage": "envelope", "status": "REJECT", "D_buf_cyc": 34, "reason": "D_buf_exceeds_hw_max"},
    {"d": 13, "pool": 800, "stage": "envelope", "status": "REJECT", "D_buf_cyc": 34, "reason": "D_buf_exceeds_hw_max"}
  ],

  "selection_rule": "min_eps_wc over ADMIT_CANDIDATE",
  "selected_objective_value": 0.0064
}
```

---

## 11. Quarantined Open Research Interface (G1 + G4)

Deriving a tight, sound tail bound for $\Pr\left[\sum_{i=1}^{K} r_i W_i > \varepsilon_{\text{slack}}\right] \le \gamma_{\text{stall}}$ when multiple compute components share one heralding link with depolarizing `direct -> distill -> discard` pool aging and full seam-batch commits remains an open research problem. Independent Chernoff bounds underestimate correlated tail risk and **MUST NOT** be shipped as certified admission checks.

In `ltc` v1.0, this problem is quarantined behind `#ltc.stall_model.mode = "correlated_queue_plugin"`. Unregistered plugins **MUST** fail admission with a structured rejection error (`UNREGISTERED_STALL_PLUGIN`). Production deployments under v1.0 use `mode = "prefill"` or `mode = "timeout"`.