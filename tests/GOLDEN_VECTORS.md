# Golden Vectors and Conformance Matrix (`qt-ltc` v1.0)

This file is the hand-verified numerical and behavioral ground truth for `pytest`.

**Anti-Tautology Rule:** Unit tests **MUST** compare outputs against the literal expected constants tabulated below. Never compute expected values inside a test using the same helper function under test.

**Normative Tolerances:**
- `V5` budget conservation: `abs((eps_wc + eps_slack) - eps_max) <= 1e-12`
- `V6` suffix monotonicity float guard: `1e-15`
- `V10c` JSON float round-trip parity: `abs(a - b) <= 1e-15`
- `V10a` / `V10b` SHA-256 digests: exact lowercase 64-hex-character byte equality (`"sha256:<64 hex>"`)

---

## 1. Verified Numeric Truth Tables

### Table 1.1: SKYTALE Hardware Profile Baseline (`d = 3, 5, 7, 9`)

Anchored to the September 2026 Qblox + Riverlane Deltaflow 2 Project SKYTALE dataset (`tau_se_ns = 1000`, `t_dec0_ns = 4100`, `D_hw_max_cyc = 32`).

| `d_clean` | Physical Qubits | `w_cut_clean` | `t_io_ns` | `t_dec0_ns` | `t_dec_ns` | Total Loop (`ns`) | Step `Delta` (`ns`) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `3` | 17 | `6` | `1114` | `4100` | `1672` | `6886` | — |
| `5` | 49 | `10` | `1114` | `4100` | `2602` | `7816` | `+930` |
| `7` | 97 | `14` | `1114` | `4100` | `4652` | `9866` | `+2050` |
| `9` | 161 | `18` | `1220` | `4100` | `6566` | `11886` | `+2020` |

*Linear-extrapolation sanity check (Milestone 3):* Extrapolating linearly from `d=3 -> 5` (`+465 ns/d`) predicts `6886 + 6 * 465 = 9676 ns` at `d = 9`, underpredicting measured `11886 ns` by `2210 ns` (`18.6%`).

### Table 1.2: Reference `template_lut` at `d = 9` and `D_buf_cyc` Derivation

Profile parameters: `t_io_ns = 1220`, `t_dec0_ns = 4100`, `tau_se_ns = 1000`, `D_hw_max_cyc = 32`.

| `id` | `kind` | `d_eff` | `w_cut` | `p_cyc` | `d_eps_drop` | `t_dec_ns` | Floor Tabulated Clean `d` (`t_dec_ns`) | Total Loop (`ns`) | `ceil(loop / tau_se_ns)` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `clean` | `9` | `18` | `1.2e-9` | `4.0e-6` | `6566` | `d=9` (`6566`) | `11886` | `12` |
| `1` | `bulk_1_data` | `8` | `20` | `3.8e-9` | `1.1e-5` | `7120` | `d=7` (`4652`) | `12440` | `13` |
| `2` | `edge_1_coupl` | `7` | `22` | `1.2e-8` | `3.4e-5` | `7890` | `d=7` (`4652`) | `13210` | `14` |

- **Sound `D_buf_cyc`:** `max(12, 13, 14) = 14 <= 32` (`PASS`).
- **Critical off-by-one trap:** `D_buf_cyc = 13` covers `id=1` (`12440 ns`) but underprovisions `id=2` (`13210 ns -> 14`) and **MUST** fail with `V3_DBUF_UNDERPROVISIONED`.

### Table 1.3: 5-Op `distributed_t_gadget_tail` Suffix Hazard Chain

Component 0 parameters: `ltc.active_patches = 50`, `ltc.resid_tmpl_id = 1` (`k_resid = 1`, `id != 0`, `d_eff = 8 < 9`, `kind = "bulk_1_data" != "clean"` per `ADR-013`) at residual bulk rate `3.8e-9 / cyc` -> `r_cyc_resid = 50 * 3.8e-9 = 1.9e-7 / cyc`.
Formula per op: `op_hazard = latency_cyc * 1.9e-7 + error_cost`; `eps_suffix[u] = op_hazard[u] + eps_suffix[v]`.

| Reverse Order | Operation | `latency_cyc` | `error_cost` | Memory Term (`latency_cyc * r_cyc`) | Exact `op_hazard` | Exact `eps_suffix` | Branch Class |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| 1 (tail) | `ltc.cond_clifford "S"` | `9` | `0.0` | `1.71e-6` | `1.71e-6` | `1.71e-6` | `clifford_sinkable` (`max_sink_cyc = 9`) |
| 2 | `ltc.t_inject` | `18` | `1.0e-5` | `3.42e-6` | `1.342e-5` | `1.513e-5` | `hard_barrier` |
| 3 | `ltc.remote_seam_merge` | `9` | `5.0e-5` | `1.71e-6` | `5.171e-5` | `6.684e-5` | `hard_barrier` (`seam_d = 9`, `batch_size = 153`) |
| 4 | `ltc.patch_rotate` | `27` | `2.1e-7` | `5.13e-6` | `5.34e-6` | `7.218e-5` | `pauli_deferred` |
| 5 (entry) | `ltc.code_convert` | `9` | `1.4e-6` | `1.71e-6` | `3.11e-6` | `7.529e-5` | `pauli_deferred` (`src_d = 2`, `dst_d = 9`) |

- **Seam batch identity (`V7`):** `B(seam_d = 9) = 9 * (2 * 9 - 1) = 9 * 17 = 153` pairs (`17` pairs/cycle across `9` QEC cycles).
- **Speculation cap identity (`V4`):** `H_max_cyc = 9`, `D_buf_cyc = 14` -> `spec_cap_cyc = min(14, 9) = 9`; `cond_clifford.max_sink_cyc = 9 <= 9` (`PASS`).

### Table 1.4: Full-Program Budget, Stall Check, and Non-Monotonic `(d, pool)` Sweep

| Quantity | Formula / Input | Expected Value | Check |
| :--- | :--- | :---: | :--- |
| `eps_max` | Declared budget ceiling | `1.0e-2` (`0.01`) | Input |
| `program_eps_suffix_entry` | Full program entry suffix | `6.18e-3` (`0.00618`) | Pass 3 output |
| `eps_fault_events` | `M_max = 2` fault reroute debits | `2.04e-5` (`0.0000204`) | Pass 3 output |
| `eps_tail_overflow` | Tail overflow past `D_buf_cyc = 14` | `1.996e-4` (`0.0001996`) | Pass 3 output |
| `eps_wc` | `6.18e-3 + 2.04e-5 + 1.996e-4` | `6.40e-3` (`0.0064`) | Exact sum |
| `eps_slack` | `1.0e-2 - 6.40e-3` | `3.60e-3` (`0.0036`) | `V5`: `abs((6.4e-3 + 3.6e-3) - 1.0e-2) = 0.0 <= 1e-12` |
| `wait_hazard_det` (`timeout`) | `K=4 * W_max_cyc=900 * r_cyc=1.9e-7` | `6.84e-4` (`0.000684`) | `V9`: `6.84e-4 <= 3.60e-3` (`PASS`) |
| `pr_any_timeout` (`d=9, pool=400`) | Admission estimator | `4.2e-4` (`0.00042`) | `4.2e-4 <= gamma_timeout (1.0e-3)` (`PASS`) |
| `pr_any_timeout` (`d=11, pool=600`) | Admission estimator | `4.0852326563812444e-4` (`0.00040852326563812444`) | `<= gamma_timeout (1.0e-3)` (`PASS`) |

**Expected Non-Monotonic Sweep Outcomes (`sweep_objective = "min_eps_wc"`):**
- `(7, 150)` and `(7, 300)` -> `REJECT` at `hazard` (`eps_wc = 1.42e-2 > 1.0e-2`).
- `(9, 200)` -> `REJECT` at `stall` (`pr_any_timeout = 1.2e-2 > 1.0e-3`).
- `(9, 400)` -> **`ADMIT` WINNER** (`eps_wc = 6.40e-3`, `D_buf_cyc = 14`).
- `(11, 300)` -> `REJECT` at `stall`; `(11, 600)` -> `ADMIT_CANDIDATE` (`eps_wc = 7.10e-3`, loses to `d=9` on `min_eps_wc`).
- `(13, 400)` and `(13, 800)` -> `REJECT` at `envelope` (`D_buf_cyc = 34 > D_hw_max_cyc = 32`).

### Table 1.5: Depolarizing Buffer Aging (`direct -> distill -> discard`) & Prefill TTL

Policy parameters: `tau_coh_us = 25000.0`, `tau_se_ns = 1000` (`tau_coh_cyc = 25000`), `f_cross = 0.962`, `f_discard = 0.850`, asymptote `F_inf = 0.25`.

| Scenario | `F_0` | Initial Regime | Exact `t_cross_cyc` (`DIRECT -> DISTILL`) | Exact `T_expire_cyc` (`DISTILL -> EVICTED`) |
| :--- | :---: | :--- | :---: | :---: |
| Raw heralded pair | `0.940` | `HERALDED_DISTILL` | `0` (already below `0.962`) | `floor(25000 * ln(0.690 / 0.600)) = 3494` |
| Distilled ready pair | `0.985` | `HERALDED_DIRECT` | `floor(25000 * ln(0.735 / 0.712)) = 794` | `floor(25000 * ln(0.735 / 0.600)) = 5073` |

- **Prefill TTL boundary vector (`V9`, using `T_expire_cyc = 3494`, `last_merge_seam_d = 9`):**
  - `last_merge_cyc = 3485` -> `3485 + 9 = 3494 <= 3494` (`PASS`).
  - `last_merge_cyc = 3486` -> `3486 + 9 = 3495 > 3494` (`FAIL`: `V9_PREFILL_TTL_EXCEEDED`).
- **Batch commit guard vector (Supervisor Milestone 5, `seam_d = 9`):**
  - Batch of 153 pairs where oldest remaining TTL `min(T_expire_cyc(s) - age_cyc(s)) = 9` -> `COMMIT` (`PASS`).
  - Batch of 153 pairs where 152 pairs have remaining TTL `100` and 1 pair has remaining TTL `8` -> `WAIT` (must NOT commit on freshest pair).

### Table 1.6: Exact IEEE-754 Binary64 Hex-Float Vectors (`mlir_generic_canonical_ssa_v1`)

| Decimal Value | Exact Lowercase 16-Hex IEEE-754 Literal |
| :---: | :---: |
| `0.0` | `0x0000000000000000` |
| `1.0e-3` (`0.001`) | `0x3f50624dd2f1a9fc` |
| `1.0e-2` (`0.01`) | `0x3f847ae147ae147b` |
| `0.25` | `0x3fd0000000000000` |
| `0.85` | `0x3feb333333333333` |
| `1.0` | `0x3ff0000000000000` |
| `250.0` | `0x406f400000000000` |
| `25000.0` | `0x40d86a0000000000` |

---

## 2. Required Negative Mutation Matrix (`V1`–`V10c`)

Every row defines a mandatory fixture in `tests/fixtures/invalid/` created by applying a single minimal mutation to the valid golden fixture.

| Test ID | Invariant | Minimal Mutation Applied to Valid Fixture | Expected Diagnostic Code |
| :--- | :---: | :--- | :--- |
| `INV-V1-01` | `V1` | Change `admitted.profile_hash` last hex char (MLIR and QIR slot 0) | `V1_PROFILE_HASH_MISMATCH` |
| `INV-V1-02` | `V1` | Set `admitted.admitted_d = 11` while `profile.d = 9` | `V1_DISTANCE_MISMATCH` |
| `INV-V1-03` | `V1` | Set `envelope.k_resid = 4` while `k_max = 3` | `V1_INVALID_K_RESID` |
| `INV-V1-04` | `V1` | Set `envelope.classes = []` | `V1_EMPTY_FAULT_CLASSES` |
| `INV-V1-05` | `V1` | Set `ltc.active_patches = 0` | `V1_INVALID_ACTIVE_PATCHES` |
| `INV-V2-01` | `V2` | Add template with `d_eff = 2` (below `max(3, min_table_d)`) | `V2_DEFF_BELOW_FLOOR` |
| `INV-V2-02` | `V2` | Set `tmpl[1].w_cut = 0` | `V2_INVALID_WCUT` |
| `INV-V2-03` | `V2` | Set `tmpl[1].t_dec_ns = 4000` (below `d=7` clean floor `4652`) | `V2_TDEC_BELOW_BASELINE` |
| `INV-V2-04` | `V2` | Add duplicate template with `id = 1` (`p_cyc = 1.0e-12`) | `V2_DUPLICATE_TEMPLATE_ID` |
| `INV-V2-05` | `V2` | Set `ltc.resid_tmpl_id = 99` (absent from `template_lut`) | `V2_UNKNOWN_RESID_TMPL` |
| `INV-V2-06` | `V2` | Set `ltc.resid_tmpl_id = 0` while `k_resid = 1` | `V2_INVALID_RESID_TMPL` |
| `INV-V2-07` | `V2` | Set `tmpl[1].p_cyc = 0.0` (non-positive hazard rate) | `V2_INVALID_P_CYC` |
| `INV-V2-08` | `V2` | Set `tmpl[1].p_cyc = -1.0e-9` (negative hazard rate) | `V2_INVALID_P_CYC` |
| `INV-V2-09` | `V2` | Set `tmpl[1].d_eps_drop = -1.0e-5` (negative late-verdict debit) | `V2_INVALID_D_EPS_DROP` |
| `INV-V3-01` | `V3` | Set `admitted.D_buf_cyc = 13` (off-by-one against `id=2` at `13210 ns`) | `V3_DBUF_UNDERPROVISIONED` |
| `INV-V3-02` | `V3` | Set `admitted.D_buf_cyc = 33` while `D_hw_max_cyc = 32` | `V3_DBUF_EXCEEDS_HW_MAX` |
| `INV-V4-01` | `V4` | Set `admitted.spec_cap_cyc = 10` while `min(14, 9) = 9` | `V4_SPECCAP_MISMATCH` |
| `INV-V4-02` | `V4` | Set `cond_clifford.max_sink_cyc = 10` while `spec_cap_cyc = 9` | `V4_SINK_EXCEEDS_SPECCAP` |
| `INV-V5-01` | `V5` | Set `eps_wc = 6.40e-3`, `eps_slack = 3.61e-3` (sum `1.001e-2 != 1.0e-2`) | `V5_BUDGET_NOT_CONSERVED` |
| `INV-V5-02` | `V5` | Set `eps_wc = 1.01e-2`, `eps_slack = -1.0e-4` | `V5_NEGATIVE_SLACK` |
| `INV-V6-01` | `V6` | Set `ltc.schedule_verified = false` | `V6_SCHEDULE_UNVERIFIED` |
| `INV-V6-02` | `V6` | Lower `t_inject.eps_suffix` from `1.513e-5` to `1.500e-5` | `V6_SUFFIX_NON_MONOTONE` |
| `INV-V7-01` | `V7` | Pass `orient = "zx"` directly to `remote_seam_merge` with `orient = "xz"` | `V7_PATCH_TYPE_MISMATCH` |
| `INV-V7-02` | `V7` | Set `seam_batch<d_s=9, mode="full_batch", batch_size=17>` (single-round bug) | `V7_SEAM_BATCH_TOO_SMALL` |
| `INV-V8-01` | `V8` | Reuse `%fac` in a second `ltc.t_inject` op | `V8_SLOT_LINEARITY_VIOLATION` |
| `INV-V8-02` | `V8` | Reuse `%batch` in a second `ltc.remote_seam_merge` op | `V8_SLOT_LINEARITY_VIOLATION` |
| `INV-V9-01` | `V9` | `mode = "prefill"`, `K = 4`, `B(9) = 153` (`612` needed), `admitted_pool = 400` | `V9_PREFILL_POOL_INSUFFICIENT` |
| `INV-V9-02` | `V9` | `mode = "prefill"`, `last_merge_cyc = 3486`, `seam_d = 9`, `T_expire_cyc = 3494` | `V9_PREFILL_TTL_EXCEEDED` |
| `INV-V9-03` | `V9` | `mode = "timeout"`, `gamma_timeout = null` | `V9_TIMEOUT_GAMMA_MISSING` |
| `INV-V9-04` | `V9` | `mode = "timeout"`, `W_max_cyc = 5000` (`4*5000*1.9e-7 = 3.8e-3 > 3.6e-3`) | `V9_TIMEOUT_HAZARD_EXCEEDS_SLACK` |
| `INV-V9-05` | `V9` | `mode = "correlated_queue_plugin"`, `gamma_stall = null` | `V9_PLUGIN_GAMMA_MISSING` |
| `INV-V10A-01` | `V10a` | Alter `witness.selection_rule` after signing without updating `witness_hash` | `V10A_WITNESS_HASH_MISMATCH` |
| `INV-V10B-01` | `V10b` | Modify `t_inject` `latency_cyc` in MLIR without recomputing `verified_ir_hash` | `V10B_IR_HASH_MISMATCH` |
| `INV-V10B-02` | `V10b` | Swap `cond_s` before `t_inject` in QIR without recomputing `verified_qir_hash` | `V10B_QIR_HASH_MISMATCH` |
| `INV-V10B-03` | `V10b` | Pass `--qir` with witness having `artifact_scope = "mlir_only"` | `V10B_SCOPE_MISMATCH` |
| `INV-V10C-01` | `V10c` | Re-sign witness with `selected.arithmetic.eps_wc = 6.41e-3` while IR has `6.40e-3` | `V10C_FIELD_DRIFT` |
| `INV-V10C-02` | `V10c` | Re-sign witness with `selected.profile_hash` differing from QIR `!qir.ltc.admitted[0]` | `V10C_FIELD_DRIFT` |

---

## 3. Default-Deny QIR Projection Rejection Matrix

Every fixture below takes the valid golden `.ll` file and injects one prohibited construct; `qir/projector.py` **MUST** reject it with the exact code listed.

| Test ID | Prohibited Construct Injected into `.ll` | Expected Diagnostic Code |
| :--- | :--- | :--- |
| `QIR-NEG-01` | `!qir.ltc.admitted` with 11 elements (missing slot 0 `profile_hash`) | `QIR_MISSING_METADATA` |
| `QIR-NEG-02` | Aggregate return `{i1, i1}` or `<4 x i32>` vector SSA value | `QIR_PROHIBITED_TYPE` |
| `QIR-NEG-03` | Function parameter typed `void` | `QIR_VOID_NON_RETURN` |
| `QIR-NEG-04` | Pointer operand typed `ptr addrspace(1)` | `QIR_NONZERO_ADDRSPACE` |
| `QIR-NEG-05` | `br i1 undef, label %b1, label %b2` | `QIR_PROHIBITED_CONSTANT` |
| `QIR-NEG-06` | `call void @__quantum__ltc__cond_s(ptr %0, i1 poison)` | `QIR_PROHIBITED_CONSTANT` |
| `QIR-NEG-07` | Module-level `@g = internal constant i32 0` | `QIR_PROHIBITED_GLOBAL` |
| `QIR-NEG-08` | `getelementptr i8, ptr %0, i64 1` | `QIR_PROHIBITED_OPCODE` |
| `QIR-NEG-09` | `%x = frem double %a, %b` | `QIR_PROHIBITED_OPCODE` |
| `QIR-NEG-10` | `%x = atomicrmw add ptr %p, i32 1 seq_cst` | `QIR_PROHIBITED_OPCODE` |
| `QIR-NEG-11` | `unreachable` or `%y = freeze i1 %m` | `QIR_PROHIBITED_OPCODE` |
| `QIR-NEG-12` | `call void %fptr(ptr %0)` (indirect call) | `QIR_INDIRECT_CALL` |
| `QIR-NEG-13` | `%v = load volatile i64, ptr %p, align 8` | `QIR_VOLATILE_OR_ATOMIC_MEM` |
| `QIR-NEG-14` | `musttail call void @__quantum__ltc__cond_s(ptr %0, i1 %m)` | `QIR_PROHIBITED_ATTR` |
| `QIR-NEG-15` | `call void @foo(ptr byval(i64) %0)` or `ptr align 8 %0` | `QIR_PROHIBITED_ATTR` |
| `QIR-NEG-16` | `%q = udiv exact i32 %a, %b` or `%r = or disjoint i32 %a, %b` | `QIR_PROHIBITED_POISON_FLAG` |
| `QIR-NEG-17` | `%c = icmp samesign slt i32 %a, %b` or `%z = zext nneg i32 %a to i64` | `QIR_PROHIBITED_POISON_FLAG` |
| `QIR-NEG-18` | `%f = fadd fast double %a, %b`, `fadd contract`, or `fadd nnan` | `QIR_PROHIBITED_FASTMATH` |

---

## 4. Canonicalization Determinism Matrix

### 4.1 Semantic-Preserving Permutations (MUST Yield Byte-Identical Digests)

| Test ID | Layer | Permutation Applied | Expected Result |
| :--- | :---: | :--- | :--- |
| `DET-EQ-01` | MLIR | Reorder keys in `module attributes { ... }` and `#ltc.profile_fingerprint<...>` | Identical `verified_ir_hash` |
| `DET-EQ-02` | MLIR | Add `loc("foo.mlir":12:4)` annotations and rename root `module @renamed` | Identical `verified_ir_hash` |
| `DET-EQ-03` | MLIR | Rename all SSA values (`%q_comp -> %alpha`, `%m_bit -> %flag`) | Identical `verified_ir_hash` |
| `DET-EQ-04` | MLIR | Swap top-level print order (`func.func` before `ltc.template_lut`) | Identical `verified_ir_hash` |
| `DET-EQ-05` | MLIR | Print `0.01` vs `1.0e-2` vs `10.0e-3` in `eps_max` | Identical `verified_ir_hash` (`0x3f847ae147ae147b`) |
| `DET-EQ-06` | QIR | Add `source_filename`, `target datalayout`, `!dbg !99`, `#dbg_value`, `llvm.lifetime.start` | Identical `verified_qir_hash` |
| `DET-EQ-07` | QIR | Renumber LLVM metadata slots (`!0.. !8` -> `!40.. !48`) and switch `%Qubit*` <-> `ptr` | Identical `verified_qir_hash` |
| `DET-EQ-08` | QIR | Add allowlisted hints (`signext i1`, `noundef ptr`, `tail call`) and `add nsw nuw` | Identical `verified_qir_hash` |
| `DET-EQ-09` | QIR | Lower unstamped MLIR (`witness_hash=""`) vs stamped MLIR (`witness_hash="sha256:..."`) | Identical `verified_qir_hash` |

### 4.2 Semantic Mutations (MUST Yield Distinct Digests)

| Test ID | Layer | Mutation Applied | Expected Result |
| :--- | :---: | :--- | :--- |
| `DET-NEQ-01` | MLIR | Swap `cf.cond_br` true/false targets (`scf.if` rejected with `QIR_UNLOWERABLE_OP` in v1.0) | Distinct `verified_ir_hash` |
| `DET-NEQ-02` | QIR | Change `load i32, ptr %0` to `load i64, ptr %0` | Distinct `verified_qir_hash` |
| `DET-NEQ-03` | QIR | Change `icmp eq i32 %0, %1` to `icmp slt i32 %0, %1` | Distinct `verified_qir_hash` |
| `DET-NEQ-04` | QIR | Change `!ltc.cyc !{i32 18}` to `!ltc.cyc !{i32 19}` on `t_inject` | Distinct `verified_qir_hash` |
| `DET-NEQ-05` | QIR | Swap `br i1 %c, label %t, label %f` to `br i1 %c, label %f, label %t` | Distinct `verified_qir_hash` |