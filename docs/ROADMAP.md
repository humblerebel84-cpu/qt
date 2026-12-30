# Roadmap (`qt-ltc` v0.3.0 / v1.0)

Work strictly in milestone order. A milestone is **DONE** only when every listed exit criterion passes via automated tests on Windows.

**Current baseline:** `v0.3.0` (Milestones M0–M5 complete, plus `ADR-016`–`ADR-022`, Track 1 Willow latency study, Track 2A cultivation stress model, and Track 2B constrained OpenQASM 3.0 frontend; **8** Draft 2020-12 JSON schemas: 6 pre-Step-3 + `pbc_circuit` + `hardware_map`). Completed post-`v0.3.0`: Track 2A empirical cultivation sweep ([TRACK2A_CULTIVATION_STUDY.md](TRACK2A_CULTIVATION_STUDY.md)), Track 3 `ltc` v2.0 design-only RFC ([RFC_LTC_V2.md](RFC_LTC_V2.md), merged on `main` `3aedf3d`, PR `#24`), and Track 2C cross-modality stress study ([TRACK2C_CROSS_MODALITY_STUDY.md](TRACK2C_CROSS_MODALITY_STUDY.md)).

---

## Milestone 0 — Specification, Schemas, and Golden Fixtures
**Goal:** Lock all machine-readable contracts and hand-verified test vectors before writing application logic.

**Deliverables:**
- `docs/SPEC_LTC_V1.md` (consolidated normative `ltc` v1.0 spec).
- `docs/ARCHITECTURE.md` (module boundaries, AST/IR dataclasses, error codes).
- `tests/GOLDEN_VECTORS.md` (all verified arithmetic tables and negative mutation matrix).
- `schemas/profile_fingerprint.schema.json`, `schemas/witness_bundle.schema.json`, `schemas/qir_projection.schema.json`.
- `pyproject.toml` configured for Python 3.12/3.13, `ruff`, `mypy --strict`, `pytest`, and pinned dependencies (`stim==1.16.0`, `pymatching==2.4.0`, `llvmlite==0.50.0`, `jcs==0.3.0`, `jsonschema`).
- Golden fixture files in `tests/fixtures/valid/` (the 5-op `distributed_t_gadget_tail` `.mlir`, `.ll`, and `.witness.json` with `D_buf_cyc = 14`, `spec_cap_cyc = 9`, `batch_size = 153`, suffix chain `7.529e-5 -> 7.218e-5 -> 6.684e-5 -> 1.513e-5 -> 1.71e-6`, `eps_wc = 6.40e-3`, `eps_slack = 3.60e-3`) plus at least one invalid fixture per invariant `V1`–`V10c` in `tests/fixtures/invalid/`.

**Exit Criteria:**
- `pip install -e ".[dev]"` succeeds cleanly in a fresh Windows `.venv`.
- All valid JSON fixtures validate against `schemas/*.schema.json`.
- Every arithmetic number in `tests/fixtures/valid/` matches `tests/GOLDEN_VECTORS.md` exactly.

---

## Milestone 1 — Canonicalizers and `V1`–`V10c` Verifier Core
**Goal:** Implement the pure, dependency-free deterministic core (`src/qt_ltc/core/` and `src/qt_ltc/verifier/`).

**Deliverables:**
- Recursive-descent parser and AST for the `ltc` v1.0 MLIR subset.
- `mlir_generic_canonical_ssa_v1` canonical printer (inline aliases, stripped locations/root `sym_name`, `(sym_name, op_name)` top-level sort, fixed-successor RPO + region-index numbering, IEEE-754 lowercase hex floats, blank `witness_hash = ""`).
- Recursive-descent LLVM IR text parser and default-deny `qir_ltc_projection_jcs_v1` extractor (enforcing ADR-004 allowlists for types, constants, opcodes, globals, `addrspace(0)`, call/param strip allowlist, `nsw`/`nuw` strip, strict rejection of fast-math, `frem`, `undef`/`poison`, and unlisted attributes).
- RFC 8785 JCS + SHA-256 helper (`jcs==0.3.0`).
- Verifier engine implementing `V1` through `V10c` (including 12-slot `!qir.ltc.admitted` parity and float tolerance `<= 1e-15`).
- CLI command: `qt-ltc verify --ir <file> --witness <file> [--qir <file>]`.

**Exit Criteria:**
- All valid golden fixtures return `PASS` with exit code `0`.
- Every mutated negative fixture (covering `V1`–`V10c`, off-by-one `D_buf_cyc = 13`, witness drift, `-ffast-math`, `frem`, `undef`, `byval`, `musttail`, `addrspace(1)`, `getelementptr`, indirect `call`, `volatile load`) returns `FAIL` with the exact expected diagnostic code.
- Re-running canonicalization after permuting MLIR dictionary keys, source locations, SSA names, or LLVM metadata slot IDs yields byte-identical `verified_ir_hash` and `verified_qir_hash`.
- `ruff`, `mypy --strict`, and `pytest -q` pass with zero imports from `stim`, `pymatching`, or `llvmlite` inside `core/` or `verifier/`.

---

## Milestone 2 — `llvmlite` QIR Lowering & Dual-Hash Round-Trip Proof
**Goal:** Emit valid QIR LLVM IR from verified `ltc` MLIR and prove end-to-end cross-layer verification (`src/qt_ltc/qir/`).

**Deliverables:**
- `llvmlite` 0.50.0 emitter producing `!qir.ltc.version`, `!qir.ltc.profile`, 12-slot `!qir.ltc.admitted`, `!qir.ltc.policy`, `!qir.ltc.stall` (verifying `null` handling for `gamma_stall`), `!qir.ltc.envelope`, `!qir.ltc.classes`, per-instruction `!ltc.branch`, `!ltc.cyc`, `!ltc.suffix`, `!ltc.comp` metadata, and CFG lowering (`cf.br`, `cf.cond_br` with block-arg `phi`s, and `cf.switch`); only the closed regionless MLIR op allowlist is accepted, and structured `scf.*` / arbitrary custom or region-carrying ops are rejected with `QIR_UNLOWERABLE_OP` (lower structured control flow with `--convert-scf-to-cf` before `qt-ltc verify`).
- Bitcode-to-text normalizer wrapping `llvmlite.binding.parse_bitcode()` and `parse_assembly().verify()`.
- Acyclic 5-step witness assembly and stamping pipeline (generating both `verified_ir_hash` and `verified_qir_hash`, computing `witness_hash`, and stamping both artifacts).

**Exit Criteria:**
- Emitted QIR for the 5-op golden fixture passes `llvmlite.binding.parse_assembly().verify()` with zero LLVM verification errors.
- Round-tripping the emitted QIR through `.bc` -> text -> `qir_ltc_projection_jcs_v1` produces the identical `verified_qir_hash` and passes `qt-ltc verify` (`V1`–`V10c`, `artifact_scope = "mlir_and_qir"`).
- Lowering an already-stamped MLIR module vs. an unstamped MLIR module yields identical `verified_qir_hash`.

---

## Milestone 3 — Stim Circuit-Level Dropout Rewriter & Template LUT Generator
**Goal:** Generate physics-grounded `template_lut` tables from real rotated surface-code circuits on Windows (`src/qt_ltc/physics/`).

**Deliverables:**
- Rotated surface-code Stim circuit builder with configurable SI1000 circuit-level noise (including idle depolarization).
- Circuit-level single-dropout rewriter supporting bulk data, bulk ancilla, edge, and coupler dropouts via merged super-stabilizer schedules (no raw DEM edge deletion).
- Canonical template enumerator (`clean`, `bulk`, `edge`, `corner` classes) calling `circuit.detector_error_model(decompose_errors=True)`, computing exact `d_eff` via graphlike shortest logical error search, sampling syndrome weights `w` to compute `w_cut(alpha_cut)`, and decoding with `pymatching==2.4.0` to compute `p_cyc` and `d_eps_drop`.
- CLI command: `qt-ltc synth-lut --profile <profile.json> [--templates <kinds>] [--rounds <n>] [--shots <n>] [--alpha-cut <a>] [--seed <n>] --out <lut.json>`.

**Exit Criteria:**
- Generated DEMs for all clean and single-dropout templates at `d in {3, 5, 7, 9}` load cleanly into `pymatching.Matching.from_detector_error_model()` with zero undecomposed-hyperedge errors.
- Single bulk data-qubit dropout at `d = 9` yields `d_eff = 8` (or strictly less than `9` with verified super-stabilizer weight) and `p_cyc(dropout) > p_cyc(clean)`.
- Leave-one-distance-out timing check against SKYTALE `d in {3, 5, 7, 9}` passes and confirms linear extrapolation from `d = 3 -> 5` underpredicts `d = 9`.
- Emitted `template_lut` passes `V2` and `V3` checks.

---

## Milestone 4 — Three-Pass Admission Gate & End-to-End Thin Vertical Slice
**Goal:** Connect all passes into a single auditable admission pipeline (`src/qt_ltc/admission/` and `src/qt_ltc/cli/`).
**Status:** **DONE** — M4a (envelope synthesis + stall evaluators), M4b (hazard verification + shared V4–V6/V9 helpers), M4c (qsink schedule + admission gate + `qt-ltc admit` CLI + witness hardening), and M4d (packaged-wheel CI admission smoke + documentation alignment) verified via automated tests on Windows.

**Deliverables:**
- Pass 1 (`ltc-envelope-synth`), Pass 2 (`ltc-qsink-schedule` hard-capped by `D_buf_cyc` and `barrier_set`), and Pass 3 (`ltc-hazard-verify` backward `eps_suffix` pass with explicit `k_resid = 0` handling).
- Non-monotonic `(d, pool)` sweep supporting `min_eps_wc`, `min_t_prog`, and `min_t_prog_x_eps_wc`.
- Stall-model evaluators for `prefill` (`last_merge_cyc + last_merge_seam_d <= T_expire_cyc`) and `timeout` (`K * W_max_cyc * r_cyc_wc <= eps_slack` + `gamma_timeout` estimator), plus explicit structured rejection for unregistered `correlated_queue_plugin`.
- CLI command: `qt-ltc admit --circuit <dag.mlir> --catalog <catalog.json> --budget <budget.json> --policy <policy.json> --stall <stall.json> --out-dir <dir> [--artifact-scope {mlir_only,mlir_and_qir}] [--json]` (consuming Stim-synthesized template LUTs produced by `qt-ltc synth-lut` in `--catalog`).
- M4d release wrap-up: packaged-wheel CI `wheel-smoke` exercising `qt-ltc admit` -> `qt-ltc verify` end-to-end, checked-in admission fixture catalog/budget/policy/stall JSON, and README/roadmap alignment with the implemented toolchain.

**Exit Criteria (all completed — M4a–M4d):**
- End-to-end CLI run on a multi-candidate sweep (`d in {7, 9, 11, 13}`) reproduces the non-monotonic interior optimum (rejecting low `d` on hazard, high `d` on `D_buf_cyc > D_hw_max_cyc`, and undersized pool on `gamma_timeout`), emits stamped `.mlir`, `.ll`, `.bc`, and `.witness.json`, and self-verifies `PASS` under `qt-ltc verify`.
- Mutating the schedule after Pass 3 clears `ltc.schedule_verified` and causes `V6` to reject until re-verified.

---

## Milestone 5 — Discrete-Event Supervisor Simulator & Real Noise Replay
**Goal:** Validate runtime enforcement semantics against Stim trajectories (`M5a`), Hypothesis property & determinism suites (`M5b`), offline Willow/Sycamore `.b8` syndrome datasets (`M5c`), and standalone `v0.1.0` canonicalization/release readiness (`M5d`) (`src/qt_ltc/sim/`, `src/qt_ltc/cli/`).
**Status:** **DONE** — M5a–M5d complete and verified for `v0.1.0`. (`refill` seam runtime semantics deferred to `v0.2`; checked-in replay fixture is labeled `synthetic_zenodo_schema_sample`.)

**Deliverables:**
- **M5a — Discrete-event supervisor core (complete and verified):**
  - 4-tier causally gated escalation (`ISOLATED -> MERGE_COMMITTED -> ENTANGLED`).
  - Two-reservoir stall accounting (comm-buffer TTL `T_expire` with depolarizing `direct -> distill -> discard` aging vs. suffix-reserved compute headroom `N_idle_max_cyc = floor((eps_remaining - eps_suffix[v]) / rate)`).
  - Full seam-batch commit guard (`min(T_expire(s) - age(s)) >= seam_d`, `B(d_s) = d_s * (2*d_s - 1)`) and asynchronous background distillation worker.
  - Physical-cycle epoch write fence (`<= D_buf_cyc` cycles, AWG commit aligned to logical-round boundary, serialized across components) and monotonic `D_buf` tightening on faster profile hashes.
  - Cumulative defect map check (`delta_next in D`) with `REROUTING` state and `relocate_clean` vs. `deform_in_place` reset semantics.
  - `schemas/sim_audit_log.schema.json` validator exported via `qt_ltc.verifier.validate_sim_audit_log_schema`.
- **M5b — Hypothesis FSM & runtime property suite (`tests/unit/test_m5b_*`, complete and verified):**
  - Randomized stateful FSM safety/liveness checks, full-runtime `simulate()` safety/liveness properties, `sim_audit_log.schema.json` corpus validation, and cross-`PYTHONHASHSEED` determinism checks.
- **M5c — Zenodo replay adapter & `qt-ltc sim` CLI (`src/qt_ltc/sim/zenodo_replay.py`, complete and verified):**
  - Offline `.b8` LSB-first bit-packed decoder and JSON/JSONL per-round syndrome weight trace loader alongside overflow-safe parameterized `HeavyTailLatencyModel` $S(t \mid \delta, w)$, full syndrome-horizon cycle advancement (`max(planned_end_cycle, len(round_weights))`), and `qt-ltc sim` CLI subcommand + `wheel-smoke` CI coverage. (The 8 files in `src/qt_ltc/sim/` have **no direct third-party imports**; transitive dependency on `jsonschema`/`referencing` enters via `qt_ltc.verifier.engine`.)
  - Checked-in `tests/fixtures/sim/willow_schema_sample.*` is **synthetic** (`synthetic_zenodo_schema_sample`). Real Google Willow datasets (`10.5281/zenodo.13273331`) remain **strictly external** outside the repo (`<EXTERNAL_WILLOW_DIR>`); Track 1 (`v0.2.1`) consumes them via `scripts/run_track1_latency_study.py` against `scripts/willow_external_manifest.json` rather than checking dataset artifacts into git.
- **M5d — Standalone `qir-canonical` & `v0.1.0` release wrap-up (complete and verified):**
  - Standalone `qir-canonical` CLI (`src/qt_ltc/cli/qir_canonical.py`) supporting `.ll`/`.bc` inputs, `--strip-witness-hash` (the strict `schemas/qir_projection.schema.json`-conforming path enforcing `admitted[11] == ""` matching V10b `verified_qir_hash`) and default stamped mode (`qir_ltc_projection_jcs_v1_stamped`, valid only with `allow_stamped_witness_hash=True` — raw JSON keeps `projection_version = "qir_ltc_projection_jcs_v1"` with a nonblank `module_metadata.admitted[11]`, which fails strict `schemas/qir_projection.schema.json:65`), `--hash-only`, atomic non-same-file `--out`, and UTF-8 LF stdout/stderr output.
  - CI `wheel-smoke` parity assertions (`qir-canonical <admitted.ll|admitted.bc> --strip-witness-hash --hash-only == verified_qir_hash`) and engineering field survey (`docs/FIELD_SURVEY_2026.md`).

**Exit Criteria (all completed — M5a–M5d):**
- [x] (**M5a**) Property tests verify across 10,000+ simulated events: zero Tier-1 discards after `MERGE_COMMITTED`, zero double-debited idle ticks, zero AWG commits mid-window, zero premature window truncations during `D_buf` shrink, and zero mid-merge starvation when full-batch guard holds.
- [x] (**M5b**) Hypothesis FSM/runtime safety & liveness properties, audit-log schema fuzzing, and cross-`PYTHONHASHSEED` determinism tests pass under both derandomized and randomized runs.
- [x] (**M5c**) Replay harness completes cleanly over offline Willow/Sycamore-layout syndrome data (`synthetic_zenodo_schema_sample`) and outputs schema-validated Tier-1/2/3/4 incident and budget audit logs via `qt-ltc sim`.
- [x] (**M5d**) Standalone `qir-canonical` matches `verified_qir_hash` identically across `.ll` and `.bc` artifacts in both unit tests and installed `wheel-smoke` CI, with `v0.1.0` docs reconciled.

---

## Completed in `v0.2.0` (`ADR-016`–`ADR-020`)

- Physics hazard-estimator calibration (**`ADR-016`**):
  - [x] Mod-2 per-cycle hazard conversion and per-trigger `d_eps_drop` semantics in `src/qt_ltc/physics/lut_synth.py` (Stim `SI1000` applies specifically to `qt-ltc synth-lut`; heavy-tail latency modeling and `.b8`/JSONL replay remain Milestone 5c in `src/qt_ltc/sim/zenodo_replay.py`).
- Discrete-event horizon and idle-component accounting (`v0.1.1` Track 1 audit item 3.2 — **resolved per `ADR-017`**):
  - [x] Dynamic drain horizon continues advancing auto `VerdictOntimeEvent`s past `planned_end_cycle` while queued/paused ops drain to `eps_suffix == 0.0`, failing closed (`truncated = True`, `verdict = "FAIL"`, `HORIZON_CAP_EXCEEDED`) if the deterministic cycle cap is exhausted.
  - [x] Live-component idle-window debits begin at each component's first `_execute_op_start`, continue across inter-op and `FENCED` gaps while live, and end permanently at retirement (`unstarted == 0`, no queued ops, active op `completed == True`) or `ABORTED`.
- Cross-component error-budget reconciliation (**`ADR-018`**, Option A resolved):
  - [x] Reconcile `_SimRuntime` with the static module-global `ltc` v1.0 contract via a single shared `eps_remaining` pool, monotonic program-wide `shared_eps_suffix` frontier, single physical-cycle `active_patches` debit with replay deduplication, and immediate module-fatal Tier-4 abort.
  - [ ] Deferred to `ltc` v2.0: Option B per-component partitioned `eps_max[c]` / `active_patches[c]` for multi-tenant spatially disjoint QPU scheduling, plus optional static inter-op idle-gap reservation.
- Phase B stress-trace transport & multi-component fixtures (**`ADR-019`**, Step 2 resolved):
  - [x] `schemas/sim_stress_trace.schema.json` (`ltc_stress_trace_v1`), `validate_stress_trace_schema()`, `qt-ltc sim --stress-events`, and multi-component five-op `prefill` fixture suite (`tests/fixtures/step2_multicomp/`).
- Phase B Step 3 frontend & synthetic benchmarks (**`ADR-020`**, resolved):
  - [x] Pure-stdlib non-regex `src/qt_ltc/frontend/` (`pbc_circuit_v1`, `hardware_map_v1`, constrained OpenQASM 2 Clifford+T parser without `measure`/`barrier`/multi-bit `if`, direct-API semantic validation, and `qt-ltc compile`) plus unrolled synthetic benchmarks (`qft_3q`, `adder_4q`, `ising_3q`, `pbc_five_op` with hand-authored costs).

## Track 1 (`v0.2.1`) — External Willow Calibration & Latency-Sensitivity Harness

- [x] Checksum-verified external dataset manifest (`scripts/willow_external_manifest.json`, `willow_external_manifest_v1`, DOI `10.5281/zenodo.13273331`, 10 required relative paths, byte sizes, SHA-256 digests; zero `.b8` or external payloads checked into git).
- [x] Hardened Track 1 study harness (`scripts/run_track1_latency_study.py`): fail-closed required-path and DOI validation before opening external inputs, transactional multi-file `--out-json`/`--out-md` staging/rollback with collision guard and structured exit code `2`, field-level hybrid/control provenance (`hardware_map_artifact_provenance = "synthetic"`, `dataset_provenance = "all_zero_synthetic_control"` for zero controls, dynamic caveats), byte-identical deterministic JSON/Markdown outputs (no embedded `elapsed_s`), cross-dataset shot-count validation, narrowed `FrontendError` handling, explicit `skipped_part_b_configs`, and `13`/`130` expected-count enforcement.
- [x] Unit & regression suite (`tests/unit/test_v021_track1_study.py`, 25 tests): manifest coverage/DOI/malformed/tamper/TOCTOU/`OSError` (file and root) checks, output collision, transactional rollback (single and double failure + fd leak guard), byte-identical JSON+Markdown determinism across repeated runs and worker counts, worker exception fidelity, queued-future cancellation on worker error, and `BrokenProcessPool` handling, strict external metadata cross-checks, external orchestration contract, non-empty skip/default-manifest zero-skip enforcement, synthetic-smoke and replay-summary invariants, and narrowed exception handling.
- [x] Verified external study write-up (`docs/TRACK1_WILLOW_LATENCY_STUDY.md`): 13 Part A static feasibility rows and 130 Part B replay cells × 1,000 shots (130,000 shots, `fail_count = 0`, `skipped_part_b_configs = []`) across real Willow `d=5`/`d=7` 31-round prefixes and all-zero synthetic controls.

## Track 2A (`v0.3.0`, `ADR-021`) — Magic-State Cultivation Post-Selection & Retry Stress Model

- [x] **Accepted / Implemented (`tests/unit/test_v030_adr021_cultivation.py`, 11 tests):** [ADR-021](DECISIONS.md) implements the opt-in pure-stdlib `CultivationModel` (`src/qt_ltc/sim/types.py`, with per-field/aggregate discard ceilings and `__post_init__` validation), unified pre-launch `ltc.t_inject` cursor gating (`planned_start_cycles[op_cursor] + schedule_shift_cyc == cycle`), `ADR-018` single-debit hazard conservation, parallel-factory `Tier1DiscardEvent` rotation accounting, module-fatal `CULTIVATION_WAIT_TIMEOUT` aborts, single-source `simulate()` persistent per-op RNG seed derivation, `replay_zenodo_slice(..., cultivation_model=...)` forwarding, and `--cultivation-model` CLI wiring with zero changes to all 8 frozen `ltc` v1.0 schemas. Lands before Track 2B (OpenQASM 3 subset) and Track 3 (`ltc` v2.0 RFC).
- [x] **Empirical Willow `d=7` cultivation sweep (`scripts/run_track2a_cultivation_study.py`, `tests/unit/test_v030_track2a_study.py` — 18 tests, [TRACK2A_CULTIVATION_STUDY.md](TRACK2A_CULTIVATION_STUDY.md)):** Executed at commit `a397ec2` (`v0.3.0` baseline `9fc1943`; stale `.venv` editable metadata recorded `qt_ltc_version = "0.1.0"`) over checksum-verified external Google Willow `d=7` 31-round slices (`10.5281/zenodo.13273331`, `willow_105Q_d7_X_r30` aliased to `real_willow_d7_x_r30`, plus verified all-zero `clean_zero_d7` control): `134` study cells (Parts A–E) + `1` separate OpenQASM 3.0 parity verification cell = `135` cells × `1,000` shots (**135,000 shots**), `fail_count = 0`, `fail_horizon_cap_count = 0`, `abort_other_count = 0`, `pass_count = 105,269` across the 134 study cells (plus `1,000` passes in the parity verification cell), `abort_headroom_count = 23,367` (`61` cells), `abort_cultivation_timeout_count = 5,364` (`10` Part B cells), and `qasm3_parity_check.parity_verified = true` (`raw_mlir_sha256 = sha256:63f8d907c869696965a6faae88bdb2a1966f15e6b9b12212fc256f69a686eabc`).

## Track 2B (`v0.3.0`, `ADR-022`) — Constrained OpenQASM 3.0 Frontend

- [x] **Accepted / Implemented (`tests/unit/test_v030_adr022_qasm3.py`, 143 tests):** [ADR-022](DECISIONS.md) implements the `1A + 2A + 3A` constrained acyclic OpenQASM 3.0 frontend: zero changes to all 8 frozen schemas (Option `1A`, omitting optional `source_provenance` in QASM 3 `.pbc.json` while recording `"qasm3_lowered"` in `compile_manifest_v1` and CLI `--json` output via narrowed `compile_pbc_to_ltc(..., manifest_source_provenance: Literal["qasm3_lowered"] | None = None)`), explicit `--qasm3 <path>` in `qt-ltc compile` using bounded `load_qasm3_file()` (cap-before-decode) and keeping `--qasm` strictly OpenQASM 2.0 (Option `2A`), and dedicated pure-stdlib, regex-free `src/qt_ltc/frontend/qasm3.py` expanding the AST-isolated frontend lock from 5 to 6 files (Option `3A`, with `NotImplementedError` AST check added). Explicit public API/AST contracts, direct-API `_validate_qasm3_program()` revalidation, exhaustive fail-closed construct/error-code mappings (including `= measure` and non-allowlisted gates), normative byte/token/statement/register/depth caps, single-level `if { ... }` `EpochBarrier` rules, and scoped QASM 2/3 parity precede Track 3 (`ltc` v2.0 RFC).

## Track 3 (`ltc` v2.0 Design-Only RFC)

- [x] **Merged (`main` `3aedf3d`, PR `#24`, [RFC_LTC_V2.md](RFC_LTC_V2.md)):** Side-by-side design specification (`§1`–`§6`) passed final read-only audit and merged on `main` under six locked decisions (`D1`–`D6`): opt-in versioned v2.0 specs/schemas with frozen v1.0 baseline (`D1`), partitioned `eps_max[c]`/`active_patches[c]` + schema-defined per-component watermark policy + strictly module-fatal Tier-4 abort (`D2`), first-class `ltc.measure`/`ltc.reset`/`ltc.barrier` + multi-block `cf.cond_br` + `pbc_circuit_v2` (`D3`), `sim_audit_log_v2` cultivation observability + optional bounded bank guardrail (`D4`), F8 hazard upgrades + optional `study_report_v2` schema (`D5`), and explicit non-goals/qLDPC boundary (`D6`). Track 2C empirical Go/No-Go gate completed cleanly (`total_fail_count = 0`, `total_fail_horizon_cap_count = 0`). Slice 1 locked by [ADR-023](DECISIONS.md) (`1A -> 1B -> 1C`: companion schemas + CLI dispatch, partitioned static admission/verifier/QIR v2, and partitioned runtime accounting + `|C| = 1` parity oracles).

## Known Limits & Deferred to `v1.1` / `v2.0` (With `qSink`)

- Sequential single-stream runtime schedule under a module-global budget; parallel/partitioned per-component budgets deferred to `ltc` v2.0.
- Constrained OpenQASM 2/3.0 frontends (`measure`, `reset`, `barrier`, parametric gates, `else`, multi-bit/inverted `if`, and multi-block CFG remain deferred to `ltc` v2.0).
- Direct Python callers passing `>4,300`-digit integers to `validate_hardware_map_schema()` may hit Python's `str()` digit-conversion limit in `src/qt_ltc/verifier/engine.py:278-283`; JSON and CLI paths reject them earlier as `FRONTEND_SCHEMA_ERROR`.
- External Willow validation data (`10.5281/zenodo.13273331`) stays strictly outside git (`<EXTERNAL_WILLOW_DIR>`); reproduced locally via `scripts/run_track1_latency_study.py` against `scripts/willow_external_manifest.json`.
- Hazard-model upgrade (`F8` scheduled design item): explicit `K_merges` in MLIR module attributes, CFG-aware prefill TTL accumulation, and dominance-aware `V6` suffix propagation (coupled with `qSink` multi-block code sinking).

## Track 2C (`v0.3.0`) — Cross-Modality Stress Study

- [x] **Completed (`scripts/run_track2c_cross_modality_study.py`, `tests/unit/test_v030_track2c_study.py` — 7 tests, [TRACK2C_CROSS_MODALITY_STUDY.md](TRACK2C_CROSS_MODALITY_STUDY.md)):** Executed at commit `d2490f7` (`main` `3aedf3d`, `v0.3.0` baseline `9fc1943`, `qt_ltc_version = "0.3.0"`, `pyproject_version = "0.3.0"`, `seed = 42`, `shots_per_cell = 1000`): `58` CI-self-contained core cells (Part A `24` trapped-ion high-keep cultivation, Part B `22` modular high-error seams, Part C `12` two-stage lognormal vs. Pareto) + `6` optional checksum-verified Google Willow `d=7` contrast cells (`10.5281/zenodo.13273331`, `manifest_sha256 = sha256:76ad5cfb80de354f6b4eb9aa527a332769c83d132c12ffd9037811105edf428e`) + `120` static `V5` seam-error admission rows (`83` admitted, `37` rejected), `total_fail_count = 0`, `total_fail_horizon_cap_count = 0`, `abort_other_count = 0`. Core totals: `51,654` pass / `6,346` aborted (`4,171` HR, `2,175` TO); Willow totals: `5,328` pass / `672` aborted (`672` HR). Go verdict for `ltc` v2.0 `D1`–`D6` with zero RFC revisions required before Slice 1 ADR.

---

## Explicitly Out of Scope for v1.0 (Deferred to v1.1 / v2.0)

- Analytical correlated aging-pool queueing bound (G1 + G4) — isolated behind `mode = "correlated_queue_plugin"`.
- Native C++ out-of-tree MLIR dialect build (WSL2/Linux) and Rust core rewrite.
- Full general-purpose ingestion adapters for Qiskit, Cirq, OpenQASM 3 (beyond the constrained `ADR-022` subset), and commercial QECi wire framing.
- On-prem Slurm HRES / QRMI SPANK pre-flight admission plugin.
