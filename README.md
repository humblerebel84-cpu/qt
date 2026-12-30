# qt-ltc

A machine-checkable Logical Timing Contract (`ltc` v1.0) verifier, canonicalizer, Stim defect-envelope analyser, and admission toolchain for fault-tolerant quantum computing.

## Status

**`v0.3.0` baseline (Milestones M0–M5 + `ADR-016`–`ADR-022` + Track 1 Willow latency study + Track 2A cultivation stress model + Track 2B OpenQASM 3.0 frontend).** Lint, formatting, strict typing, unit/conformance/property tests, determinism/V10 checks, and packaged wheel smoke checks are enforced in CI on Linux and Windows.

Merged on `main` alongside the frozen `v0.3.0` code/schema baseline (`ltc` v1.0 contract, **8** frozen Draft 2020-12 schemas): Track 1 (Willow latency study), Track 2A (Willow cultivation stress model and empirical sweep), Track 2B (constrained OpenQASM 3.0 frontend), Track 2C (cross-modality stress study), and Track 3 (`ltc` v2.0 design-only RFC, [RFC_LTC_V2.md](docs/RFC_LTC_V2.md); implementation not yet started).

Implemented through `v0.3.0`:
- `ltc v1.0` MLIR verification (`V1`–`V10c` invariants) and default-deny `qir_ltc_projection_jcs_v1` QIR projection across **8** Draft 2020-12 JSON schemas (`profile_fingerprint`, `template_lut`, `witness_bundle`, `qir_projection`, `sim_audit_log`, `sim_stress_trace`, `pbc_circuit`, and `hardware_map`)
- Deterministic MLIR canonicalization and dual-hash cryptographic witnessing (`verified_ir_hash`, `verified_qir_hash`, `witness_hash`)
- LLVM QIR lowering and bitcode round-trip via `llvmlite`, plus the standalone `qir-canonical` CLI for `.ll`/`.bc` canonical JCS projection and `verified_qir_hash` auditing
- Stim `SI1000` defect-envelope template LUT synthesis (`qt-ltc synth-lut`) with `ADR-016` mod-2 per-cycle hazard conversion and per-trigger `d_eps_drop` semantics
- Three-pass admission pipeline (`ltc-envelope-synth`, `ltc-qsink-schedule`, `ltc-hazard-verify`), non-monotonic `(d, pool)` sweep over `min_eps_wc` / `min_t_prog` / `min_t_prog_x_eps_wc`, and fail-closed stall-model evaluation (`prefill`, `timeout`, certified `correlated_queue_plugin`)
- End-to-end `qt-ltc admit` CLI that assembles and stamps `.mlir`, `.ll`/`.bc`, and schema-validated `.witness.json` bundles and self-verifies them under `qt-ltc verify`
- Discrete-event runtime supervisor simulator (`src/qt_ltc/sim/`, 8 modules with **no direct third-party imports**; transitive dependency on `jsonschema`/`referencing` via `qt_ltc.verifier.engine`): 4-tier escalation, physical-cycle epoch write fence, monotonic `D_buf` shrink, async `direct -> distill -> discard` pool, Hypothesis property & cross-`PYTHONHASHSEED` determinism suites, Milestone 5c `.b8`/JSONL replay adapter (`src/qt_ltc/sim/zenodo_replay.py`) + `HeavyTailLatencyModel` (`qt-ltc sim`), `ADR-017` dynamic drain horizon and live-component idle-window semantics, and `ADR-018` module-global shared runtime budget, program-wide `shared_eps_suffix` frontier, single physical-cycle `active_patches` debit, and module-fatal Tier-4 abort
- Phase B stress-trace transport and multi-component fixtures (`ADR-019`): `schemas/sim_stress_trace.schema.json` (`ltc_stress_trace_v1`), `qt-ltc sim --stress-events`, and multi-component 5-op `prefill` fixtures (`tests/fixtures/step2_multicomp/`)
- Pure-stdlib non-regex compiler frontend and CLI (`ADR-020`, `src/qt_ltc/frontend/`): `pbc_circuit_v1` and `hardware_map_v1` schemas/validators, constrained OpenQASM 2 Clifford+T parser, direct-API semantic validation, and `qt-ltc compile` emitting unstamped raw LTC MLIR and paired `ltc_stress_trace_v1` traces for unrolled synthetic benchmarks (`qft_3q`, `adder_4q`, `ising_3q`, `pbc_five_op`)
- Magic-state cultivation post-selection & retry stress model (`ADR-021`, Track 2A): opt-in pure-stdlib `CultivationModel` and `qt-ltc sim --cultivation-model` gating `ltc.t_inject` launches with parallel-factory `Tier1DiscardEvent` rotation accounting, single-debit hazard conservation, module-fatal `CULTIVATION_WAIT_TIMEOUT` aborts, and zero changes to all 8 frozen schemas
- Constrained OpenQASM 3.0 frontend (`ADR-022`, Track 2B, `src/qt_ltc/frontend/qasm3.py`): pure-stdlib, regex-free parser and `qt-ltc compile --qasm3` dispatch (keeping `--qasm` strictly OpenQASM 2.0) supporting scalar/array `qubit`/`bit`, `stdgates.inc`, block comments, and single-level `if (...) { ... }` blocks with Option `1A` provenance (omitting optional `source_provenance` in `.pbc.json` while recording `"qasm3_lowered"` in `compile_manifest_v1` and `--json` stdout) and a 6-file AST-isolated frontend boundary

Benchmark provenance, empirical studies, and `ltc` v2.0 RFC:
- Checked-in `tests/fixtures/sim/willow_schema_sample.*` and Step 3 benchmarks (`qft_3q`, `adder_4q`, `ising_3q`, `pbc_five_op`) are **synthetic** (hand-authored costs on Step 3 benchmarks; `SI1000` circuit noise is tied specifically to `qt-ltc synth-lut`).
- Real Google Willow datasets (`10.5281/zenodo.13273331`) remain **strictly external** outside the repository (`<EXTERNAL_WILLOW_DIR>`) and are verified via [willow_external_manifest.json](scripts/willow_external_manifest.json) rather than checked into git:
  - [TRACK1_WILLOW_LATENCY_STUDY.md](docs/TRACK1_WILLOW_LATENCY_STUDY.md) — Track 1 (`v0.2.1`) Google Willow `d=5`/`d=7` heavy-tail decoder latency sweep (`13` Part A static rows + `130` Part B replay cells at `1,000` shots/cell via [run_track1_latency_study.py](scripts/run_track1_latency_study.py); external dataset `10.5281/zenodo.13273331`, not checked into git)
  - [TRACK2A_CULTIVATION_STUDY.md](docs/TRACK2A_CULTIVATION_STUDY.md) — Track 2A (`v0.3.0`, `ADR-021`) Google Willow `d=7` magic-state cultivation sweep (`134` study cells + `1` OpenQASM 3.0 parity cell at `1,000` shots/cell via [run_track2a_cultivation_study.py](scripts/run_track2a_cultivation_study.py); external dataset `10.5281/zenodo.13273331`, not checked into git)
  - [TRACK2C_CROSS_MODALITY_STUDY.md](docs/TRACK2C_CROSS_MODALITY_STUDY.md) — Track 2C (`v0.3.0`) cross-modality stress study (`58` CI-self-contained core cells + `6` optional Willow `d=7` contrast cells + `120` static `V5` rows at `1,000` shots/cell via [run_track2c_cross_modality_study.py](scripts/run_track2c_cross_modality_study.py); Go verdict for `ltc` v2.0 `D1`–`D6`)
  - [RFC_LTC_V2.md](docs/RFC_LTC_V2.md) — Track 3 design-only `ltc` v2.0 specification (`§1`–`§6` audited and merged on `main`; implementation not yet started)

Known limits and deferred items (`v1.1+` / `v2.0`):
- Runtime schedule executes as a sequential single-stream program under a module-global budget (`ADR-018`); parallel/partitioned per-component budgets (`eps_max[c]`, `active_patches[c]`) are deferred to a future `ltc` v2.0.
- The OpenQASM 2/3.0 frontends target constrained acyclic Clifford+T subsets (`measure`, `reset`, `barrier`, parametric gates, `else`, multi-bit/inverted `if`, and multi-block CFG remain deferred to `ltc` v2.0).
- Direct Python callers passing `>4,300`-digit integers to `validate_hardware_map_schema()` may hit Python's `str()` digit-conversion limit when formatting the diagnostic message (`src/qt_ltc/verifier/engine.py:278-283`); JSON and CLI paths reject `>4,300`-digit integers earlier as `FRONTEND_SCHEMA_ERROR`.
- Runtime `refill` seam semantics, `DEGRADED` watermark thresholds, cyclic CFG support, and `FTQC` MLIR dialect / qLDPC code-family extensions (see [FIELD_SURVEY_2026.md](docs/FIELD_SURVEY_2026.md) and [ROADMAP.md](docs/ROADMAP.md)).

## Install (from source)

```bash
pip install -e ".[dev]"
```

Requires Python 3.12–3.14.

## Verification gates

```bash
ruff check src tests schemas
ruff format --check src tests schemas
mypy --strict --no-incremental src tests
pytest -q -p no:cacheprovider
pytest -q -p no:cacheprovider -k "determinism or v10"
```

CI runs the unit/conformance suite and the determinism/V10 selection under multiple `PYTHONHASHSEED` values on Linux and Windows, and builds a wheel for an isolated `wheel-smoke` job that exercises the packaged `qt-ltc` CLI end-to-end.

## CLI usage

All commands print human-readable output by default; pass `--json` for structured output. Exit codes are `0` for `PASS`/`ADMIT`, `1` for `FAIL`/`REJECT`, and `2` for CLI/I/O usage errors.

### `qt-ltc synth-lut`

Synthesize a hardware-only `template_lut` JSON from Stim SI1000 circuits and PyMatching decoding:

```bash
qt-ltc synth-lut \
  --profile tests/fixtures/valid/profile_sc_grid_2d_d9.json \
  --templates clean \
  --rounds 2 \
  --shots 64 \
  --alpha-cut 1e-5 \
  --seed 7 \
  --out lut.json \
  --json
```

### `qt-ltc admit`

Run the three-pass admission gate over a host-side profile catalog and emit stamped `.mlir`, `.ll`, `.bc`, and `.witness.json` artifacts. The default `--artifact-scope mlir_and_qir` writes all four files; `--artifact-scope mlir_only` writes only `.mlir` and `.witness.json`:

```bash
qt-ltc admit \
  --circuit tests/fixtures/valid/distributed_t_gadget_tail.mlir \
  --catalog tests/fixtures/valid/admission_catalog.json \
  --budget tests/fixtures/valid/admission_budget.json \
  --policy tests/fixtures/valid/admission_policy.json \
  --stall tests/fixtures/valid/admission_stall.json \
  --out-dir out/admitted \
  --artifact-scope mlir_and_qir \
  --json
```

### `qt-ltc verify`

Verify MLIR alone, or MLIR with a witness and QIR (`.ll` text or `.bc` bitcode). `--witness` and `--qir` are optional and may be omitted independently:

```bash
qt-ltc verify \
  --ir out/admitted/distributed_t_gadget_tail.mlir \
  --witness out/admitted/distributed_t_gadget_tail.witness.json \
  --qir out/admitted/distributed_t_gadget_tail.ll \
  --json
```

### `qt-ltc compile`

Compile a constrained OpenQASM 2 (`--qasm`), constrained OpenQASM 3.0 (`--qasm3`, `ADR-022`), or `pbc_circuit_v1` JSON (`--pbc`) program plus a `hardware_map_v1` config into unstamped raw `ltc` MLIR, paired `ltc_stress_trace_v1` JSON, and admission inputs (using hand-authored synthetic costs in `hw_map_synthetic_d7.json`; `--qasm3` omits optional `source_provenance` in `.pbc.json` while recording `"qasm3_lowered"` in `compile_manifest_v1` and `--json` stdout):

```bash
qt-ltc compile \
  --qasm tests/fixtures/step3_benchmarks/qft_3q.qasm \
  --hw-map tests/fixtures/step3_benchmarks/hw_map_synthetic_d7.json \
  --out-dir out/compiled \
  --json

qt-ltc compile \
  --qasm3 path/to/circuit.qasm3 \
  --hw-map tests/fixtures/step3_benchmarks/hw_map_synthetic_d7.json \
  --out-dir out/compiled_qasm3 \
  --json
```

### `qt-ltc sim`

Run the discrete-event runtime supervisor simulator in single-shot mode (optionally with `--stress-events` for `ltc_stress_trace_v1` JSON traces) or replay multi-shot `.b8`/JSONL syndrome slices under a parameterized heavy-tail latency model (`willow_schema_sample.*` is synthetic; real Willow datasets remain external):

```bash
qt-ltc sim \
  --ir out/admitted/distributed_t_gadget_tail.mlir \
  --witness out/admitted/distributed_t_gadget_tail.witness.json \
  --out out/sim_single.json \
  --json

qt-ltc sim \
  --ir out/admitted/distributed_t_gadget_tail.mlir \
  --witness out/admitted/distributed_t_gadget_tail.witness.json \
  --replay tests/fixtures/sim/willow_schema_sample.b8 \
  --replay-meta tests/fixtures/sim/willow_schema_sample.meta.json \
  --latency-model tests/fixtures/sim/latency_model_sample.json \
  --shots 16 \
  --seed 7 \
  --out out/sim_replay.json \
  --json
```

### `qir-canonical`

Project textual QIR (`.ll`) or LLVM bitcode (`.bc`) into canonical RFC 8785 JCS JSON and SHA-256 digests (`--strip-witness-hash` is the strict `schemas/qir_projection.schema.json` conforming path enforcing `admitted[11] == ""` per `qir_ltc_projection_jcs_v1`; default stamped mode validates `admitted[11]` under `allow_stamped_witness_hash=True` with `qir_ltc_projection_jcs_v1_stamped`, while keeping raw `projection_version = "qir_ltc_projection_jcs_v1"` and any nonblank `module_metadata.admitted[11]`, so stamped output fails strict `schemas/qir_projection.schema.json:65`):

```bash
qir-canonical out/admitted/distributed_t_gadget_tail.ll --strip-witness-hash --hash-only
qir-canonical out/admitted/distributed_t_gadget_tail.bc --strip-witness-hash --out out/qir_proj.json --json
```

## Documentation

- [SPEC_LTC_V1.md](docs/SPEC_LTC_V1.md) — normative specification
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — system design
- [DECISIONS.md](docs/DECISIONS.md) — ADRs
- [ROADMAP.md](docs/ROADMAP.md) — milestones M0–M5
- [FIELD_SURVEY_2026.md](docs/FIELD_SURVEY_2026.md) — hardware/control landscape and post-`v0.1.0` priorities
- [TRACK1_WILLOW_LATENCY_STUDY.md](docs/TRACK1_WILLOW_LATENCY_STUDY.md) — Track 1 external Willow `d=5`/`d=7` heavy-tail latency study (`v0.2.1`)
- [TRACK2A_CULTIVATION_STUDY.md](docs/TRACK2A_CULTIVATION_STUDY.md) — Track 2A external Willow `d=7` cultivation sweep (`v0.3.0`, `ADR-021`)
- [TRACK2C_CROSS_MODALITY_STUDY.md](docs/TRACK2C_CROSS_MODALITY_STUDY.md) — Track 2C cross-modality stress study (`v0.3.0`)
- [RFC_LTC_V2.md](docs/RFC_LTC_V2.md) — Track 3 `ltc` v2.0 design-only RFC (§1–§6 audited; implementation not yet started)

## License

Apache-2.0
