# qt-ltc

A machine-checkable Logical Timing Contract (`ltc` v1.0) verifier, canonicalizer, Stim defect-envelope analyser, and admission toolchain for fault-tolerant quantum computing.

## Status

**Milestones M0–M5 — complete and verified (`v0.1.0`).** Lint, formatting, strict typing, unit/conformance/property tests, determinism/V10 checks, and packaged wheel smoke checks are enforced in CI on Linux and Windows.

Implemented in `v0.1.0`:
- `ltc v1.0` MLIR verification (`V1`–`V10c` invariants) and default-deny `qir_ltc_projection_jcs_v1` QIR projection
- Deterministic MLIR canonicalization and dual-hash cryptographic witnessing (`verified_ir_hash`, `verified_qir_hash`, `witness_hash`)
- LLVM QIR lowering and bitcode round-trip via `llvmlite`, plus the standalone `qir-canonical` CLI for `.ll`/`.bc` canonical JCS projection and `verified_qir_hash` auditing
- Stim SI1000 defect-envelope template LUT synthesis (`qt-ltc synth-lut`)
- Three-pass admission pipeline (`ltc-envelope-synth`, `ltc-qsink-schedule`, `ltc-hazard-verify`), non-monotonic `(d, pool)` sweep over `min_eps_wc` / `min_t_prog` / `min_t_prog_x_eps_wc`, and fail-closed stall-model evaluation (`prefill`, `timeout`, certified `correlated_queue_plugin`)
- End-to-end `qt-ltc admit` CLI that assembles and stamps `.mlir`, `.ll`/`.bc`, and schema-validated `.witness.json` bundles and self-verifies them under `qt-ltc verify`
- Milestone 5a–5c discrete-event runtime supervisor simulator (`src/qt_ltc/sim/`: 4-tier escalation, physical-cycle epoch write fence, monotonic `D_buf` shrink, async `direct -> distill -> discard` pool, Hypothesis property & cross-`PYTHONHASHSEED` determinism suites, pure-stdlib `.b8`/JSONL Zenodo replay adapter `zenodo_replay.py`, heavy-tail latency model `HeavyTailLatencyModel`, and `qt-ltc sim` CLI subcommand)

Deferred to `v0.2` / `v1.1+`:
- Runtime `refill` seam semantics, `DEGRADED` watermark thresholds, cyclic CFG support, and `FTQC` MLIR dialect / qLDPC code-family extensions (see [FIELD_SURVEY_2026.md](docs/FIELD_SURVEY_2026.md) and [ROADMAP.md](docs/ROADMAP.md))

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

### `qt-ltc sim`

Run the discrete-event runtime supervisor simulator in single-shot mode or replay multi-shot `.b8`/JSONL syndrome slices under a parameterized heavy-tail latency model:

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

## License

Apache-2.0
