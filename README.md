# qt-ltc

A machine-checkable Logical Timing Contract (`ltc` v1.0) verifier, canonicalizer, Stim defect-envelope analyser, and admission toolchain for fault-tolerant quantum computing.

## Status

**Milestone M3.1 — verified** (209 tests passing; `ruff` and `mypy --strict` clean; enforced in CI).

Implemented today:
- `ltc v1.0` MLIR verification (`V1`–`V10c` invariants)
- Deterministic MLIR canonicalization and cryptographic witnessing
- LLVM QIR lowering and bitcode round-trip via `llvmlite`
- Defect-envelope template LUT synthesis from Stim circuits (`qt-ltc synth-lut`)

Not yet implemented:
- Compiler passes (`ltc-envelope-synth`, `ltc-qsink-schedule`, `ltc-hazard-verify`)
- Admission gate (`qt-ltc admit`)
- Runtime supervisor simulator
- Standalone `qir-canonical` tool

## Install (from source)

```bash
pip install -e ".[dev]"
```

Requires Python 3.12–3.14.

## Checks

```bash
ruff check src tests schemas
ruff format --check src tests schemas
mypy --strict --no-incremental src tests
pytest -q
```

## Documentation

- [SPEC_LTC_V1.md](docs/SPEC_LTC_V1.md) — normative specification
- [ARCHITECTURE.md](docs/ARCHITECTURE.md) — system design
- [DECISIONS.md](docs/DECISIONS.md) — ADRs
- [ROADMAP.md](docs/ROADMAP.md) — milestones M0–M5

## License

Apache-2.0
