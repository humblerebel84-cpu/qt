# AGENTS.md — Operating Rules for `qt` (`qt-ltc`)

This repository implements the **Logical Timing Contract (`ltc` v1.0)** verifier, canonicalizers, admission gate, Stim defect-envelope analyser, and runtime supervisor simulator.

Repository folder: `qt/`
Python package & CLI name: `qt_ltc` / `qt-ltc` (chosen to avoid collisions with the Qt GUI framework).

---

## 1. Source-of-Truth Hierarchy

When instructions conflict, resolve strictly in this order:

1. `docs/SPEC_LTC_V1.md` — Normative specification (types, attributes, invariants `V1`–`V10c`, canonicalizers, witness schema).
2. `docs/DECISIONS.md` — Locked Architecture Decision Records (ADRs). Do not reverse any ADR without explicit human approval.
3. `docs/ARCHITECTURE.md` — Module boundaries and inter-pass data contracts.
4. `docs/ROADMAP.md` — Active milestone scope and exit criteria.
5. `tests/GOLDEN_VECTORS.md` — Hand-verified numeric truth tables and required negative test mutations.

If you encounter an ambiguity or contradiction in `docs/SPEC_LTC_V1.md`, **stop and report the exact clause** instead of guessing or inventing fields.

---

## 2. Environment and Mandatory Verification Commands (Windows)

Target runtime: **Python 3.12–3.14 on Windows x86-64** inside `.venv` (verified on host Python 3.14.4).

Before reporting any task complete, run every applicable command below from the repository root and verify zero errors and zero warnings:

```powershell
# 1. Lint & formatting check
ruff check src tests
ruff format --check src tests

# 2. Strict static type checking
mypy --strict src tests

# 3. Full unit and conformance test suite
pytest -q
```

When modifying canonicalizers or witness hashing, also run the determinism check (two independent invocations must produce byte-identical SHA-256 digests):

```powershell
pytest -q -k "determinism or v10"
```

Do not claim completion if any command fails, is skipped, or was not executed.

---

## 3. Hard Engineering Prohibitions

Violating any item below is a rejected change:

1. **No placeholders or stubs:** Never leave `TODO`, `FIXME`, `pass`, `...`, or `NotImplementedError` in production code paths. Exception: `mode = "correlated_queue_plugin"` explicitly returns a structured `UnsupportedPluginError` until an external plugin is registered.
2. **No regex parsers for IR:** Never parse MLIR or LLVM/QIR textual IR with regular expressions. Use a dedicated lexer and recursive-descent parser for both `mlir_generic_canonical_ssa_v1` and `qir_ltc_projection_jcs_v1`.
3. **No raw LLVM bitcode hashing:** Never hash `.bc` bytes or `llvm-dis` output for `verified_qir_hash`. Always project through the default-deny `qir_ltc_projection_jcs_v1` schema and canonicalize with RFC 8785 JCS.
4. **Strict default-deny on QIR projection:** Any unlisted LLVM type, constant (`undef`, `poison`, `zeroinitializer`), opcode (`frem`, `getelementptr`, `unreachable`, `freeze`, `atomicrmw`, `cmpxchg`, `fence`, indirect `call`), module global, non-zero `addrspace(N)`, `volatile`/atomic load or store, fast-math flag, poison flag (`exact`, `disjoint`, `samesign`, `nneg`), or non-allowlisted call/parameter attribute (`musttail`, `notail`, `byval`, `inalloca`, `sret`, `preallocated`, `byref`, `align N`) MUST raise a deterministic rejection error.
5. **Strict unit hygiene:** Store all durations in physical QEC cycles (`_cyc`) or nanoseconds (`_ns`). Never store logical rounds as an IR or schema attribute.
6. **No DEM edge deletion for physical dropouts:** Never simulate a physical qubit or coupler dropout by manually deleting DEM edges or injecting undecomposed hyperedges into PyMatching. Always rewrite the **Stim circuit** (with SI1000 circuit noise) and call `circuit.detector_error_model(decompose_errors=True)`.
7. **No CPU timing as FPGA latency:** Never use `pymatching.Matching.decode_batch()` wall-clock times as hardware latency curves. Use Stim + PyMatching strictly for physics (`d_eff`, `p_cyc`, syndrome-weight distributions `w`, `w_cut`) and read latency parameters from `#ltc.profile_fingerprint`.
8. **No test weakening:** Never loosen float tolerances beyond `1e-12` (budget conservation `V5`) or `1e-15` (witness JSON float comparison `V10c`), never delete failing mutation tests, and never compute expected golden values at test time using the same function under test.
9. **No unapproved dependencies:** Do not add third-party packages outside `pyproject.toml` without updating `docs/DECISIONS.md` and obtaining human sign-off.

---

## 4. Scope and Git Discipline

- Work strictly within the **single active milestone** designated in `docs/ROADMAP.md`. Do not build future-milestone features (e.g., Slurm/QRMI plugins, C++ MLIR dialects, or Zenodo replay harnesses) before prior milestone exit criteria pass.
- Keep modules decoupled per `docs/ARCHITECTURE.md`:
  - `src/qt_ltc/core/` and `src/qt_ltc/verifier/` MUST NOT import `stim`, `pymatching`, or `llvmlite`.
  - `src/qt_ltc/physics/` owns all Stim/PyMatching code.
  - `src/qt_ltc/qir/` isolates `llvmlite` emission and bitcode-to-text normalization.
- Every bug fix or invariant implementation requires:
  1. At least one positive golden fixture test.
  2. At least one negative mutation test asserting the exact failure code (e.g., `V3_DBUF_UNDERPROVISIONED`, `V10C_FIELD_DRIFT`, `QIR_PROHIBITED_FASTMATH`).
- All JSON outputs written by the CLI or witness builder must be UTF-8, Unix LF (`\n`), and validated against `schemas/*.schema.json`.

---

## 5. Reporting Format After Each Task

When finishing a task, report only:
1. Files created or modified.
2. Exact verification commands run and their observed pass/fail counts.
3. Any spec edge case or blocker discovered (with file and line references).