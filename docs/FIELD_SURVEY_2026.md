# Fault-Tolerant Timing, Control Interconnects, and Admission Field Survey (2026)

This document situates `qt-ltc` `v0.1.0` against the 2025–2026 fault-tolerant quantum computing (FTQC) control, decoder, and compiler ecosystem and records engineering priorities for `v0.2` and hardware integration.

---

## 1. Executive Thesis

Fault-tolerant execution stacks have bifurcated cleanly into:

1. **ECC-aware logical compilation** (e.g., ORNL's `FTQC` MLIR dialect lowering logical operations and `#ftqc.ecc<K, d>` attributes down to QIR, OpenQASM 3, Stim, or hardware targets), and
2. **Low-latency real-time QPU-to-decoder control stacks** (`NVQLink`, `CUDA-Q QEC`, `OPX1000`, `THQLink`, `Deltaflow 2`).

Between them sits an **admission and runtime-timing contract gap**. Logical compilers select code parameters and measure gate counts, while control stacks target microsecond round-trip latencies — yet neither produces a cryptographic, hardware-bound proof that a lowered QIR binary respects physical cycle budgets (`D_buf_cyc`), speculation horizons (`H_max_cyc`, `spec_cap_cyc`), defect-envelope fallbacks (`d_eff`, `w_cut`), reserve headroom (`eps_suffix[v]`), and seam rendezvous expiries (`T_expire_cyc`). `qt-ltc` `v0.1.0` supplies that missing verification and runtime supervisor layer.

---

## 2. 2025–2026 Hardware, Decoder, and Compiler Landscape

### 2.1 Real-Time QPU-to-Decoder Interconnects

- **NVIDIA `NVQLink` & `CUDA-Q QEC 0.6` (`cudaq-realtime`):** Streamline QEC syndrome transport via RDMA-backed ring buffers directly between control electronics and CPU/GPU decoder hosts, reducing OS scheduling jitter compared to user-space socket paths.
- **Quantum Machines `OPX1000` + NVIDIA `GH200` (Nov 2026 benchmarks):** Reported steady-state ~2.4 µs two-way round-trip latency and PyMatching decoding below 1 µs/round at surface-code distances `d = 7` and `d = 11`, with elevated latency excursions concentrated in early warm-up shots rather than steady-state operation.
- **`THQLink` (Aug 2026):** Evaluated interconnect hop latency as the binding constraint on maximum supportable real-time code distance, contrasting deterministic optical/RDMA framing against TCP/IP tail jitter and PCIe fan-out scaling limits.

### 2.2 Non-Clifford Feed-Forward Backlog Formalization (`SIFL` / `SSFL`)

- Quantum Machines `SIFL` / `SSFL` (`arXiv:2311.07121v4`, Aug 2025) formalized how syndrome backlogs diverge ahead of non-commuting non-Clifford feed-forward barriers when average decode throughput falls below syndrome arrival rate or hits unabsorbed tail latency spikes.
- `qt-ltc` mirrors these stability boundaries directly in static invariants `V3` (`D_buf_cyc`), `V4` (`spec_cap_cyc == min(D_buf_cyc, H_max_cyc)` and `max_sink_cyc <= spec_cap_cyc`), `qsink` barrier preservation (`barrier_set`), `V6` (`ltc.schedule_verified` and `eps_suffix` monotonicity), and `V9` (prefill TTL / timeout hazard guard), as well as dynamic runtime tail-hazard accounting via `HeavyTailLatencyModel` (`warmup_shots`, `warmup_scale_ns`, `p_tail`).

### 2.3 Real-Time Decoders by Code Family

Decoder architectures and latency claims vary by code family and remain strictly separate across vendors:

- **Rotated Surface Codes — NVIDIA Ising CNN Pre-Decoder + PyMatching (`CUDA-Q QEC 0.6`, Apr 2026):** Reported ~2.1 µs/round total decoding using an FP16 CNN pre-decoder on Blackwell B300 paired with PyMatching on Grace CPU for `d = 13` (`p = 0.003`, 104 rounds/shot).
- **qLDPC / Bivariate Bicycle Codes — IBM `Relay-BP` & `Pelagos`:** `Relay-BP` (introduced Aug 2025; reported meeting IBM Starling real-time targets Nov 2026) and the GPU-accelerated `Pelagos` solver focus on sparse parity-check qLDPC families requiring parallel message-passing schedules rather than pure 2D MWPM.
- **Commercial Control Integration — Riverlane `Deltaflow 2` & IonQ:** Riverlane `Deltaflow 2` provides hardware-coupled FPGA decoding pipelines, while IonQ dual-decoder orchestration targets concurrent trapped-ion logical operations (MegaQuOp roadmap).

### 2.4 ECC-Aware MLIR Compilation (`FTQC`)

- **ORNL `FTQC` MLIR Dialect (`arXiv:2611.13301v1`, Nov 2026):** Introduces `#ftqc.ecc<K, d>` across `steane`, `surface`, and `color_code` families and lowers logical programs to OpenQASM 3, QIR, Stim, and IQM JSON, computing logical-to-physical resource expansions.
- **Complementary Boundary:** `FTQC` performs representation and structural lowering (`K`, `d`, resource estimates) without encoding hardware-clock `tau_se_ns` envelopes, suffix hazard reserves, atomic QIR projections, or dual-hash witness binding (`V10a`–`V10c`).

---

## 3. Mapping `qt-ltc` `v0.1.0` to This Landscape

| Concern | External Ecosystem Layer | `qt-ltc` `v0.1.0` Component |
| :--- | :--- | :--- |
| Hardware decoder characterization | `CUDA-Q QEC` / Stim + PyMatching / FPGA LUTs | `qt-ltc synth-lut` (`physics/`) generating `#ltc.template_lut` JSON |
| Admission & speculation bounds | `SIFL` backlog crossing & compiler lowering | Three-pass sweep (`admission/`) + `qt-ltc admit` |
| Tamper-evident IR/QIR parity | MLIR (`FTQC`) + QIR LLVM bitcode | `V1`–`V10c` (`verifier/`), `mlir_generic_canonical_ssa_v1`, `qir_ltc_projection_jcs_v1`, standalone `qir-canonical` |
| Tail latency & escalation verification | `NVQLink` / `OPX1000` warm-up & heavy tails | Pure-stdlib `sim/` (`fsm`, `fence`, `buffer`, `HeavyTailLatencyModel`, `zenodo_replay.py`, `qt-ltc sim`) |

---

## 4. Post-`v0.1.0` Roadmap Priorities

1. **Track B (Compiler & Code-Family Adoption — `v0.2`):**
   - `FTQC` MLIR dialect adapter importing `#ftqc.ecc<K, d>` metadata into `#ltc.defect_envelope` and admission catalogs cleanly without weakening `ltc` default-deny semantics.
   - Multi-family LUT extensions supporting `steane`, `color_code`, and qLDPC decoders (`Relay-BP` / BP-OSD latency tables alongside MWPM).
   - Deferred v1.0 kernel upgrades: runtime `refill` seam semantics, `DEGRADED` low-water threshold enforcement, relative tolerances for `_check_v6`, explicit `K_merges` + cyclic CFG bounded-horizon support (`F8`), and certified `correlated_queue_plugin` queueing models.
2. **Track A (Hardware Telemetry Validation — when controller access is available):**
   - Direct controller telemetry ingestion into `profile_catalog[d]`, explicitly partitioning cold-start `warmup_shots` from steady-state `t_io_ns` / `t_dec_table` measurements.
   - Dynamic `SIFL`-inspired multi-component backlog constraints calibrated against real RDMA/FPGA hardware traces.
