# Track 2A Empirical Google Willow `d=7` Magic-State Cultivation Study (`v0.3.0`, `ADR-021`)

This study evaluates the unmodified `qt-ltc` `v0.3.0` (`9fc194386853d5d7d3f1cc8339449188340da5f8`) `compile -> admit -> verify -> replay_zenodo_slice(..., cultivation_model=...)` pipeline implemented via `ADR-021` against checksum-verified external Google Willow surface-code data (`10.5281/zenodo.13273331`) across **134** locked study cells (Parts A–E) plus **1** separate OpenQASM 3.0 parity verification cell (**135** total replay cells × 1,000 shots = **135,000 replayed shots**).

All metrics in this document are generated directly from the verified deterministic `track2a_cultivation_study_v1` JSON report produced by `scripts/run_track2a_cultivation_study.py` at commit `a397ec289580c510a0a2218ba861002c27010132` (`fail_count = 0`, `fail_horizon_cap_count = 0`, `abort_other_count = 0`, zero CR/CRLF bytes, no `elapsed_s` embedded in report artifacts).

## 1. Baseline, Output Artifacts & Reproduction Command

- **Harness commits (`feat/v030-track2a-study`, cut from `v0.3.0` `9fc194386853d5d7d3f1cc8339449188340da5f8`):**
  - `ac034ee21ae759161b9624bc48af8bbedd951a60` — Track 2A harness (`scripts/run_track2a_cultivation_study.py`) and CI-safe suite (`tests/unit/test_v030_track2a_study.py`).
  - `a397ec289580c510a0a2218ba861002c27010132` — `EXPECTED_EXTERNAL_DATASET_NAME = "willow_105Q_d7_X_r30"` fix matching the verified external `d7_meta_preview.json`.
- **Production changes:** None (`src/`, `schemas/`, `scripts/run_track1_latency_study.py`, `scripts/willow_external_manifest.json`, `pyproject.toml`, and `docs/SPEC_LTC_V1.md` untouched).
- **Manifest verification:** `manifest_sha256 = "sha256:76ad5cfb80de354f6b4eb9aa527a332769c83d132c12ffd9037811105edf428e"`, `source_doi = "10.5281/zenodo.13273331"` (all 10 manifest-listed external files verified byte-for-byte pre-load and re-verified post-load; `clean_zero_d7` verified strictly all-zero across all loaded shots and rounds).
- **External output artifacts (`%TEMP%\track2a_cultivation_run_v1\`, not checked into git):**

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `report.json` | 293,557 | `884d98279364ad4bd0c58d650c476be961f73958459abd32cbfff71174b0ad32` |
| `report.md` | 27,152 | `5991a3a62a6f739dbcb2994e2940e62b7ca95b25a60f5fe0b4e8e05366be1c27` |

### Exact Reproduction Command

```powershell
.\.venv\Scripts\python.exe scripts\run_track2a_cultivation_study.py `
  --willow-dir <EXTERNAL_WILLOW_DIR> `
  --shots 1000 --seed 42 --workers 4 `
  --out-dir "$env:TEMP\track2a_cultivation_run_v1"
```

Observed CLI completion line (`EXIT=0`, wall time `00:31:43.7419669`; timing is emitted only to stdout/stderr, never into report files):

```text
TRACK2A_OK mode=external_willow shots=1000 study_cells=134 verification_cells=1 total_cells=135 elapsed_s=1902.65
```

Report metadata: `report_version = "track2a_cultivation_study_v1"`, `mode = "external_willow"`, `seed = 42`, `shot_offset = 0`, `shots_per_cell = 1000`, `study_cell_count = 134`, `verification_cell_count = 1`, `total_replay_cells = 135`, `hardware_replay_rounds = 31`.

## 2. Provenance, Version & Alias Disclosures, and Methodology Caveats

> [!NOTE]
> **Stale editable `.dist-info` version field:** `report.json` records `"qt_ltc_version": "0.1.0"` because the local `.venv` retained editable metadata in `qt_ltc-0.1.0.dist-info/METADATA` while `pyproject.toml` is `0.3.0` and the run executed at commit `a397ec2` on top of tag `v0.3.0` (`9fc194386853d5d7d3f1cc8339449188340da5f8`). `report.json` and `report.md` were left unmodified verbatim as generated. Refresh `.venv` metadata (`pip install -e . --no-build-isolation --no-deps`) before future studies.

> [!NOTE]
> **External dataset name alias:** The external metadata file `step3_d7/d7_meta_preview.json` carries `"dataset_name": "willow_105Q_d7_X_r30"` (strictly validated by `EXPECTED_EXTERNAL_DATASET_NAME`), while `report.json` and `report.md` alias it under the Track 1 label `"real_willow_d7_x_r30"`.

| Report Provenance Field | Value |
|---|---|
| `hardware_catalog_source` | `external_google_willow_adr016_calibrated_catalogs` |
| `hardware_syndrome_source` | `external_google_willow_zenodo_10.5281/zenodo.13273331` |
| `control_dataset_source` | `all_zero_synthetic_control` |
| `hardware_replay_rounds` | `31` |
| `compiled_circuit_op_costs` | `synthetic_hand_authored_step3_benchmarks` |
| `envelope_and_epoch_defaults_source` | `synthetic_hand_authored_step3_benchmarks` |
| `latency_excursion_model` | `parameterized_heavy_tail_over_catalog_t_base_ns` |
| `cultivation_stress_model` | `adr021_post_selection_retry_stress_model` |
| `hardware_map_artifact_provenance` | `synthetic` |

### Dataset Metadata

| Report Label | Source Metadata Name | Loaded Shots | Rounds | Code Distance | Detectors | Per-Row `dataset_provenance` |
|---|---|---:|---:|---:|---:|---|
| `clean_zero_d7` | synthetic control (derived from `d7_meta_preview.json` geometry) | 1000 | 31 | 7 | 1440 | `all_zero_synthetic_control` |
| `real_willow_d7_x_r30` | `willow_105Q_d7_X_r30` | 1000 | 31 | 7 | 1440 | `external_google_willow_zenodo_10.5281/zenodo.13273331` |

### Methodology Caveats & Non-Blocking Residual Observations

1. **31-round prefix vs. full schedule horizon:** Replay injects a 31-round syndrome prefix (real Willow plus all-zero synthetic control) onto 63-259-cycle compiled schedules (adder_4q=259, pbc_five_op=63, qft_3q=210); cycles beyond the syndrome prefix draw no further syndrome weights or latency excursions.
2. **`wait_cyc_per_shot` accounting boundary:** wait_cyc_per_shot sums recorded active_wait_cyc from CULTIVATION_ACCEPTED effects and CULTIVATION_WAIT_TIMEOUT incident details per shot; mid-wait HEADROOM_EXHAUSTED aborts emit no final wait record.
3. **Hybrid synthetic/hardware provenance:** External inputs supply the `ADR-016`-calibrated `d=7` catalog (`w_cut = 14`, `p_cyc = 0.001958906412`, `d_eps_drop = 0.115823409911`, `tau_se_ns = 1100`, `p_phys = 0.003`; yielding derived `D_buf_cyc = 10` via `compute_required_d_buf_cyc()` from `t_io_ns = 1220`, `t_dec0_ns = 4100`, `t_dec_ns = 4652`, `tau_se_ns = 1100`) and 31-round syndrome slices, while compiled op costs (`t_inject` `latency_cyc = 14`, `error_cost = 5.0e-6`) and envelope/epoch defaults come from hand-authored Step 3 benchmarks (`hardware_map_artifact_provenance = "synthetic"`).
4. **Non-blocking harness observations:** `parse_benchmarks_arg()` filters empty CSV tokens; `--shots`/`--workers` have no explicit upper cap; `track2a_cultivation_study_v1` has no Draft 2020-12 schema under the frozen 8-schema `schemas/` directory; post-load TOCTOU re-verification relies on the documented immutable-input precondition.

## 3. Aggregate Outcome Totals & OpenQASM 3.0 Parity Verification

| Metric | Observed Total (134 Study Cells) |
|---|---:|
| Total study shots (`134 × 1,000`) | 134,000 |
| Total verification shots (`qasm3_parity_check`, cell #135) | 1,000 |
| Grand total replayed shots | 135,000 |
| `pass_count` (study cells) | 105,269 |
| `aborted_count` (study cells) | 28,731 |
| `abort_headroom_count` (`HEADROOM_EXHAUSTED`) | 23,367 across 61 cells |
| `abort_cultivation_timeout_count` (`CULTIVATION_WAIT_TIMEOUT`) | 5,364 across 10 cells |
| `abort_other_count` | 0 |
| `fail_count` | 0 |
| `fail_horizon_cap_count` | 0 |

### 135th Verification Cell — OpenQASM 3.0 Parity (`qasm3_parity_check`)

- **Verification cell ID:** `verify:qasm3_parity:qft_3q:real_willow_d7_x_r30:eps0.75:R0_clean_baseline:p008_k8`
- **Paired Part E study cell ID:** `E:qft_3q:real_willow_d7_x_r30:eps0.75:R0_clean_baseline:p008_k8`
- **Source frontend:** `qasm3_lowered` vs. `qasm2_lowered`
- **`raw_mlir_sha256`:** `sha256:63f8d907c869696965a6faae88bdb2a1966f15e6b9b12212fc256f69a686eabc` (exact match)
- **`parity_verified`:** `True` (`mismatches = []` across `raw_mlir_sha256` and all 21 replay counters/distributions)
- **Verified row metrics:** `pass=1000/1000`, `degraded_final=1000`, `aborted=0`, `tier1_total=92,376` (`92.376`/shot), `tier2_total=1,029`, `wait_cyc mean/p50/p95/max = 44.079/42.0/91.0/168.0`, `total_cycles mean/p50/p95/max = 254.674/252.0/301.0/378.0`, `eps_rem min/mean = 0.009358/0.247818`.

## 4. Key Empirical Findings

### 4.1 Parallel Factory Scaling Under Unbounded Retry (Part A, `real_willow_d7_x_r30`, `R0`)

| Circuit | `eps_max` | `C0_disabled` | `p008_k1` | `p008_k8` | `p008_k16` | `p008_k32` |
|---|---:|---:|---:|---:|---:|---:|
| `pbc_five_op` | 0.55 | 1.0000 | 0.9150 | 1.0000 | 1.0000 | 1.0000 |
| `pbc_five_op` | 0.75 | 1.0000 | 0.9750 | 1.0000 | 1.0000 | 1.0000 |
| `pbc_five_op` | 0.99 | 1.0000 | 0.9920 | 1.0000 | 1.0000 | 1.0000 |
| `adder_4q` | 0.55 | 0.9720 | 0.0000 | 0.0140 | 0.2750 | 0.8450 |
| `adder_4q` | 0.75 | 1.0000 | 0.0000 | 0.9510 | 0.9990 | 0.9990 |
| `adder_4q` | 0.99 | 1.0000 | 0.0200 | 1.0000 | 1.0000 | 1.0000 |

- **Single-factory cultivation collapses multi-`T` survival:** At `p_accept = 0.08`, `k = 1`, `adder_4q` (8 `t_inject` ops) drops to `0.0000` pass rate at `eps_max = 0.55` and `0.75`, and `0.0200` at `eps_max = 0.99`. Increasing parallelism to `k = 8` lifts `adder_4q` `eps_max = 0.75` to `0.9510` (`121.73` Tier-1 discards/shot), and `k = 16` reaches `0.9990` (`165.38` discards/shot). At the tight `eps_max = 0.55` cliff (`~21` wait cycles of slack), even `k = 32` achieves `0.8450`.
- **Headroom vs. explicit timeout crossover (Part B):** All `5,364` `CULTIVATION_WAIT_TIMEOUT` aborts occur in the **10** `att7_k1_mw28`, `att7_k8_mw28`, and `att7_k16_mw0` cells. On `adder_4q` at `eps_max = 0.55` (slack `≈21` wait cycles `< 28`), `att7_k1_mw28` (`pass=0`, `HR=1000`, `TO=0`) and `att7_k8_mw28` (`pass=14`, `HR=986`, `TO=0`) exhaust headroom before reaching the 28-cycle timeout, whereas `att7_k16_mw0` hits immediate timeout (`HR=27`, `TO=878` at `eps=0.55`; `HR=0`, `TO=902` at `eps=0.75`). On `pbc_five_op` (`eps=0.55`), `att7_k1_mw28` yields `TO=721`, `att7_k8_mw28` yields `TO=76`, and `att7_k16_mw0` yields `TO=276` (identical at `eps=0.75`).
- **Pre-stocked ready states & higher `p_accept` (Part C):** Full ready-state coverage restores baseline survival with zero cultivation discards (`adder_4q` `eps=0.55` `p008_k8_ready8`: `pass=972/1000`, `T1=0`; `pbc_five_op` `eps=0.55` `p008_k1_ready1`: `pass=1000/1000`, `T1=0`). Half-stock `p008_k8_ready4` lifts `adder_4q` `eps=0.55` to `0.1840`, while raising `p_accept` to `0.20` (`p020_k8_ready0`) lifts `adder_4q` `eps=0.55` to `0.5260`. On `qft_3q` `eps=0.55` (Part E), `p008_k8_ready3` lifts survival from `0.7860` to `0.9450`.
- **Compounding decoder tail latency and cultivation wait (Part D & E):** Under `R3_heavy_tail_53us` (`p_tail = 0.05`), `adder_4q` `eps=0.75` drops from `0.7890` (`C0_disabled`) to `0.4160` (`p008_k8`) and `0.5780` (`p008_k16`). At `eps=0.99`, `adder_4q` `R3` moves from `0.9900` (`C0_disabled`) to `0.8860` (`p008_k8`) and `0.9480` (`p008_k16`). On `qft_3q` `eps=0.55` `p008_k8`, switching `R0 -> R3` reduces pass rate from `0.7860` to `0.1950`.

## 5. Part A — Parallel Factory Scaling & Clean Control (`60` cells)

| Circuit | Dataset | `eps_max` | Regime | Profile | `p_acc` | `att` | `k` | `ready` | `mw` | Pass | Degraded | Aborted | Fail | Pass Rate | Abort HR | Abort TO | T1/shot | Ready Cons | Wait mean/p50/p95/max | TotCyc mean/p50/p95/max | `eps_rem` min/mean |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.194910/0.423198 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 915 | 85 | 85 | 0 | 0.9150 | 85 | 0 | 10.93 | 0 | 59.50/42.0/175.0/217.0 | 137.85/119.0/253.0/273.0 | 0.002937/0.277788 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.165526/0.403879 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.194910/0.414676 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 33.72 | 0 | 0.59/0.0/7.0/21.0 | 71.54/71.0/78.0/84.0 | 0.194910/0.420941 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.394910/0.623198 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 975 | 22 | 25 | 0 | 0.9750 | 25 | 0 | 11.54 | 0 | 72.91/49.0/224.0/315.0 | 144.20/119.0/308.0/378.0 | 0.009501/0.465349 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.365526/0.603879 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.394910/0.614676 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 33.72 | 0 | 0.59/0.0/7.0/21.0 | 71.54/71.0/78.0/84.0 | 0.394910/0.620941 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.634910/0.863198 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 992 | 8 | 8 | 0 | 0.9920 | 8 | 0 | 11.80 | 0 | 79.13/56.0/245.0/441.0 | 146.51/119.0/315.0/504.0 | 0.002679/0.700840 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.605526/0.843879 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.634910/0.854676 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 33.72 | 0 | 0.59/0.0/7.0/21.0 | 71.54/71.0/78.0/84.0 | 0.634910/0.860941 |
| `pbc_five_op` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.426556/0.426556 |
| `pbc_five_op` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 916 | 75 | 84 | 0 | 0.9160 | 84 | 0 | 10.96 | 0 | 59.66/42.0/175.0/217.0 | 138.06/119.0/253.0/273.0 | 0.015186/0.280742 |
| `pbc_five_op` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.234584/0.407238 |
| `pbc_five_op` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.330570/0.418035 |
| `pbc_five_op` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 33.72 | 0 | 0.59/0.0/7.0/21.0 | 71.54/71.0/78.0/84.0 | 0.385419/0.424300 |
| `pbc_five_op` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.626556/0.626556 |
| `pbc_five_op` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 976 | 23 | 24 | 0 | 0.9760 | 24 | 0 | 11.56 | 0 | 73.19/49.0/224.0/315.0 | 144.38/119.0/315.0/378.0 | 0.009501/0.468371 |
| `pbc_five_op` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.434584/0.607238 |
| `pbc_five_op` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.530570/0.618035 |
| `pbc_five_op` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 33.72 | 0 | 0.59/0.0/7.0/21.0 | 71.54/71.0/78.0/84.0 | 0.585419/0.624300 |
| `pbc_five_op` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.866556/0.866556 |
| `pbc_five_op` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 993 | 9 | 7 | 0 | 0.9930 | 7 | 0 | 11.81 | 0 | 79.55/56.0/245.0/441.0 | 146.63/119.0/315.0/504.0 | 0.002679/0.703958 |
| `pbc_five_op` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.674584/0.847238 |
| `pbc_five_op` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.770570/0.858035 |
| `pbc_five_op` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 33.72 | 0 | 0.59/0.0/7.0/21.0 | 71.54/71.0/78.0/84.0 | 0.825419/0.864300 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 972 | 972 | 28 | 0 | 0.9720 | 28 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 259.98/267.0/267.0/267.0 | 0.042418/0.055790 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 0 | 0 | 1000 | 0 | 0.0000 | 1000 | 0 | 3.81 | 0 | 3.04/0.0/21.0/21.0 | 56.64/50.0/78.0/134.0 | 0.287366/0.439028 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 14 | 14 | 986 | 0 | 0.0140 | 986 | 0 | 49.00 | 0 | 13.83/14.0/21.0/21.0 | 124.83/106.0/267.0/274.0 | 0.013034/0.305463 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 275 | 275 | 725 | 0 | 0.2750 | 725 | 0 | 128.77 | 0 | 13.10/14.0/21.0/21.0 | 210.41/246.0/274.0/274.0 | 0.013034/0.139181 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 845 | 845 | 155 | 0 | 0.8450 | 155 | 0 | 257.83 | 0 | 4.08/0.0/14.0/21.0 | 259.34/267.0/274.0/274.0 | 0.013034/0.050380 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.010771/0.239059 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 0 | 0 | 1000 | 0 | 0.0000 | 1000 | 0 | 17.77 | 0 | 58.53/63.0/119.0/119.0 | 193.01/180.0/257.0/348.0 | 0.068080/0.368455 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 951 | 951 | 49 | 0 | 0.9510 | 49 | 0 | 121.73 | 0 | 57.17/56.0/105.0/119.0 | 314.74/315.0/357.0/378.0 | 0.003183/0.129926 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 999 | 999 | 1 | 0 | 0.9990 | 1 | 0 | 165.38 | 0 | 19.89/21.0/49.0/77.0 | 281.92/280.0/308.0/336.0 | 0.016895/0.195689 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 999 | 999 | 1 | 0 | 0.9990 | 1 | 0 | 267.55 | 0 | 4.28/0.0/14.0/28.0 | 270.27/267.0/274.0/287.0 | 0.097211/0.225746 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.250771/0.479059 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 20 | 20 | 980 | 0 | 0.0200 | 980 | 0 | 35.56 | 0 | 164.09/182.0/245.0/245.0 | 357.50/359.0/436.0/504.0 | 0.002486/0.286195 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 123.38 | 0 | 58.96/56.0/112.0/182.0 | 319.14/315.0/371.0/441.0 | 0.106060/0.361309 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 165.52 | 0 | 19.91/21.0/49.0/77.0 | 282.12/280.0/308.0/336.0 | 0.195921/0.435303 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 267.62 | 0 | 4.29/0.0/14.0/28.0 | 270.35/267.0/274.0/287.0 | 0.221387/0.465591 |
| `adder_4q` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.042418/0.042418 |
| `adder_4q` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 0 | 0 | 1000 | 0 | 0.0000 | 1000 | 0 | 3.92 | 0 | 3.12/0.0/21.0/21.0 | 57.73/50.0/78.0/134.0 | 0.287366/0.436849 |
| `adder_4q` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 14 | 14 | 986 | 0 | 0.0140 | 986 | 0 | 50.38 | 0 | 14.21/14.0/21.0/21.0 | 127.97/106.0/267.0/274.0 | 0.013034/0.299265 |
| `adder_4q` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 283 | 283 | 717 | 0 | 0.2830 | 717 | 0 | 132.39 | 0 | 13.48/14.0/21.0/21.0 | 215.81/246.0/274.0/274.0 | 0.013034/0.128599 |
| `adder_4q` | `clean_zero_d7` | 0.55 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 870 | 870 | 130 | 0 | 0.8700 | 130 | 0 | 265.25 | 0 | 4.21/0.0/14.0/21.0 | 266.45/267.0/274.0/274.0 | 0.013034/0.036579 |
| `adder_4q` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.242418/0.242418 |
| `adder_4q` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 0 | 0 | 1000 | 0 | 0.0000 | 1000 | 0 | 18.00 | 0 | 59.72/70.0/119.0/119.0 | 195.34/180.0/257.0/348.0 | 0.068080/0.367242 |
| `adder_4q` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 963 | 963 | 37 | 0 | 0.9630 | 37 | 0 | 122.40 | 0 | 57.65/56.0/105.0/119.0 | 316.47/315.0/364.0/378.0 | 0.009308/0.129905 |
| `adder_4q` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 165.52 | 0 | 19.91/21.0/49.0/77.0 | 282.12/280.0/308.0/336.0 | 0.091582/0.198662 |
| `adder_4q` | `clean_zero_d7` | 0.75 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 267.62 | 0 | 4.29/0.0/14.0/28.0 | 270.35/267.0/274.0/287.0 | 0.187568/0.228950 |
| `adder_4q` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.482418/0.482418 |
| `adder_4q` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 20 | 20 | 980 | 0 | 0.0200 | 980 | 0 | 35.82 | 0 | 165.12/189.0/245.0/245.0 | 359.64/359.0/436.0/504.0 | 0.002486/0.285365 |
| `adder_4q` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 123.38 | 0 | 58.96/56.0/112.0/182.0 | 319.14/315.0/371.0/441.0 | 0.125897/0.364668 |
| `adder_4q` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 165.52 | 0 | 19.91/21.0/49.0/77.0 | 282.12/280.0/308.0/336.0 | 0.331582/0.438662 |
| `adder_4q` | `clean_zero_d7` | 0.99 | `R0_clean_baseline` | `p008_k32` | 0.08 | 7 | 32 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 267.62 | 0 | 4.29/0.0/14.0/28.0 | 270.35/267.0/274.0/287.0 | 0.427568/0.468950 |

## 6. Part B — Attempt Period & Timeout Boundaries (`20` cells)

| Circuit | Dataset | `eps_max` | Regime | Profile | `p_acc` | `att` | `k` | `ready` | `mw` | Pass | Degraded | Aborted | Fail | Pass Rate | Abort HR | Abort TO | T1/shot | Ready Cons | Wait mean/p50/p95/max | TotCyc mean/p50/p95/max | `eps_rem` min/mean |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att7_k1_mw28` | 0.08 | 7 | 1 | 0 | 28 | 279 | 0 | 721 | 0 | 0.2790 | 0 | 721 | 3.29 | 0 | 23.07/28.0/28.0/28.0 | 67.77/64.0/84.0/84.0 | 0.194920/0.416488 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att7_k8_mw28` | 0.08 | 7 | 8 | 0 | 28 | 924 | 0 | 76 | 0 | 0.9240 | 0 | 76 | 14.60 | 0 | 7.12/7.0/28.0/28.0 | 73.99/71.0/84.0/84.0 | 0.165526/0.409323 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att7_k16_mw0` | 0.08 | 7 | 16 | 0 | 0 | 724 | 0 | 276 | 0 | 0.7240 | 0 | 276 | 15.28 | 0 | 0.00/0.0/0.0/0.0 | 61.34/71.0/71.0/71.0 | 0.194910/0.438339 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att14_k8_mwNone` | 0.08 | 14 | 8 | 0 | None | 1000 | 4 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 15.54/14.0/56.0/196.0 | 82.62/78.0/119.0/259.0 | 0.042611/0.392276 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att14_k16_mwNone` | 0.08 | 14 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 5.39/0.0/28.0/98.0 | 74.38/71.0/91.0/161.0 | 0.194910/0.412247 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att7_k1_mw28` | 0.08 | 7 | 1 | 0 | 28 | 279 | 0 | 721 | 0 | 0.2790 | 0 | 721 | 3.29 | 0 | 23.07/28.0/28.0/28.0 | 67.77/64.0/84.0/84.0 | 0.394920/0.616488 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att7_k8_mw28` | 0.08 | 7 | 8 | 0 | 28 | 924 | 0 | 76 | 0 | 0.9240 | 0 | 76 | 14.60 | 0 | 7.12/7.0/28.0/28.0 | 73.99/71.0/84.0/84.0 | 0.365526/0.609323 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att7_k16_mw0` | 0.08 | 7 | 16 | 0 | 0 | 724 | 0 | 276 | 0 | 0.7240 | 0 | 276 | 15.28 | 0 | 0.00/0.0/0.0/0.0 | 61.34/71.0/71.0/71.0 | 0.394910/0.638339 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att14_k8_mwNone` | 0.08 | 14 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 15.54/14.0/56.0/196.0 | 82.62/78.0/119.0/259.0 | 0.242611/0.592276 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att14_k16_mwNone` | 0.08 | 14 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 5.39/0.0/28.0/98.0 | 74.38/71.0/91.0/161.0 | 0.394910/0.612247 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att7_k1_mw28` | 0.08 | 7 | 1 | 0 | 28 | 0 | 0 | 1000 | 0 | 0.0000 | 1000 | 0 | 3.81 | 0 | 3.04/0.0/21.0/21.0 | 56.64/50.0/78.0/134.0 | 0.287366/0.439028 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att7_k8_mw28` | 0.08 | 7 | 8 | 0 | 28 | 14 | 14 | 986 | 0 | 0.0140 | 986 | 0 | 49.00 | 0 | 13.83/14.0/21.0/21.0 | 124.83/106.0/267.0/274.0 | 0.013034/0.305463 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att7_k16_mw0` | 0.08 | 7 | 16 | 0 | 0 | 95 | 95 | 905 | 0 | 0.0950 | 27 | 878 | 52.12 | 0 | 0.00/0.0/0.0/0.0 | 100.13/85.0/267.0/267.0 | 0.042418/0.356993 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att14_k8_mwNone` | 0.08 | 14 | 8 | 0 | None | 4 | 4 | 996 | 0 | 0.0040 | 996 | 0 | 28.31 | 0 | 6.80/0.0/14.0/14.0 | 99.80/78.0/211.0/267.0 | 0.026752/0.354519 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `att14_k16_mwNone` | 0.08 | 14 | 16 | 0 | None | 95 | 95 | 905 | 0 | 0.0950 | 905 | 0 | 92.50 | 0 | 8.93/14.0/14.0/14.0 | 171.51/155.0/267.0/267.0 | 0.026752/0.215424 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att7_k1_mw28` | 0.08 | 7 | 1 | 0 | 28 | 0 | 0 | 1000 | 0 | 0.0000 | 1 | 999 | 4.53 | 0 | 31.70/28.0/49.0/112.0 | 72.09/57.0/134.0/253.0 | 0.256190/0.607310 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att7_k8_mw28` | 0.08 | 7 | 8 | 0 | 28 | 556 | 556 | 444 | 0 | 0.5560 | 5 | 439 | 89.48 | 0 | 42.63/42.0/77.0/112.0 | 238.07/280.0/329.0/371.0 | 0.023020/0.281017 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att7_k16_mw0` | 0.08 | 7 | 16 | 0 | 0 | 98 | 98 | 902 | 0 | 0.0980 | 0 | 902 | 53.63 | 0 | 0.00/0.0/0.0/0.0 | 102.69/85.0/267.0/267.0 | 0.126594/0.548784 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att14_k8_mwNone` | 0.08 | 14 | 8 | 0 | None | 559 | 559 | 441 | 0 | 0.5590 | 441 | 0 | 101.26 | 0 | 80.61/84.0/112.0/112.0 | 311.43/315.0/371.0/371.0 | 0.016895/0.136444 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `att14_k16_mwNone` | 0.08 | 14 | 16 | 0 | None | 979 | 979 | 21 | 0 | 0.9790 | 21 | 0 | 164.58 | 0 | 39.12/42.0/98.0/112.0 | 298.17/302.0/348.0/371.0 | 0.016895/0.163875 |

## 7. Part C — Pre-Stocked Ready States & `p_accept = 0.20` (`12` cells)

| Circuit | Dataset | `eps_max` | Regime | Profile | `p_acc` | `att` | `k` | `ready` | `mw` | Pass | Degraded | Aborted | Fail | Pass Rate | Abort HR | Abort TO | T1/shot | Ready Cons | Wait mean/p50/p95/max | TotCyc mean/p50/p95/max | `eps_rem` min/mean |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k1_ready1` | 0.08 | 7 | 1 | 1 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 1000 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.194910/0.423198 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p020_k1_ready0` | 0.20 | 7 | 1 | 0 | None | 1000 | 6 | 0 | 0 | 1.0000 | 0 | 0 | 3.99 | 0 | 27.91/21.0/91.0/210.0 | 93.86/84.0/154.0/273.0 | 0.015186/0.365657 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k1_ready1` | 0.08 | 7 | 1 | 1 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 1000 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.394910/0.623198 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p020_k1_ready0` | 0.20 | 7 | 1 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 3.99 | 0 | 27.91/21.0/91.0/210.0 | 93.86/84.0/154.0/273.0 | 0.215186/0.565657 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k8_ready4` | 0.08 | 7 | 8 | 4 | None | 184 | 184 | 816 | 0 | 0.1840 | 816 | 0 | 39.49 | 3892 | 11.80/14.0/21.0/21.0 | 217.63/211.0/274.0/274.0 | 0.013034/0.124382 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k8_ready8` | 0.08 | 7 | 8 | 8 | None | 972 | 972 | 28 | 0 | 0.9720 | 28 | 0 | 0.00 | 7780 | 0.00/0.0/0.0/0.0 | 259.98/267.0/267.0/267.0 | 0.042418/0.055790 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k1_ready4` | 0.08 | 7 | 1 | 4 | None | 0 | 0 | 1000 | 0 | 0.0000 | 1000 | 0 | 3.81 | 3892 | 3.00/0.0/21.0/21.0 | 159.43/155.0/190.0/267.0 | 0.026752/0.237599 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p020_k8_ready0` | 0.20 | 7 | 8 | 0 | None | 526 | 526 | 474 | 0 | 0.5260 | 474 | 0 | 62.48 | 0 | 9.53/7.0/21.0/21.0 | 242.96/267.0/274.0/274.0 | 0.013034/0.077449 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k8_ready4` | 0.08 | 7 | 8 | 4 | None | 994 | 994 | 6 | 0 | 0.9940 | 6 | 0 | 61.76 | 4000 | 29.43/28.0/70.0/112.0 | 290.85/287.0/329.0/371.0 | 0.003183/0.177538 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k8_ready8` | 0.08 | 7 | 8 | 8 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 8000 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.010771/0.239059 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k1_ready4` | 0.08 | 7 | 1 | 4 | None | 87 | 87 | 913 | 0 | 0.0870 | 913 | 0 | 17.31 | 4000 | 56.17/63.0/119.0/119.0 | 298.92/292.0/350.0/378.0 | 0.009308/0.160903 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p020_k8_ready0` | 0.20 | 7 | 8 | 0 | None | 999 | 999 | 1 | 0 | 0.9990 | 1 | 0 | 69.02 | 0 | 11.43/7.0/28.0/56.0 | 274.88/274.0/287.0/315.0 | 0.042361/0.211530 |

## 8. Part D — Compounding Decoder Tail Latency × Cultivation (`24` cells)

| Circuit | Dataset | `eps_max` | Regime | Profile | `p_acc` | `att` | `k` | `ready` | `mw` | Pass | Degraded | Aborted | Fail | Pass Rate | Abort HR | Abort TO | T1/shot | Ready Cons | Wait mean/p50/p95/max | TotCyc mean/p50/p95/max | `eps_rem` min/mean |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R2_moderate_tail_6us` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.279086/0.597716 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `C0_disabled` | — | — | — | — | — | 997 | 7 | 3 | 0 | 0.9970 | 3 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 70.87/71.0/71.0/71.0 | 0.047439/0.453958 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R2_moderate_tail_6us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.249703/0.578398 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 997 | 18 | 3 | 0 | 0.9970 | 3 | 0 | 15.85 | 0 | 7.76/7.0/28.0/98.0 | 76.56/78.0/91.0/161.0 | 0.018056/0.434668 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R2_moderate_tail_6us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.279086/0.589195 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 997 | 8 | 3 | 0 | 0.9970 | 3 | 0 | 21.11 | 0 | 2.69/0.0/14.0/49.0 | 73.01/71.0/78.0/112.0 | 0.047439/0.445436 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R2_moderate_tail_6us` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.519086/0.837716 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `C0_disabled` | — | — | — | — | — | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 71.00/71.0/71.0/71.0 | 0.171616/0.693400 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R2_moderate_tail_6us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.489703/0.818398 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 15.88 | 0 | 7.77/7.0/28.0/98.0 | 76.69/78.0/91.0/161.0 | 0.142232/0.674082 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R2_moderate_tail_6us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.519086/0.829195 |
| `pbc_five_op` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 0 | 0 | 0 | 1.0000 | 0 | 0 | 21.16 | 0 | 2.69/0.0/14.0/49.0 | 73.14/71.0/78.0/112.0 | 0.171616/0.684879 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R2_moderate_tail_6us` | `C0_disabled` | — | — | — | — | — | 999 | 999 | 1 | 0 | 0.9990 | 1 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 266.75/267.0/267.0/267.0 | 0.010771/0.214164 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `C0_disabled` | — | — | — | — | — | 789 | 789 | 211 | 0 | 0.7890 | 211 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 215.32/267.0/267.0/267.0 | 0.010771/0.199842 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R2_moderate_tail_6us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 873 | 873 | 127 | 0 | 0.8730 | 127 | 0 | 116.88 | 0 | 53.75/56.0/105.0/119.0 | 302.65/308.0/357.0/378.0 | 0.003183/0.128262 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 416 | 416 | 584 | 0 | 0.4160 | 584 | 0 | 67.07 | 0 | 28.13/21.0/84.0/119.0 | 180.61/233.0/336.0/378.0 | 0.003183/0.255534 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R2_moderate_tail_6us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 977 | 977 | 23 | 0 | 0.9770 | 23 | 0 | 162.95 | 0 | 19.50/17.5/49.0/77.0 | 277.90/274.0/308.0/336.0 | 0.003183/0.178218 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 578 | 578 | 422 | 0 | 0.5780 | 422 | 0 | 106.62 | 0 | 11.45/7.0/42.0/70.0 | 187.90/274.0/302.0/329.0 | 0.003183/0.242418 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R2_moderate_tail_6us` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 267.00/267.0/267.0/267.0 | 0.134947/0.453578 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `C0_disabled` | — | — | — | — | — | 990 | 990 | 10 | 0 | 0.9900 | 10 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 264.60/267.0/267.0/267.0 | 0.019124/0.315335 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R2_moderate_tail_6us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 123.38 | 0 | 58.96/56.0/112.0/182.0 | 319.14/315.0/371.0/441.0 | 0.025249/0.335828 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 886 | 886 | 114 | 0 | 0.8860 | 114 | 0 | 115.63 | 0 | 53.54/49.0/105.0/182.0 | 299.58/308.0/364.0/441.0 | 0.003949/0.231362 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R2_moderate_tail_6us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 165.52 | 0 | 19.91/21.0/49.0/77.0 | 282.12/280.0/308.0/336.0 | 0.093810/0.409822 |
| `adder_4q` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 948 | 948 | 52 | 0 | 0.9480 | 52 | 0 | 161.16 | 0 | 19.17/14.0/49.0/70.0 | 274.71/274.0/308.0/329.0 | 0.013252/0.281533 |

## 9. Part E — `qft_3q` Cross-Circuit Validation (`18` cells)

| Circuit | Dataset | `eps_max` | Regime | Profile | `p_acc` | `att` | `k` | `ready` | `mw` | Pass | Degraded | Aborted | Fail | Pass Rate | Abort HR | Abort TO | T1/shot | Ready Cons | Wait mean/p50/p95/max | TotCyc mean/p50/p95/max | `eps_rem` min/mean |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `qft_3q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 999 | 999 | 1 | 0 | 0.9990 | 1 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 217.79/218.0/218.0/218.0 | 0.022630/0.135605 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 1 | 1 | 999 | 0 | 0.0010 | 999 | 0 | 10.68 | 0 | 23.53/14.0/70.0/70.0 | 100.91/106.0/169.0/266.0 | 0.028755/0.350117 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 786 | 786 | 214 | 0 | 0.7860 | 214 | 0 | 86.00 | 0 | 38.31/35.0/70.0/70.0 | 230.59/238.0/273.0/273.0 | 0.012841/0.095486 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 975 | 975 | 25 | 0 | 0.9750 | 25 | 0 | 123.18 | 0 | 14.66/14.0/35.0/70.0 | 226.64/225.0/245.0/273.0 | 0.012841/0.105306 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.55 | `R0_clean_baseline` | `p008_k8_ready3` | 0.08 | 7 | 8 | 3 | None | 945 | 945 | 55 | 0 | 0.9450 | 55 | 0 | 44.68 | 2998 | 20.20/14.0/49.0/70.0 | 230.05/225.0/259.0/273.0 | 0.012841/0.097960 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.55 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 195 | 195 | 805 | 0 | 0.1950 | 805 | 0 | 33.31 | 0 | 10.96/0.0/63.0/70.0 | 85.21/29.0/259.0/273.0 | 0.012841/0.299112 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 218.00/218.0/218.0/218.0 | 0.106807/0.335095 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 37 | 37 | 963 | 0 | 0.0370 | 963 | 0 | 24.55 | 0 | 97.88/112.0/168.0/168.0 | 241.57/236.0/327.0/379.0 | 0.007399/0.273376 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 92.38 | 0 | 44.08/42.0/91.0/168.0 | 254.67/252.0/301.0/378.0 | 0.009358/0.247818 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 124.08 | 0 | 14.91/14.0/35.0/77.0 | 228.57/225.0/245.0/287.0 | 0.106807/0.301437 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.75 | `R0_clean_baseline` | `p008_k8_ready3` | 0.08 | 7 | 8 | 3 | None | 1000 | 1000 | 0 | 0 | 1.0000 | 0 | 0 | 45.75 | 3000 | 21.66/17.5/56.0/126.0 | 234.41/228.0/266.0/336.0 | 0.077423/0.289296 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.75 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 699 | 699 | 301 | 0 | 0.6990 | 301 | 0 | 72.23 | 0 | 31.89/28.0/77.0/133.0 | 195.46/238.0/287.0/344.0 | 0.003233/0.226663 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `C0_disabled` | — | — | — | — | — | 1000 | 1 | 0 | 0 | 1.0000 | 0 | 0 | 0.00 | 0 | 0.00/0.0/0.0/0.0 | 218.00/218.0/218.0/218.0 | 0.346807/0.575095 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k1` | 0.08 | 7 | 1 | 0 | None | 203 | 200 | 797 | 0 | 0.2030 | 797 | 0 | 40.55 | 0 | 209.08/231.0/294.0/294.0 | 398.51/394.0/483.0/504.0 | 0.002535/0.205911 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 1000 | 78 | 0 | 0 | 1.0000 | 0 | 0 | 92.38 | 0 | 44.08/42.0/91.0/168.0 | 254.67/252.0/301.0/378.0 | 0.249358/0.487818 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k16` | 0.08 | 7 | 16 | 0 | None | 1000 | 6 | 0 | 0 | 1.0000 | 0 | 0 | 124.08 | 0 | 14.91/14.0/35.0/77.0 | 228.57/225.0/245.0/287.0 | 0.346807/0.541437 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.99 | `R0_clean_baseline` | `p008_k8_ready3` | 0.08 | 7 | 8 | 3 | None | 1000 | 15 | 0 | 0 | 1.0000 | 0 | 0 | 45.75 | 3000 | 21.66/17.5/56.0/126.0 | 234.41/228.0/266.0/336.0 | 0.317423/0.529296 |
| `qft_3q` | `real_willow_d7_x_r30` | 0.99 | `R3_heavy_tail_53us` | `p008_k8` | 0.08 | 7 | 8 | 0 | None | 974 | 671 | 26 | 0 | 0.9740 | 26 | 0 | 90.95 | 0 | 42.95/42.0/91.0/161.0 | 250.41/252.0/301.0/371.0 | 0.005461/0.327898 |
