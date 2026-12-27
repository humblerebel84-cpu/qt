# Track 1 External Google Willow Calibration & Latency-Sensitivity Study (`v0.2.1`)

This study evaluates the unmodified `qt-ltc` `v0.2.0` (`6b16f729f9d1a3377ebefb8ef5291f2809e3c175`) `compile -> admit -> verify -> replay_zenodo_slice` pipeline against checksum-verified external Google Willow surface-code data (`10.5281/zenodo.13273331`) across 13 static admission configurations (Part A) and 130 runtime replay cells × 1,000 shots = **130,000 replayed shots** (Part B).

All numbers in this document are verified directly from the deterministic `track1_latency_study_v1` JSON output produced by `scripts/run_track1_latency_study.py` (`fail_count = 0`, `skipped_part_b_configs = []`, zero CR/CRLF bytes, no `elapsed_s` embedded in report artifacts).

## 1. Baseline, Manifest Policy & Reproduction Command

- **Baseline tag / commit:** `v0.2.0` (`6b16f729f9d1a3377ebefb8ef5291f2809e3c175`).
- **Production changes:** None (`src/`, `schemas/`, `pyproject.toml`, and `docs/SPEC_LTC_V1.md` untouched).
- **External dataset policy:** Raw `.b8` detection-event files, Zenodo archives, and calibrated external catalog JSONs remain strictly outside git (`<EXTERNAL_WILLOW_DIR>`, e.g., `C:\scratch\willow\`). The checked-in manifest `scripts/willow_external_manifest.json` (`willow_external_manifest_v1`) stores only relative paths, byte sizes, lowercase SHA-256 digests, and public DOI metadata (`10.5281/zenodo.13273331`).
- **Fail-closed verification:** Before opening any input under `--willow-dir`, `validate_required_external_manifest()` verifies `source_doi == "10.5281/zenodo.13273331"` and exact presence of all 10 required relative paths (`REQUIRED_EXTERNAL_PATHS`), then `verify_external_manifest()` validates exact byte sizes and SHA-256 digests for all 10 files (followed by manifest-equality revalidation). Precondition: `--willow-dir` and the manifest must remain immutable during a run because `load_zenodo_meta` / `load_b8_shots` open verified filesystem paths directly.

### Exact Reproduction Command

```powershell
.\.venv\Scripts\python.exe -B scripts\run_track1_latency_study.py `
  --willow-dir <EXTERNAL_WILLOW_DIR> `
  --out-json "$env:TEMP\track1_willow_run_v2\report.json" `
  --out-md "$env:TEMP\track1_willow_run_v2\report.md" `
  --shots 1000 --seed 42 --workers 16
```

Observed CLI status line (runtime timing is emitted only to stdout/stderr, never into report files):

```text
TRACK1_OK mode=external_willow shots=1000 part_a=13 part_b=130 elapsed_s=445.739
```

Report header metadata: `schema_version = "track1_latency_study_v1"`, `mode = "external_willow"`, `seed = 42`, `shots_per_cell = 1000`, `shot_offset = 0`, `manifest_verified = true`, `manifest_file_count = 10`, `skipped_part_b_configs = []`. Note: `--shots` specifies the maximum number of shots loaded per dataset starting at `--shot-offset`, and `shots_per_cell` records the actual verified common count loaded across all datasets.

## 2. Hybrid Provenance Separation

Because compiled benchmarks reuse hand-authored Step 3 circuit operation costs, envelope parameters, and epoch defaults while `schemas/hardware_map.schema.json` remains frozen, the study strictly separates hardware-derived and synthetic inputs in both compiled `HardwareMap` artifacts and report metadata:

| Report Provenance Field | Value |
|---|---|
| `hardware_catalog_source` | `external_google_willow_adr016_calibrated_catalogs` |
| `hardware_syndrome_source` | `external_google_willow_zenodo_10.5281/zenodo.13273331` |
| `control_dataset_source` | `all_zero_synthetic_control` |
| `hardware_replay_rounds` | `31` |
| `compiled_circuit_op_costs` | `synthetic_hand_authored_step3_benchmarks` |
| `envelope_and_epoch_defaults_source` | `synthetic_hand_authored_step3_benchmarks` |
| `latency_excursion_model` | `parameterized_heavy_tail_over_catalog_t_base_ns` |
| `hardware_map_artifact_provenance` | `synthetic` |

- **Compiled `HardwareMap` artifact label:** Always stamped `"synthetic"` (never `"willow_calibrated"`).
- **External `ADR-016` catalog parameters:**
  - `d=5` (`willow_cal_d5_degraded_catalog.json`): `w_cut = 10`, `p_cyc = 0.005120210490`, `d_eps_drop = 0.274568264987`, `tau_se_ns = 1100`, `p_phys = 0.003`.
  - `d=7` (`willow_cal_d7_w14_degraded_catalog.json`): `w_cut = 14`, `p_cyc = 0.001958906412`, `d_eps_drop = 0.115823409911`, `tau_se_ns = 1100`, `p_phys = 0.003`.
- **Dataset metadata (per dataset, verified equal `loaded_shots = 1000`):**

| Dataset Label | Loaded Shots | Rounds | Code Distance | Per-Row `dataset_provenance` |
|---|---:|---:|---:|---|
| `clean_zero_d5` | 1000 | 31 | 5 | `all_zero_synthetic_control` |
| `clean_zero_d7` | 1000 | 31 | 7 | `all_zero_synthetic_control` |
| `real_willow_d5_x_r30` | 1000 | 31 | 5 | `external_google_willow_zenodo_10.5281/zenodo.13273331` |
| `real_willow_d7_x_r30` | 1000 | 31 | 7 | `external_google_willow_zenodo_10.5281/zenodo.13273331` |

### Latency Excursion Regimes (`HeavyTailLatencyModel`)

All five regimes apply a parameterized Pareto heavy-tail latency excursion above the catalog `t_base_ns` (`t_io_ns = 1220`, `t_dec0_ns = 4100`, `t_dec_ns = 2602` at `d=5` or `4652` at `d=7`):

| Regime | `p_tail` | `tail_dist` | `tail_scale_ns` | `tail_alpha` |
|---|---:|---|---:|---:|
| `R0_clean_baseline` | 0.0 | `pareto` | 1.0 | 2.0 |
| `R1_mild_tail_1us` | 0.001 | `pareto` | 1000.0 | 2.0 |
| `R2_moderate_tail_6us` | 0.01 | `pareto` | 6350.0 | 2.0 |
| `R3_heavy_tail_53us` | 0.05 | `pareto` | 53000.0 | 2.0 |
| `R4_severe_burst_90us` | 0.10 | `pareto` | 90000.0 | 1.8 |

## 3. Methodology Caveats

1. **31-round prefix vs. full schedule horizon:** Replay injects a 31-round syndrome prefix (real Willow plus all-zero synthetic control) onto 63-259-cycle compiled schedules (adder_4q=259, ising_3q=182, pbc_five_op=63, qft_3q=210).
   Cycles beyond round 30 experience no further syndrome-weight injections or parameterized heavy-tail latency draws (latency is sampled once per syndrome round inside the 31-round loop in `src/qt_ltc/sim/zenodo_replay.py:778-820`); remaining cycles continue executing planned operations and accruing per-cycle hazard via auto on-time `w=0` events (`src/qt_ltc/sim/simulator.py:1445-1465`; `src/qt_ltc/sim/fsm.py:186-188`).
2. **Survival-truncation bias in all-shot `mean_eps_remaining`:** Early Tier-4 aborts halt execution before remaining scheduled cycles accrue per-cycle hazard. As abort rates climb, the unconditional all-shot `mean_eps_remaining` can *increase* counter-intuitively (for example, `ising_3q` `d=7` `eps_max = 0.55` on `clean_zero_d7` rises from `0.174931` at `R2` (`984` passes) to `0.245061` at `R3` (`565` passes) and `0.351477` at `R4` (`181` passes)). Always interpret `mean_eps_remaining` jointly with `pass_rate` and `aborted_count`.
3. **`epochs_committed == pass_count` across all 130 cells:** Every replayed circuit places its feed-forward epoch barrier at the end of the circuit, so any shot that triggers a Tier-4 abort halts before committing an epoch, while every passing shot commits exactly 1 epoch.

## 4. Part A — Static Admission Feasibility Matrix (`eps_max = 0.99`)

Evaluated at `resid_tmpl_id = 0`, `k_resid = 0`, `eps_max = 0.99`, `prefill` stall model (`builtin.prefill_v1`, `contention_group = "link_0"`), and `oldest_direct` / `full_seam_batch` policy (`watermark_pairs = 200`, `tau_coh_us = 25000.0`).

| Circuit | d | `active_patches` | `eps_max` | Admitted | `T_prog_cyc` | `req_pool` | `D_buf_cyc` | `eps_wc` | `eps_slack` | Rejection Codes |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `qft_3q` | 5 | 1 | 0.99 | `False` | 210 | 315 | 8 | 1.075495 | -0.085495 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `qft_3q` | 5 | 3 | 0.99 | `False` | 210 | 315 | 8 | 3.225983 | -2.235983 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `qft_3q` | 7 | 1 | 0.99 | `True` | 210 | 637 | 10 | 0.411661 | 0.578339 | — |
| `qft_3q` | 7 | 3 | 0.99 | `False` | 210 | 637 | 10 | 1.234402 | -0.244402 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `adder_4q` | 5 | 1 | 0.99 | `False` | 259 | 405 | 8 | 1.326435 | -0.336435 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `adder_4q` | 5 | 4 | 0.99 | `False` | 259 | 405 | 8 | 5.304839 | -4.314839 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `adder_4q` | 7 | 1 | 0.99 | `True` | 259 | 819 | 10 | 0.507697 | 0.482303 | — |
| `adder_4q` | 7 | 4 | 0.99 | `False` | 259 | 819 | 10 | 2.029768 | -1.039768 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `ising_3q` | 5 | 1 | 0.99 | `True` | 182 | 180 | 8 | 0.932065 | 0.057935 | — |
| `ising_3q` | 5 | 3 | 0.99 | `False` | 182 | 180 | 8 | 2.795821 | -1.805821 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `ising_3q` | 7 | 1 | 0.99 | `True` | 182 | 364 | 10 | 0.356747 | 0.633253 | — |
| `ising_3q` | 7 | 3 | 0.99 | `False` | 182 | 364 | 10 | 1.069789 | -0.079789 | `ADMIT_NO_FEASIBLE_CANDIDATE`, `V5_BUDGET_EXCEEDED` |
| `pbc_five_op` | 7 | 1 | 0.99 | `True` | 63 | 91 | 10 | 0.123559 | 0.866441 | — |

Key Part A observations:

- **Multi-patch contention fails static budget (`V5_BUDGET_EXCEEDED`):** Under `ADR-018` module-global `active_patches` multiplication, every `active_patches = num_qubits` (`3` or `4`) configuration is rejected at both `d=5` and `d=7`.
- **Code distance unlocks feasibility:** At `active_patches = 1`, `qft_3q` (`eps_wc = 1.075495`) and `adder_4q` (`eps_wc = 1.326435`) are rejected at `d=5` and admitted at `d=7` (`eps_wc = 0.411661` and `0.507697`). Only `ising_3q` (`T_prog_cyc = 182`) is admitted at `d=5` (`eps_wc = 0.932065`, `eps_slack = 0.057935`).

## 5. Part B — Key Findings

### 5.1 Quantized Burst-Tolerance Ladder

Each admitted configuration tolerates an integer count of `d_eps_drop` late-verdict penalties before exhausting its static slack:

$$k_{\text{tol}} = \left\lfloor \frac{\varepsilon_{\text{slack}}}{\Delta\varepsilon_{\text{drop}}} \right\rfloor$$

Configurations with identical $(d, k_{\text{tol}})$ exhibit identical pass rates across all five latency regimes (for example, `qft_3q` and `ising_3q` at `d=7, eps_max=0.55` both have $k_{\text{tol}} = 1$; `adder_4q` and `qft_3q` at `d=7, eps_max=0.75` both have $k_{\text{tol}} = 2$; `ising_3q` `d=7, eps_max=0.75` and `pbc_five_op` `d=7, eps_max=0.55` both have $k_{\text{tol}} = 3$; `adder_4q` and `qft_3q` at `d=7, eps_max=0.99` both have $k_{\text{tol}} = 4$).

| Circuit | d | `eps_max` | `eps_wc` | `eps_slack` | $k_{\text{tol}}$ | `eps_max <= 2*eps_wc` | Clean `R0` Degraded | Willow `R0` Pass | Willow `R2` Pass | Willow `R3` Pass | Willow `R4` Pass | Willow `R0` Late | Willow `R0` T4 |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `adder_4q` | 7 | 0.55 | 0.507697 | 0.042303 | 0 | `True` | 1000/1000 | 0.9720 | 0.7740 | 0.2260 | 0.0420 | 28 | 28 |
| `ising_3q` | 5 | 0.99 | 0.932065 | 0.057935 | 0 | `True` | 1000/1000 | 0.9910 | 0.7820 | 0.2250 | 0.0400 | 9 | 9 |
| `qft_3q` | 7 | 0.55 | 0.411661 | 0.138339 | 1 | `True` | 1000/1000 | 0.9990 | 0.9780 | 0.5570 | 0.1760 | 29 | 1 |
| `ising_3q` | 7 | 0.55 | 0.356747 | 0.193253 | 1 | `True` | 1000/1000 | 0.9990 | 0.9780 | 0.5570 | 0.1760 | 29 | 1 |
| `adder_4q` | 7 | 0.75 | 0.507697 | 0.242303 | 2 | `True` | 1000/1000 | 1.0000 | 0.9990 | 0.7890 | 0.3980 | 29 | 0 |
| `qft_3q` | 7 | 0.75 | 0.411661 | 0.338339 | 2 | `True` | 1000/1000 | 1.0000 | 0.9990 | 0.7890 | 0.3980 | 29 | 0 |
| `ising_3q` | 7 | 0.75 | 0.356747 | 0.393253 | 3 | `False` | 0/1000 | 1.0000 | 1.0000 | 0.9460 | 0.6360 | 29 | 0 |
| `pbc_five_op` | 7 | 0.55 | 0.123559 | 0.426441 | 3 | `False` | 0/1000 | 1.0000 | 1.0000 | 0.9460 | 0.6360 | 29 | 0 |
| `adder_4q` | 7 | 0.99 | 0.507697 | 0.482303 | 4 | `True` | 1000/1000 | 1.0000 | 1.0000 | 0.9900 | 0.8010 | 29 | 0 |
| `qft_3q` | 7 | 0.99 | 0.411661 | 0.578339 | 4 | `False` | 0/1000 | 1.0000 | 1.0000 | 0.9900 | 0.8010 | 29 | 0 |
| `ising_3q` | 7 | 0.99 | 0.356747 | 0.633253 | 5 | `False` | 0/1000 | 1.0000 | 1.0000 | 0.9970 | 0.9190 | 29 | 0 |
| `pbc_five_op` | 7 | 0.75 | 0.123559 | 0.626441 | 5 | `False` | 0/1000 | 1.0000 | 1.0000 | 0.9970 | 0.9190 | 29 | 0 |
| `pbc_five_op` | 7 | 0.99 | 0.123559 | 0.866441 | 7 | `False` | 0/1000 | 1.0000 | 1.0000 | 1.0000 | 0.9890 | 29 | 0 |

### 5.2 Intrinsic Willow Bursts vs. Classical Decoder Tail Latency

- **Intrinsic `d=7` Willow syndrome bursts (`R0_clean_baseline`):** Over `1,000` shots × `31` rounds = `31,000` shot-rounds, `real_willow_d7_x_r30` emits **`29`** intrinsic overweight-syndrome late verdicts (`29 / 31,000 = 0.094%`), vs. **`0`** on `clean_zero_d7`. In `adder_4q` at `d=7, eps_max = 0.55` ($k_{\text{tol}} = 0$), `total_late_verdicts = 28` and `total_tier4_aborts = 28` because one shot contains two overweight rounds and aborts on the first (confirmed by `adder_4q` at `eps_max = 0.75`, where `total_late_verdicts = 29` and `total_tier4_aborts = 0`).
- **Classical tail latency dominates at `R2 -> R3`:** Transitioning from `R2_moderate_tail_6us` (`p_tail = 0.01`) to `R3_heavy_tail_53us` (`p_tail = 0.05`) cuts `real_willow_d7_x_r30` pass rate at `eps_max = 0.55` by **`-42.1 pp`** on `qft_3q` (`0.9780 -> 0.5570`) and `ising_3q` (`0.9780 -> 0.5570`), and by **`-54.8 pp`** on `adder_4q` (`0.7740 -> 0.2260`). Nearly identical drops occur on `clean_zero_d7` (`-41.9 pp` and `-56.5 pp`), confirming that classical decoder tail excursions—not intrinsic `d=7` syndrome bursts—drive the cliff.

### 5.3 Fixed `eps_wc` Watermark (`DEGRADED` State on Clean Runs)

In the supervisor FSM (`src/qt_ltc/sim/fsm.py:151`), a component enters `DEGRADED` when remaining budget drops to or below the static worst-case watermark (`eps_remaining <= eps_wc`, equivalently `eps_max - haz <= eps_wc`, which reduces to `eps_max <= 2 * eps_wc` on clean runs where `haz ≈ eps_wc`). Whenever `eps_max <= 2 * eps_wc`, even a zero-burst baseline shot (`clean_zero_*` at `R0_clean_baseline`) finishes with `degraded_final_count = 1000/1000` (exact match across all 13 admitted configurations in the ladder table above: `True -> 1000/1000`, `False -> 0/1000`).

### 5.4 `d=5` vs. `d=7` Comparison (`ising_3q`, `eps_max = 0.99`, `real_willow`)

Raising distance from `d=5` ($k_{\text{tol}} = 0$, `eps_slack = 0.057935`) to `d=7` ($k_{\text{tol}} = 5$, `eps_slack = 0.633253`) eliminates all Tier-4 aborts through `R2` and raises `R4` survival from `0.0400` to `0.9190`:

| d | Dataset | Regime | Pass | Aborted | Pass Rate | Degraded Final | Min `eps_rem` | Mean `eps_rem` | Max Haz | Late Verdicts | T4 Aborts |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | `real_willow_d5_x_r30` | `R0_clean_baseline` | 991 | 9 | 0.9910 | 991 | 0.058010 | 0.065584 | 0.931990 | 9 | 9 |
| 5 | `real_willow_d5_x_r30` | `R1_mild_tail_1us` | 982 | 18 | 0.9820 | 982 | 0.058010 | 0.073183 | 0.931990 | 18 | 18 |
| 5 | `real_willow_d5_x_r30` | `R2_moderate_tail_6us` | 782 | 218 | 0.7820 | 782 | 0.058010 | 0.244138 | 0.931990 | 218 | 218 |
| 5 | `real_willow_d5_x_r30` | `R3_heavy_tail_53us` | 225 | 775 | 0.2250 | 225 | 0.058010 | 0.735943 | 0.931990 | 775 | 775 |
| 5 | `real_willow_d5_x_r30` | `R4_severe_burst_90us` | 40 | 960 | 0.0400 | 40 | 0.058010 | 0.913673 | 0.931990 | 960 | 960 |
| 7 | `real_willow_d7_x_r30` | `R0_clean_baseline` | 1000 | 0 | 1.0000 | 0 | 0.401721 | 0.630009 | 0.588279 | 29 | 0 |
| 7 | `real_willow_d7_x_r30` | `R1_mild_tail_1us` | 1000 | 0 | 1.0000 | 0 | 0.401721 | 0.628967 | 0.588279 | 38 | 0 |
| 7 | `real_willow_d7_x_r30` | `R2_moderate_tail_6us` | 1000 | 0 | 1.0000 | 1 | 0.285898 | 0.604528 | 0.704102 | 249 | 0 |
| 7 | `real_willow_d7_x_r30` | `R3_heavy_tail_53us` | 997 | 3 | 0.9970 | 208 | 0.054251 | 0.461468 | 0.935749 | 1495 | 3 |
| 7 | `real_willow_d7_x_r30` | `R4_severe_burst_90us` | 919 | 81 | 0.9190 | 521 | 0.054251 | 0.317089 | 0.935749 | 3028 | 81 |

## 6. Full `d=7` Replay Summary Tables

### 6.1 `real_willow_d7_x_r30` (60 cells, `dataset_provenance = external_google_willow_zenodo_10.5281/zenodo.13273331`)

| Circuit | `eps_max` | Regime | Pass | Fail | Aborted | Pass Rate | Degraded Final | Min `eps_rem` | Mean `eps_rem` | Max Haz | Late Verdicts | T2 Late FB | T2 Epoch TO | T4 Aborts | Epochs Committed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qft_3q` | 0.55 | `R0_clean_baseline` | 999 | 0 | 1 | 0.9990 | 999 | 0.022630 | 0.135605 | 0.527370 | 29 | 28 | 999 | 1 | 999 |
| `qft_3q` | 0.55 | `R1_mild_tail_1us` | 999 | 0 | 1 | 0.9990 | 999 | 0.022630 | 0.134562 | 0.527370 | 38 | 37 | 999 | 1 | 999 |
| `qft_3q` | 0.55 | `R2_moderate_tail_6us` | 978 | 0 | 22 | 0.9780 | 978 | 0.022630 | 0.120478 | 0.527370 | 248 | 226 | 978 | 22 | 978 |
| `qft_3q` | 0.55 | `R3_heavy_tail_53us` | 557 | 0 | 443 | 0.5570 | 557 | 0.022630 | 0.216419 | 0.527370 | 1217 | 774 | 557 | 443 | 557 |
| `qft_3q` | 0.55 | `R4_severe_burst_90us` | 176 | 0 | 824 | 0.1760 | 176 | 0.022630 | 0.343411 | 0.527370 | 1782 | 958 | 176 | 824 | 176 |
| `qft_3q` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.106807 | 0.335095 | 0.643193 | 29 | 29 | 1000 | 0 | 1000 |
| `qft_3q` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.106807 | 0.334053 | 0.643193 | 38 | 38 | 1000 | 0 | 1000 |
| `qft_3q` | 0.75 | `R2_moderate_tail_6us` | 999 | 0 | 1 | 0.9990 | 999 | 0.106807 | 0.310104 | 0.643193 | 249 | 248 | 999 | 1 | 999 |
| `qft_3q` | 0.75 | `R3_heavy_tail_53us` | 789 | 0 | 211 | 0.7890 | 789 | 0.106807 | 0.275624 | 0.643193 | 1428 | 1217 | 789 | 211 | 789 |
| `qft_3q` | 0.75 | `R4_severe_burst_90us` | 398 | 0 | 602 | 0.3980 | 398 | 0.106807 | 0.357971 | 0.643193 | 2384 | 1782 | 398 | 602 | 398 |
| `qft_3q` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1 | 0.346807 | 0.575095 | 0.643193 | 29 | 29 | 1000 | 0 | 1000 |
| `qft_3q` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1 | 0.346807 | 0.574053 | 0.643193 | 38 | 38 | 1000 | 0 | 1000 |
| `qft_3q` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 22 | 0.230984 | 0.549614 | 0.759016 | 249 | 249 | 1000 | 0 | 1000 |
| `qft_3q` | 0.99 | `R3_heavy_tail_53us` | 990 | 0 | 10 | 0.9900 | 433 | 0.115160 | 0.410412 | 0.874840 | 1492 | 1482 | 990 | 10 | 990 |
| `qft_3q` | 0.99 | `R4_severe_burst_90us` | 801 | 0 | 199 | 0.8010 | 625 | 0.115160 | 0.332989 | 0.874840 | 2947 | 2748 | 801 | 199 | 801 |
| `adder_4q` | 0.55 | `R0_clean_baseline` | 972 | 0 | 28 | 0.9720 | 972 | 0.042418 | 0.055790 | 0.507582 | 28 | 0 | 972 | 28 | 972 |
| `adder_4q` | 0.55 | `R1_mild_tail_1us` | 963 | 0 | 37 | 0.9630 | 963 | 0.042418 | 0.060056 | 0.507582 | 37 | 0 | 963 | 37 | 963 |
| `adder_4q` | 0.55 | `R2_moderate_tail_6us` | 774 | 0 | 226 | 0.7740 | 774 | 0.042418 | 0.150477 | 0.507582 | 226 | 0 | 774 | 226 | 774 |
| `adder_4q` | 0.55 | `R3_heavy_tail_53us` | 226 | 0 | 774 | 0.2260 | 226 | 0.042418 | 0.418349 | 0.507582 | 774 | 0 | 226 | 774 | 226 |
| `adder_4q` | 0.55 | `R4_severe_burst_90us` | 42 | 0 | 958 | 0.0420 | 42 | 0.042418 | 0.513919 | 0.507582 | 958 | 0 | 42 | 958 | 42 |
| `adder_4q` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.010771 | 0.239059 | 0.739229 | 29 | 29 | 1000 | 0 | 1000 |
| `adder_4q` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.010771 | 0.238016 | 0.739229 | 38 | 38 | 1000 | 0 | 1000 |
| `adder_4q` | 0.75 | `R2_moderate_tail_6us` | 999 | 0 | 1 | 0.9990 | 999 | 0.010771 | 0.214164 | 0.739229 | 249 | 248 | 999 | 1 | 999 |
| `adder_4q` | 0.75 | `R3_heavy_tail_53us` | 789 | 0 | 211 | 0.7890 | 789 | 0.010771 | 0.199842 | 0.739229 | 1428 | 1217 | 789 | 211 | 789 |
| `adder_4q` | 0.75 | `R4_severe_burst_90us` | 398 | 0 | 602 | 0.3980 | 398 | 0.010771 | 0.319724 | 0.739229 | 2384 | 1782 | 398 | 602 | 398 |
| `adder_4q` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.250771 | 0.479059 | 0.739229 | 29 | 29 | 1000 | 0 | 1000 |
| `adder_4q` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.250771 | 0.478016 | 0.739229 | 38 | 38 | 1000 | 0 | 1000 |
| `adder_4q` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.134947 | 0.453578 | 0.855053 | 249 | 249 | 1000 | 0 | 1000 |
| `adder_4q` | 0.99 | `R3_heavy_tail_53us` | 990 | 0 | 10 | 0.9900 | 990 | 0.019124 | 0.315335 | 0.970876 | 1492 | 1482 | 990 | 10 | 990 |
| `adder_4q` | 0.99 | `R4_severe_burst_90us` | 801 | 0 | 199 | 0.8010 | 801 | 0.019124 | 0.256055 | 0.970876 | 2947 | 2748 | 801 | 199 | 801 |
| `ising_3q` | 0.55 | `R0_clean_baseline` | 999 | 0 | 1 | 0.9990 | 999 | 0.077544 | 0.190464 | 0.472456 | 29 | 28 | 999 | 1 | 999 |
| `ising_3q` | 0.55 | `R1_mild_tail_1us` | 999 | 0 | 1 | 0.9990 | 999 | 0.077544 | 0.189421 | 0.472456 | 38 | 37 | 999 | 1 | 999 |
| `ising_3q` | 0.55 | `R2_moderate_tail_6us` | 978 | 0 | 22 | 0.9780 | 978 | 0.077544 | 0.174183 | 0.472456 | 248 | 226 | 978 | 22 | 978 |
| `ising_3q` | 0.55 | `R3_heavy_tail_53us` | 557 | 0 | 443 | 0.5570 | 557 | 0.077544 | 0.246997 | 0.472456 | 1217 | 774 | 557 | 443 | 557 |
| `ising_3q` | 0.55 | `R4_severe_burst_90us` | 176 | 0 | 824 | 0.1760 | 176 | 0.077544 | 0.353060 | 0.472456 | 1782 | 958 | 176 | 824 | 176 |
| `ising_3q` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 28 | 0.161721 | 0.390009 | 0.588279 | 29 | 29 | 1000 | 0 | 1000 |
| `ising_3q` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 37 | 0.161721 | 0.388967 | 0.588279 | 38 | 38 | 1000 | 0 | 1000 |
| `ising_3q` | 0.75 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 226 | 0.045898 | 0.364528 | 0.704102 | 249 | 249 | 1000 | 0 | 1000 |
| `ising_3q` | 0.75 | `R3_heavy_tail_53us` | 946 | 0 | 54 | 0.9460 | 720 | 0.045898 | 0.244741 | 0.704102 | 1482 | 1428 | 946 | 54 | 946 |
| `ising_3q` | 0.75 | `R4_severe_burst_90us` | 636 | 0 | 364 | 0.6360 | 594 | 0.045898 | 0.232083 | 0.704102 | 2748 | 2384 | 636 | 364 | 636 |
| `ising_3q` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.401721 | 0.630009 | 0.588279 | 29 | 29 | 1000 | 0 | 1000 |
| `ising_3q` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.401721 | 0.628967 | 0.588279 | 38 | 38 | 1000 | 0 | 1000 |
| `ising_3q` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 1 | 0.285898 | 0.604528 | 0.704102 | 249 | 249 | 1000 | 0 | 1000 |
| `ising_3q` | 0.99 | `R3_heavy_tail_53us` | 997 | 0 | 3 | 0.9970 | 208 | 0.054251 | 0.461468 | 0.935749 | 1495 | 1492 | 997 | 3 | 997 |
| `ising_3q` | 0.99 | `R4_severe_burst_90us` | 919 | 0 | 81 | 0.9190 | 521 | 0.054251 | 0.317089 | 0.935749 | 3028 | 2947 | 919 | 81 | 919 |
| `pbc_five_op` | 0.55 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.194910 | 0.423198 | 0.355090 | 29 | 29 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.55 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.194910 | 0.422155 | 0.355090 | 38 | 38 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.55 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 1 | 0.079086 | 0.397716 | 0.470914 | 249 | 249 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.55 | `R3_heavy_tail_53us` | 946 | 0 | 54 | 0.9460 | 157 | 0.079086 | 0.265338 | 0.470914 | 1482 | 1428 | 946 | 54 | 946 |
| `pbc_five_op` | 0.55 | `R4_severe_burst_90us` | 636 | 0 | 364 | 0.6360 | 238 | 0.079086 | 0.180399 | 0.470914 | 2748 | 2384 | 636 | 364 | 636 |
| `pbc_five_op` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.394910 | 0.623198 | 0.355090 | 29 | 29 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.394910 | 0.622155 | 0.355090 | 38 | 38 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.75 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.279086 | 0.597716 | 0.470914 | 249 | 249 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.75 | `R3_heavy_tail_53us` | 997 | 0 | 3 | 0.9970 | 7 | 0.047439 | 0.453958 | 0.702561 | 1495 | 1492 | 997 | 3 | 997 |
| `pbc_five_op` | 0.75 | `R4_severe_burst_90us` | 919 | 0 | 81 | 0.9190 | 118 | 0.047439 | 0.291392 | 0.702561 | 3028 | 2947 | 919 | 81 | 919 |
| `pbc_five_op` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.634910 | 0.863198 | 0.355090 | 29 | 29 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.634910 | 0.862155 | 0.355090 | 38 | 38 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.519086 | 0.837716 | 0.470914 | 249 | 249 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R3_heavy_tail_53us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.171616 | 0.693400 | 0.818384 | 1495 | 1495 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R4_severe_burst_90us` | 989 | 0 | 11 | 0.9890 | 11 | 0.055793 | 0.514120 | 0.934207 | 3061 | 3050 | 989 | 11 | 989 |

### 6.2 `clean_zero_d7` (60 cells, `dataset_provenance = all_zero_synthetic_control`)

| Circuit | `eps_max` | Regime | Pass | Fail | Aborted | Pass Rate | Degraded Final | Min `eps_rem` | Mean `eps_rem` | Max Haz | Late Verdicts | T2 Late FB | T2 Epoch TO | T4 Aborts | Epochs Committed |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qft_3q` | 0.55 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.138454 | 0.138454 | 0.411546 | 0 | 0 | 1000 | 0 | 1000 |
| `qft_3q` | 0.55 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.022630 | 0.137411 | 0.527370 | 9 | 9 | 1000 | 0 | 1000 |
| `qft_3q` | 0.55 | `R2_moderate_tail_6us` | 984 | 0 | 16 | 0.9840 | 984 | 0.022630 | 0.120896 | 0.527370 | 219 | 203 | 984 | 16 | 984 |
| `qft_3q` | 0.55 | `R3_heavy_tail_53us` | 565 | 0 | 435 | 0.5650 | 565 | 0.022630 | 0.214043 | 0.527370 | 1203 | 768 | 565 | 435 | 565 |
| `qft_3q` | 0.55 | `R4_severe_burst_90us` | 181 | 0 | 819 | 0.1810 | 181 | 0.022630 | 0.341553 | 0.527370 | 1776 | 957 | 181 | 819 | 181 |
| `qft_3q` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.338454 | 0.338454 | 0.411546 | 0 | 0 | 1000 | 0 | 1000 |
| `qft_3q` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.222630 | 0.337411 | 0.527370 | 9 | 9 | 1000 | 0 | 1000 |
| `qft_3q` | 0.75 | `R2_moderate_tail_6us` | 999 | 0 | 1 | 0.9990 | 999 | 0.106807 | 0.313463 | 0.643193 | 220 | 219 | 999 | 1 | 999 |
| `qft_3q` | 0.75 | `R3_heavy_tail_53us` | 797 | 0 | 203 | 0.7970 | 797 | 0.106807 | 0.274260 | 0.643193 | 1406 | 1203 | 797 | 203 | 797 |
| `qft_3q` | 0.75 | `R4_severe_burst_90us` | 403 | 0 | 597 | 0.4030 | 403 | 0.106807 | 0.356769 | 0.643193 | 2373 | 1776 | 403 | 597 | 403 |
| `qft_3q` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.578454 | 0.578454 | 0.411546 | 0 | 0 | 1000 | 0 | 1000 |
| `qft_3q` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.462630 | 0.577411 | 0.527370 | 9 | 9 | 1000 | 0 | 1000 |
| `qft_3q` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 16 | 0.230984 | 0.552973 | 0.759016 | 220 | 220 | 1000 | 0 | 1000 |
| `qft_3q` | 0.99 | `R3_heavy_tail_53us` | 992 | 0 | 8 | 0.9920 | 427 | 0.115160 | 0.412590 | 0.874840 | 1465 | 1457 | 992 | 8 | 992 |
| `qft_3q` | 0.99 | `R4_severe_burst_90us` | 806 | 0 | 194 | 0.8060 | 625 | 0.115160 | 0.333033 | 0.874840 | 2926 | 2732 | 806 | 194 | 806 |
| `adder_4q` | 0.55 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.042418 | 0.042418 | 0.507582 | 0 | 0 | 1000 | 0 | 1000 |
| `adder_4q` | 0.55 | `R1_mild_tail_1us` | 991 | 0 | 9 | 0.9910 | 991 | 0.042418 | 0.046684 | 0.507582 | 9 | 0 | 991 | 9 | 991 |
| `adder_4q` | 0.55 | `R2_moderate_tail_6us` | 797 | 0 | 203 | 0.7970 | 797 | 0.042418 | 0.139436 | 0.507582 | 203 | 0 | 797 | 203 | 797 |
| `adder_4q` | 0.55 | `R3_heavy_tail_53us` | 232 | 0 | 768 | 0.2320 | 232 | 0.042418 | 0.415376 | 0.507582 | 768 | 0 | 232 | 768 | 232 |
| `adder_4q` | 0.55 | `R4_severe_burst_90us` | 43 | 0 | 957 | 0.0430 | 43 | 0.042418 | 0.513290 | 0.507582 | 957 | 0 | 43 | 957 | 43 |
| `adder_4q` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.242418 | 0.242418 | 0.507582 | 0 | 0 | 1000 | 0 | 1000 |
| `adder_4q` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.126594 | 0.241375 | 0.623406 | 9 | 9 | 1000 | 0 | 1000 |
| `adder_4q` | 0.75 | `R2_moderate_tail_6us` | 999 | 0 | 1 | 0.9990 | 999 | 0.010771 | 0.217523 | 0.739229 | 220 | 219 | 999 | 1 | 999 |
| `adder_4q` | 0.75 | `R3_heavy_tail_53us` | 797 | 0 | 203 | 0.7970 | 797 | 0.010771 | 0.197711 | 0.739229 | 1406 | 1203 | 797 | 203 | 797 |
| `adder_4q` | 0.75 | `R4_severe_burst_90us` | 403 | 0 | 597 | 0.4030 | 403 | 0.010771 | 0.318042 | 0.739229 | 2373 | 1776 | 403 | 597 | 403 |
| `adder_4q` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.482418 | 0.482418 | 0.507582 | 0 | 0 | 1000 | 0 | 1000 |
| `adder_4q` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.366594 | 0.481375 | 0.623406 | 9 | 9 | 1000 | 0 | 1000 |
| `adder_4q` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.134947 | 0.456936 | 0.855053 | 220 | 220 | 1000 | 0 | 1000 |
| `adder_4q` | 0.99 | `R3_heavy_tail_53us` | 992 | 0 | 8 | 0.9920 | 992 | 0.019124 | 0.317322 | 0.970876 | 1465 | 1457 | 992 | 8 | 992 |
| `adder_4q` | 0.99 | `R4_severe_burst_90us` | 806 | 0 | 194 | 0.8060 | 806 | 0.019124 | 0.255619 | 0.970876 | 2926 | 2732 | 806 | 194 | 806 |
| `ising_3q` | 0.55 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.193368 | 0.193368 | 0.356632 | 0 | 0 | 1000 | 0 | 1000 |
| `ising_3q` | 0.55 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 1000 | 0.077544 | 0.192325 | 0.472456 | 9 | 9 | 1000 | 0 | 1000 |
| `ising_3q` | 0.55 | `R2_moderate_tail_6us` | 984 | 0 | 16 | 0.9840 | 984 | 0.077544 | 0.174931 | 0.472456 | 219 | 203 | 984 | 16 | 984 |
| `ising_3q` | 0.55 | `R3_heavy_tail_53us` | 565 | 0 | 435 | 0.5650 | 565 | 0.077544 | 0.245061 | 0.472456 | 1203 | 768 | 565 | 435 | 565 |
| `ising_3q` | 0.55 | `R4_severe_burst_90us` | 181 | 0 | 819 | 0.1810 | 181 | 0.077544 | 0.351477 | 0.472456 | 1776 | 957 | 181 | 819 | 181 |
| `ising_3q` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.393368 | 0.393368 | 0.356632 | 0 | 0 | 1000 | 0 | 1000 |
| `ising_3q` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 9 | 0.277544 | 0.392325 | 0.472456 | 9 | 9 | 1000 | 0 | 1000 |
| `ising_3q` | 0.75 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 203 | 0.045898 | 0.367887 | 0.704102 | 220 | 220 | 1000 | 0 | 1000 |
| `ising_3q` | 0.75 | `R3_heavy_tail_53us` | 949 | 0 | 51 | 0.9490 | 717 | 0.045898 | 0.246305 | 0.704102 | 1457 | 1406 | 949 | 51 | 949 |
| `ising_3q` | 0.75 | `R4_severe_burst_90us` | 641 | 0 | 359 | 0.6410 | 598 | 0.045898 | 0.231766 | 0.704102 | 2732 | 2373 | 641 | 359 | 641 |
| `ising_3q` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.633368 | 0.633368 | 0.356632 | 0 | 0 | 1000 | 0 | 1000 |
| `ising_3q` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.517544 | 0.632325 | 0.472456 | 9 | 9 | 1000 | 0 | 1000 |
| `ising_3q` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 1 | 0.285898 | 0.607887 | 0.704102 | 220 | 220 | 1000 | 0 | 1000 |
| `ising_3q` | 0.99 | `R3_heavy_tail_53us` | 997 | 0 | 3 | 0.9970 | 200 | 0.054251 | 0.464596 | 0.935749 | 1468 | 1465 | 997 | 3 | 997 |
| `ising_3q` | 0.99 | `R4_severe_burst_90us` | 923 | 0 | 77 | 0.9230 | 520 | 0.054251 | 0.318254 | 0.935749 | 3003 | 2926 | 923 | 77 | 923 |
| `pbc_five_op` | 0.55 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.426556 | 0.426556 | 0.123444 | 0 | 0 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.55 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.310733 | 0.425514 | 0.239267 | 9 | 9 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.55 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 1 | 0.079086 | 0.401075 | 0.470914 | 220 | 220 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.55 | `R3_heavy_tail_53us` | 949 | 0 | 51 | 0.9490 | 152 | 0.079086 | 0.267602 | 0.470914 | 1457 | 1406 | 949 | 51 | 949 |
| `pbc_five_op` | 0.55 | `R4_severe_burst_90us` | 641 | 0 | 359 | 0.6410 | 238 | 0.079086 | 0.181248 | 0.470914 | 2732 | 2373 | 641 | 359 | 641 |
| `pbc_five_op` | 0.75 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.626556 | 0.626556 | 0.123444 | 0 | 0 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.75 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.510733 | 0.625514 | 0.239267 | 9 | 9 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.75 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.279086 | 0.601075 | 0.470914 | 220 | 220 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.75 | `R3_heavy_tail_53us` | 997 | 0 | 3 | 0.9970 | 5 | 0.047439 | 0.457085 | 0.702561 | 1468 | 1465 | 997 | 3 | 997 |
| `pbc_five_op` | 0.75 | `R4_severe_burst_90us` | 923 | 0 | 77 | 0.9230 | 117 | 0.047439 | 0.293489 | 0.702561 | 3003 | 2926 | 923 | 77 | 923 |
| `pbc_five_op` | 0.99 | `R0_clean_baseline` | 1000 | 0 | 0 | 1.0000 | 0 | 0.866556 | 0.866556 | 0.123444 | 0 | 0 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R1_mild_tail_1us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.750733 | 0.865514 | 0.239267 | 9 | 9 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R2_moderate_tail_6us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.519086 | 0.841075 | 0.470914 | 220 | 220 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R3_heavy_tail_53us` | 1000 | 0 | 0 | 1.0000 | 0 | 0.171616 | 0.696528 | 0.818384 | 1468 | 1468 | 1000 | 0 | 1000 |
| `pbc_five_op` | 0.99 | `R4_severe_burst_90us` | 989 | 0 | 11 | 0.9890 | 11 | 0.055793 | 0.517016 | 0.934207 | 3036 | 3025 | 989 | 11 | 989 |
