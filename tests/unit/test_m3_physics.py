from __future__ import annotations

import ast
import json
import math
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import numpy as np
import pymatching
import pytest
import stim
from jsonschema import Draft202012Validator

from qt_ltc.cli.main import main as cli_main
from qt_ltc.core import ErrorCode, LtcError, canonicalize_mlir, parse_mlir
from qt_ltc.core.model import CleanDecodeRow, ProfileFingerprint
from qt_ltc.physics import (
    SKYTALE_BENCHMARK_ROWS,
    build_clean_patch_spec,
    build_template_circuit,
    emit_memory_z_circuit,
    per_cycle_hazard,
    profile_from_mapping,
    skytale_leave_one_out_check,
    synthesize_template_lut,
    wilson_upper_bound,
)
from qt_ltc.physics.circuits import SI1000NoiseParams, TemplateKind
from qt_ltc.verifier import verify_parsed

REPO_ROOT = Path(__file__).resolve().parents[2]
PHYSICS_DIR = REPO_ROOT / "src" / "qt_ltc" / "physics"
CORE_DIR = REPO_ROOT / "src" / "qt_ltc" / "core"
VERIFIER_DIR = REPO_ROOT / "src" / "qt_ltc" / "verifier"
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
PROFILE_JSON = VALID_DIR / "profile_sc_grid_2d_d9.json"
VALID_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
LUT_SCHEMA = REPO_ROOT / "schemas" / "template_lut.schema.json"


@contextmanager
def _hermetic_temp_dir() -> Iterator[Path]:
    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_m3_") as tmp:
            yield Path(tmp)
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as tmp:
            yield Path(tmp)


def _ast_imported_roots(py_file: Path) -> set[str]:
    tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
                roots.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module is not None:
            roots.add(node.module.split(".")[0])
            roots.add(node.module)
    return roots


def test_import_isolation_between_physics_and_core_verifier() -> None:
    forbidden_in_physics = {
        "llvmlite",
        "qt_ltc.qir",
        "qt_ltc.verifier",
        "qt_ltc.admission",
        "qt_ltc.sim",
    }
    for py_file in PHYSICS_DIR.glob("*.py"):
        imports = _ast_imported_roots(py_file)
        for bad in forbidden_in_physics:
            assert bad not in imports, f"Forbidden import {bad!r} in {py_file.name}"
            assert not any(imp.startswith(f"{bad}.") for imp in imports), (
                f"Forbidden import prefix {bad!r} in {py_file.name}"
            )

    forbidden_in_kernel = {"stim", "pymatching", "numpy", "scipy", "llvmlite", "qt_ltc.physics"}
    for folder in (CORE_DIR, VERIFIER_DIR):
        for py_file in folder.glob("*.py"):
            imports = _ast_imported_roots(py_file)
            for bad in forbidden_in_kernel:
                assert bad not in imports, f"Forbidden import {bad!r} in {py_file}"


def test_d3_bulk_dropout_rewriter_and_distance_floor_guard() -> None:
    circuit = build_template_circuit(3, "bulk_1_data", rounds=3, p_phys=0.001)
    dem = circuit.detector_error_model(decompose_errors=True)
    matching = pymatching.Matching.from_detector_error_model(dem)
    assert matching.num_detectors > 0
    assert len(dem.shortest_graphlike_error()) == 2

    # Verify a noiseless single-qubit data X flip triggers detectors
    clean_spec = build_clean_patch_spec(3)
    noiseless = emit_memory_z_circuit(
        clean_spec,
        rounds=2,
        p_phys=0.0,
        noise_override=SI1000NoiseParams.from_p_phys(0.0),
    )
    injected = stim.Circuit()
    injected.append("X_ERROR", [0], 1.0)
    combined = stim.Circuit()
    first = True
    for inst in noiseless:
        combined.append(inst)
        if first and inst.name == "TICK":
            combined += injected
            first = False
    det_row = combined.compile_detector_sampler(seed=0).sample(shots=1)[0]
    assert int(np.count_nonzero(det_row)) > 0

    # ADR-015 item 6: refuse V2 LUT emission when d_eff=2 < floor 3
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 3
    profile_d3 = profile_from_mapping(raw_prof)
    with pytest.raises(LtcError) as exc_floor:
        synthesize_template_lut(
            profile_d3,
            templates=("clean", "bulk_1_data"),
            rounds=3,
            shots=200,
            seed=1,
        )
    assert exc_floor.value.diagnostic.code == ErrorCode.V2_DEFF_BELOW_FLOOR


@pytest.mark.parametrize("distance", [5, 7, 9])
def test_d5_d7_d9_templates_decompose_and_yield_strictly_degraded_d_eff(distance: int) -> None:
    kinds: tuple[TemplateKind, ...] = ("clean", "bulk_1_data", "edge_1_data", "corner_1_data")
    for kind in kinds:
        circuit = build_template_circuit(distance, kind, rounds=distance, p_phys=0.001)
        dem = circuit.detector_error_model(decompose_errors=True)
        matching = pymatching.Matching.from_detector_error_model(dem)
        assert matching.num_detectors > 0
        d_eff = len(dem.shortest_graphlike_error())
        expected_d = distance if kind == "clean" else distance - 1
        assert d_eff == expected_d, (
            f"{kind} at d={distance}: expected d_eff={expected_d}, got {d_eff}"
        )


def test_synthesized_lut_validates_schema_and_passes_verifier_v2_v3() -> None:
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5
    profile_d5 = profile_from_mapping(raw_prof)
    lut_schema = Draft202012Validator(json.loads(LUT_SCHEMA.read_text(encoding="utf-8")))

    res_lut = synthesize_template_lut(
        profile_d5,
        templates=("bulk_1_data", "clean", "edge_1_data", "corner_1_data"),
        rounds=5,
        shots=500,
        seed=11,
    )
    lut_schema.validate(res_lut.payload)

    assert [e.id for e in res_lut.entries] == [0, 1, 2, 3]
    assert [e.kind for e in res_lut.entries] == [
        "clean",
        "bulk_1_data",
        "edge_1_data",
        "corner_1_data",
    ]
    assert res_lut.payload["template_lut_sym"] == "lut_sc_grid_2d_d5"
    assert res_lut.entries[0].d_eff == 5
    assert all(e.d_eff == 4 for e in res_lut.entries[1:])
    assert all(0.0 < e.p_cyc <= 1.0 for e in res_lut.entries)
    assert all(e.w_cut >= 1 for e in res_lut.entries)

    # P2: explicit @-prefixed sym is normalized to bare symbol matching MlirModule/AdmittedContract
    norm_lut = synthesize_template_lut(
        profile_d5,
        templates=("clean",),
        rounds=5,
        shots=50,
        template_lut_sym="@lut_custom_d5",
    )
    assert norm_lut.payload["template_lut_sym"] == "lut_custom_d5"

    # Plug synthesized LUT into a d=5 MlirModule and verify V2 + V3 cleanly
    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    max_t_dec = max(e.t_dec_ns for e in res_lut.entries)
    req_d_buf = math.ceil(
        (profile_d5.t_io_ns + profile_d5.t_dec0_ns + max_t_dec) / profile_d5.tau_se_ns
    )
    sym_str = res_lut.template_lut_sym
    assert sym_str == res_lut.payload["template_lut_sym"]
    mod_d5 = replace(
        base_mod,
        profile=profile_d5,
        template_lut=res_lut.entries,
        admitted=replace(
            base_mod.admitted,
            admitted_d=5,
            D_buf_cyc=req_d_buf,
            spec_cap_cyc=min(req_d_buf, base_mod.admitted.H_max_cyc),
            template_lut_sym=sym_str,
        ),
        functions=(),
    )
    assert sym_str.lstrip("@") == mod_d5.admitted.template_lut_sym
    res_verify = verify_parsed(mod_d5)
    assert res_verify.passed, f"Unexpected V2/V3 diagnostics: {res_verify.diagnostics}"


def test_high_noise_bulk_dropout_p_cyc_strictly_exceeds_clean_deterministically() -> None:
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5
    raw_prof["p_phys"] = 0.006
    profile = profile_from_mapping(raw_prof)

    run_a = synthesize_template_lut(
        profile,
        templates=("clean", "bulk_1_data"),
        rounds=5,
        shots=5000,
        seed=42,
    )
    run_b = synthesize_template_lut(
        profile,
        templates=("clean", "bulk_1_data"),
        rounds=5,
        shots=5000,
        seed=42,
    )
    assert run_a.payload == run_b.payload
    clean_entry, bulk_entry = run_a.entries
    assert bulk_entry.p_cyc > clean_entry.p_cyc, (
        f"Expected bulk p_cyc ({bulk_entry.p_cyc}) > clean p_cyc ({clean_entry.p_cyc})"
    )


def test_adr015_zero_syndrome_clamp_and_tail_event_branches() -> None:
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5
    raw_prof["p_phys"] = 1e-12
    ultra_clean = profile_from_mapping(raw_prof)

    res_clamp = synthesize_template_lut(
        ultra_clean,
        templates=("clean",),
        rounds=3,
        shots=50,
        seed=0,
    )
    assert res_clamp.entries[0].w_cut == 1
    assert res_clamp.entries[0].p_cyc > 0.0
    assert res_clamp.stats[0].w_cut_clamped is True
    assert res_clamp.stats[0].used_tail_fallback is True
    assert res_clamp.entries[0].d_eps_drop >= res_clamp.entries[0].p_cyc
    assert any("clamped w_cut=1" in w for w in res_clamp.warnings)

    # Trigger >= 100 tail events branch via high alpha_cut and elevated physical noise
    raw_prof["p_phys"] = 0.02
    noisy_prof = profile_from_mapping(raw_prof)
    res_tail = synthesize_template_lut(
        noisy_prof,
        templates=("clean",),
        rounds=4,
        shots=1000,
        alpha_cut=0.25,
        seed=5,
    )
    assert res_tail.stats[0].n_tail >= 100
    assert res_tail.stats[0].used_tail_fallback is False
    assert 0.0 <= res_tail.entries[0].d_eps_drop <= 1.0


def test_skytale_leave_one_distance_out_and_missing_profile_row_cli_io_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = skytale_leave_one_out_check(SKYTALE_BENCHMARK_ROWS)
    assert report.loop_lo_ns == 6886
    assert report.loop_mid_ns == 7816
    assert report.predicted_target_ns == pytest.approx(9676.0, abs=1e-12)
    assert report.measured_target_ns == 11886
    assert report.underprediction_ns == pytest.approx(2210.0, abs=1e-12)
    assert report.underprediction_ratio == pytest.approx(2210.0 / 11886.0, abs=1e-12)
    assert report.underprediction_ratio * 100.0 == pytest.approx(18.59, abs=0.05)

    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    # Delete exact d=9 row from t_dec_table -> must fail with CLI_IO_ERROR (no top-end extrapolation)
    raw_prof["t_dec_table"] = [row for row in raw_prof["t_dec_table"] if row[0] != 9]
    bad_prof: ProfileFingerprint = profile_from_mapping(raw_prof)
    with pytest.raises(LtcError) as exc_missing:
        synthesize_template_lut(bad_prof, templates=("clean",), shots=100)
    assert exc_missing.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with _hermetic_temp_dir() as tmp_dir:
        missing_prof_file = tmp_dir / "no_d9_row.json"
        out_lut = tmp_dir / "out_lut.json"
        missing_prof_file.write_text(json.dumps(raw_prof) + "\n", encoding="utf-8")

        rc_bad = cli_main(
            [
                "synth-lut",
                "--profile",
                str(missing_prof_file),
                "--templates",
                "clean",
                "--shots",
                "100",
                "--out",
                str(out_lut),
                "--json",
            ]
        )
        assert rc_bad == 2
        captured_bad = json.loads(capsys.readouterr().out)
        assert captured_bad["diagnostics"][0]["code"] == "CLI_IO_ERROR"

        # End-to-end CLI success at d=5 -> UTF-8 LF schema-valid JSON + diagnostics
        ok_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
        ok_prof["d"] = 5
        ok_prof_file = tmp_dir / "profile_d5.json"
        ok_prof_file.write_text(json.dumps(ok_prof) + "\n", encoding="utf-8")

        rc_ok = cli_main(
            [
                "synth-lut",
                "--profile",
                str(ok_prof_file),
                "--templates",
                "clean,bulk_1_data",
                "--shots",
                "300",
                "--seed",
                "7",
                "--out",
                str(out_lut),
                "--json",
            ]
        )
        assert rc_ok == 0
        raw_out = out_lut.read_bytes()
        assert b"\r\n" not in raw_out
        lut_obj = json.loads(raw_out.decode("utf-8"))
        validator = Draft202012Validator(json.loads(LUT_SCHEMA.read_text(encoding="utf-8")))
        validator.validate(lut_obj)
        cli_summary = cast(dict[str, Any], json.loads(capsys.readouterr().out))
        assert cli_summary["verdict"] == "PASS"
        assert [s["shots"] for s in cli_summary["stats"]] == [300, 300]
        assert all(isinstance(s["k_fail"], int) for s in cli_summary["stats"])


def test_clean_decode_row_type_reexported() -> None:
    row = CleanDecodeRow(d_clean=3, w_cut_clean=6, t_dec_ns=1672)
    assert row.d_clean == 3


def test_p1_p3_p6_seed_alpha_validation_clean_guard_and_verifier_dup_id(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5
    profile_d5 = profile_from_mapping(raw_prof)

    # P1: Negative seed, overflow seed (>= 2**64), seed + tmpl_id overflow, NaN/inf alpha_cut -> CLI_IO_ERROR
    for bad_seed in (-1, 1 << 64):
        with pytest.raises(LtcError) as exc_s:
            synthesize_template_lut(profile_d5, templates=("clean",), shots=10, seed=bad_seed)
        assert exc_s.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with pytest.raises(LtcError) as exc_ovf:
        synthesize_template_lut(
            profile_d5,
            templates=("clean", "bulk_1_data"),
            shots=10,
            seed=(1 << 64) - 1,
        )
    assert exc_ovf.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    for bad_alpha in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(LtcError) as exc_a:
            synthesize_template_lut(
                profile_d5,
                templates=("clean",),
                shots=10,
                alpha_cut=bad_alpha,
            )
        assert exc_a.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with _hermetic_temp_dir() as tmp_dir:
        prof_file = tmp_dir / "p5.json"
        out_lut = tmp_dir / "out.json"
        prof_file.write_text(json.dumps(raw_prof) + "\n", encoding="utf-8")

        for extra_args in (["--seed", "-1"], ["--seed", str(1 << 64)], ["--alpha-cut", "nan"]):
            rc = cli_main(
                [
                    "synth-lut",
                    "--profile",
                    str(prof_file),
                    "--templates",
                    "clean",
                    "--shots",
                    "10",
                    *extra_args,
                    "--out",
                    str(out_lut),
                    "--json",
                ]
            )
            assert rc == 2
            payload_err = json.loads(capsys.readouterr().out)
            assert payload_err["diagnostics"][0]["code"] == "CLI_IO_ERROR"

    # P3: Clean template whose DEM yields d_eff != profile.d -> V2_INVALID_RESID_TMPL
    import qt_ltc.physics.lut_synth as lut_synth_mod

    def _under_distance_clean(
        distance: int,
        kind: TemplateKind,
        *,
        rounds: int,
        p_phys: float,
        noise_override: SI1000NoiseParams | None = None,
    ) -> stim.Circuit:
        del distance
        return build_template_circuit(
            3,
            kind,
            rounds=rounds,
            p_phys=p_phys,
            noise_override=noise_override,
        )

    monkeypatch.setattr(lut_synth_mod, "build_template_circuit", _under_distance_clean)
    with pytest.raises(LtcError) as exc_clean_d:
        synthesize_template_lut(profile_d5, templates=("clean",), shots=10)
    assert exc_clean_d.value.diagnostic.code == ErrorCode.V2_INVALID_RESID_TMPL

    # P6: Duplicate IDs pass JSON schema structurally (JSON Schema limit) but fail V2 in verifier
    dup_lut_payload: dict[str, Any] = {
        "template_lut_sym": "lut_dup",
        "template_lut": [
            {
                "id": 1,
                "kind": "bulk_1_data",
                "d_eff": 4,
                "w_cut": 10,
                "p_cyc": 1.0e-4,
                "d_eps_drop": 1.0e-3,
                "t_dec_ns": 2602,
            },
            {
                "id": 1,
                "kind": "edge_1_data",
                "d_eff": 4,
                "w_cut": 10,
                "p_cyc": 1.0e-4,
                "d_eps_drop": 1.0e-3,
                "t_dec_ns": 2602,
            },
        ],
    }
    schema_validator = Draft202012Validator(json.loads(LUT_SCHEMA.read_text(encoding="utf-8")))
    schema_validator.validate(dup_lut_payload)

    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    dup_mod = replace(
        base_mod,
        profile=profile_d5,
        template_lut=(base_mod.template_lut[1], base_mod.template_lut[1]),
        functions=(),
    )
    res_dup = verify_parsed(dup_mod)
    assert not res_dup.passed
    assert ErrorCode.V2_DUPLICATE_TEMPLATE_ID in {d.code for d in res_dup.diagnostics}


def test_r1_r2_r4_r5_failfast_symbol_math_errors_and_mlir_roundtrip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import qt_ltc.physics.lut_synth as lut_synth_mod

    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5
    profile_d5 = profile_from_mapping(raw_prof)

    # R4: Synthesized d=5 LUT + bare template_lut_sym survives canonicalize_mlir -> parse_mlir -> verify_parsed
    res_lut = synthesize_template_lut(
        profile_d5,
        templates=("clean", "bulk_1_data"),
        rounds=5,
        shots=200,
        seed=9,
    )
    sym = res_lut.template_lut_sym
    assert sym == "lut_sc_grid_2d_d5"

    base_mod = parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))
    max_t_dec = max(e.t_dec_ns for e in res_lut.entries)
    req_d_buf = math.ceil(
        (profile_d5.t_io_ns + profile_d5.t_dec0_ns + max_t_dec) / profile_d5.tau_se_ns
    )
    mod_d5 = replace(
        base_mod,
        profile=profile_d5,
        template_lut=res_lut.entries,
        template_lut_sym=sym,
        admitted=replace(
            base_mod.admitted,
            admitted_d=5,
            D_buf_cyc=req_d_buf,
            spec_cap_cyc=min(req_d_buf, base_mod.admitted.H_max_cyc),
            template_lut_sym=sym,
        ),
        functions=(),
    )
    canon = canonicalize_mlir(mod_d5)
    assert f'sym_name = "{sym}"' in canon
    assert f"template_lut_sym = @{sym}" in canon
    reparsed = parse_mlir(canon)
    assert reparsed.template_lut_sym == sym
    assert reparsed.admitted.template_lut_sym == sym
    res_roundtrip = verify_parsed(reparsed)
    assert res_roundtrip.passed, f"Unexpected roundtrip diagnostics: {res_roundtrip.diagnostics}"

    # R2: Public math helpers raise structured LtcError(CLI_IO_ERROR), never raw ValueError/ZeroDivisionError
    with pytest.raises(LtcError) as exc_w1:
        wilson_upper_bound(0, 0)
    assert exc_w1.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with pytest.raises(LtcError) as exc_w2:
        wilson_upper_bound(5, 4)
    assert exc_w2.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with pytest.raises(LtcError) as exc_w3:
        wilson_upper_bound(0, 10, z=float("nan"))
    assert exc_w3.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with pytest.raises(LtcError) as exc_p1:
        per_cycle_hazard(0.1, 0)
    assert exc_p1.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    with pytest.raises(LtcError) as exc_p2:
        per_cycle_hazard(1.5, 3)
    assert exc_p2.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    # R1 & R5: Invalid template_lut_sym fails fast before invoking build_template_circuit
    def _must_not_call(*args: Any, **kwargs: Any) -> stim.Circuit:
        raise AssertionError("build_template_circuit must not be called on invalid symbol")

    monkeypatch.setattr(lut_synth_mod, "build_template_circuit", _must_not_call)
    for bad_sym in ("@", "", "bad sym", "9invalid", "bad-dash"):
        with pytest.raises(LtcError) as exc_sym:
            synthesize_template_lut(
                profile_d5,
                templates=("clean",),
                shots=10,
                template_lut_sym=bad_sym,
            )
        assert exc_sym.value.diagnostic.code == ErrorCode.CLI_IO_ERROR


def test_m1_m2_default_machine_sanitization_and_strict_int_math_guards() -> None:
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5

    # M1: Hyphenated or punctuation-only profile.machine sanitizes cleanly for default symbol
    raw_prof["machine"] = "sc-grid-2d"
    prof_hyphen = profile_from_mapping(raw_prof)
    res_hyphen = synthesize_template_lut(
        prof_hyphen,
        templates=("clean",),
        rounds=5,
        shots=50,
        seed=3,
    )
    assert res_hyphen.template_lut_sym == "lut_sc_grid_2d_d5"
    assert res_hyphen.payload["template_lut_sym"] == "lut_sc_grid_2d_d5"

    raw_prof["machine"] = "---"
    prof_punct = profile_from_mapping(raw_prof)
    res_punct = synthesize_template_lut(
        prof_punct,
        templates=("clean",),
        rounds=5,
        shots=50,
        seed=3,
    )
    assert res_punct.template_lut_sym == "lut_machine_d5"

    # Explicit template_lut_sym remains strict even when machine sanitization is active
    with pytest.raises(LtcError) as exc_exp:
        synthesize_template_lut(
            prof_hyphen,
            templates=("clean",),
            shots=10,
            template_lut_sym="bad-dash",
        )
    assert exc_exp.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    # M2: Non-integer floats, NaNs, bools, and strings rejected on n/k/rounds -> CLI_IO_ERROR
    for bad_n in (float("nan"), 10.5, True, "10"):
        with pytest.raises(LtcError) as exc_wn:
            wilson_upper_bound(0, cast(Any, bad_n))
        assert exc_wn.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    for bad_k in (float("nan"), 1.5, False, "1"):
        with pytest.raises(LtcError) as exc_wk:
            wilson_upper_bound(cast(Any, bad_k), 10)
        assert exc_wk.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    for bad_r in (float("nan"), 2.5, True, "2"):
        with pytest.raises(LtcError) as exc_pr:
            per_cycle_hazard(0.5, cast(Any, bad_r))
        assert exc_pr.value.diagnostic.code == ErrorCode.CLI_IO_ERROR


def test_adr016_mod2_per_cycle_hazard_and_per_trigger_d_eps_drop() -> None:
    """Verify ADR-016 mod-2 conversion boundaries and per-trigger d_eps_drop semantics."""
    # Exact mod-2 boundaries: 0.0 -> 0.0, 0.499999 -> mod-2 closed form, 0.5 -> 0.5, 1.0 -> 0.5.
    assert per_cycle_hazard(0.0, 30) == 0.0
    p_near_half = 0.499999
    expected_near_half = 0.5 * (1.0 - math.pow(1.0 - 2.0 * p_near_half, 1.0 / 30.0))
    assert per_cycle_hazard(p_near_half, 30) == pytest.approx(expected_near_half, abs=1e-15)
    assert 0.0 < per_cycle_hazard(p_near_half, 30) < 0.5
    assert per_cycle_hazard(0.5, 30) == 0.5
    assert per_cycle_hazard(1.0, 30) == 0.5

    p_sample = 0.12986
    expected_sample = 0.5 * (1.0 - math.pow(1.0 - 2.0 * p_sample, 1.0 / 30.0))
    assert per_cycle_hazard(p_sample, 30) == pytest.approx(expected_sample, abs=1e-15)

    for bad_p in (-1e-12, 1.0 + 1e-12, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(LtcError) as exc_bad:
            per_cycle_hazard(bad_p, 30)
        assert exc_bad.value.diagnostic.code == ErrorCode.CLI_IO_ERROR

    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5

    # Tail branch (n_tail >= 100): per-trigger wilson_ucb without 1/rounds shrinkage.
    raw_prof["p_phys"] = 0.02
    noisy_prof = profile_from_mapping(raw_prof)
    res_tail = synthesize_template_lut(
        noisy_prof,
        templates=("clean",),
        rounds=10,
        shots=1000,
        alpha_cut=0.25,
        seed=5,
    )
    stat_tail = res_tail.stats[0]
    assert stat_tail.n_tail >= 100
    assert stat_tail.used_tail_fallback is False
    expected_tail_drop = min(0.5, wilson_upper_bound(stat_tail.k_tail_fail, stat_tail.n_tail))
    assert res_tail.entries[0].d_eps_drop == pytest.approx(expected_tail_drop, abs=1e-15)
    assert res_tail.entries[0].d_eps_drop <= 0.5

    # Fallback branch (n_tail < 100): fail-closed per-trigger min(0.5, wilson_ucb(k_raw_fail, shots)).
    raw_prof["p_phys"] = 0.003
    std_prof = profile_from_mapping(raw_prof)
    res_fb = synthesize_template_lut(
        std_prof,
        templates=("clean",),
        rounds=30,
        shots=2000,
        alpha_cut=1e-5,
        seed=0,
    )
    stat_fb = res_fb.stats[0]
    assert stat_fb.n_tail < 100
    assert stat_fb.used_tail_fallback is True
    expected_fb_drop = min(0.5, wilson_upper_bound(stat_fb.k_raw_fail, stat_fb.shots))
    assert res_fb.entries[0].d_eps_drop == pytest.approx(expected_fb_drop, abs=1e-15)
    assert 0.4 < res_fb.entries[0].d_eps_drop <= 0.5


def test_adr016_d_eps_drop_clamps_to_half_when_wilson_exceeds_half() -> None:
    """Explicitly exercise min(0.5, wilson_ucb(...)) clamping when raw Wilson UCB > 0.5."""
    raw_prof = json.loads(PROFILE_JSON.read_text(encoding="utf-8"))
    raw_prof["d"] = 5

    # 1. Fallback branch (used_tail_fallback=True) with high p_phys pushes wilson_ucb > 0.5.
    raw_prof["p_phys"] = 0.015
    fb_prof = profile_from_mapping(raw_prof)
    res_fb = synthesize_template_lut(
        fb_prof,
        templates=("clean",),
        rounds=30,
        shots=400,
        alpha_cut=1e-5,
        seed=0,
    )
    stat_fb = res_fb.stats[0]
    assert stat_fb.n_tail < 100
    assert stat_fb.used_tail_fallback is True
    assert wilson_upper_bound(stat_fb.k_raw_fail, stat_fb.shots) > 0.5
    assert res_fb.entries[0].d_eps_drop == 0.5
    assert 0.0 < res_fb.entries[0].p_cyc <= 0.5

    # 2. Tail branch (used_tail_fallback=False) with n_tail >= 100 and tail failure UCB > 0.5.
    raw_prof["p_phys"] = 0.04
    tail_prof = profile_from_mapping(raw_prof)
    res_tail = synthesize_template_lut(
        tail_prof,
        templates=("clean",),
        rounds=15,
        shots=1000,
        alpha_cut=0.25,
        seed=0,
    )
    stat_tail = res_tail.stats[0]
    assert stat_tail.n_tail >= 100
    assert stat_tail.used_tail_fallback is False
    assert wilson_upper_bound(stat_tail.k_tail_fail, stat_tail.n_tail) > 0.5
    assert res_tail.entries[0].d_eps_drop == 0.5
    assert 0.0 < res_tail.entries[0].p_cyc <= 0.5
