from __future__ import annotations

import ast
import json
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.admission import (
    StallEvaluationResult,
    StallPluginRegistry,
    compute_t_expire_cyc,
    default_stall_registry,
    evaluate_prefill_stall,
    evaluate_stall_model,
    evaluate_timeout_stall,
    run_pass_envelope,
    validate_stall_model,
)
from qt_ltc.cli.main import main as cli_main
from qt_ltc.core import (
    ErrorCode,
    LtcError,
    format_f64_hex,
    parse_f64_literal,
    parse_mlir,
)
from qt_ltc.core.model import MlirBlock, MlirFunc, MlirModule, MlirOp, MlirRegion, StallModel
from qt_ltc.qir.projector import extract_qir_bundle
from qt_ltc.verifier import (
    check_witness_invariants,
    validate_resid_template,
    validate_template_lut,
    verify_artifacts,
    verify_parsed,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_MLIR = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"
VALID_LL = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.ll"
VALID_WITNESS = (
    REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.witness.json"
)
ADMISSION_DIR = REPO_ROOT / "src" / "qt_ltc" / "admission"
FORBIDDEN_M4A_IMPORTS = frozenset({"stim", "pymatching", "numpy", "scipy", "llvmlite"})


def _load_module() -> MlirModule:
    return parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))


def test_m4a_error_codes_registered() -> None:
    assert ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT.value == "ADMIT_PROFILE_CATALOG_CONFLICT"
    assert ErrorCode.V9_TIMEOUT_WMAX_MISSING.value == "V9_TIMEOUT_WMAX_MISSING"
    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    arch_text = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    assert "V9_TIMEOUT_WMAX_MISSING" in arch_text
    assert "W_max_cyc > 0" in spec_text
    assert "(12/35)" in spec_text


def test_validate_template_lut_direct_unit_rules() -> None:
    module = _load_module()
    profile = module.profile
    entries = module.template_lut

    assert validate_template_lut(entries, profile) == ()

    empty_table_profile = replace(profile, t_dec_table=())
    diags_empty_table = validate_template_lut(entries, empty_table_profile)
    assert {d.code for d in diags_empty_table} == {ErrorCode.V2_DEFF_BELOW_FLOOR}

    dup_entry = replace(entries[1], p_cyc=1.0e-12)
    diags_dup = validate_template_lut((*entries, dup_entry, dup_entry), profile)
    dup_codes = [d.code for d in diags_dup]
    assert dup_codes.count(ErrorCode.V2_DUPLICATE_TEMPLATE_ID) == 1

    bad_cases = (
        (replace(entries[1], d_eff=2), ErrorCode.V2_DEFF_BELOW_FLOOR),
        (replace(entries[1], w_cut=0), ErrorCode.V2_INVALID_WCUT),
        (replace(entries[1], w_cut=cast(Any, True)), ErrorCode.V2_INVALID_WCUT),
        (replace(entries[1], p_cyc=0.0), ErrorCode.V2_INVALID_P_CYC),
        (replace(entries[1], p_cyc=-1.0e-9), ErrorCode.V2_INVALID_P_CYC),
        (replace(entries[1], p_cyc=1.5), ErrorCode.V2_INVALID_P_CYC),
        (replace(entries[1], d_eps_drop=-1.0e-5), ErrorCode.V2_INVALID_D_EPS_DROP),
        (replace(entries[1], d_eps_drop=1.5), ErrorCode.V2_INVALID_D_EPS_DROP),
        (replace(entries[1], t_dec_ns=4000), ErrorCode.V2_TDEC_BELOW_BASELINE),
        (replace(entries[1], t_dec_ns=-1), ErrorCode.V2_TDEC_BELOW_BASELINE),
    )
    for bad_entry, expected_code in bad_cases:
        diags = validate_template_lut((entries[0], bad_entry, entries[2]), profile)
        assert expected_code in {d.code for d in diags}, expected_code


def test_validate_resid_template_direct_unit_rules() -> None:
    module = _load_module()
    profile = module.profile
    entries = module.template_lut
    envelope_k1 = module.envelope
    envelope_k0 = replace(envelope_k1, k_resid=0)

    p_cyc_k1, diags_k1 = validate_resid_template(entries, envelope_k1, profile, 1)
    assert diags_k1 == ()
    assert p_cyc_k1 == 3.8e-9

    p_cyc_k0, diags_k0 = validate_resid_template(entries, envelope_k0, profile, 0)
    assert diags_k0 == ()
    assert p_cyc_k0 == 1.2e-9

    p_cyc_bad_k0, diags_bad_k0 = validate_resid_template(entries, envelope_k0, profile, 1)
    assert {d.code for d in diags_bad_k0} == {ErrorCode.V2_INVALID_RESID_TMPL}
    assert p_cyc_bad_k0 == 3.8e-9

    p_cyc_bad_k1, diags_bad_k1 = validate_resid_template(entries, envelope_k1, profile, 0)
    assert {d.code for d in diags_bad_k1} == {ErrorCode.V2_INVALID_RESID_TMPL}
    assert p_cyc_bad_k1 == 1.2e-9

    p_cyc_unknown, diags_unknown = validate_resid_template(entries, envelope_k1, profile, 99)
    assert {d.code for d in diags_unknown} == {ErrorCode.V2_UNKNOWN_RESID_TMPL}
    assert p_cyc_unknown is None

    dup_entry = replace(entries[1], p_cyc=7.6e-9)
    p_cyc_dup, diags_dup = validate_resid_template((*entries, dup_entry), envelope_k1, profile, 1)
    assert diags_dup == ()
    assert p_cyc_dup == 7.6e-9


def test_run_pass_envelope_golden_fixture_passes_with_required_d_buf_14() -> None:
    module = _load_module()
    result = run_pass_envelope(
        module.profile,
        module.envelope,
        module.template_lut,
        resid_tmpl_id=1,
    )
    assert result.passed, result.diagnostics
    assert result.required_d_buf_cyc == 14
    assert result.resid_tmpl_id == 1
    assert result.p_cyc_resid == 3.8e-9


def test_run_pass_envelope_negative_boundaries() -> None:
    module = _load_module()
    profile = module.profile
    envelope = module.envelope
    entries = module.template_lut

    res_missing_resid = run_pass_envelope(profile, envelope, entries)
    assert not res_missing_resid.passed
    assert {d.code for d in res_missing_resid.diagnostics} == {ErrorCode.V2_INVALID_RESID_TMPL}
    assert res_missing_resid.resid_tmpl_id is None
    assert res_missing_resid.p_cyc_resid is None
    assert res_missing_resid.required_d_buf_cyc == 14

    envelope_k0 = replace(envelope, k_resid=0)
    res_k0_explicit_bad = run_pass_envelope(profile, envelope_k0, entries, resid_tmpl_id=1)
    assert not res_k0_explicit_bad.passed
    assert {d.code for d in res_k0_explicit_bad.diagnostics} == {ErrorCode.V2_INVALID_RESID_TMPL}

    res_k0_auto = run_pass_envelope(profile, envelope_k0, entries)
    assert res_k0_auto.passed, res_k0_auto.diagnostics
    assert res_k0_auto.resid_tmpl_id == 0
    assert res_k0_auto.p_cyc_resid == 1.2e-9

    res_dbuf_overflow = run_pass_envelope(
        replace(profile, D_hw_max_cyc=13),
        envelope,
        entries,
        resid_tmpl_id=1,
    )
    assert not res_dbuf_overflow.passed
    assert {d.code for d in res_dbuf_overflow.diagnostics} == {ErrorCode.V3_DBUF_EXCEEDS_HW_MAX}
    assert res_dbuf_overflow.required_d_buf_cyc == 14

    res_dbuf_boundary = run_pass_envelope(
        replace(profile, D_hw_max_cyc=14),
        envelope,
        entries,
        resid_tmpl_id=1,
    )
    assert res_dbuf_boundary.passed, res_dbuf_boundary.diagnostics

    res_bad_k_resid = run_pass_envelope(
        profile,
        replace(envelope, k_resid=4),
        entries,
        resid_tmpl_id=1,
    )
    assert not res_bad_k_resid.passed
    assert ErrorCode.V1_INVALID_K_RESID in {d.code for d in res_bad_k_resid.diagnostics}

    res_empty_classes = run_pass_envelope(
        profile,
        replace(envelope, classes=()),
        entries,
        resid_tmpl_id=1,
    )
    assert not res_empty_classes.passed
    assert {d.code for d in res_empty_classes.diagnostics} == {ErrorCode.V1_EMPTY_FAULT_CLASSES}

    res_bad_tau = run_pass_envelope(
        replace(profile, tau_se_ns=0),
        envelope,
        entries,
        resid_tmpl_id=1,
    )
    assert not res_bad_tau.passed
    assert ErrorCode.V3_DBUF_UNDERPROVISIONED in {d.code for d in res_bad_tau.diagnostics}
    assert res_bad_tau.required_d_buf_cyc is None

    res_huge_tau = run_pass_envelope(
        replace(profile, tau_se_ns=10**400),
        envelope,
        entries,
        resid_tmpl_id=1,
    )
    assert not res_huge_tau.passed
    assert {d.code for d in res_huge_tau.diagnostics} == {ErrorCode.V3_DBUF_UNDERPROVISIONED}
    assert res_huge_tau.required_d_buf_cyc is None


def test_stall_prefill_pass_pool_and_ttl_boundaries() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    prefill = replace(
        module.stall_model,
        mode="prefill",
        plugin_id="builtin.prefill_v1",
    )

    assert validate_stall_model(prefill).passed

    res_pass = evaluate_stall_model(
        prefill,
        k_merges=1,
        required_pool=153,
        admitted_pool=153,
        max_merge_end_cyc=3494,
        policy=policy,
        profile=profile,
    )
    assert res_pass.passed, res_pass.diagnostics
    assert res_pass.mode == "prefill"
    assert res_pass.k_merges == 1
    assert res_pass.wait_hazard_det is None
    assert res_pass.pr_any_timeout is None
    assert res_pass.t_expire_cyc == 3494

    res_direct = evaluate_prefill_stall(
        k_merges=1,
        required_pool=153,
        admitted_pool=153,
        max_merge_end_cyc=3494,
        policy=policy,
        stall_model=prefill,
        tau_se_ns=profile.tau_se_ns,
    )
    assert res_direct.passed, res_direct.diagnostics
    assert res_direct.t_expire_cyc == 3494

    res_pool_fail = evaluate_stall_model(
        prefill,
        k_merges=1,
        required_pool=153,
        admitted_pool=152,
        max_merge_end_cyc=3494,
        policy=policy,
        profile=profile,
    )
    assert not res_pool_fail.passed
    assert {d.code for d in res_pool_fail.diagnostics} == {ErrorCode.V9_PREFILL_POOL_INSUFFICIENT}

    res_ttl_fail = evaluate_stall_model(
        prefill,
        k_merges=1,
        required_pool=153,
        admitted_pool=153,
        max_merge_end_cyc=3495,
        policy=policy,
        profile=profile,
    )
    assert not res_ttl_fail.passed
    assert {d.code for d in res_ttl_fail.diagnostics} == {ErrorCode.V9_PREFILL_TTL_EXCEEDED}


def test_stall_timeout_validation_evaluation_and_verifier_wmax_rule() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    stall = module.stall_model

    validation = validate_stall_model(stall)
    assert validation.passed, validation.diagnostics
    assert validation.mode == "timeout"
    assert validation.plugin_id == "builtin.timeout_v1"

    res_pass = evaluate_stall_model(
        stall,
        k_merges=4,
        required_pool=612,
        admitted_pool=400,
        max_merge_end_cyc=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=policy,
        profile=profile,
    )
    assert res_pass.passed, res_pass.diagnostics
    assert res_pass.mode == "timeout"
    assert res_pass.k_merges == 4
    assert res_pass.wait_hazard_det is not None
    assert abs(res_pass.wait_hazard_det - 6.84e-4) <= 1e-15
    assert res_pass.pr_any_timeout is not None
    assert res_pass.pr_any_timeout <= 0.001
    assert res_pass.t_expire_cyc is None

    missing_gamma = replace(stall, gamma_timeout=None)
    val_missing_gamma = validate_stall_model(missing_gamma)
    assert not val_missing_gamma.passed
    assert {d.code for d in val_missing_gamma.diagnostics} == {ErrorCode.V9_TIMEOUT_GAMMA_MISSING}

    for bad_wmax in (None, 0, -1):
        bad_wmax_stall = replace(stall, W_max_cyc=bad_wmax)
        val_bad_wmax = validate_stall_model(bad_wmax_stall)
        assert not val_bad_wmax.passed
        assert {d.code for d in val_bad_wmax.diagnostics} == {ErrorCode.V9_TIMEOUT_WMAX_MISSING}
        eval_bad_wmax = evaluate_stall_model(
            bad_wmax_stall,
            k_merges=1,
            r_cyc_resid=1.9e-7,
            eps_slack=0.0036,
            admitted_pool=400,
            policy=policy,
            profile=profile,
        )
        assert not eval_bad_wmax.passed
        assert {d.code for d in eval_bad_wmax.diagnostics} == {ErrorCode.V9_TIMEOUT_WMAX_MISSING}

    base_mod = _load_module()
    for bad_wmax in (None, 0):
        bad_mod = replace(
            base_mod,
            stall_model=replace(base_mod.stall_model, W_max_cyc=bad_wmax),
        )
        res_verify = verify_parsed(bad_mod)
        assert not res_verify.passed
        assert ErrorCode.V9_TIMEOUT_WMAX_MISSING in {d.code for d in res_verify.diagnostics}

    tight_hazard_stall = replace(stall, W_max_cyc=5000)
    res_hazard_fail = evaluate_timeout_stall(
        k_merges=4,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        admitted_pool=400,
        policy=policy,
        stall_model=tight_hazard_stall,
        profile=profile,
    )
    assert not res_hazard_fail.passed
    assert {d.code for d in res_hazard_fail.diagnostics} == {
        ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK
    }
    assert res_hazard_fail.wait_hazard_det is not None
    assert abs(res_hazard_fail.wait_hazard_det - 3.8e-3) <= 1e-15

    res_gamma_fail = evaluate_timeout_stall(
        k_merges=4,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        admitted_pool=400,
        policy=policy,
        stall_model=stall,
        pr_any_timeout=0.012,
    )
    assert not res_gamma_fail.passed
    assert {d.code for d in res_gamma_fail.diagnostics} == {
        ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK
    }

    res_pool_estimator_fail = evaluate_timeout_stall(
        k_merges=4,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        admitted_pool=200,
        policy=policy,
        stall_model=stall,
        profile=profile,
    )
    assert not res_pool_estimator_fail.passed
    assert {d.code for d in res_pool_estimator_fail.diagnostics} == {
        ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK
    }
    assert res_pool_estimator_fail.pr_any_timeout is not None
    assert abs(res_pool_estimator_fail.pr_any_timeout - 0.012) <= 1e-15


def test_stall_correlated_plugin_registry_isolation() -> None:
    module = _load_module()
    stall = module.stall_model
    corr = replace(
        stall,
        mode="correlated_queue_plugin",
        gamma_stall=1.0e-3,
        plugin_id="custom.correlated_v1",
    )

    default_registry = default_stall_registry()
    assert "builtin.prefill_v1" in default_registry
    assert "builtin.timeout_v1" in default_registry
    assert "custom.correlated_v1" not in default_registry

    val_default = validate_stall_model(corr)
    assert not val_default.passed
    assert {d.code for d in val_default.diagnostics} == {ErrorCode.UNREGISTERED_STALL_PLUGIN}

    custom_registry = StallPluginRegistry()
    assert len(custom_registry) == 0
    custom_registry.register("custom.correlated_v1", mode="correlated_queue_plugin")
    assert "custom.correlated_v1" in custom_registry
    assert custom_registry.has("custom.correlated_v1")

    val_custom = validate_stall_model(corr, registry=custom_registry)
    assert val_custom.passed, val_custom.diagnostics
    assert not validate_stall_model(corr).passed
    assert "custom.correlated_v1" not in default_stall_registry()
    assert "custom.correlated_v1" not in default_registry.plugin_ids()

    mutated_default = default_stall_registry()
    mutated_default.register("leak.check_v1", mode="prefill")
    assert "leak.check_v1" not in default_stall_registry()

    missing_gamma_stall = replace(corr, gamma_stall=None)
    val_missing_gamma = validate_stall_model(missing_gamma_stall, registry=custom_registry)
    assert not val_missing_gamma.passed
    assert {d.code for d in val_missing_gamma.diagnostics} == {ErrorCode.V9_PLUGIN_GAMMA_MISSING}

    res_handlerless_eval = evaluate_stall_model(corr, registry=custom_registry)
    assert not res_handlerless_eval.passed
    assert {d.code for d in res_handlerless_eval.diagnostics} == {
        ErrorCode.UNREGISTERED_STALL_PLUGIN
    }

    def _custom_handler(stall_model: StallModel) -> StallEvaluationResult:
        return StallEvaluationResult(
            mode=stall_model.mode,
            k_merges=3,
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=None,
            diagnostics=(),
        )

    handler_registry = StallPluginRegistry()
    handler_registry.register(
        "custom.correlated_v1",
        _custom_handler,
        mode="correlated_queue_plugin",
    )
    res_custom_eval = evaluate_stall_model(corr, k_merges=7, registry=handler_registry)
    assert res_custom_eval.passed, res_custom_eval.diagnostics
    assert res_custom_eval.mode == "correlated_queue_plugin"
    assert res_custom_eval.k_merges == 3


def test_stall_plugin_mode_compatibility_rejects_cross_mode_ids() -> None:
    module = _load_module()
    stall = module.stall_model

    prefill_with_timeout_plugin = replace(
        stall,
        mode="prefill",
        plugin_id="builtin.timeout_v1",
    )
    val_prefill = validate_stall_model(prefill_with_timeout_plugin)
    assert not val_prefill.passed
    assert {d.code for d in val_prefill.diagnostics} == {ErrorCode.UNREGISTERED_STALL_PLUGIN}
    eval_prefill = evaluate_stall_model(prefill_with_timeout_plugin)
    assert not eval_prefill.passed
    assert {d.code for d in eval_prefill.diagnostics} == {ErrorCode.UNREGISTERED_STALL_PLUGIN}

    timeout_with_prefill_plugin = replace(
        stall,
        mode="timeout",
        plugin_id="builtin.prefill_v1",
    )
    val_timeout = validate_stall_model(timeout_with_prefill_plugin)
    assert not val_timeout.passed
    assert {d.code for d in val_timeout.diagnostics} == {ErrorCode.UNREGISTERED_STALL_PLUGIN}

    custom = StallPluginRegistry()
    custom.register("custom.correlated_only", mode="correlated_queue_plugin")
    assert not validate_stall_model(
        replace(stall, mode="timeout", plugin_id="custom.correlated_only"),
        registry=custom,
    ).passed


def test_stall_evaluators_fail_closed_on_missing_context() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    stall = module.stall_model
    prefill = replace(
        stall,
        mode="prefill",
        plugin_id="builtin.prefill_v1",
    )

    res_missing_hazard_ctx = evaluate_stall_model(
        stall,
        k_merges=4,
        admitted_pool=400,
        policy=policy,
        profile=profile,
    )
    assert not res_missing_hazard_ctx.passed
    assert res_missing_hazard_ctx.wait_hazard_det is None
    assert {d.code for d in res_missing_hazard_ctx.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_MISSING
    }
    assert {d.location for d in res_missing_hazard_ctx.diagnostics} == {
        "r_cyc_resid",
        "eps_slack",
    }

    res_missing_policy = evaluate_stall_model(
        stall,
        k_merges=4,
        admitted_pool=400,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=None,
        profile=profile,
    )
    assert not res_missing_policy.passed
    assert res_missing_policy.pr_any_timeout is None
    assert res_missing_policy.diagnostics

    res_timeout_defaults = evaluate_timeout_stall()
    assert not res_timeout_defaults.passed
    assert res_timeout_defaults.diagnostics

    res_prefill_defaults = evaluate_prefill_stall()
    assert not res_prefill_defaults.passed
    assert res_prefill_defaults.diagnostics

    zero_watermark_policy = replace(policy, watermark_pairs=0)
    res_zero_watermark = evaluate_timeout_stall(
        k_merges=4,
        admitted_pool=400,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=zero_watermark_policy,
        stall_model=stall,
        profile=profile,
    )
    assert not res_zero_watermark.passed
    assert res_zero_watermark.pr_any_timeout is None

    res_zero_pool = evaluate_timeout_stall(
        k_merges=4,
        admitted_pool=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=policy,
        stall_model=stall,
        profile=profile,
    )
    assert not res_zero_pool.passed
    assert res_zero_pool.pr_any_timeout is None

    res_bad_prefill_policy = evaluate_prefill_stall(
        k_merges=1,
        required_pool=153,
        admitted_pool=153,
        max_merge_end_cyc=3495,
        policy=replace(policy, f_discard=0.25),
        stall_model=prefill,
        profile=profile,
    )
    assert not res_bad_prefill_policy.passed
    assert {d.code for d in res_bad_prefill_policy.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_INVALID
    }


def test_stall_timeout_pr_any_timeout_matches_golden_d9_candidates() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    stall = module.stall_model

    for admitted_pool, expected_pr, expected_passed in (
        (200, 0.012, False),
        (400, 0.00042, True),
    ):
        result = evaluate_timeout_stall(
            k_merges=4,
            required_pool=612,
            admitted_pool=admitted_pool,
            max_merge_end_cyc=0,
            r_cyc_resid=1.9e-7,
            eps_slack=0.0036,
            policy=policy,
            stall_model=stall,
            profile=profile,
        )
        assert result.pr_any_timeout is not None
        assert abs(result.pr_any_timeout - expected_pr) <= 1e-15
        assert result.passed is expected_passed, result.diagnostics

    profile_d11 = replace(profile, d=11)
    res_d11_pass = evaluate_timeout_stall(
        k_merges=4,
        required_pool=924,
        admitted_pool=600,
        max_merge_end_cyc=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=policy,
        stall_model=stall,
        profile=profile_d11,
    )
    assert res_d11_pass.pr_any_timeout is not None
    assert abs(res_d11_pass.pr_any_timeout - 0.00040852326563812444) <= 1e-15
    assert res_d11_pass.pr_any_timeout <= 0.001
    assert res_d11_pass.passed

    res_d11_reject = evaluate_timeout_stall(
        k_merges=4,
        required_pool=924,
        admitted_pool=300,
        max_merge_end_cyc=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=policy,
        stall_model=stall,
        profile=profile_d11,
    )
    assert res_d11_reject.pr_any_timeout is not None
    assert res_d11_reject.pr_any_timeout > 0.001
    assert not res_d11_reject.passed


def test_m4a_f1_invalid_ttl_inputs_are_structured_diagnostics_not_raw_exceptions(
    capsys: pytest.CaptureFixture[str],
) -> None:
    base_text = VALID_MLIR.read_text(encoding="utf-8")
    prefill_text = base_text.replace('mode = "timeout"', 'mode = "prefill"', 1)

    tau0_text = prefill_text.replace("tau_se_ns = 1000 : i64", "tau_se_ns = 0 : i64", 1)
    res_tau0 = verify_artifacts(tau0_text)
    assert not res_tau0.passed
    assert ErrorCode.V3_DBUF_UNDERPROVISIONED in {d.code for d in res_tau0.diagnostics}

    fd_text = prefill_text.replace(
        "f_discard = 0.850 : f64",
        "f_discard = 0.250 : f64",
        1,
    )
    res_fd = verify_artifacts(fd_text)
    assert not res_fd.passed
    assert ErrorCode.V9_PREFILL_TTL_EXCEEDED in {d.code for d in res_fd.diagnostics}

    def _run_cli(tmp: Path) -> None:
        cli_file = tmp / "bad_ttl.mlir"
        cli_file.write_text(fd_text, encoding="utf-8")
        rc = cli_main(["verify", "--ir", str(cli_file), "--json"])
        assert rc == 1
        cli_payload = json.loads(capsys.readouterr().out)
        assert any(
            item["code"] == ErrorCode.V9_PREFILL_TTL_EXCEEDED.value
            for item in cli_payload["diagnostics"]
        )

    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_m4a_") as tmp:
            _run_cli(Path(tmp))
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as tmp:
            _run_cli(Path(tmp))

    base_mod = _load_module()
    prefill_mod = replace(
        base_mod,
        stall_model=replace(
            base_mod.stall_model,
            mode="prefill",
            plugin_id="builtin.prefill_v1",
        ),
    )
    for bad_policy in (
        replace(base_mod.policy, f0_nominal=float("nan")),
        replace(base_mod.policy, f_discard=float("nan")),
        replace(base_mod.policy, tau_coh_us=float("inf")),
        replace(base_mod.policy, tau_coh_us=float("nan")),
        replace(base_mod.policy, tau_coh_us=0.0),
        replace(base_mod.policy, f0_nominal=0.25),
    ):
        res = verify_parsed(replace(prefill_mod, policy=bad_policy))
        assert not res.passed
        assert ErrorCode.V9_PREFILL_TTL_EXCEEDED in {d.code for d in res.diagnostics}

    assert compute_t_expire_cyc(replace(base_mod.policy, tau_coh_us=float("nan")), 1000) is None
    assert compute_t_expire_cyc(base_mod.policy, 0) is None


def test_admission_m4a_modules_have_no_forbidden_imports() -> None:
    for filename in ("pipeline.py", "pass_envelope.py", "stall_models.py"):
        path = ADMISSION_DIR / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_M4A_IMPORTS, f"{filename} imports {top}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                assert top not in FORBIDDEN_M4A_IMPORTS, f"{filename} imports {top}"


def test_m4a_r1_timeout_estimator_requires_valid_explicit_context() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    stall = module.stall_model

    missing_profile = evaluate_timeout_stall(
        k_merges=4,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        admitted_pool=400,
        policy=policy,
        stall_model=stall,
    )
    assert not missing_profile.passed
    assert missing_profile.pr_any_timeout is None
    assert {d.code for d in missing_profile.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in missing_profile.diagnostics} == {"profile"}

    missing_policy = evaluate_timeout_stall(
        k_merges=4,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        admitted_pool=400,
        profile=profile,
        stall_model=stall,
    )
    assert not missing_policy.passed
    assert missing_policy.pr_any_timeout is None
    assert {d.code for d in missing_policy.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in missing_policy.diagnostics} == {"policy"}

    for bad_d in (0, -1, True, 9.0, "9", 10**400):
        res_bad_d = evaluate_timeout_stall(
            k_merges=4,
            r_cyc_resid=1.9e-7,
            eps_slack=0.0036,
            admitted_pool=400,
            policy=policy,
            profile=replace(profile, d=cast(Any, bad_d)),
            stall_model=stall,
        )
        assert not res_bad_d.passed
        assert res_bad_d.pr_any_timeout is None
        assert {d.code for d in res_bad_d.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_bad_d.diagnostics} == {"profile.d"}

    for bad_watermark in (0, -1, True, 200.0, "200", 10**400):
        res_bad_wm = evaluate_timeout_stall(
            k_merges=4,
            r_cyc_resid=1.9e-7,
            eps_slack=0.0036,
            admitted_pool=400,
            policy=replace(policy, watermark_pairs=cast(Any, bad_watermark)),
            profile=profile,
            stall_model=stall,
        )
        assert not res_bad_wm.passed
        assert res_bad_wm.pr_any_timeout is None
        assert {d.code for d in res_bad_wm.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_bad_wm.diagnostics} == {"policy.watermark_pairs"}

    for bad_pool in (0, -1, True, 400.0, "400", 10**400):
        res_bad_pool = evaluate_timeout_stall(
            k_merges=4,
            r_cyc_resid=1.9e-7,
            eps_slack=0.0036,
            admitted_pool=cast(Any, bad_pool),
            policy=policy,
            profile=profile,
            stall_model=stall,
        )
        assert not res_bad_pool.passed
        assert res_bad_pool.pr_any_timeout is None
        assert {d.code for d in res_bad_pool.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_bad_pool.diagnostics} == {"admitted_pool"}

    res_d11 = evaluate_timeout_stall(
        k_merges=4,
        required_pool=924,
        admitted_pool=600,
        max_merge_end_cyc=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=policy,
        profile=replace(profile, d=11),
        stall_model=stall,
    )
    assert res_d11.passed, res_d11.diagnostics
    assert res_d11.pr_any_timeout is not None
    assert abs(res_d11.pr_any_timeout - 0.00040852326563812444) <= 1e-15

    res_d9_same_pool = evaluate_timeout_stall(
        k_merges=4,
        required_pool=612,
        admitted_pool=600,
        max_merge_end_cyc=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=policy,
        profile=profile,
        stall_model=stall,
    )
    assert res_d9_same_pool.passed, res_d9_same_pool.diagnostics
    assert res_d9_same_pool.pr_any_timeout is not None
    assert abs(res_d9_same_pool.pr_any_timeout - 1.47e-5) <= 1e-15
    assert res_d11.pr_any_timeout != res_d9_same_pool.pr_any_timeout


def test_m4a_r2_stall_numeric_domains_fail_closed() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    stall = module.stall_model

    def eval_timeout(**overrides: Any) -> StallEvaluationResult:
        kwargs: dict[str, Any] = {
            "k_merges": 4,
            "r_cyc_resid": 1.9e-7,
            "eps_slack": 0.0036,
            "admitted_pool": 400,
            "policy": policy,
            "profile": profile,
            "stall_model": stall,
        }
        kwargs.update(overrides)
        return evaluate_timeout_stall(**kwargs)

    for bad_r in (float("nan"), float("inf"), -1.0e-9, True, "1.9e-7", 10**400):
        res_r = eval_timeout(r_cyc_resid=bad_r)
        assert not res_r.passed
        assert res_r.wait_hazard_det is None
        assert {d.code for d in res_r.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_r.diagnostics} == {"r_cyc_resid"}

    for bad_slack in (float("nan"), float("inf"), -1.0, True, "0.0036", 10**400):
        res_slack = eval_timeout(eps_slack=bad_slack)
        assert not res_slack.passed
        assert res_slack.wait_hazard_det is None
        assert {d.code for d in res_slack.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_slack.diagnostics} == {"eps_slack"}

    for bad_k in (-1, True, 4.0, "4"):
        res_k = eval_timeout(k_merges=bad_k)
        assert not res_k.passed
        assert {d.code for d in res_k.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_k.diagnostics} == {"k_merges"}

    res_k_huge = eval_timeout(k_merges=10**400)
    assert not res_k_huge.passed
    assert {d.code for d in res_k_huge.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_k_huge.diagnostics} == {"k_merges"}

    for bad_pr in (float("nan"), float("inf"), -0.1, 1.5, True, "0.1", 10**400):
        res_pr = eval_timeout(pr_any_timeout=bad_pr)
        assert not res_pr.passed
        assert res_pr.pr_any_timeout is None
        assert {d.code for d in res_pr.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_pr.diagnostics} == {"pr_any_timeout"}

    res_pr_zero = eval_timeout(pr_any_timeout=0.0)
    assert res_pr_zero.passed, res_pr_zero.diagnostics
    assert res_pr_zero.pr_any_timeout == 0.0

    res_pr_one = eval_timeout(pr_any_timeout=1.0)
    assert not res_pr_one.passed
    assert res_pr_one.pr_any_timeout == 1.0
    assert {d.code for d in res_pr_one.diagnostics} == {ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK}

    for bad_gamma in (float("nan"), float("inf"), 0.0, -1.0, True, "1e-3", 10**400):
        bad_stall = replace(stall, gamma_timeout=cast(Any, bad_gamma))
        val_gamma = validate_stall_model(bad_stall)
        assert not val_gamma.passed
        assert {d.code for d in val_gamma.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in val_gamma.diagnostics} == {"stall_model.gamma_timeout"}
        eval_gamma = eval_timeout(stall_model=bad_stall)
        assert not eval_gamma.passed
        assert {d.code for d in eval_gamma.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in eval_gamma.diagnostics} == {"stall_model.gamma_timeout"}
        verify_gamma = verify_parsed(replace(module, stall_model=bad_stall))
        assert not verify_gamma.passed
        assert {d.code for d in verify_gamma.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}

    corr_registry = StallPluginRegistry()
    corr_registry.register("custom.correlated_r2", mode="correlated_queue_plugin")
    for bad_gamma_stall in (float("nan"), float("inf"), 0.0, -1.0, True, "1e-3", 10**400):
        corr_stall = replace(
            stall,
            mode="correlated_queue_plugin",
            gamma_stall=cast(Any, bad_gamma_stall),
            plugin_id="custom.correlated_r2",
        )
        val_corr = validate_stall_model(corr_stall, registry=corr_registry)
        assert not val_corr.passed
        assert {d.code for d in val_corr.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in val_corr.diagnostics} == {"stall_model.gamma_stall"}
        eval_corr = evaluate_stall_model(corr_stall, registry=corr_registry)
        assert not eval_corr.passed
        assert {d.code for d in eval_corr.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in eval_corr.diagnostics} == {"stall_model.gamma_stall"}
        verify_corr = verify_parsed(replace(module, stall_model=corr_stall))
        assert not verify_corr.passed
        assert {d.code for d in verify_corr.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}

    for bad_wmax in (None, 0, -1):
        missing_wmax = replace(stall, W_max_cyc=bad_wmax)
        assert {d.code for d in validate_stall_model(missing_wmax).diagnostics} == {
            ErrorCode.V9_TIMEOUT_WMAX_MISSING
        }
        assert {d.code for d in eval_timeout(stall_model=missing_wmax).diagnostics} == {
            ErrorCode.V9_TIMEOUT_WMAX_MISSING
        }
        res_verify_wmax = verify_parsed(replace(module, stall_model=missing_wmax))
        assert not res_verify_wmax.passed
        assert {d.code for d in res_verify_wmax.diagnostics} == {ErrorCode.V9_TIMEOUT_WMAX_MISSING}

    for invalid_wmax in (True, 900.0, "900", 10**400):
        bad_wmax_stall = replace(stall, W_max_cyc=cast(Any, invalid_wmax))
        val_invalid_wmax = validate_stall_model(bad_wmax_stall)
        assert not val_invalid_wmax.passed
        assert {d.code for d in val_invalid_wmax.diagnostics} == {
            ErrorCode.V9_STALL_CONTEXT_INVALID
        }
        assert {d.location for d in val_invalid_wmax.diagnostics} == {"stall_model.W_max_cyc"}
        eval_invalid_wmax = eval_timeout(stall_model=bad_wmax_stall)
        assert not eval_invalid_wmax.passed
        assert {d.code for d in eval_invalid_wmax.diagnostics} == {
            ErrorCode.V9_STALL_CONTEXT_INVALID
        }
        assert {d.location for d in eval_invalid_wmax.diagnostics} == {"stall_model.W_max_cyc"}
        verify_invalid_wmax = verify_parsed(replace(module, stall_model=bad_wmax_stall))
        assert not verify_invalid_wmax.passed
        assert {d.code for d in verify_invalid_wmax.diagnostics} == {
            ErrorCode.V9_STALL_CONTEXT_INVALID
        }


def test_m4a_r2_parsers_reject_non_finite_and_boolean_float_attrs() -> None:
    mlir_text = VALID_MLIR.read_text(encoding="utf-8")
    ll_text = VALID_LL.read_text(encoding="utf-8")
    huge_int = "9" * 400

    for literal in ("nan", "inf", "-inf", "1.0e400", "0x7ff8000000000000"):
        mutated_mlir = mlir_text.replace(
            "gamma_timeout = 1.0e-3 : f64",
            f"gamma_timeout = {literal} : f64",
            1,
        )
        assert mutated_mlir != mlir_text
        with pytest.raises(LtcError) as exc_info:
            parse_mlir(mutated_mlir)
        assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    for old, new in (
        ("gamma_timeout = 1.0e-3 : f64", "gamma_timeout = true"),
        ("eps_slack = 3.60e-3 : f64", "eps_slack = true"),
        ("gamma_timeout = 1.0e-3 : f64", f"gamma_timeout = {huge_int} : f64"),
        ("eps_slack = 3.60e-3 : f64", f"eps_slack = {huge_int} : f64"),
    ):
        mutated_mlir = mlir_text.replace(old, new, 1)
        assert mutated_mlir != mlir_text
        with pytest.raises(LtcError) as exc_info:
            parse_mlir(mutated_mlir)
        assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    with pytest.raises(LtcError) as exc_huge_format:
        format_f64_hex(cast(Any, 10**400))
    assert exc_huge_format.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX
    with pytest.raises(LtcError) as exc_over_parse:
        parse_f64_literal("1.0e400")
    assert exc_over_parse.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    for literal in ("nan", "inf", "-inf", "1.0e400", "0x7ff8000000000000"):
        mutated_ll = ll_text.replace(
            "!12 = !{double 7.529000e-05}",
            f"!12 = !{{double {literal}}}",
            1,
        )
        assert mutated_ll != ll_text
        with pytest.raises(LtcError) as exc_ll:
            extract_qir_bundle(mutated_ll)
        assert exc_ll.value.diagnostic.code == ErrorCode.PARSE_LLVM_SYNTAX
        res_ll = verify_artifacts(mlir_text, qir_text=mutated_ll)
        assert not res_ll.passed
        assert {d.code for d in res_ll.diagnostics} == {ErrorCode.PARSE_LLVM_SYNTAX}


def test_m4a_r2_module_fields_and_witness_reject_malformed_values() -> None:
    module = _load_module()
    mlir_text = VALID_MLIR.read_text(encoding="utf-8")
    valid_witness_text = VALID_WITNESS.read_text(encoding="utf-8")

    for bad_eps_wc in (float("nan"), True, 10**400):
        mod = replace(module, admitted=replace(module.admitted, eps_wc=cast(Any, bad_eps_wc)))
        res = verify_parsed(mod)
        assert not res.passed
        assert {d.code for d in res.diagnostics} == {ErrorCode.V5_BUDGET_NOT_CONSERVED}

    for bad_eps_max in (float("nan"), True, 10**400):
        mod = replace(module, budget=replace(module.budget, eps_max=cast(Any, bad_eps_max)))
        res = verify_parsed(mod)
        assert not res.passed
        assert {d.code for d in res.diagnostics} == {ErrorCode.V5_BUDGET_NOT_CONSERVED}

    for bad_slack in (float("inf"), True, 10**400):
        mod = replace(module, admitted=replace(module.admitted, eps_slack=cast(Any, bad_slack)))
        res = verify_parsed(mod)
        assert not res.passed
        assert ErrorCode.V5_BUDGET_NOT_CONSERVED in {d.code for d in res.diagnostics}
        assert ErrorCode.V9_STALL_CONTEXT_INVALID in {d.code for d in res.diagnostics}

    res_neg_slack = verify_parsed(
        replace(module, admitted=replace(module.admitted, eps_slack=-1.0e-4))
    )
    assert not res_neg_slack.passed
    assert ErrorCode.V5_NEGATIVE_SLACK in {d.code for d in res_neg_slack.diagnostics}

    def mutate_template(index: int, **changes: Any) -> MlirModule:
        entries = tuple(
            replace(entry, **changes) if idx == index else entry
            for idx, entry in enumerate(module.template_lut)
        )
        return replace(module, template_lut=entries)

    for bad_p_cyc in (float("nan"), True):
        res_pcyc = verify_parsed(mutate_template(1, p_cyc=bad_p_cyc))
        assert not res_pcyc.passed
        assert {d.code for d in res_pcyc.diagnostics} == {ErrorCode.V2_INVALID_P_CYC}
    for bad_drop in (float("nan"), True):
        res_drop = verify_parsed(mutate_template(1, d_eps_drop=bad_drop))
        assert not res_drop.passed
        assert {d.code for d in res_drop.diagnostics} == {ErrorCode.V2_INVALID_D_EPS_DROP}

    res_wcut_bool = verify_parsed(mutate_template(1, w_cut=True))
    assert not res_wcut_bool.passed
    assert {d.code for d in res_wcut_bool.diagnostics} == {ErrorCode.V2_INVALID_WCUT}

    for token in ("NaN", "Infinity", "-Infinity", "1e400"):
        bad_witness = valid_witness_text.replace("0.00040852326563812444", token, 1)
        assert bad_witness != valid_witness_text
        res_tok = verify_artifacts(mlir_text, witness_text=bad_witness)
        assert not res_tok.passed
        assert {d.code for d in res_tok.diagnostics} == {ErrorCode.SCHEMA_VALIDATION_FAILED}

    huge_witness_text = valid_witness_text.replace("0.0064", "1e400", 1)
    res_huge = verify_artifacts(mlir_text, witness_text=huge_witness_text)
    assert not res_huge.passed
    assert {d.code for d in res_huge.diagnostics} == {ErrorCode.JCS_UNSAFE_INTEGER}

    for bad_value, expected_code in (
        (True, ErrorCode.SCHEMA_VALIDATION_FAILED),
        ("0.0064", ErrorCode.SCHEMA_VALIDATION_FAILED),
        (float("nan"), ErrorCode.JCS_UNSAFE_INTEGER),
        (float("inf"), ErrorCode.JCS_UNSAFE_INTEGER),
        (10**400, ErrorCode.JCS_UNSAFE_INTEGER),
    ):
        witness = json.loads(valid_witness_text)
        witness["selected"]["arithmetic"]["eps_wc"] = bad_value
        res_wit = verify_parsed(module, witness=cast(Any, witness))
        assert not res_wit.passed
        assert {d.code for d in res_wit.diagnostics} == {expected_code}

    for bad_scalar in (True, "0.0064"):
        witness = json.loads(valid_witness_text)
        witness["selected"]["arithmetic"]["eps_wc"] = bad_scalar
        outcome = check_witness_invariants(module, cast(Any, witness))
        assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in outcome.diagnostics}

    witness_r_bool = json.loads(valid_witness_text)
    witness_r_bool["selected"]["stall_verdict"]["r_cyc_resid_wc"] = True
    outcome_r = check_witness_invariants(module, cast(Any, witness_r_bool))
    assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in outcome_r.diagnostics}

    witness_pr_nan = json.loads(valid_witness_text)
    witness_pr_nan["selected"]["stall_verdict"]["pr_any_timeout"] = float("nan")
    with pytest.raises(LtcError) as exc_wit:
        check_witness_invariants(module, cast(Any, witness_pr_nan))
    assert exc_wit.value.diagnostic.code == ErrorCode.JCS_UNSAFE_INTEGER
    res_pr_nan = verify_parsed(module, witness=cast(Any, witness_pr_nan))
    assert not res_pr_nan.passed
    assert {d.code for d in res_pr_nan.diagnostics} == {ErrorCode.JCS_UNSAFE_INTEGER}


def test_m4a_r2_huge_latency_and_suffix_metadata_fail_closed() -> None:
    module = _load_module()
    mlir_text = VALID_MLIR.read_text(encoding="utf-8")
    ll_text = VALID_LL.read_text(encoding="utf-8")
    huge_latency = "9" * 400

    for old, new in (
        (
            "latency_cyc = 9 : i32, error_cost = 1.4e-6 : f64",
            f"latency_cyc = {huge_latency} : i32, error_cost = 1.4e-6 : f64",
        ),
        ("latency_cyc = 27 : i32", f"latency_cyc = {huge_latency} : i32"),
    ):
        mutated_mlir = mlir_text.replace(old, new, 1)
        assert mutated_mlir != mlir_text
        res_lat = verify_artifacts(mutated_mlir)
        assert not res_lat.passed
        assert {d.code for d in res_lat.diagnostics} == {ErrorCode.V6_SUFFIX_NON_MONOTONE}

    fn = module.functions[0]
    block = fn.body.blocks[0]

    def mutate_op_attr(index: int, key: str, value: object) -> MlirModule:
        ops = list(block.ops)
        old_op = ops[index]
        new_attrs = tuple(
            (attr_key, cast(Any, value) if attr_key == key else attr_val)
            for attr_key, attr_val in old_op.attrs
        )
        ops[index] = replace(old_op, attrs=new_attrs)
        new_block = replace(block, ops=tuple(ops))
        new_body = replace(fn.body, blocks=(new_block, *fn.body.blocks[1:]))
        new_fn = replace(fn, body=new_body)
        return replace(module, functions=(new_fn, *module.functions[1:]))

    res_prog_lat = verify_parsed(mutate_op_attr(0, "latency_cyc", 10**400))
    assert not res_prog_lat.passed
    assert {d.code for d in res_prog_lat.diagnostics} == {ErrorCode.V6_SUFFIX_NON_MONOTONE}

    res_prog_err = verify_parsed(mutate_op_attr(0, "error_cost", 10**400))
    assert not res_prog_err.passed
    assert {d.code for d in res_prog_err.diagnostics} == {ErrorCode.PARSE_MLIR_SYNTAX}

    res_prog_suffix = verify_parsed(mutate_op_attr(0, "eps_suffix", 10**400))
    assert not res_prog_suffix.passed
    assert {d.code for d in res_prog_suffix.diagnostics} == {
        ErrorCode.PARSE_MLIR_SYNTAX,
        ErrorCode.V6_SCHEDULE_UNVERIFIED,
    }

    huge_meta_ll = ll_text.replace(
        "!12 = !{double 7.529000e-05}",
        f"!12 = !{{i64 {huge_latency}}}",
        1,
    )
    assert huge_meta_ll != ll_text
    with pytest.raises(LtcError) as exc_meta:
        extract_qir_bundle(huge_meta_ll)
    assert exc_meta.value.diagnostic.code == ErrorCode.QIR_MISSING_METADATA
    res_meta = verify_artifacts(mlir_text, qir_text=huge_meta_ll)
    assert not res_meta.passed
    assert {d.code for d in res_meta.diagnostics} == {ErrorCode.QIR_MISSING_METADATA}


def test_m4a_r3_prefill_context_validation_and_ttl_helpers() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    prefill = replace(
        module.stall_model,
        mode="prefill",
        plugin_id="builtin.prefill_v1",
    )

    res_defaults = evaluate_prefill_stall()
    assert not res_defaults.passed
    assert res_defaults.mode == "prefill"
    assert res_defaults.t_expire_cyc is None
    assert {d.code for d in res_defaults.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_defaults.diagnostics} == {
        "admitted_pool",
        "k_merges",
        "max_merge_end_cyc",
        "policy",
        "required_pool",
        "stall_model",
    }

    def eval_prefill(**overrides: Any) -> StallEvaluationResult:
        kwargs: dict[str, Any] = {
            "k_merges": 1,
            "required_pool": 153,
            "admitted_pool": 153,
            "max_merge_end_cyc": 3494,
            "policy": policy,
            "profile": profile,
            "stall_model": prefill,
        }
        kwargs.update(overrides)
        return evaluate_prefill_stall(**kwargs)

    res_valid = eval_prefill()
    assert res_valid.passed, res_valid.diagnostics
    assert res_valid.t_expire_cyc == 3494

    res_no_policy = eval_prefill(policy=None)
    assert not res_no_policy.passed
    assert res_no_policy.t_expire_cyc is None
    assert {d.code for d in res_no_policy.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_no_policy.diagnostics} == {"policy"}

    res_no_profile_tau = eval_prefill(profile=None)
    assert not res_no_profile_tau.passed
    assert res_no_profile_tau.t_expire_cyc is None
    assert {d.code for d in res_no_profile_tau.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_no_profile_tau.diagnostics} == {"tau_se_ns"}

    res_no_stall = eval_prefill(stall_model=None)
    assert not res_no_stall.passed
    assert res_no_stall.t_expire_cyc == 3494
    assert {d.code for d in res_no_stall.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_no_stall.diagnostics} == {"stall_model"}

    res_bad_stall_type = eval_prefill(stall_model="not-a-stall")
    assert not res_bad_stall_type.passed
    assert {d.code for d in res_bad_stall_type.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_bad_stall_type.diagnostics} == {"stall_model"}

    res_bad_stall_mode = eval_prefill(stall_model=module.stall_model)
    assert not res_bad_stall_mode.passed
    assert res_bad_stall_mode.mode == "timeout"
    assert {d.code for d in res_bad_stall_mode.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_bad_stall_mode.diagnostics} == {"stall_model.mode"}

    res_bad_profile_type = eval_prefill(profile="not-a-profile")
    assert not res_bad_profile_type.passed
    assert res_bad_profile_type.t_expire_cyc is None
    assert {d.code for d in res_bad_profile_type.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_INVALID
    }
    assert {d.location for d in res_bad_profile_type.diagnostics} == {"profile"}

    res_bad_policy_type = eval_prefill(policy="not-a-policy")
    assert not res_bad_policy_type.passed
    assert res_bad_policy_type.t_expire_cyc is None
    assert {d.code for d in res_bad_policy_type.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_bad_policy_type.diagnostics} == {"policy"}

    for bad_tau in (0, -1, True, 1000.0, "1000", 10**400):
        res_tau = eval_prefill(tau_se_ns=cast(Any, bad_tau))
        assert not res_tau.passed
        assert res_tau.t_expire_cyc is None
        assert {d.code for d in res_tau.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_tau.diagnostics} == {"tau_se_ns"}

    for bad_profile_tau in (0, -1, True, 1000.0, "1000", 10**400):
        res_profile_tau = eval_prefill(
            profile=replace(profile, tau_se_ns=cast(Any, bad_profile_tau))
        )
        assert not res_profile_tau.passed
        assert res_profile_tau.t_expire_cyc is None
        assert {d.code for d in res_profile_tau.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_profile_tau.diagnostics} == {"profile.tau_se_ns"}

    res_k_omitted = eval_prefill(k_merges=None)
    assert not res_k_omitted.passed
    assert {d.code for d in res_k_omitted.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_k_omitted.diagnostics} == {"k_merges"}

    for bad_k in (-1, True, 1.0, "1", 10**400):
        res_k = eval_prefill(k_merges=bad_k)
        assert not res_k.passed
        assert {d.code for d in res_k.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_k.diagnostics} == {"k_merges"}

    res_req_omitted = eval_prefill(required_pool=None)
    assert not res_req_omitted.passed
    assert {d.code for d in res_req_omitted.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_req_omitted.diagnostics} == {"required_pool"}

    res_req_zero = eval_prefill(required_pool=0)
    assert not res_req_zero.passed
    assert {d.code for d in res_req_zero.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_req_zero.diagnostics} == {"required_pool"}

    for bad_req in (-1, True, 153.0, "153", 10**400):
        res_req = eval_prefill(required_pool=bad_req)
        assert not res_req.passed
        assert {d.code for d in res_req.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_req.diagnostics} == {"required_pool"}

    res_admitted_omitted = eval_prefill(admitted_pool=None)
    assert not res_admitted_omitted.passed
    assert {d.code for d in res_admitted_omitted.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_MISSING
    }
    assert {d.location for d in res_admitted_omitted.diagnostics} == {"admitted_pool"}

    for bad_admitted in (-1, True, 153.0, "153", 10**400):
        res_admitted = eval_prefill(admitted_pool=bad_admitted)
        assert not res_admitted.passed
        assert {d.code for d in res_admitted.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_admitted.diagnostics} == {"admitted_pool"}

    res_admitted_zero = eval_prefill(admitted_pool=0)
    assert not res_admitted_zero.passed
    assert {d.code for d in res_admitted_zero.diagnostics} == {
        ErrorCode.V9_PREFILL_POOL_INSUFFICIENT
    }

    res_max_omitted = eval_prefill(max_merge_end_cyc=None)
    assert not res_max_omitted.passed
    assert {d.code for d in res_max_omitted.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_max_omitted.diagnostics} == {"max_merge_end_cyc"}

    res_max_zero = eval_prefill(max_merge_end_cyc=0)
    assert not res_max_zero.passed
    assert {d.code for d in res_max_zero.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_max_zero.diagnostics} == {"max_merge_end_cyc"}

    for bad_max in (-1, True, 3494.0, "3494", 10**400):
        res_max = eval_prefill(max_merge_end_cyc=bad_max)
        assert not res_max.passed
        assert {d.code for d in res_max.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_max.diagnostics} == {"max_merge_end_cyc"}

    for bad_expire in (-1, True, 3494.0, "3494", 10**400):
        res_expire = eval_prefill(t_expire_cyc=bad_expire)
        assert not res_expire.passed
        assert res_expire.t_expire_cyc is None
        assert {d.code for d in res_expire.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_expire.diagnostics} == {"t_expire_cyc"}

    res_explicit_expire = eval_prefill(
        policy=None,
        profile=None,
        t_expire_cyc=5000,
    )
    assert res_explicit_expire.passed, res_explicit_expire.diagnostics
    assert res_explicit_expire.t_expire_cyc == 5000

    for bad_policy in (
        replace(policy, tau_coh_us=0.0),
        replace(policy, tau_coh_us=float("nan")),
        replace(policy, f0_nominal=float("nan")),
        replace(policy, f_discard=0.25),
        replace(policy, f_discard=float("inf")),
    ):
        res_policy = eval_prefill(policy=bad_policy)
        assert not res_policy.passed
        assert res_policy.t_expire_cyc is None
        assert {d.code for d in res_policy.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_policy.diagnostics} == {"policy"}

    res_verify_tau = verify_parsed(
        replace(
            module,
            stall_model=prefill,
            profile=replace(module.profile, tau_se_ns=cast(Any, True)),
        )
    )
    assert not res_verify_tau.passed
    assert ErrorCode.V9_STALL_CONTEXT_INVALID in {d.code for d in res_verify_tau.diagnostics}

    assert compute_t_expire_cyc(policy, 1000) == 3494
    assert compute_t_expire_cyc(cast(Any, None), 1000) is None
    for bad_tau_arg in (0, -1, True, 1000.0, 10**400):
        assert compute_t_expire_cyc(policy, cast(Any, bad_tau_arg)) is None
    for bad_policy_arg in (
        replace(policy, tau_coh_us=0.0),
        replace(policy, tau_coh_us=float("nan")),
        replace(policy, f0_nominal=float("inf")),
        replace(policy, f_discard=0.25),
    ):
        assert compute_t_expire_cyc(bad_policy_arg, 1000) is None


def test_m4a_r_c_zero_merge_prefill_contract_passes_evaluator_and_verifier() -> None:
    module = _load_module()
    profile = module.profile
    policy = module.policy
    prefill = replace(
        module.stall_model,
        mode="prefill",
        plugin_id="builtin.prefill_v1",
    )

    def eval_zero(**overrides: Any) -> StallEvaluationResult:
        kwargs: dict[str, Any] = {
            "k_merges": 0,
            "required_pool": 0,
            "admitted_pool": 0,
            "max_merge_end_cyc": 0,
            "stall_model": prefill,
        }
        kwargs.update(overrides)
        return evaluate_prefill_stall(**kwargs)

    res_zero = eval_zero()
    assert res_zero.passed, res_zero.diagnostics
    assert res_zero.mode == "prefill"
    assert res_zero.k_merges == 0
    assert res_zero.t_expire_cyc is None

    res_zero_max_none = eval_zero(max_merge_end_cyc=None)
    assert res_zero_max_none.passed, res_zero_max_none.diagnostics
    assert res_zero_max_none.t_expire_cyc is None

    res_zero_admitted_capacity = eval_zero(admitted_pool=1)
    assert res_zero_admitted_capacity.passed, res_zero_admitted_capacity.diagnostics

    res_zero_ttl = eval_zero(policy=policy, profile=profile)
    assert res_zero_ttl.passed, res_zero_ttl.diagnostics
    assert res_zero_ttl.t_expire_cyc == 3494

    res_zero_explicit_ttl = eval_zero(t_expire_cyc=5000)
    assert res_zero_explicit_ttl.passed, res_zero_explicit_ttl.diagnostics
    assert res_zero_explicit_ttl.t_expire_cyc == 5000

    res_req_omitted = eval_zero(required_pool=None)
    assert not res_req_omitted.passed
    assert {d.code for d in res_req_omitted.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_req_omitted.diagnostics} == {"required_pool"}

    for bad_req in (1, -1, True, 1.0, "0", 10**400):
        res_bad_req = eval_zero(required_pool=bad_req)
        assert not res_bad_req.passed, repr(bad_req)
        assert {d.code for d in res_bad_req.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_bad_req.diagnostics} == {"required_pool"}

    res_admitted_omitted = eval_zero(admitted_pool=None)
    assert not res_admitted_omitted.passed
    assert {d.code for d in res_admitted_omitted.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_MISSING
    }
    assert {d.location for d in res_admitted_omitted.diagnostics} == {"admitted_pool"}

    for bad_admitted in (-1, True, 1.0, "0", 10**400):
        res_bad_admitted = eval_zero(admitted_pool=bad_admitted)
        assert not res_bad_admitted.passed, repr(bad_admitted)
        assert {d.code for d in res_bad_admitted.diagnostics} == {
            ErrorCode.V9_STALL_CONTEXT_INVALID
        }
        assert {d.location for d in res_bad_admitted.diagnostics} == {"admitted_pool"}

    for bad_max in (1, -1, True, 1.0, "0", 10**400):
        res_bad_max = eval_zero(max_merge_end_cyc=bad_max)
        assert not res_bad_max.passed, repr(bad_max)
        assert {d.code for d in res_bad_max.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
        assert {d.location for d in res_bad_max.diagnostics} == {"max_merge_end_cyc"}

    res_pos_max_with_tight_ttl = eval_zero(max_merge_end_cyc=5, t_expire_cyc=1)
    assert not res_pos_max_with_tight_ttl.passed
    assert {d.code for d in res_pos_max_with_tight_ttl.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_INVALID
    }
    assert {d.location for d in res_pos_max_with_tight_ttl.diagnostics} == {"max_merge_end_cyc"}

    res_partial_ttl = eval_zero(policy=policy)
    assert not res_partial_ttl.passed
    assert res_partial_ttl.t_expire_cyc is None
    assert {d.code for d in res_partial_ttl.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_MISSING}
    assert {d.location for d in res_partial_ttl.diagnostics} == {"tau_se_ns"}

    res_bad_explicit_ttl = eval_zero(t_expire_cyc=-1)
    assert not res_bad_explicit_ttl.passed
    assert res_bad_explicit_ttl.t_expire_cyc is None
    assert {d.code for d in res_bad_explicit_ttl.diagnostics} == {
        ErrorCode.V9_STALL_CONTEXT_INVALID
    }
    assert {d.location for d in res_bad_explicit_ttl.diagnostics} == {"t_expire_cyc"}

    res_bad_zero_policy = eval_zero(
        policy=replace(policy, tau_coh_us=0.0),
        profile=profile,
    )
    assert not res_bad_zero_policy.passed
    assert res_bad_zero_policy.t_expire_cyc is None
    assert {d.code for d in res_bad_zero_policy.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_bad_zero_policy.diagnostics} == {"policy"}

    res_bad_zero_tau = eval_zero(policy=policy, tau_se_ns=0)
    assert not res_bad_zero_tau.passed
    assert res_bad_zero_tau.t_expire_cyc is None
    assert {d.code for d in res_bad_zero_tau.diagnostics} == {ErrorCode.V9_STALL_CONTEXT_INVALID}
    assert {d.location for d in res_bad_zero_tau.diagnostics} == {"tau_se_ns"}

    q_ty = module.functions[0].params[0][1]
    q_arg = ("%q", q_ty)
    patch_attrs: tuple[tuple[str, Any], ...] = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("eps_suffix", 7.218e-5),
        ("error_cost", 2.1e-7),
        ("latency_cyc", 27),
    )
    zero_merge_fn = MlirFunc(
        sym_name="zero_merge_prefill",
        params=(q_arg,),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(q_arg,),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%q_rot", q_ty),),
                            operands=("%q",),
                            attrs=patch_attrs,
                        ),
                        MlirOp(
                            op_name="func.return",
                            results=(),
                            operands=("%q_rot",),
                            attrs=(),
                        ),
                    ),
                ),
            )
        ),
    )
    zero_merge_module = replace(
        module,
        stall_model=prefill,
        admitted=replace(module.admitted, admitted_pool=0),
        functions=(zero_merge_fn,),
    )
    res_verify = verify_parsed(zero_merge_module)
    assert res_verify.passed, res_verify.diagnostics


def test_m4a_r4_d11_estimator_matches_spec_golden_and_fixtures() -> None:
    module = _load_module()
    res_d11 = evaluate_timeout_stall(
        k_merges=4,
        required_pool=924,
        admitted_pool=600,
        max_merge_end_cyc=0,
        r_cyc_resid=1.9e-7,
        eps_slack=0.0036,
        policy=module.policy,
        profile=replace(module.profile, d=11),
        stall_model=module.stall_model,
    )
    assert res_d11.passed, res_d11.diagnostics
    assert res_d11.pr_any_timeout is not None
    assert abs(res_d11.pr_any_timeout - 0.00040852326563812444) <= 1e-15

    expected_literal = "0.00040852326563812444"
    stale_literal = "0.00038"
    old_hash = "sha256:8a3e5624c7590c8fceaf12a84d41f0e1f28e245fef0536b6c5a9e2616c56b20c"
    new_hash = "sha256:b65634f8ebc0e38eb5fe59620b10bc7188ad06a9b30bdee6703d5643b0df2f12"
    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    golden_text = (REPO_ROOT / "tests" / "GOLDEN_VECTORS.md").read_text(encoding="utf-8")
    valid_witness_text = VALID_WITNESS.read_text(encoding="utf-8")
    assert expected_literal in spec_text
    assert expected_literal in golden_text
    assert expected_literal in valid_witness_text
    assert stale_literal not in spec_text
    assert stale_literal not in golden_text
    assert stale_literal not in valid_witness_text
    assert new_hash in valid_witness_text
    assert old_hash not in valid_witness_text
    assert old_hash not in spec_text
    assert old_hash not in golden_text

    valid_witness = json.loads(valid_witness_text)
    d11_candidate = valid_witness["candidates_trace"][5]
    assert d11_candidate["d"] == 11
    assert d11_candidate["pool"] == 600
    assert abs(d11_candidate["pr_any_timeout"] - 0.00040852326563812444) <= 1e-15

    for extra_fixture in (
        "INV-V10A-01.witness.json",
        "INV-V10B-03.witness.json",
        "INV-V10C-01.witness.json",
        "INV-V10C-02.witness.json",
    ):
        fixture_text = (REPO_ROOT / "tests" / "fixtures" / "invalid" / extra_fixture).read_text(
            encoding="utf-8"
        )
        assert expected_literal in fixture_text
        assert stale_literal not in fixture_text
        assert old_hash not in fixture_text
        if extra_fixture == "INV-V10A-01.witness.json":
            assert new_hash in fixture_text


def test_m4a_r5_stall_context_error_codes_registered_and_documented() -> None:
    expected_codes = {
        "V9_STALL_CONTEXT_MISSING": ErrorCode.V9_STALL_CONTEXT_MISSING,
        "V9_STALL_CONTEXT_INVALID": ErrorCode.V9_STALL_CONTEXT_INVALID,
        "V9_TIMEOUT_WMAX_MISSING": ErrorCode.V9_TIMEOUT_WMAX_MISSING,
        "V9_TIMEOUT_GAMMA_MISSING": ErrorCode.V9_TIMEOUT_GAMMA_MISSING,
        "V9_PLUGIN_GAMMA_MISSING": ErrorCode.V9_PLUGIN_GAMMA_MISSING,
        "STALL_PLUGIN_ERROR": ErrorCode.STALL_PLUGIN_ERROR,
        "ADMIT_PROFILE_CATALOG_CONFLICT": ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
    }
    for name, code in expected_codes.items():
        assert code.value == name

    code_values = [code.value for code in ErrorCode]
    assert len(code_values) == len(set(code_values))

    spec_text = (REPO_ROOT / "docs" / "SPEC_LTC_V1.md").read_text(encoding="utf-8")
    arch_text = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    for name in expected_codes:
        assert name in arch_text
    for name in (
        "V9_STALL_CONTEXT_MISSING",
        "V9_STALL_CONTEXT_INVALID",
        "STALL_PLUGIN_ERROR",
    ):
        assert name in spec_text


def test_m4a_r6_plugin_handler_failures_wrap_as_stall_plugin_error() -> None:
    module = _load_module()
    corr = replace(
        module.stall_model,
        mode="correlated_queue_plugin",
        gamma_stall=1.0e-3,
        plugin_id="custom.faulty_v1",
    )

    def good_result(stall_model: StallModel) -> StallEvaluationResult:
        return StallEvaluationResult(
            mode=stall_model.mode,
            k_merges=3,
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=None,
            diagnostics=(),
        )

    def raising(stall_model: StallModel) -> StallEvaluationResult:
        raise RuntimeError("handler exploded")

    def returns_none(stall_model: StallModel) -> Any:
        return None

    def returns_dict(stall_model: StallModel) -> Any:
        return {"mode": stall_model.mode}

    def no_arguments() -> StallEvaluationResult:
        return good_result(corr)

    def positional_only(stall_model: StallModel, /) -> StallEvaluationResult:
        return good_result(stall_model)

    def unknown_parameter(other: object) -> StallEvaluationResult:
        _ = other
        return good_result(corr)

    def kwargs_handler(**kwargs: Any) -> StallEvaluationResult:
        stall_arg = kwargs["stall_model"]
        assert isinstance(stall_arg, StallModel)
        return good_result(stall_arg)

    bad_handlers: tuple[tuple[str, Any], ...] = (
        ("raises", raising),
        ("returns_none", returns_none),
        ("returns_dict", returns_dict),
        ("no_arguments", no_arguments),
        ("positional_only", positional_only),
        ("unknown_parameter", unknown_parameter),
        ("non_callable", "not-callable"),
    )
    for label, handler in bad_handlers:
        registry = StallPluginRegistry()
        registry.register(
            "custom.faulty_v1",
            cast(Any, handler),
            mode="correlated_queue_plugin",
        )
        res = evaluate_stall_model(corr, k_merges=7, registry=registry)
        assert not res.passed, label
        assert res.mode == "correlated_queue_plugin", label
        assert res.k_merges == 7, label
        assert {d.code for d in res.diagnostics} == {ErrorCode.STALL_PLUGIN_ERROR}, label
        assert {d.location for d in res.diagnostics} == {"stall_model.plugin_id"}, label

    ok_registry = StallPluginRegistry()
    ok_registry.register(
        "custom.faulty_v1",
        kwargs_handler,
        mode="correlated_queue_plugin",
    )
    res_ok = evaluate_stall_model(corr, k_merges=7, registry=ok_registry)
    assert res_ok.passed, res_ok.diagnostics
    assert res_ok.k_merges == 3

    handlerless_registry = StallPluginRegistry()
    handlerless_registry.register(
        "custom.faulty_v1",
        mode="correlated_queue_plugin",
    )
    res_handlerless = evaluate_stall_model(corr, registry=handlerless_registry)
    assert not res_handlerless.passed
    assert {d.code for d in res_handlerless.diagnostics} == {ErrorCode.UNREGISTERED_STALL_PLUGIN}
