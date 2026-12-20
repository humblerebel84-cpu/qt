from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.admission import (
    AdmissionGateResult,
    CandidateTraceEntry,
    CatalogEntry,
    ProfileCatalog,
    StallEvaluationResult,
    StallPluginRegistry,
    build_profile_catalog,
    compute_profile_catalog_hash,
    run_admission_gate,
)
from qt_ltc.core import ErrorCode, LtcError, compute_witness_hash, parse_mlir
from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.core.model import (
    CleanDecodeRow,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    TemplateEntry,
)
from qt_ltc.verifier import verify_artifacts
from qt_ltc.verifier.engine import validate_witness_bundle_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_MLIR = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"
ADMISSION_DIR = REPO_ROOT / "src" / "qt_ltc" / "admission"
FORBIDDEN_IMPORTS = frozenset({"stim", "pymatching", "numpy", "scipy", "llvmlite", "sim"})


def _load_golden_module() -> MlirModule:
    return parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))


def _digest(label: str) -> str:
    return sha256_bytes(label.encode("utf-8"))


def _make_catalog(base: MlirModule) -> ProfileCatalog:
    p9 = base.profile
    lut9 = base.template_lut

    p7 = replace(
        p9,
        d=7,
        profile_hash=_digest("profile_d7"),
        t_dec_table=(
            CleanDecodeRow(3, 6, 1672),
            CleanDecodeRow(5, 10, 2602),
            CleanDecodeRow(7, 14, 4652),
        ),
    )
    lut7 = (
        TemplateEntry(0, "clean", 7, 14, 1.0e-7, 1.0e-6, 4652),
        TemplateEntry(1, "bulk_1_data", 6, 14, 1.0e-5, 1.0e-4, 4652),
        TemplateEntry(2, "edge_1_data", 5, 14, 2.0e-5, 2.0e-4, 4652),
    )

    p11 = replace(
        p9,
        d=11,
        profile_hash=_digest("profile_d11"),
        t_dec_table=(
            *p9.t_dec_table,
            CleanDecodeRow(11, 22, 12000),
        ),
    )
    lut11 = (
        TemplateEntry(0, "clean", 11, 22, 2.0e-11, 2.0e-7, 12000),
        TemplateEntry(1, "bulk_1_data", 10, 22, 3.0e-10, 2.0e-6, 12000),
        TemplateEntry(2, "edge_1_data", 9, 22, 1.0e-9, 8.0e-6, 12000),
    )

    p13 = replace(
        p9,
        d=13,
        profile_hash=_digest("profile_d13"),
        t_dec_table=(
            *p11.t_dec_table,
            CleanDecodeRow(13, 26, 28000),
        ),
    )
    lut13 = (
        TemplateEntry(0, "clean", 13, 26, 1.0e-12, 1.0e-8, 28000),
        TemplateEntry(1, "bulk_1_data", 12, 26, 2.0e-11, 2.0e-7, 28000),
    )

    return build_profile_catalog(
        {
            7: CatalogEntry(profile=p7, template_lut=lut7, template_lut_sym="lut_sc_grid_2d_d7"),
            9: CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym),
            11: CatalogEntry(
                profile=p11, template_lut=lut11, template_lut_sym="lut_sc_grid_2d_d11"
            ),
            13: CatalogEntry(
                profile=p13, template_lut=lut13, template_lut_sym="lut_sc_grid_2d_d13"
            ),
        }
    )


def test_m4c_non_monotonic_interior_optimum_admit_and_full_verify() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)
    candidates = (
        (7, 150),
        (7, 300),
        (9, 150),
        (9, 400),
        (11, 300),
        (11, 600),
        (13, 400),
        (13, 800),
    )
    mod = replace(base, budget=replace(base.budget, sweep_candidates=candidates))

    res = run_admission_gate(mod, catalog, artifact_scope="mlir_and_qir")
    assert isinstance(res, AdmissionGateResult)
    assert res.passed
    assert res.verdict == "ADMIT"
    assert res.artifact_scope == "mlir_and_qir"
    assert res.diagnostics == ()
    assert res.stamped_bundle is not None
    assert res.witness == res.stamped_bundle.stamped_witness
    assert res.selected_d == 9
    assert res.selected_pool == 400
    assert res.selected_objective_value is not None

    # Validate witness bundle directly against schemas/witness_bundle.schema.json.
    assert validate_witness_bundle_schema(res.witness) is None

    # Verify full V1-V10c invariants on stamped MLIR, QIR, and witness JSON.
    ver = verify_artifacts(
        res.stamped_bundle.stamped_mlir_text,
        witness_text=res.stamped_bundle.stamped_witness_json,
        qir_text=res.stamped_bundle.stamped_qir_text,
    )
    assert ver.passed, ver.diagnostics

    # Verify trace covers hazard (d=7), stall (undersized pools), envelope (d=13), and ADMIT_CANDIDATE.
    by_pair = {(t.d, t.pool): t for t in res.candidates_trace}
    assert by_pair[(7, 150)].stage == "hazard"
    assert by_pair[(7, 150)].status == "REJECT"
    assert by_pair[(7, 150)].reason == ErrorCode.V5_BUDGET_EXCEEDED.value

    assert by_pair[(9, 150)].stage == "stall"
    assert by_pair[(9, 150)].status == "REJECT"

    assert by_pair[(11, 300)].stage == "stall"
    assert by_pair[(11, 300)].status == "REJECT"

    assert by_pair[(13, 400)].stage == "envelope"
    assert by_pair[(13, 400)].status == "REJECT"
    assert by_pair[(13, 400)].reason == ErrorCode.V3_DBUF_EXCEEDS_HW_MAX.value

    assert by_pair[(9, 400)].status == "ADMIT_CANDIDATE"
    assert by_pair[(11, 600)].status == "ADMIT_CANDIDATE"
    inputs_map = cast(dict[str, JsonValue], res.witness["inputs"])
    assert inputs_map["profile_catalog_hash"] == compute_profile_catalog_hash(catalog)


def test_m4c_all_three_objectives_and_deterministic_tie_break() -> None:
    base = _load_golden_module()
    base_cat = _make_catalog(base)

    # Make d=11 strictly lower eps_wc than d=9 (higher p_cyc at d=9, same t_dec_ns at d=11)
    # while both share T_prog_cyc=72 so min_t_prog ties and selects smaller d=9 via tie-break.
    e9 = base_cat[9]
    e11 = base_cat[11]
    obj_cat = build_profile_catalog(
        {
            9: replace(
                e9,
                template_lut=(
                    e9.template_lut[0],
                    replace(e9.template_lut[1], p_cyc=1.0e-7),
                    *e9.template_lut[2:],
                ),
            ),
            11: CatalogEntry(
                profile=replace(
                    e11.profile,
                    t_dec_table=(*e9.profile.t_dec_table, CleanDecodeRow(11, 22, 6566)),
                ),
                template_lut=tuple(replace(t, t_dec_ns=6566) for t in e11.template_lut),
                template_lut_sym=e11.template_lut_sym,
            ),
        }
    )
    candidates = ((11, 600), (9, 400))

    res_eps = run_admission_gate(
        replace(
            base,
            budget=replace(base.budget, sweep_objective="min_eps_wc", sweep_candidates=candidates),
        ),
        obj_cat,
        artifact_scope="mlir_only",
    )
    assert res_eps.passed and res_eps.selected_d == 11 and res_eps.selected_pool == 600

    res_tprog = run_admission_gate(
        replace(
            base,
            budget=replace(base.budget, sweep_objective="min_t_prog", sweep_candidates=candidates),
        ),
        obj_cat,
        artifact_scope="mlir_only",
    )
    assert res_tprog.passed and res_tprog.selected_d == 9 and res_tprog.selected_pool == 400
    assert res_tprog.selected_objective_value == 72.0

    res_prod = run_admission_gate(
        replace(
            base,
            budget=replace(
                base.budget, sweep_objective="min_t_prog_x_eps_wc", sweep_candidates=candidates
            ),
        ),
        obj_cat,
        artifact_scope="mlir_only",
    )
    assert res_prod.passed and res_prod.selected_d == 11
    assert res_eps.selected_objective_value is not None
    assert res_prod.selected_objective_value == pytest.approx(
        72.0 * res_eps.selected_objective_value, rel=0.0, abs=1e-15
    )

    # Exact tie-break determinism across (objective_value, d, pool_size, D_buf_cyc, profile_hash),
    # independent of sweep_candidates ordering: same d=9 with pool=500 vs pool=400.
    tie_mod_ab = replace(
        base,
        budget=replace(
            base.budget,
            sweep_objective="min_t_prog",
            sweep_candidates=((9, 500), (9, 400), (11, 600)),
        ),
    )
    tie_mod_ba = replace(
        base,
        budget=replace(
            base.budget,
            sweep_objective="min_t_prog",
            sweep_candidates=((11, 600), (9, 400), (9, 500)),
        ),
    )
    tie_a = run_admission_gate(tie_mod_ab, obj_cat, artifact_scope="mlir_only")
    tie_b = run_admission_gate(tie_mod_ba, obj_cat, artifact_scope="mlir_only")
    assert tie_a.selected_d == 9 and tie_a.selected_pool == 400
    assert tie_b.selected_d == 9 and tie_b.selected_pool == 400
    assert tie_a.witness["selected"] == tie_b.witness["selected"]


def test_m4c_catalog_validation_conflicts_and_upfront_fail_closed() -> None:
    base = _load_golden_module()
    p9 = base.profile
    lut9 = base.template_lut
    p11 = replace(
        p9,
        d=11,
        profile_hash=_digest("profile_d11_unique"),
        t_dec_table=(*p9.t_dec_table, CleanDecodeRow(11, 22, 6566)),
    )

    # Empty catalog -> ADMIT_PROFILE_CATALOG_MISSING
    with pytest.raises(LtcError) as empty_exc:
        build_profile_catalog({})
    assert empty_exc.value.diagnostic.code == ErrorCode.ADMIT_PROFILE_CATALOG_MISSING

    with pytest.raises(LtcError) as empty_seq_exc:
        build_profile_catalog(())
    assert empty_seq_exc.value.diagnostic.code == ErrorCode.ADMIT_PROFILE_CATALOG_MISSING

    # Duplicate profile_hash -> ADMIT_PROFILE_CATALOG_CONFLICT
    dup_hash_entry_11 = CatalogEntry(
        profile=replace(p11, profile_hash=p9.profile_hash),
        template_lut=lut9,
        template_lut_sym="lut_dup_hash",
    )
    with pytest.raises(LtcError) as dup_hash_exc:
        build_profile_catalog(
            [
                CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym),
                dup_hash_entry_11,
            ]
        )
    assert dup_hash_exc.value.diagnostic.code == ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT

    # Duplicate profile.d in sequence -> ADMIT_PROFILE_CATALOG_CONFLICT
    with pytest.raises(LtcError) as dup_d_exc:
        build_profile_catalog(
            [
                CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym),
                CatalogEntry(
                    profile=replace(p9, profile_hash=_digest("other_hash_d9")),
                    template_lut=lut9,
                    template_lut_sym="lut_other_d9",
                ),
            ]
        )
    assert dup_d_exc.value.diagnostic.code == ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT

    # Mapping key != entry.profile.d -> ADMIT_PROFILE_CATALOG_CONFLICT
    with pytest.raises(LtcError) as key_mismatch_exc:
        build_profile_catalog(
            {
                7: CatalogEntry(
                    profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym
                ),
            }
        )
    assert key_mismatch_exc.value.diagnostic.code == ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT

    # Invalid template_lut_sym -> LtcError (PARSE_MLIR_SYNTAX)
    for bad_sym in ("", "@lut_x", "9invalid", "bad-dash"):
        with pytest.raises(LtcError):
            build_profile_catalog(
                {9: CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=bad_sym)}
            )

    # Empty sweep_candidates & negative pool_size / bool pool_size -> fail closed with LtcError
    cat9 = build_profile_catalog(
        [CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym)]
    )
    empty_sweep = replace(base, budget=replace(base.budget, sweep_candidates=()))
    with pytest.raises(LtcError) as empty_cand_exc:
        run_admission_gate(empty_sweep, cat9)
    assert empty_cand_exc.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    neg_pool = replace(base, budget=replace(base.budget, sweep_candidates=((9, -1),)))
    with pytest.raises(LtcError) as neg_pool_exc:
        run_admission_gate(neg_pool, cat9)
    assert neg_pool_exc.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX

    bool_pool = replace(
        base,
        budget=replace(base.budget, sweep_candidates=cast(Any, ((9, True),))),
    )
    with pytest.raises(LtcError):
        run_admission_gate(bool_pool, cat9)

    # Unregistered correlated_queue_plugin -> raises UNREGISTERED_STALL_PLUGIN before sweeping
    plugin_mod = replace(
        base,
        stall_model=replace(
            base.stall_model,
            mode="correlated_queue_plugin",
            gamma_timeout=None,
            gamma_stall=1.0e-3,
            plugin_id="unregistered.custom_plugin",
        ),
        budget=replace(base.budget, sweep_candidates=((99, 400),)),
    )
    with pytest.raises(LtcError) as plugin_exc:
        run_admission_gate(plugin_mod, cat9)
    assert plugin_exc.value.diagnostic.code == ErrorCode.UNREGISTERED_STALL_PLUGIN

    # Catalog hash is order-independent across insertion orders
    cat_ab = build_profile_catalog(
        {
            9: CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym),
            11: CatalogEntry(profile=p11, template_lut=lut9, template_lut_sym="lut_d11"),
        }
    )
    cat_ba = build_profile_catalog(
        [
            CatalogEntry(profile=p11, template_lut=lut9, template_lut_sym="lut_d11"),
            CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym),
        ]
    )
    assert compute_profile_catalog_hash(cat_ab) == compute_profile_catalog_hash(cat_ba)


def test_m4c_missing_catalog_entry_reject_witness_and_mlir_only() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)

    # Missing d=15 hits stage="catalog" with ADMIT_PROFILE_CATALOG_MISSING while d=9 admits.
    mixed = replace(base, budget=replace(base.budget, sweep_candidates=((15, 400), (9, 400))))
    res_mixed = run_admission_gate(mixed, catalog, artifact_scope="mlir_only")
    assert res_mixed.passed
    assert res_mixed.verdict == "ADMIT"
    assert res_mixed.artifact_scope == "mlir_only"
    assert res_mixed.stamped_bundle is not None
    assert res_mixed.stamped_bundle.stamped_qir_text is None
    assert res_mixed.stamped_bundle.stamped_qir_bitcode is None
    assert res_mixed.witness["verified_qir_hash"] is None
    assert validate_witness_bundle_schema(res_mixed.witness) is None
    assert (
        verify_artifacts(
            res_mixed.stamped_bundle.stamped_mlir_text,
            witness_text=res_mixed.stamped_bundle.stamped_witness_json,
        ).passed
        is True
    )
    first_trace = res_mixed.candidates_trace[0]
    assert first_trace == CandidateTraceEntry(
        d=15,
        pool=400,
        stage="catalog",
        status="REJECT",
        reason=ErrorCode.ADMIT_PROFILE_CATALOG_MISSING.value,
    )

    # All candidates rejected -> schema-valid signed REJECT witness
    all_bad = replace(
        base,
        budget=replace(base.budget, sweep_candidates=((15, 400), (7, 150), (13, 800))),
    )
    rej = run_admission_gate(all_bad, catalog, artifact_scope="mlir_and_qir")
    assert not rej.passed
    assert rej.verdict == "REJECT"
    assert rej.stamped_bundle is None
    assert rej.selected_d is None
    assert rej.selected_pool is None
    assert rej.selected_objective_value is None
    assert ErrorCode.ADMIT_NO_FEASIBLE_CANDIDATE in {d.code for d in rej.diagnostics}
    assert rej.witness["verified_ir_hash"] is None
    assert rej.witness["verified_qir_hash"] is None
    assert rej.witness["selected"] is None
    assert rej.witness["selected_objective_value"] is None
    assert rej.witness["witness_hash"] == compute_witness_hash(rej.witness)
    assert validate_witness_bundle_schema(rej.witness) is None


def test_m4c_prefill_mode_including_k0_and_k_resid_explicit_binding() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)

    # 1. prefill mode ADMIT (K=1 merge requires pool >= B(9) = 81; pool=200 passes, pool=50 rejects)
    prefill_stall = replace(
        base.stall_model,
        mode="prefill",
        W_max_cyc=None,
        gamma_timeout=None,
        gamma_stall=None,
        plugin_id="builtin.prefill_v1",
    )
    prefill_mod = replace(
        base,
        stall_model=prefill_stall,
        budget=replace(base.budget, sweep_candidates=((9, 50), (9, 200))),
    )
    prefill_admit = run_admission_gate(prefill_mod, catalog, artifact_scope="mlir_and_qir")
    assert prefill_admit.passed
    assert prefill_admit.selected_pool == 200
    assert prefill_admit.stamped_bundle is not None
    assert validate_witness_bundle_schema(prefill_admit.witness) is None
    assert (
        verify_artifacts(
            prefill_admit.stamped_bundle.stamped_mlir_text,
            witness_text=prefill_admit.stamped_bundle.stamped_witness_json,
            qir_text=prefill_admit.stamped_bundle.stamped_qir_text,
        ).passed
        is True
    )
    assert prefill_admit.candidates_trace[0].stage == "stall"
    assert prefill_admit.candidates_trace[0].reason == ErrorCode.V9_PREFILL_POOL_INSUFFICIENT.value

    # 2. prefill mode REJECT due to short TTL
    short_ttl_mod = replace(
        prefill_mod,
        policy=replace(base.policy, tau_coh_us=1.0),
        budget=replace(base.budget, sweep_candidates=((9, 200),)),
    )
    prefill_rej = run_admission_gate(short_ttl_mod, catalog, artifact_scope="mlir_only")
    assert not prefill_rej.passed
    assert prefill_rej.verdict == "REJECT"
    assert prefill_rej.candidates_trace[0].reason == ErrorCode.V9_PREFILL_TTL_EXCEEDED.value
    assert validate_witness_bundle_schema(prefill_rej.witness) is None

    # 3. K = 0 single-node prefill (no ltc.remote_seam_merge ops, pool = 0 passes!)
    fn = base.functions[0]
    blk = fn.body.blocks[0]
    single_node_ops = tuple(op for op in blk.ops if op.op_name != "ltc.remote_seam_merge")
    # Update operand of t_inject/cond_clifford to %q0 -> rewrite single ltc.patch_rotate + return
    q_ty = fn.params[0][1]

    single_fn = MlirFunc(
        sym_name="single_node",
        params=(("%q0", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty),),
                    ops=(
                        MlirOp(
                            op_name="ltc.patch_rotate",
                            results=(("%q1", q_ty),),
                            operands=("%q0",),
                            attrs=(
                                ("branch_class", "pauli_deferred"),
                                ("component_id", 0),
                                ("eps_suffix", 0.0),
                                ("error_cost", 1.0e-7),
                                ("latency_cyc", 12),
                            ),
                        ),
                        MlirOp(op_name="func.return", results=(), operands=("%q1",), attrs=()),
                    ),
                ),
            )
        ),
    )
    assert len(single_node_ops) < len(blk.ops)
    k0_mod = replace(
        base,
        stall_model=prefill_stall,
        budget=replace(base.budget, sweep_candidates=((9, 0),)),
        functions=(single_fn,),
    )
    k0_res = run_admission_gate(k0_mod, catalog, artifact_scope="mlir_and_qir")
    assert k0_res.passed, k0_res.diagnostics
    assert k0_res.selected_d == 9 and k0_res.selected_pool == 0
    assert k0_res.stamped_bundle is not None
    assert validate_witness_bundle_schema(k0_res.witness) is None
    assert (
        verify_artifacts(
            k0_res.stamped_bundle.stamped_mlir_text,
            witness_text=k0_res.stamped_bundle.stamped_witness_json,
            qir_text=k0_res.stamped_bundle.stamped_qir_text,
        ).passed
        is True
    )

    # 4. k_resid > 0 strictly respects module.resid_tmpl_id (no silent fallback)
    missing_resid_mod = replace(
        base,
        envelope=replace(base.envelope, k_resid=1),
        resid_tmpl_id=99,
        budget=replace(base.budget, sweep_candidates=((9, 400),)),
    )
    res_missing_resid = run_admission_gate(missing_resid_mod, catalog)
    assert not res_missing_resid.passed
    assert res_missing_resid.candidates_trace[0].stage == "envelope"
    assert res_missing_resid.candidates_trace[0].reason == ErrorCode.V2_UNKNOWN_RESID_TMPL.value

    clean_resid_mod = replace(
        base,
        envelope=replace(base.envelope, k_resid=1),
        resid_tmpl_id=0,
        budget=replace(base.budget, sweep_candidates=((9, 400),)),
    )
    res_clean_resid = run_admission_gate(clean_resid_mod, catalog)
    assert not res_clean_resid.passed
    assert res_clean_resid.candidates_trace[0].stage == "envelope"
    assert res_clean_resid.candidates_trace[0].reason == ErrorCode.V2_INVALID_RESID_TMPL.value


def test_m4c_correlated_queue_plugin_registry_dispatch() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)

    def _ok_handler(**kwargs: object) -> StallEvaluationResult:
        _ = kwargs
        return StallEvaluationResult(
            mode="correlated_queue_plugin",
            k_merges=1,
            wait_hazard_det=None,
            pr_any_timeout=0.0002,
            t_expire_cyc=None,
            diagnostics=(),
            soundness_certified=True,
        )

    reg = StallPluginRegistry()
    reg.register("custom.queue_v1", _ok_handler, mode="correlated_queue_plugin")
    plugin_mod = replace(
        base,
        stall_model=replace(
            base.stall_model,
            mode="correlated_queue_plugin",
            gamma_timeout=None,
            gamma_stall=1.0e-3,
            plugin_id="custom.queue_v1",
        ),
        budget=replace(base.budget, sweep_candidates=((9, 400),)),
    )
    res = run_admission_gate(plugin_mod, catalog, artifact_scope="mlir_only", registry=reg)
    assert res.passed, res.diagnostics
    assert validate_witness_bundle_schema(res.witness) is None


def test_m4c_admission_modules_have_no_forbidden_imports() -> None:
    targets = (
        "gate.py",
        "pipeline.py",
        "pass_envelope.py",
        "pass_qsink.py",
        "pass_hazard.py",
        "stall_models.py",
    )
    for filename in targets:
        path = ADMISSION_DIR / filename
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top not in FORBIDDEN_IMPORTS, f"{filename} imports {top}"
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                top = node.module.split(".", 1)[0]
                assert top not in FORBIDDEN_IMPORTS, f"{filename} imports {top}"
