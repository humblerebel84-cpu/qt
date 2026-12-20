from __future__ import annotations

import ast
import importlib
import json
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.admission import (
    CatalogEntry,
    EnvelopeSynthResult,
    HazardVerifyResult,
    QsinkScheduleResult,
    StallEvaluationResult,
    StallPluginRegistry,
    build_profile_catalog,
    compute_profile_catalog_hash,
    compute_t_expire_cyc,
    run_admission_gate,
    run_pass_qsink,
)
from qt_ltc.admission.gate import (
    _compute_objective_value,
    _FeasibleCandidate,
    _finite_any_float,
    _finite_nonneg_float,
)
from qt_ltc.cli.main import _expect_float
from qt_ltc.cli.main import main as cli_main
from qt_ltc.core import Diagnostic, ErrorCode, LtcError, compute_witness_hash, parse_mlir
from qt_ltc.core.jcs_hash import sha256_bytes
from qt_ltc.core.model import (
    AttrValue,
    CleanDecodeRow,
    LqubitType,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    ProfileFingerprint,
    TemplateEntry,
)
from qt_ltc.verifier import validate_witness_bundle_schema, verify_artifacts
from qt_ltc.verifier.engine import (
    validate_witness_bundle_schema as engine_validate_witness_bundle_schema,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_MLIR = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"
ADMISSION_DIR = REPO_ROOT / "src" / "qt_ltc" / "admission"
FORBIDDEN_IMPORTS = frozenset({"stim", "pymatching", "numpy", "scipy", "llvmlite", "sim"})


def _load_golden_module() -> MlirModule:
    return parse_mlir(VALID_MLIR.read_text(encoding="utf-8"))


def _digest(label: str) -> str:
    return sha256_bytes(label.encode("utf-8"))


def _profile_d(base: MlirModule, d: int, label: str) -> ProfileFingerprint:
    p9 = base.profile
    table = list(p9.t_dec_table)
    if d not in {row.d_clean for row in table}:
        table.append(CleanDecodeRow(d, d * 2, max(row.t_dec_ns for row in table) + d * 1000))
    return replace(
        p9,
        d=d,
        profile_hash=_digest(label),
        t_dec_table=tuple(sorted(table, key=lambda r: r.d_clean)),
    )


def _make_catalog(base: MlirModule) -> Any:
    p9 = base.profile
    lut9 = base.template_lut
    p7 = _profile_d(base, 7, "profile_d7")
    lut7 = (
        TemplateEntry(0, "clean", 7, 14, 1.0e-7, 1.0e-6, 4652),
        TemplateEntry(1, "bulk_1_data", 6, 14, 1.0e-5, 1.0e-4, 4652),
        TemplateEntry(2, "edge_1_data", 5, 14, 2.0e-5, 2.0e-4, 4652),
    )
    p11 = _profile_d(base, 11, "profile_d11")
    lut11 = (
        TemplateEntry(0, "clean", 11, 22, 2.0e-11, 2.0e-7, 12000),
        TemplateEntry(1, "bulk_1_data", 10, 22, 3.0e-10, 2.0e-6, 12000),
        TemplateEntry(2, "edge_1_data", 9, 22, 1.0e-9, 8.0e-6, 12000),
    )
    p13 = _profile_d(base, 13, "profile_d13")
    lut13 = (
        TemplateEntry(0, "clean", 13, 26, 1.0e-12, 1.0e-8, 28000),
        TemplateEntry(1, "bulk_1_data", 12, 26, 2.0e-11, 2.0e-7, 28000),
    )
    return build_profile_catalog(
        {
            7: CatalogEntry(profile=p7, template_lut=lut7, template_lut_sym="lut_d7"),
            9: CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym),
            11: CatalogEntry(profile=p11, template_lut=lut11, template_lut_sym="lut_d11"),
            13: CatalogEntry(profile=p13, template_lut=lut13, template_lut_sym="lut_d13"),
        }
    )


def _profile_json(profile: ProfileFingerprint) -> dict[str, Any]:
    return {
        "profile_hash": profile.profile_hash,
        "machine": profile.machine,
        "d": profile.d,
        "ctrl_fw": profile.ctrl_fw,
        "dec_fw": profile.dec_fw,
        "p_phys": profile.p_phys,
        "tau_se_ns": profile.tau_se_ns,
        "t_io_ns": profile.t_io_ns,
        "t_dec0_ns": profile.t_dec0_ns,
        "D_hw_max_cyc": profile.D_hw_max_cyc,
        "lambda_fault_per_cyc": profile.lambda_fault_per_cyc,
        "n_detect_cyc": profile.n_detect_cyc,
        "t_solve_wc_ns": profile.t_solve_wc_ns,
        "barrier_set": list(profile.barrier_set),
        "t_dec_table": [
            [row.d_clean, row.w_cut_clean, row.t_dec_ns] for row in profile.t_dec_table
        ],
    }


def _lut_json(entry: CatalogEntry) -> dict[str, Any]:
    return {
        "template_lut_sym": entry.template_lut_sym,
        "template_lut": [
            {
                "id": tmpl.id,
                "kind": tmpl.kind,
                "d_eff": tmpl.d_eff,
                "w_cut": tmpl.w_cut,
                "p_cyc": tmpl.p_cyc,
                "d_eps_drop": tmpl.d_eps_drop,
                "t_dec_ns": tmpl.t_dec_ns,
            }
            for tmpl in entry.template_lut
        ],
    }


def _catalog_json(base: MlirModule, catalog: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for d, entry in catalog.entries_by_d.items():
        payload[str(d)] = {
            "profile": _profile_json(entry.profile),
            "template_lut_sym": entry.template_lut_sym,
            "template_lut": _lut_json(entry)["template_lut"],
        }
    return payload


def _budget_json(base: MlirModule, *, candidates: list[list[int]] | None = None) -> dict[str, Any]:
    return {
        "eps_max": base.budget.eps_max,
        "alpha_cut": base.budget.alpha_cut,
        "beta_fault": base.budget.beta_fault,
        "sweep_objective": base.budget.sweep_objective,
        "sweep_candidates": (
            candidates
            if candidates is not None
            else [[d, pool] for d, pool in base.budget.sweep_candidates]
        ),
    }


def _policy_json(base: MlirModule) -> dict[str, Any]:
    p = base.policy
    return {
        "select": p.select,
        "batch_commit": p.batch_commit,
        "distill_trigger": p.distill_trigger,
        "watermark_pairs": p.watermark_pairs,
        "f0_nominal": p.f0_nominal,
        "f_cross": p.f_cross,
        "f_discard": p.f_discard,
        "tau_coh_us": p.tau_coh_us,
        "decay_model": p.decay_model,
        "link_rate_hz": p.link_rate_hz,
    }


def _stall_json(base: MlirModule) -> dict[str, Any]:
    s = base.stall_model
    return {
        "mode": s.mode,
        "W_max_cyc": s.W_max_cyc,
        "gamma_timeout": s.gamma_timeout,
        "gamma_stall": s.gamma_stall,
        "plugin_id": s.plugin_id,
        "contention_group": s.contention_group,
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_bytes((json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8"))


def _correlated_case() -> tuple[MlirModule, Any]:
    base = _load_golden_module()
    catalog = _make_catalog(base)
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
    return plugin_mod, catalog


def _run_correlated_result(
    plugin_mod: MlirModule,
    catalog: Any,
    *,
    result: StallEvaluationResult | Any,
) -> Any:
    def _handler(**kwargs: object) -> StallEvaluationResult:
        _ = kwargs
        return cast(StallEvaluationResult, result)

    registry = StallPluginRegistry()
    registry.register("custom.queue_v1", _handler, mode="correlated_queue_plugin")
    return run_admission_gate(
        plugin_mod,
        catalog,
        artifact_scope="mlir_only",
        registry=registry,
    )


def test_m4c_f1_correlated_plugin_fail_closed_and_bound_semantics() -> None:
    plugin_mod, catalog = _correlated_case()

    def make_result(
        *,
        mode: str = "correlated_queue_plugin",
        pr_any_timeout: object = 0.0002,
        certified: object = True,
    ) -> Any:
        return StallEvaluationResult(
            mode=cast(Any, mode),
            k_merges=1,
            wait_hazard_det=None,
            pr_any_timeout=cast(Any, pr_any_timeout),
            t_expire_cyc=None,
            diagnostics=(),
            soundness_certified=cast(Any, certified),
        )

    invalid_bound_cases: tuple[tuple[str, Any], ...] = (
        ("none", make_result(pr_any_timeout=None)),
        ("nan", make_result(pr_any_timeout=float("nan"))),
        ("inf", make_result(pr_any_timeout=float("inf"))),
        ("negative", make_result(pr_any_timeout=-0.1)),
        ("above_one", make_result(pr_any_timeout=1.1)),
        ("uncertified", make_result(certified=False)),
        ("wrong_mode", make_result(mode="timeout")),
    )
    for label, result in invalid_bound_cases:
        res = _run_correlated_result(plugin_mod, catalog, result=result)
        assert not res.passed, label
        assert res.verdict == "REJECT", label
        trace_entry = res.candidates_trace[0]
        assert trace_entry.stage == "stall", label
        assert trace_entry.status == "REJECT", label
        assert trace_entry.reason == ErrorCode.STALL_PLUGIN_ERROR.value, label
        assert validate_witness_bundle_schema(res.witness) is None, label

    over_gamma = _run_correlated_result(
        plugin_mod,
        catalog,
        result=make_result(pr_any_timeout=0.002),
    )
    assert not over_gamma.passed
    assert over_gamma.candidates_trace[0].stage == "stall"
    assert over_gamma.candidates_trace[0].reason == ErrorCode.V9_STALL_CONTEXT_INVALID.value
    assert validate_witness_bundle_schema(over_gamma.witness) is None

    boundary = _run_correlated_result(
        plugin_mod,
        catalog,
        result=make_result(pr_any_timeout=1.0e-3),
    )
    assert boundary.passed, boundary.diagnostics
    assert boundary.stamped_bundle is not None
    assert validate_witness_bundle_schema(boundary.witness) is None
    selected = cast(dict[str, Any], boundary.witness["selected"])
    stall_verdict = cast(dict[str, Any], selected["stall_verdict"])
    assert stall_verdict["mode"] == "correlated_queue_plugin"
    assert stall_verdict["plugin_id"] == "custom.queue_v1"
    assert stall_verdict["tail_prob_upper"] == pytest.approx(1.0e-3, rel=0.0, abs=1e-15)
    assert stall_verdict["gamma_stall"] == pytest.approx(1.0e-3, rel=0.0, abs=1e-15)
    assert stall_verdict["soundness_certified"] is True
    assert stall_verdict["passed"] is True
    assert (
        verify_artifacts(
            boundary.stamped_bundle.stamped_mlir_text,
            witness_text=boundary.stamped_bundle.stamped_witness_json,
        ).passed
        is True
    )

    valid = _run_correlated_result(plugin_mod, catalog, result=make_result())
    assert valid.passed, valid.diagnostics
    valid_selected = cast(dict[str, Any], valid.witness["selected"])
    valid_stall = cast(dict[str, Any], valid_selected["stall_verdict"])
    assert valid_stall["tail_prob_upper"] == pytest.approx(2.0e-4, rel=0.0, abs=1e-15)


def _make_sinkable_function_module(base: MlirModule) -> MlirModule:
    q_ty = LqubitType("rotated_surface", 9, "xz")
    patch_attrs: tuple[tuple[str, AttrValue], ...] = (
        ("branch_class", "pauli_deferred"),
        ("component_id", 0),
        ("error_cost", 1.0e-7),
        ("latency_cyc", 4),
    )
    ops = (
        MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_a", q_ty),),
            operands=("%q0",),
            attrs=patch_attrs,
        ),
        MlirOp(
            op_name="ltc.cond_clifford",
            results=(("%q_b", q_ty),),
            operands=("%q_a", "%c"),
            attrs=(
                ("branch_class", "clifford_sinkable"),
                ("component_id", 0),
                ("error_cost", 0.0),
                ("gate", "S"),
                ("latency_cyc", 3),
                ("max_sink_cyc", 20),
            ),
        ),
        MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_o1", q_ty),),
            operands=("%q_other",),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("error_cost", 1.0e-7),
                ("latency_cyc", 8),
            ),
        ),
        MlirOp(
            op_name="ltc.patch_rotate",
            results=(("%q_o2", q_ty),),
            operands=("%q_o1",),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", 0),
                ("error_cost", 1.0e-7),
                ("latency_cyc", 7),
            ),
        ),
        MlirOp(op_name="func.return", results=(), operands=("%q_b",), attrs=()),
    )
    fn = MlirFunc(
        sym_name="sink_demo",
        params=(("%q0", q_ty), ("%q_other", q_ty), ("%c", "i1")),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty), ("%q_other", q_ty), ("%c", "i1")),
                    ops=ops,
                ),
            )
        ),
    )
    return replace(base, functions=(fn,))


def _op_result_order(module: MlirModule) -> list[str]:
    return [name for op in module.functions[0].body.blocks[0].ops for name, _ in op.results]


def test_m4c_f2_pass2_qsink_caps_barriers_dependencies_and_witness_entry() -> None:
    base = _load_golden_module()
    sink_mod = _make_sinkable_function_module(base)

    # D_buf_cyc=14 caps sum of crossed latency: 8 crosses q_o1, then 8+7=15 > 14 stops.
    res_dbuf = run_pass_qsink(sink_mod, d_buf_cyc=14)
    assert res_dbuf.passed, res_dbuf.diagnostics
    assert isinstance(res_dbuf, QsinkScheduleResult)
    assert res_dbuf.scheduled_module is not None
    assert res_dbuf.moved_ops == 1
    assert res_dbuf.max_sink_distance_cyc == 8
    assert _op_result_order(res_dbuf.scheduled_module) == ["%q_a", "%q_o1", "%q_b", "%q_o2"]
    assert res_dbuf.scheduled_module.schedule_verified is False

    # max_sink_cyc <= D_buf_cyc hard cap: max_sink_cyc=7 blocks crossing latency-8 q_o1.
    fn = sink_mod.functions[0]
    block = fn.body.blocks[0]
    ops = list(block.ops)
    cond_op = ops[1]
    cond_attrs = tuple((k, 7 if k == "max_sink_cyc" else v) for k, v in cond_op.attrs)
    max_sink_mod = replace(
        sink_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(
                    blocks=(
                        replace(block, ops=(ops[0], replace(cond_op, attrs=cond_attrs), *ops[2:])),
                    )
                ),
            ),
        ),
    )
    res_max = run_pass_qsink(max_sink_mod, d_buf_cyc=14)
    assert res_max.passed, res_max.diagnostics
    assert res_max.moved_ops == 0
    assert res_max.max_sink_distance_cyc == 0
    assert res_max.scheduled_module is not None
    assert _op_result_order(res_max.scheduled_module) == ["%q_a", "%q_b", "%q_o1", "%q_o2"]

    # Barrier hard_barrier / barrier_set entry stops sinking entirely.
    barrier_ops = list(ops)
    barrier_ops[2] = replace(
        barrier_ops[2],
        attrs=(
            ("branch_class", "reset"),
            ("component_id", 0),
            ("error_cost", 1.0e-7),
            ("latency_cyc", 8),
        ),
    )
    barrier_mod = replace(
        sink_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(blocks=(replace(block, ops=tuple(barrier_ops)),)),
            ),
        ),
    )
    res_barrier = run_pass_qsink(barrier_mod, d_buf_cyc=14)
    assert res_barrier.passed
    assert res_barrier.moved_ops == 0
    assert res_barrier.scheduled_module is not None
    assert _op_result_order(res_barrier.scheduled_module) == ["%q_a", "%q_b", "%q_o1", "%q_o2"]

    barrier_override = run_pass_qsink(
        replace(
            sink_mod,
            profile=replace(
                sink_mod.profile,
                barrier_set=("live_cond_meas", "non_clifford", "reset", "pauli_deferred"),
            ),
        ),
        d_buf_cyc=14,
    )
    assert barrier_override.passed
    assert barrier_override.moved_ops == 0
    assert barrier_override.scheduled_module is not None
    assert _op_result_order(barrier_override.scheduled_module) == [
        "%q_a",
        "%q_b",
        "%q_o1",
        "%q_o2",
    ]

    # SSA dependency on cond_clifford result prevents reordering.
    dep_ops = list(ops)
    dep_ops[2] = replace(dep_ops[2], operands=("%q_b",))
    dep_ops[3] = replace(dep_ops[3], operands=("%q_o1",))
    dep_mod = replace(
        sink_mod,
        functions=(
            replace(
                fn,
                body=MlirRegion(blocks=(replace(block, ops=tuple(dep_ops)),)),
            ),
        ),
    )
    res_dep = run_pass_qsink(dep_mod, d_buf_cyc=14)
    assert res_dep.passed
    assert res_dep.moved_ops == 0
    assert res_dep.scheduled_module is not None
    assert _op_result_order(res_dep.scheduled_module) == ["%q_a", "%q_b", "%q_o1", "%q_o2"]

    # Invalid D_buf / malformed max_sink_cyc fail closed with structured diagnostics.
    bad_dbuf = run_pass_qsink(sink_mod, d_buf_cyc=0)
    assert not bad_dbuf.passed
    assert bad_dbuf.scheduled_module is None
    assert bad_dbuf.diagnostics[0].code == ErrorCode.V3_DBUF_TOO_SMALL
    for bad_max in (-1, True):
        bad_attrs = tuple(
            (k, cast(Any, bad_max) if k == "max_sink_cyc" else v) for k, v in cond_op.attrs
        )
        bad_mod = replace(
            sink_mod,
            functions=(
                replace(
                    fn,
                    body=MlirRegion(
                        blocks=(
                            replace(
                                block,
                                ops=(ops[0], replace(cond_op, attrs=bad_attrs), *ops[2:]),
                            ),
                        )
                    ),
                ),
            ),
        )
        bad_res = run_pass_qsink(bad_mod, d_buf_cyc=14)
        assert not bad_res.passed
        assert bad_res.scheduled_module is None
        assert bad_res.diagnostics[0].code == ErrorCode.PARSE_MLIR_SYNTAX

    # Gate integration: Pass 2 runs before Pass 3 and witness records all three passes.
    catalog = _make_catalog(base)
    gate_mod = _make_sinkable_function_module(base)
    gate_mod = replace(
        gate_mod,
        budget=replace(gate_mod.budget, sweep_candidates=((9, 400),)),
    )
    gate_fn = gate_mod.functions[0]
    gate_blk = gate_fn.body.blocks[0]
    gate_ops = list(gate_blk.ops)
    gate_cond = gate_ops[1]
    gate_cond_attrs = tuple((k, 9 if k == "max_sink_cyc" else v) for k, v in gate_cond.attrs)
    gate_mod = replace(
        gate_mod,
        functions=(
            replace(
                gate_fn,
                body=MlirRegion(
                    blocks=(
                        replace(
                            gate_blk,
                            ops=(
                                gate_ops[0],
                                replace(gate_cond, attrs=gate_cond_attrs),
                                *gate_ops[2:],
                            ),
                        ),
                    )
                ),
            ),
        ),
    )
    gate_res = run_admission_gate(gate_mod, catalog, artifact_scope="mlir_only")
    assert gate_res.passed, gate_res.diagnostics
    passes_raw = cast(list[dict[str, Any]], gate_res.witness["passes"])
    assert [item["name"] for item in passes_raw] == [
        "ltc-envelope-synth",
        "ltc-qsink-schedule",
        "ltc-hazard-verify",
    ]
    for item in passes_raw:
        assert str(item["dag_hash"]).startswith("sha256:")
        assert len(str(item["dag_hash"])) == 71
    assert passes_raw[1]["dag_hash"] != passes_raw[0]["dag_hash"]
    assert passes_raw[1]["dag_hash"] != passes_raw[2]["dag_hash"]
    assert validate_witness_bundle_schema(gate_res.witness) is None
    assert gate_res.stamped_bundle is not None
    assert (
        verify_artifacts(
            gate_res.stamped_bundle.stamped_mlir_text,
            witness_text=gate_res.stamped_bundle.stamped_witness_json,
        ).passed
        is True
    )

    # Malformed sinkable op rejects at stage="qsink" with schema-valid trace.
    bad_gate_mod = replace(
        _make_sinkable_function_module(base),
        budget=replace(base.budget, sweep_candidates=((9, 400),)),
    )
    bad_fn = bad_gate_mod.functions[0]
    bad_blk = bad_fn.body.blocks[0]
    bad_ops = list(bad_blk.ops)
    bad_ops[1] = replace(
        bad_ops[1],
        attrs=tuple((k, v) for k, v in bad_ops[1].attrs if k != "max_sink_cyc"),
    )
    bad_gate = replace(
        bad_gate_mod,
        functions=(
            replace(
                bad_fn,
                body=MlirRegion(blocks=(replace(bad_blk, ops=tuple(bad_ops)),)),
            ),
        ),
    )
    bad_gate_res = run_admission_gate(bad_gate, catalog, artifact_scope="mlir_only")
    assert not bad_gate_res.passed
    assert bad_gate_res.candidates_trace[0].stage == "qsink"
    assert bad_gate_res.candidates_trace[0].reason == ErrorCode.PARSE_MLIR_SYNTAX.value
    assert validate_witness_bundle_schema(bad_gate_res.witness) is None


def test_m4c_f3_catalog_profile_template_domains_fail_upfront() -> None:
    base = _load_golden_module()
    p9 = base.profile
    lut9 = base.template_lut
    zero_multiset = replace(
        p9,
        t_io_ns=0,
        t_dec0_ns=0,
        t_dec_table=(CleanDecodeRow(9, 18, 0),),
    )
    zero_lut = (
        TemplateEntry(0, "clean", 9, 18, 1.2e-9, 4.0e-6, 0),
        TemplateEntry(1, "bulk_1_data", 8, 20, 3.8e-9, 1.1e-5, 0),
        TemplateEntry(2, "edge_1_coupl", 7, 22, 1.2e-8, 3.4e-5, 0),
    )

    profile_variants: tuple[tuple[str, ProfileFingerprint], ...] = (
        ("bad_hash_short", replace(p9, profile_hash="sha256:deadbeef")),
        ("bad_hash_upper", replace(p9, profile_hash="sha256:" + "A" * 64)),
        ("bad_hash_prefix", replace(p9, profile_hash="md5:" + "a" * 64)),
        ("d_below_3", replace(p9, d=2)),
        ("d_too_large", replace(p9, d=9007199254740992)),
        ("machine_empty", replace(p9, machine="")),
        ("ctrl_fw_empty", replace(p9, ctrl_fw="")),
        ("dec_fw_empty", replace(p9, dec_fw="")),
        ("p_phys_zero", replace(p9, p_phys=0.0)),
        ("p_phys_above_one", replace(p9, p_phys=1.1)),
        ("p_phys_nan", replace(p9, p_phys=float("nan"))),
        ("tau_se_zero", replace(p9, tau_se_ns=0)),
        ("tau_se_bool", replace(p9, tau_se_ns=cast(Any, True))),
        ("t_io_negative", replace(p9, t_io_ns=-1)),
        ("t_dec0_too_large", replace(p9, t_dec0_ns=9007199254740992)),
        ("D_hw_zero", replace(p9, D_hw_max_cyc=0)),
        ("lambda_negative", replace(p9, lambda_fault_per_cyc=-1.0e-9)),
        ("lambda_nan", replace(p9, lambda_fault_per_cyc=float("nan"))),
        ("n_detect_negative", replace(p9, n_detect_cyc=-1)),
        ("t_solve_negative", replace(p9, t_solve_wc_ns=-1)),
        ("barriers_empty", replace(p9, barrier_set=())),
        ("barriers_duplicate", replace(p9, barrier_set=("reset", "reset"))),
        ("barriers_wrong_type", replace(p9, barrier_set=cast(Any, ["reset"]))),
        ("tdec_table_empty", replace(p9, t_dec_table=())),
        (
            "tdec_row_d_below_3",
            replace(
                p9,
                t_dec_table=(CleanDecodeRow(2, 6, 1672), *p9.t_dec_table),
            ),
        ),
        (
            "tdec_row_wcut_zero",
            replace(
                p9,
                t_dec_table=(CleanDecodeRow(9, 0, 6566),),
            ),
        ),
        (
            "tdec_row_negative_ns",
            replace(
                p9,
                t_dec_table=(CleanDecodeRow(9, 18, -1),),
            ),
        ),
    )
    for label, profile in profile_variants:
        with pytest.raises(LtcError) as exc_info:
            build_profile_catalog(
                {
                    profile.d: CatalogEntry(
                        profile=profile,
                        template_lut=lut9,
                        template_lut_sym=base.template_lut_sym,
                    )
                }
            )
        assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX, label

    template_variants: tuple[tuple[str, tuple[TemplateEntry, ...]], ...] = (
        ("lut_empty", ()),
        ("id_negative", (replace(lut9[0], id=-1), *lut9[1:])),
        ("kind_empty", (replace(lut9[0], kind=""), *lut9[1:])),
        ("d_eff_below_3", (replace(lut9[0], d_eff=2), *lut9[1:])),
        ("w_cut_zero", (replace(lut9[0], w_cut=0), *lut9[1:])),
        ("w_cut_too_large", (replace(lut9[0], w_cut=9007199254740992), *lut9[1:])),
        ("p_cyc_zero", (replace(lut9[0], p_cyc=0.0), *lut9[1:])),
        ("p_cyc_above_one", (replace(lut9[0], p_cyc=1.1), *lut9[1:])),
        ("p_cyc_nan", (replace(lut9[0], p_cyc=float("nan")), *lut9[1:])),
        ("d_eps_negative", (replace(lut9[0], d_eps_drop=-0.1), *lut9[1:])),
        ("d_eps_above_one", (replace(lut9[0], d_eps_drop=1.1), *lut9[1:])),
        ("d_eps_nan", (replace(lut9[0], d_eps_drop=float("nan")), *lut9[1:])),
        ("t_dec_negative", (replace(lut9[0], t_dec_ns=-1), *lut9[1:])),
        ("entry_wrong_type", (cast(Any, "not-a-template"),)),
    )
    for label, lut in template_variants:
        with pytest.raises(LtcError) as exc_info:
            build_profile_catalog(
                {
                    9: CatalogEntry(
                        profile=p9,
                        template_lut=lut,
                        template_lut_sym=base.template_lut_sym,
                    )
                }
            )
        assert exc_info.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX, label

    with pytest.raises(LtcError) as zero_dbuf_exc:
        build_profile_catalog(
            {
                9: CatalogEntry(
                    profile=zero_multiset,
                    template_lut=zero_lut,
                    template_lut_sym=base.template_lut_sym,
                )
            }
        )
    assert zero_dbuf_exc.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX
    assert zero_dbuf_exc.value.diagnostic.location == "profile_catalog[9].template_lut"

    with pytest.raises(LtcError) as bad_key_exc:
        build_profile_catalog(
            {2: CatalogEntry(profile=p9, template_lut=lut9, template_lut_sym=base.template_lut_sym)}
        )
    assert bad_key_exc.value.diagnostic.code in {
        ErrorCode.PARSE_MLIR_SYNTAX,
        ErrorCode.ADMIT_PROFILE_CATALOG_CONFLICT,
    }


def test_m4c_f3_gate_preconditions_fail_upfront_not_during_assembly() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)
    cat9 = build_profile_catalog(
        [
            CatalogEntry(
                profile=base.profile,
                template_lut=base.template_lut,
                template_lut_sym=base.template_lut_sym,
            )
        ]
    )

    def expect_gate_error(
        mod: MlirModule,
        expected_code: ErrorCode,
        label: str,
        *,
        scope: Any = "mlir_only",
    ) -> None:
        with pytest.raises(LtcError) as exc_info:
            run_admission_gate(mod, cat9, artifact_scope=scope)
        assert exc_info.value.diagnostic.code == expected_code, label
        assert exc_info.value.diagnostic.code not in {
            ErrorCode.WITNESS_POSTCONDITION_FAILED,
            ErrorCode.SCHEMA_VALIDATION_FAILED,
        }, label

    # Catalog used by build_profile_catalog must have 9 + template entries; cat9 built above.
    assert len(catalog) >= 4

    with pytest.raises(LtcError) as scope_exc:
        run_admission_gate(base, cat9, artifact_scope=cast(Any, "bad_scope"))
    assert scope_exc.value.diagnostic.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    profile_bad = (
        replace(base.profile, profile_hash="sha256:bad"),
        replace(base.profile, d=2),
        replace(base.profile, D_hw_max_cyc=0),
        replace(base.profile, p_phys=float("nan")),
    )
    for idx, prof in enumerate(profile_bad):
        expect_gate_error(
            replace(base, profile=prof),
            ErrorCode.PARSE_MLIR_SYNTAX,
            f"profile_{idx}",
        )

    # Module template_lut domain and zero-latency D_buf_cyc=0 fail upfront.
    bad_lut = (replace(base.template_lut[0], p_cyc=0.0), *base.template_lut[1:])
    expect_gate_error(
        replace(base, template_lut=bad_lut),
        ErrorCode.PARSE_MLIR_SYNTAX,
        "module_lut_p_cyc",
    )
    zero_prof = replace(base.profile, t_io_ns=0, t_dec0_ns=0)
    zero_lut = tuple(replace(t, t_dec_ns=0) for t in base.template_lut)
    expect_gate_error(
        replace(base, profile=zero_prof, template_lut=zero_lut),
        ErrorCode.PARSE_MLIR_SYNTAX,
        "module_zero_dbuf",
    )

    envelope_cases: tuple[tuple[str, Any, ErrorCode], ...] = (
        ("classes_empty", replace(base.envelope, classes=()), ErrorCode.V1_EMPTY_FAULT_CLASSES),
        (
            "classes_duplicate",
            replace(base.envelope, classes=cast(Any, ("data", "data"))),
            ErrorCode.V1_EMPTY_FAULT_CLASSES,
        ),
        (
            "classes_invalid",
            replace(base.envelope, classes=cast(Any, ("bogus",))),
            ErrorCode.V1_EMPTY_FAULT_CLASSES,
        ),
        ("k_resid_gt_kmax", replace(base.envelope, k_resid=4), ErrorCode.V1_INVALID_K_RESID),
        ("k_max_negative", replace(base.envelope, k_max=-1), ErrorCode.PARSE_MLIR_SYNTAX),
        ("c_max_zero", replace(base.envelope, c_max=0), ErrorCode.PARSE_MLIR_SYNTAX),
        (
            "reroute_invalid",
            replace(base.envelope, reroute_mode=cast(Any, "bogus")),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
        (
            "scope_invalid",
            replace(base.envelope, template_scope=cast(Any, "bogus")),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
    )
    for label, env, code in envelope_cases:
        expect_gate_error(replace(base, envelope=env), code, label)

    budget_cases: tuple[tuple[str, Any], ...] = (
        ("eps_max_zero", replace(base.budget, eps_max=0.0)),
        ("eps_max_negative", replace(base.budget, eps_max=-1.0)),
        ("eps_max_nan", replace(base.budget, eps_max=float("nan"))),
        ("eps_max_inf", replace(base.budget, eps_max=float("inf"))),
        ("alpha_zero", replace(base.budget, alpha_cut=0.0)),
        ("alpha_above_one", replace(base.budget, alpha_cut=1.1)),
        ("beta_zero", replace(base.budget, beta_fault=0.0)),
        ("beta_above_one", replace(base.budget, beta_fault=1.1)),
        ("objective_bad", replace(base.budget, sweep_objective=cast(Any, "bogus"))),
        ("candidate_d_below_3", replace(base.budget, sweep_candidates=((2, 400),))),
        (
            "candidate_d_too_large",
            replace(base.budget, sweep_candidates=((9007199254740992, 400),)),
        ),
        ("candidate_pool_negative", replace(base.budget, sweep_candidates=((9, -1),))),
        (
            "candidate_pool_too_large",
            replace(base.budget, sweep_candidates=((9, 9007199254740992),)),
        ),
        ("candidate_empty", replace(base.budget, sweep_candidates=())),
    )
    for label, bud in budget_cases:
        expect_gate_error(replace(base, budget=bud), ErrorCode.PARSE_MLIR_SYNTAX, label)

    policy_cases: tuple[tuple[str, Any], ...] = (
        ("select_bad", replace(base.policy, select=cast(Any, "bogus"))),
        ("batch_bad", replace(base.policy, batch_commit=cast(Any, "bogus"))),
        ("distill_bad", replace(base.policy, distill_trigger=cast(Any, "bogus"))),
        ("decay_bad", replace(base.policy, decay_model=cast(Any, "bogus"))),
        ("watermark_negative", replace(base.policy, watermark_pairs=-1)),
        ("watermark_bool", replace(base.policy, watermark_pairs=cast(Any, True))),
        ("f0_floor", replace(base.policy, f0_nominal=0.25)),
        ("f0_above_one", replace(base.policy, f0_nominal=1.1)),
        ("fcross_low", replace(base.policy, f_cross=0.2)),
        ("fdiscard_nan", replace(base.policy, f_discard=float("nan"))),
        ("tau_coh_zero", replace(base.policy, tau_coh_us=0.0)),
        ("tau_coh_nan", replace(base.policy, tau_coh_us=float("nan"))),
        ("link_zero", replace(base.policy, link_rate_hz=0.0)),
        ("link_inf", replace(base.policy, link_rate_hz=float("inf"))),
    )
    for label, pol in policy_cases:
        expect_gate_error(replace(base, policy=pol), ErrorCode.PARSE_MLIR_SYNTAX, label)

    gamma_cases: tuple[tuple[str, Any, ErrorCode], ...] = (
        (
            "timeout_gamma_above_one",
            replace(base.stall_model, gamma_timeout=1.5),
            ErrorCode.V9_STALL_CONTEXT_INVALID,
        ),
        (
            "timeout_gamma_zero",
            replace(base.stall_model, gamma_timeout=0.0),
            ErrorCode.V9_STALL_CONTEXT_INVALID,
        ),
        (
            "timeout_gamma_nan",
            replace(base.stall_model, gamma_timeout=float("nan")),
            ErrorCode.V9_STALL_CONTEXT_INVALID,
        ),
        (
            "timeout_gamma_missing",
            replace(base.stall_model, gamma_timeout=None),
            ErrorCode.V9_TIMEOUT_GAMMA_MISSING,
        ),
        (
            "timeout_wmax_missing",
            replace(base.stall_model, W_max_cyc=None),
            ErrorCode.V9_TIMEOUT_WMAX_MISSING,
        ),
        (
            "timeout_wmax_too_large",
            replace(base.stall_model, W_max_cyc=9007199254740992),
            ErrorCode.V9_STALL_CONTEXT_INVALID,
        ),
        (
            "timeout_gamma_stall_nonnull",
            replace(base.stall_model, gamma_stall=1.0e-3),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
        (
            "timeout_plugin_empty",
            replace(base.stall_model, plugin_id=""),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
        (
            "timeout_contention_empty",
            replace(base.stall_model, contention_group=""),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
        (
            "mode_invalid",
            replace(base.stall_model, mode=cast(Any, "bogus")),
            ErrorCode.PARSE_MLIR_SYNTAX,
        ),
    )
    for label, stall, code in gamma_cases:
        expect_gate_error(replace(base, stall_model=stall), code, label)

    prefill_bad = replace(
        base.stall_model,
        mode="prefill",
        plugin_id="builtin.prefill_v1",
        W_max_cyc=None,
        gamma_stall=None,
        gamma_timeout=1.0e-3,
    )
    expect_gate_error(
        replace(base, stall_model=prefill_bad),
        ErrorCode.PARSE_MLIR_SYNTAX,
        "prefill_gamma_timeout_nonnull",
    )

    corr_registry = StallPluginRegistry()
    corr_registry.register("custom.q", mode="correlated_queue_plugin")
    corr_bad = replace(
        base.stall_model,
        mode="correlated_queue_plugin",
        gamma_timeout=None,
        gamma_stall=1.5,
        plugin_id="custom.q",
    )
    corr_mod = replace(base, stall_model=corr_bad)
    with pytest.raises(LtcError) as corr_exc:
        run_admission_gate(corr_mod, cat9, artifact_scope="mlir_only", registry=corr_registry)
    assert corr_exc.value.diagnostic.code == ErrorCode.V9_STALL_CONTEXT_INVALID

    admitted_bad = (
        replace(base.admitted, D_buf_cyc=0),
        replace(base.admitted, T_prog_cyc=0),
        replace(base.admitted, profile_hash="sha256:bad"),
    )
    for idx, admitted in enumerate(admitted_bad):
        expect_gate_error(
            replace(base, admitted=admitted),
            ErrorCode.PARSE_MLIR_SYNTAX,
            f"admitted_{idx}",
        )
    expect_gate_error(
        replace(base, active_patches=0),
        ErrorCode.V1_INVALID_ACTIVE_PATCHES,
        "active_patches_zero",
    )
    expect_gate_error(
        replace(base, resid_tmpl_id=-1),
        ErrorCode.PARSE_MLIR_SYNTAX,
        "resid_tmpl_negative",
    )

    # Zero-ltc function computes T_prog_cyc=0 -> rejected upfront before assembly.
    q_ty = LqubitType("rotated_surface", 9, "xz")
    zero_tprog_fn = MlirFunc(
        sym_name="zero_tprog",
        params=(("%q0", q_ty),),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(),
                    ops=(MlirOp(op_name="func.return", results=(), operands=("%q0",), attrs=()),),
                ),
            )
        ),
    )
    with pytest.raises(LtcError) as tprog_exc:
        run_admission_gate(
            replace(base, functions=(zero_tprog_fn,)),
            cat9,
            artifact_scope="mlir_only",
        )
    assert tprog_exc.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX
    assert "T_prog_cyc" in tprog_exc.value.diagnostic.message

    # Overflow guards in objective/float helpers never escape as raw OverflowError.
    with pytest.raises(LtcError) as obj_exc:
        _compute_objective_value("min_t_prog", t_prog_cyc=10**400, eps_wc=0.1)
    assert obj_exc.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX
    with pytest.raises(LtcError) as prod_exc:
        _compute_objective_value(
            "min_t_prog_x_eps_wc",
            t_prog_cyc=9007199254740991,
            eps_wc=1.0e300,
        )
    assert prod_exc.value.diagnostic.code == ErrorCode.PARSE_MLIR_SYNTAX
    assert _finite_nonneg_float(10**400) is None
    assert _finite_any_float(10**400) is None
    assert _finite_nonneg_float(True) is None


def test_m4c_f4_verifier_exports_schema_validator_and_f5_tie_break_stages() -> None:
    assert validate_witness_bundle_schema is engine_validate_witness_bundle_schema
    valid_fixture = json.loads(
        (
            REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.witness.json"
        ).read_text(encoding="utf-8")
    )
    assert validate_witness_bundle_schema(cast(Any, valid_fixture)) is None
    invalid_fixture = dict(valid_fixture)
    invalid_fixture["verdict"] = "BOGUS"
    diag = validate_witness_bundle_schema(cast(Any, invalid_fixture))
    assert diag is not None
    assert diag.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    base = _load_golden_module()
    env = EnvelopeSynthResult(None, None, None, ())
    qsink = QsinkScheduleResult(base, 0, 0, ())
    haz = HazardVerifyResult(None, None, None, None, None, None, ())
    stall = StallEvaluationResult("timeout", 0, None, None, None, (), False)
    digest_a, digest_b = sorted((_digest("tie_profile_a"), _digest("tie_profile_b")))
    assert digest_a < digest_b

    def make_candidate(d_buf: int, digest: str) -> _FeasibleCandidate:
        entry = CatalogEntry(
            profile=replace(base.profile, profile_hash=digest),
            template_lut=base.template_lut,
            template_lut_sym=base.template_lut_sym,
        )
        return _FeasibleCandidate(
            d=9,
            pool=400,
            objective_value=1.0,
            d_buf_cyc=d_buf,
            entry=entry,
            env_result=env,
            qsink_result=qsink,
            hazard_result=haz,
            stall_result=stall,
            candidate_ir_hash=digest_a,
            qsink_dag_hash=digest_a,
            lut_hash=digest_a,
        )

    low_dbuf = make_candidate(13, digest_b)
    high_dbuf = make_candidate(14, digest_a)
    assert low_dbuf.sort_key() < high_dbuf.sort_key()
    assert min((high_dbuf, low_dbuf), key=lambda c: c.sort_key()) is low_dbuf

    same_dbuf_low_hash = make_candidate(14, digest_a)
    same_dbuf_high_hash = make_candidate(14, digest_b)
    assert same_dbuf_low_hash.sort_key() < same_dbuf_high_hash.sort_key()
    assert (
        min((same_dbuf_high_hash, same_dbuf_low_hash), key=lambda c: c.sort_key())
        is same_dbuf_low_hash
    )


@pytest.fixture
def admit_tmp() -> Iterator[Path]:
    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_m4c_") as raw:
            yield Path(raw)
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as raw:
            yield Path(raw)


def test_m4c_f2_cli_admit_end_to_end_and_error_paths(
    admit_tmp: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tmp_path = admit_tmp
    base = _load_golden_module()
    catalog = _make_catalog(base)
    circuit_path = VALID_MLIR
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"
    _write_json(catalog_path, _catalog_json(base, catalog))
    _write_json(
        budget_path,
        _budget_json(
            base,
            candidates=[[7, 150], [9, 400], [11, 600], [13, 400]],
        ),
    )
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    out_dir = tmp_path / "out"
    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0, capsys.readouterr().out
    payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert payload["verdict"] == "ADMIT"
    assert payload["selected_d"] == 9
    assert payload["selected_pool"] == 400
    assert payload["passes"] == [
        "ltc-envelope-synth",
        "ltc-qsink-schedule",
        "ltc-hazard-verify",
    ]
    files = cast(dict[str, Any], payload["files"])
    mlir_out = Path(cast(str, files["mlir"]))
    ll_out = Path(cast(str, files["qir_ll"]))
    bc_out = Path(cast(str, files["qir_bc"]))
    witness_out = Path(cast(str, files["witness"]))
    for path in (mlir_out, ll_out, bc_out, witness_out):
        assert path.is_file()
        assert b"\r\n" not in path.read_bytes()
    witness_obj = cast(dict[str, Any], json.loads(witness_out.read_text(encoding="utf-8")))
    assert validate_witness_bundle_schema(cast(Any, witness_obj)) is None
    assert [p["name"] for p in cast(list[dict[str, Any]], witness_obj["passes"])] == [
        "ltc-envelope-synth",
        "ltc-qsink-schedule",
        "ltc-hazard-verify",
    ]
    ver = verify_artifacts(
        mlir_out.read_text(encoding="utf-8"),
        witness_text=witness_out.read_text(encoding="utf-8"),
        qir_text=ll_out.read_text(encoding="utf-8"),
    )
    assert ver.passed, ver.diagnostics
    rc_verify = cli_main(
        [
            "verify",
            "--ir",
            str(mlir_out),
            "--witness",
            str(witness_out),
            "--qir",
            str(ll_out),
        ]
    )
    assert rc_verify == 0
    assert "PASS" in capsys.readouterr().out

    # mlir_only mode omits .ll/.bc and sets verified_qir_hash null.
    out_mlir_only = tmp_path / "out_mlir_only"
    budget_only = tmp_path / "budget_only.json"
    _write_json(budget_only, _budget_json(base, candidates=[[9, 400]]))
    rc_only = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_only),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_mlir_only),
            "--artifact-scope",
            "mlir_only",
            "--json",
        ]
    )
    assert rc_only == 0
    only_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    only_files = cast(dict[str, Any], only_payload["files"])
    assert only_files["qir_ll"] is None
    assert only_files["qir_bc"] is None
    assert Path(cast(str, only_files["mlir"])).is_file()
    assert not (out_mlir_only / f"{circuit_path.stem}.ll").exists()
    only_witness = cast(
        dict[str, Any],
        json.loads(Path(cast(str, only_files["witness"])).read_text(encoding="utf-8")),
    )
    assert only_witness["verified_qir_hash"] is None

    # Missing file -> CLI_IO_ERROR exit 2.
    rc_missing = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(tmp_path / "missing_catalog.json"),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(tmp_path / "out_missing"),
            "--json",
        ]
    )
    assert rc_missing == 2
    missing_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert missing_payload["verdict"] == "FAIL"
    assert missing_payload["diagnostics"][0]["code"] == "CLI_IO_ERROR"

    # Malformed JSON -> SCHEMA_VALIDATION_FAILED exit 1.
    malformed_budget = tmp_path / "malformed_budget.json"
    malformed_budget.write_text("{not-json\n", encoding="utf-8")
    rc_malformed = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(malformed_budget),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(tmp_path / "out_malformed"),
            "--json",
        ]
    )
    assert rc_malformed == 1
    malformed_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert malformed_payload["diagnostics"][0]["code"] == "SCHEMA_VALIDATION_FAILED"

    # Invalid catalog profile_hash fails upfront in catalog validation, not assembly.
    bad_catalog = _catalog_json(base, catalog)
    cast(dict[str, Any], bad_catalog["9"])["profile"]["profile_hash"] = "sha256:bad"
    bad_catalog_path = tmp_path / "bad_catalog.json"
    _write_json(bad_catalog_path, bad_catalog)
    rc_bad_cat = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(bad_catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(tmp_path / "out_bad_cat"),
            "--json",
        ]
    )
    assert rc_bad_cat == 1
    bad_cat_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert bad_cat_payload["diagnostics"][0]["code"] == "PARSE_MLIR_SYNTAX"

    # All candidates rejected -> REJECT exit 1 with schema-valid signed reject witness.
    reject_budget = tmp_path / "reject_budget.json"
    _write_json(reject_budget, _budget_json(base, candidates=[[7, 150]]))
    reject_out = tmp_path / "out_reject"
    rc_reject = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(reject_budget),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(reject_out),
            "--json",
        ]
    )
    assert rc_reject == 1
    reject_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert reject_payload["verdict"] == "REJECT"
    assert reject_payload["diagnostics"][0]["code"] == "ADMIT_NO_FEASIBLE_CANDIDATE"
    reject_witness_path = Path(cast(str, reject_payload["witness"]))
    reject_witness = cast(
        dict[str, Any], json.loads(reject_witness_path.read_text(encoding="utf-8"))
    )
    assert reject_witness["verdict"] == "REJECT"
    assert validate_witness_bundle_schema(cast(Any, reject_witness)) is None


def test_m4c_remediation_modules_have_no_forbidden_imports() -> None:
    targets = (
        "gate.py",
        "pipeline.py",
        "pass_envelope.py",
        "pass_qsink.py",
        "pass_hazard.py",
        "stall_models.py",
        "witness.py",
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


def test_m4c_r1_custom_timeout_and_prefill_plugin_results_validated() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)
    one_mod = replace(base, budget=replace(base.budget, sweep_candidates=((9, 400),)))

    # 1. timeout custom handler violating pr > gamma_timeout is rejected at stage='stall'
    def _timeout_pr_high(**kwargs: Any) -> StallEvaluationResult:
        r_cyc = float(kwargs["r_cyc_resid"])
        k = int(kwargs["k_merges"])
        w = int(kwargs["stall_model"].W_max_cyc)
        return StallEvaluationResult(
            mode="timeout",
            k_merges=k,
            wait_hazard_det=float(k) * float(w) * r_cyc,
            pr_any_timeout=0.5,
            t_expire_cyc=None,
            diagnostics=(),
        )

    reg_pr_high = StallPluginRegistry()
    reg_pr_high.register("custom.timeout_bad_pr", _timeout_pr_high, mode="timeout")
    mod_pr_high = replace(
        one_mod, stall_model=replace(one_mod.stall_model, plugin_id="custom.timeout_bad_pr")
    )
    res_pr_high = run_admission_gate(
        mod_pr_high, catalog, artifact_scope="mlir_only", registry=reg_pr_high
    )
    assert res_pr_high.verdict == "REJECT"
    assert res_pr_high.candidates_trace[0].stage == "stall"
    assert res_pr_high.candidates_trace[0].reason == ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK.value

    # 2. timeout custom handler returning fabricated wait_hazard_det, None, NaN, or wrong k_merges
    for bad_result in (
        StallEvaluationResult(
            mode="timeout",
            k_merges=1,
            wait_hazard_det=999.0,
            pr_any_timeout=0.0004,
            t_expire_cyc=None,
            diagnostics=(),
        ),
        StallEvaluationResult(
            mode="timeout",
            k_merges=1,
            wait_hazard_det=None,
            pr_any_timeout=0.0004,
            t_expire_cyc=None,
            diagnostics=(),
        ),
        StallEvaluationResult(
            mode="timeout",
            k_merges=1,
            wait_hazard_det=0.0,
            pr_any_timeout=None,
            t_expire_cyc=None,
            diagnostics=(),
        ),
        StallEvaluationResult(
            mode="timeout",
            k_merges=1,
            wait_hazard_det=0.0,
            pr_any_timeout=float("nan"),
            t_expire_cyc=None,
            diagnostics=(),
        ),
        StallEvaluationResult(
            mode="timeout",
            k_merges=99,
            wait_hazard_det=0.0,
            pr_any_timeout=0.0004,
            t_expire_cyc=None,
            diagnostics=(),
        ),
    ):
        reg_bad = StallPluginRegistry()

        def _timeout_bad(
            _res: StallEvaluationResult = bad_result, **_kwargs: Any
        ) -> StallEvaluationResult:
            return _res

        reg_bad.register("custom.timeout_bad", _timeout_bad, mode="timeout")
        mod_bad = replace(
            one_mod, stall_model=replace(one_mod.stall_model, plugin_id="custom.timeout_bad")
        )
        res_bad = run_admission_gate(mod_bad, catalog, artifact_scope="mlir_only", registry=reg_bad)
        assert res_bad.verdict == "REJECT"
        assert res_bad.candidates_trace[0].stage == "stall"
        assert res_bad.candidates_trace[0].reason == ErrorCode.STALL_PLUGIN_ERROR.value

    # 3. Valid custom timeout handler matching deterministic wait_hazard_det succeeds
    def _timeout_good(**kwargs: Any) -> StallEvaluationResult:
        r_cyc = float(kwargs["r_cyc_resid"])
        k = int(kwargs["k_merges"])
        w = int(kwargs["stall_model"].W_max_cyc)
        return StallEvaluationResult(
            mode="timeout",
            k_merges=k,
            wait_hazard_det=float(k) * float(w) * r_cyc,
            pr_any_timeout=0.0004,
            t_expire_cyc=None,
            diagnostics=(),
        )

    reg_good = StallPluginRegistry()
    reg_good.register("custom.timeout_good", _timeout_good, mode="timeout")
    mod_good = replace(
        one_mod, stall_model=replace(one_mod.stall_model, plugin_id="custom.timeout_good")
    )
    res_good = run_admission_gate(mod_good, catalog, artifact_scope="mlir_only", registry=reg_good)
    assert res_good.verdict == "ADMIT"

    # 4. Custom prefill handler returning fabricated t_expire_cyc=0 is rejected with STALL_PLUGIN_ERROR
    prefill_stall = replace(
        one_mod.stall_model,
        mode="prefill",
        W_max_cyc=None,
        gamma_timeout=None,
        gamma_stall=None,
        plugin_id="custom.prefill_bad",
    )

    def _prefill_bad(**kwargs: Any) -> StallEvaluationResult:
        return StallEvaluationResult(
            mode="prefill",
            k_merges=int(kwargs["k_merges"]),
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=0,
            diagnostics=(),
        )

    reg_pf_bad = StallPluginRegistry()
    reg_pf_bad.register("custom.prefill_bad", _prefill_bad, mode="prefill")
    res_pf_bad = run_admission_gate(
        replace(one_mod, stall_model=prefill_stall),
        catalog,
        artifact_scope="mlir_only",
        registry=reg_pf_bad,
    )
    assert res_pf_bad.verdict == "REJECT"
    assert res_pf_bad.candidates_trace[0].stage == "stall"
    assert res_pf_bad.candidates_trace[0].reason == ErrorCode.STALL_PLUGIN_ERROR.value

    def _prefill_good(**kwargs: Any) -> StallEvaluationResult:
        ttl = compute_t_expire_cyc(kwargs["policy"], kwargs["profile"].tau_se_ns)
        return StallEvaluationResult(
            mode="prefill",
            k_merges=int(kwargs["k_merges"]),
            wait_hazard_det=None,
            pr_any_timeout=None,
            t_expire_cyc=ttl,
            diagnostics=(),
        )

    reg_pf_good = StallPluginRegistry()
    reg_pf_good.register("custom.prefill_good", _prefill_good, mode="prefill")
    res_pf_good = run_admission_gate(
        replace(one_mod, stall_model=replace(prefill_stall, plugin_id="custom.prefill_good")),
        catalog,
        artifact_scope="mlir_only",
        registry=reg_pf_good,
    )
    assert res_pf_good.verdict == "ADMIT"

    # 5. Verifier defense-in-depth rejects tampered timeout witness pr_any_timeout and wait_hazard_det
    assert res_good.stamped_bundle is not None
    tampered_pr = json.loads(res_good.stamped_bundle.stamped_witness_json)
    tampered_pr["selected"]["stall_verdict"]["pr_any_timeout"] = 0.5
    tampered_pr["witness_hash"] = compute_witness_hash(tampered_pr)
    old_hash = res_good.stamped_bundle.witness_hash
    ver_pr = verify_artifacts(
        res_good.stamped_bundle.stamped_mlir_text.replace(old_hash, tampered_pr["witness_hash"]),
        witness_text=json.dumps(tampered_pr),
    )
    assert not ver_pr.passed
    assert ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK in {d.code for d in ver_pr.diagnostics}

    tampered_wait = json.loads(res_good.stamped_bundle.stamped_witness_json)
    tampered_wait["selected"]["stall_verdict"]["wait_hazard_det"] = 999.0
    tampered_wait["witness_hash"] = compute_witness_hash(tampered_wait)
    ver_wait = verify_artifacts(
        res_good.stamped_bundle.stamped_mlir_text.replace(old_hash, tampered_wait["witness_hash"]),
        witness_text=json.dumps(tampered_wait),
    )
    assert not ver_wait.passed
    assert ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK in {d.code for d in ver_wait.diagnostics}

    tampered_zero = json.loads(res_good.stamped_bundle.stamped_witness_json)
    tampered_zero["selected"]["stall_verdict"]["wait_hazard_det"] = 0.0
    tampered_zero["witness_hash"] = compute_witness_hash(tampered_zero)
    ver_zero = verify_artifacts(
        res_good.stamped_bundle.stamped_mlir_text.replace(old_hash, tampered_zero["witness_hash"]),
        witness_text=json.dumps(tampered_zero),
    )
    assert not ver_zero.passed
    assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in ver_zero.diagnostics}


def test_m4c_r2_cli_huge_json_integer_overflow_fails_structured(
    admit_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tmp_path = admit_tmp
    huge = 10**400
    with pytest.raises(LtcError) as exc_info:
        _expect_float(huge, location="profile.p_phys")
    assert exc_info.value.diagnostic.code == ErrorCode.SCHEMA_VALIDATION_FAILED

    base = _load_golden_module()
    circuit_path = tmp_path / "c.mlir"
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"
    out_dir = tmp_path / "out"

    circuit_path.write_text(VALID_MLIR.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(catalog_path, _catalog_json(base, _make_catalog(base)))
    bad_budget = _budget_json(base)
    bad_budget["eps_max"] = huge
    _write_json(budget_path, bad_budget)
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 1
    err_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert err_payload["verdict"] == "FAIL"
    assert err_payload["diagnostics"][0]["code"] == ErrorCode.SCHEMA_VALIDATION_FAILED.value


def test_m4c_r3_qsink_barrier_designated_sinkable_op_not_moved() -> None:
    base = _load_golden_module()
    q_ty = base.functions[0].params[0][1]
    cond_ty: LtcType = "i1"

    sinkable_op = MlirOp(
        op_name="ltc.cond_clifford",
        results=(("%q1", q_ty),),
        operands=("%q0", "%c"),
        attrs=(
            ("branch_class", "clifford_sinkable"),
            ("component_id", 0),
            ("error_cost", 1.0e-7),
            ("gate", "X"),
            ("latency_cyc", 2),
            ("max_sink_cyc", 12),
        ),
    )
    independent_op = MlirOp(
        op_name="ltc.patch_rotate",
        results=(("%q2", q_ty),),
        operands=("%q_other",),
        attrs=(
            ("branch_class", "pauli_deferred"),
            ("component_id", 0),
            ("error_cost", 1.0e-7),
            ("latency_cyc", 5),
        ),
    )
    ret_op = MlirOp(op_name="func.return", results=(), operands=("%q1",), attrs=())

    fn_params: tuple[tuple[str, LtcType], ...] = (
        ("%q0", q_ty),
        ("%q_other", q_ty),
        ("%c", cond_ty),
    )
    fn = MlirFunc(
        sym_name="qsink_barrier_test",
        params=fn_params,
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=fn_params,
                    ops=(sinkable_op, independent_op, ret_op),
                ),
            )
        ),
    )
    mod = replace(base, functions=(fn,))

    moved_default = run_pass_qsink(mod, d_buf_cyc=14, barrier_set=("hard_barrier", "reset"))
    assert moved_default.passed
    assert moved_default.moved_ops == 1

    for custom_barriers in (
        ("clifford_sinkable",),
        ("ltc.cond_clifford",),
        ("live_cond_meas", "non_clifford", "reset", "clifford_sinkable"),
    ):
        frozen = run_pass_qsink(mod, d_buf_cyc=14, barrier_set=custom_barriers)
        assert frozen.passed
        assert frozen.moved_ops == 0
        assert frozen.max_sink_distance_cyc == 0
        assert frozen.scheduled_module is not None
        assert [op.op_name for op in frozen.scheduled_module.functions[0].body.blocks[0].ops] == [
            "ltc.cond_clifford",
            "ltc.patch_rotate",
            "func.return",
        ]


def test_m4c_r4_catalog_hash_invariant_to_unordered_fields() -> None:
    base = _load_golden_module()
    base_cat = _make_catalog(base)
    baseline_hash = compute_profile_catalog_hash(base_cat)

    # Reverse barrier_set, t_dec_table, and template_lut order in catalog entries.
    reordered_entries: dict[int, CatalogEntry] = {}
    for d, entry in reversed(list(base_cat.entries_by_d.items())):
        reordered_entries[d] = CatalogEntry(
            profile=replace(
                entry.profile,
                barrier_set=tuple(reversed(entry.profile.barrier_set)),
                t_dec_table=tuple(reversed(entry.profile.t_dec_table)),
            ),
            template_lut=tuple(reversed(entry.template_lut)),
            template_lut_sym=entry.template_lut_sym,
        )
    reordered_cat = build_profile_catalog(reordered_entries)
    assert compute_profile_catalog_hash(reordered_cat) == baseline_hash

    # envelope.classes canonical order in emitted witness
    mod_rev_classes = replace(
        base,
        envelope=replace(base.envelope, classes=cast(Any, tuple(reversed(base.envelope.classes)))),
        budget=replace(base.budget, sweep_candidates=((9, 400),)),
    )
    res_rev = run_admission_gate(mod_rev_classes, reordered_cat, artifact_scope="mlir_only")
    assert res_rev.passed
    inputs_map = cast(dict[str, Any], res_rev.witness["inputs"])
    assert inputs_map["profile_catalog_hash"] == baseline_hash
    assert inputs_map["envelope"]["classes"] == ["ancilla", "coupler", "data"]


def test_m4c_r5_cli_admit_pre_verifies_and_cleans_up_partial_writes(
    admit_tmp: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cli_module = importlib.import_module("qt_ltc.cli.main")
    tmp_path = admit_tmp
    base = _load_golden_module()
    circuit_path = tmp_path / "c.mlir"
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"

    circuit_path.write_text(VALID_MLIR.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(catalog_path, _catalog_json(base, _make_catalog(base)))
    _write_json(budget_path, _budget_json(base, candidates=[[9, 400]]))
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    # 1. Fail self-verification before writing -> out_dir remains untouched
    out_pre_fail = tmp_path / "out_pre_fail"

    def _fail_verify(*args: Any, **kwargs: Any) -> Any:
        from qt_ltc.core.errors import VerificationResult

        return VerificationResult(
            passed=False,
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.V10C_FIELD_DRIFT,
                    invariant="V10c",
                    message="injected failure",
                ),
            ),
        )

    monkeypatch.setattr(cli_module, "verify_artifacts", _fail_verify)
    rc_pre = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_pre_fail),
        ]
    )
    assert rc_pre == 1
    assert not out_pre_fail.exists()

    # 2. Succeed verification, fail second file write -> already-written .mlir is cleaned up
    monkeypatch.undo()
    out_write_fail = tmp_path / "out_write_fail"
    real_write = cli_module._write_output_file
    calls = 0

    def _fail_second_write(path: Path, data: bytes) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                "injected disk full",
                location=str(path),
            )
        real_write(path, data)

    monkeypatch.setattr(cli_module, "_write_output_file", _fail_second_write)
    rc_write = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_write_fail),
        ]
    )
    assert rc_write == 2
    assert not out_write_fail.exists()


def test_m4c_r6_docs_reconcile_admit_mlir_circuit_and_synth_lut() -> None:
    arch = (REPO_ROOT / "docs" / "ARCHITECTURE.md").read_text(encoding="utf-8")
    roadmap = (REPO_ROOT / "docs" / "ROADMAP.md").read_text(encoding="utf-8")
    assert "--circuit <dag.mlir>" in arch
    assert "--circuit <dag.mlir>" in roadmap
    assert "<dag_or_stim>" not in roadmap
    assert "qt-ltc synth-lut" in arch
    assert "qt-ltc synth-lut" in roadmap


def _resign_golden_witness(
    mlir_text: str,
    old_witness_hash: str,
    witness: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    new_hash = compute_witness_hash(cast(Any, witness))
    witness["witness_hash"] = new_hash
    return mlir_text.replace(old_witness_hash, new_hash), witness


def test_m4c_r1b_paired_tamper_stall_verdict_anchored_to_authoritative_ir() -> None:
    mlir_text = VALID_MLIR.read_text(encoding="utf-8")
    witness = cast(
        dict[str, Any],
        json.loads(
            (
                REPO_ROOT
                / "tests"
                / "fixtures"
                / "valid"
                / "distributed_t_gadget_tail.witness.json"
            ).read_text(encoding="utf-8")
        ),
    )
    old_hash = str(witness["witness_hash"])

    # 1. Paired gamma_timeout=1.0 + pr_any_timeout=0.5 against MLIR gamma_timeout=0.001.
    tampered_pr = json.loads(json.dumps(witness))
    stall_pr = cast(dict[str, Any], tampered_pr["selected"]["stall_verdict"])
    stall_pr["gamma_timeout"] = 1.0
    stall_pr["pr_any_timeout"] = 0.5
    mlir_pr, witness_pr = _resign_golden_witness(mlir_text, old_hash, tampered_pr)
    ver_pr = verify_artifacts(mlir_pr, witness_text=json.dumps(witness_pr))
    assert not ver_pr.passed
    codes_pr = {d.code for d in ver_pr.diagnostics}
    assert ErrorCode.V10C_FIELD_DRIFT in codes_pr
    assert ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK in codes_pr
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes_pr
    assert ErrorCode.V10B_IR_HASH_MISMATCH not in codes_pr

    # 2. Paired W_max_cyc=1 + wait_hazard_det=K*1*r against MLIR W_max_cyc=900.
    tampered_w = json.loads(json.dumps(witness))
    stall_w = cast(dict[str, Any], tampered_w["selected"]["stall_verdict"])
    k_merges = int(stall_w["K_merges"])
    r_cyc = 50.0 * 3.8e-9  # active_patches * resid template p_cyc
    stall_w["W_max_cyc"] = 1
    stall_w["wait_hazard_det"] = float(k_merges) * 1.0 * r_cyc
    mlir_w, witness_w = _resign_golden_witness(mlir_text, old_hash, tampered_w)
    ver_w = verify_artifacts(mlir_w, witness_text=json.dumps(witness_w))
    assert not ver_w.passed
    codes_w = {d.code for d in ver_w.diagnostics}
    assert ErrorCode.V10C_FIELD_DRIFT in codes_w
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes_w
    assert ErrorCode.V10B_IR_HASH_MISMATCH not in codes_w

    # 3. Swapped stall_verdict.mode (prefill verdict on a timeout MLIR module).
    tampered_mode = json.loads(json.dumps(witness))
    selected_mode = cast(dict[str, Any], tampered_mode["selected"])
    selected_mode["stall_verdict"] = {
        "mode": "prefill",
        "K_merges": 1,
        "required_pool": 153,
        "t_expire_cyc": 3494,
        "last_merge_end_cyc": 45,
        "passed": True,
    }
    mlir_mode, witness_mode = _resign_golden_witness(mlir_text, old_hash, tampered_mode)
    ver_mode = verify_artifacts(mlir_mode, witness_text=json.dumps(witness_mode))
    assert not ver_mode.passed
    codes_mode = {d.code for d in ver_mode.diagnostics}
    assert ErrorCode.V10C_FIELD_DRIFT in codes_mode
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes_mode
    assert ErrorCode.V10B_IR_HASH_MISMATCH not in codes_mode
    assert ErrorCode.SCHEMA_VALIDATION_FAILED not in codes_mode


def test_m4c_r1b_prefill_and_correlated_verdict_anchors() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)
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
        budget=replace(base.budget, sweep_candidates=((9, 200),)),
    )
    prefill_res = run_admission_gate(prefill_mod, catalog, artifact_scope="mlir_only")
    assert prefill_res.passed and prefill_res.stamped_bundle is not None
    prefill_bundle = prefill_res.stamped_bundle
    prefill_tampers: tuple[tuple[str, Any], ...] = (
        ("K_merges", 0),
        ("required_pool", 999),
        ("last_merge_end_cyc", 999),
    )
    for field_name, tampered_value in prefill_tampers:
        tampered = cast(dict[str, Any], json.loads(prefill_bundle.stamped_witness_json))
        prefill_verdict = cast(
            dict[str, Any], cast(dict[str, Any], tampered["selected"])["stall_verdict"]
        )
        prefill_verdict[field_name] = tampered_value
        new_hash = compute_witness_hash(cast(Any, tampered))
        tampered["witness_hash"] = new_hash
        ver = verify_artifacts(
            prefill_bundle.stamped_mlir_text.replace(prefill_bundle.witness_hash, new_hash),
            witness_text=json.dumps(tampered),
        )
        assert not ver.passed, field_name
        assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in ver.diagnostics}, field_name

    plugin_mod, plugin_catalog = _correlated_case()
    corr_res = _run_correlated_result(
        plugin_mod,
        plugin_catalog,
        result=StallEvaluationResult(
            mode="correlated_queue_plugin",
            k_merges=1,
            wait_hazard_det=None,
            pr_any_timeout=0.0002,
            t_expire_cyc=None,
            diagnostics=(),
            soundness_certified=True,
        ),
    )
    assert corr_res.passed and corr_res.stamped_bundle is not None
    corr_bundle = corr_res.stamped_bundle
    corr_tampers: tuple[tuple[str, Any], ...] = (
        ("plugin_id", "other.plugin"),
        ("gamma_stall", 0.002),
    )
    for field_name, tampered_value in corr_tampers:
        tampered = cast(dict[str, Any], json.loads(corr_bundle.stamped_witness_json))
        corr_verdict = cast(
            dict[str, Any], cast(dict[str, Any], tampered["selected"])["stall_verdict"]
        )
        corr_verdict[field_name] = tampered_value
        new_hash = compute_witness_hash(cast(Any, tampered))
        tampered["witness_hash"] = new_hash
        ver = verify_artifacts(
            corr_bundle.stamped_mlir_text.replace(corr_bundle.witness_hash, new_hash),
            witness_text=json.dumps(tampered),
        )
        assert not ver.passed, field_name
        assert ErrorCode.V10C_FIELD_DRIFT in {d.code for d in ver.diagnostics}, field_name


def test_m4c_r1c_admitted_stall_verdict_requires_passed_certification_and_tail_bound() -> None:
    mlir_text = VALID_MLIR.read_text(encoding="utf-8")
    witness = cast(
        dict[str, Any],
        json.loads(
            (
                REPO_ROOT
                / "tests"
                / "fixtures"
                / "valid"
                / "distributed_t_gadget_tail.witness.json"
            ).read_text(encoding="utf-8")
        ),
    )
    old_hash = str(witness["witness_hash"])

    tampered_passed = json.loads(json.dumps(witness))
    timeout_verdict = cast(
        dict[str, Any], cast(dict[str, Any], tampered_passed["selected"])["stall_verdict"]
    )
    timeout_verdict["passed"] = False
    mlir_passed, witness_passed = _resign_golden_witness(mlir_text, old_hash, tampered_passed)
    ver_passed = verify_artifacts(mlir_passed, witness_text=json.dumps(witness_passed))
    assert not ver_passed.passed
    codes_passed = {d.code for d in ver_passed.diagnostics}
    assert ErrorCode.V10C_FIELD_DRIFT in codes_passed
    assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes_passed
    assert ErrorCode.V10B_IR_HASH_MISMATCH not in codes_passed

    plugin_mod, catalog = _correlated_case()
    corr_res = _run_correlated_result(
        plugin_mod,
        catalog,
        result=StallEvaluationResult(
            mode="correlated_queue_plugin",
            k_merges=1,
            wait_hazard_det=None,
            pr_any_timeout=0.0002,
            t_expire_cyc=None,
            diagnostics=(),
            soundness_certified=True,
        ),
    )
    assert corr_res.passed and corr_res.stamped_bundle is not None
    corr_bundle = corr_res.stamped_bundle

    correlated_tampers: tuple[tuple[str, Any, ErrorCode], ...] = (
        ("tail_prob_upper", 0.5, ErrorCode.V9_STALL_CONTEXT_INVALID),
        ("soundness_certified", False, ErrorCode.V10C_FIELD_DRIFT),
        ("passed", False, ErrorCode.V10C_FIELD_DRIFT),
    )
    for field_name, tampered_value, expected_code in correlated_tampers:
        tampered = cast(dict[str, Any], json.loads(corr_bundle.stamped_witness_json))
        corr_verdict = cast(
            dict[str, Any], cast(dict[str, Any], tampered["selected"])["stall_verdict"]
        )
        corr_verdict[field_name] = tampered_value
        new_hash = compute_witness_hash(cast(Any, tampered))
        tampered["witness_hash"] = new_hash
        ver = verify_artifacts(
            corr_bundle.stamped_mlir_text.replace(corr_bundle.witness_hash, new_hash),
            witness_text=json.dumps(tampered),
        )
        assert not ver.passed, field_name
        codes = {d.code for d in ver.diagnostics}
        assert expected_code in codes, (field_name, codes)
        assert ErrorCode.V10A_WITNESS_HASH_MISMATCH not in codes, field_name
        assert ErrorCode.V10B_IR_HASH_MISMATCH not in codes, field_name


def test_m4c_r1d_gate_timeout_tolerance_matches_v10c() -> None:
    base = _load_golden_module()
    catalog = _make_catalog(base)
    one_mod = replace(base, budget=replace(base.budget, sweep_candidates=((9, 400),)))

    def _shifted_handler(delta: float) -> Any:
        def _handler(**kwargs: Any) -> StallEvaluationResult:
            r_cyc = float(kwargs["r_cyc_resid"])
            k = int(kwargs["k_merges"])
            w = int(kwargs["stall_model"].W_max_cyc)
            return StallEvaluationResult(
                mode="timeout",
                k_merges=k,
                wait_hazard_det=float(k) * float(w) * r_cyc + delta,
                pr_any_timeout=0.0004,
                t_expire_cyc=None,
                diagnostics=(),
            )

        return _handler

    for delta, should_admit in ((5e-16, True), (5e-13, False)):
        registry = StallPluginRegistry()
        registry.register("custom.timeout_shifted", _shifted_handler(delta), mode="timeout")
        shifted_mod = replace(
            one_mod,
            stall_model=replace(one_mod.stall_model, plugin_id="custom.timeout_shifted"),
        )
        res = run_admission_gate(
            shifted_mod,
            catalog,
            artifact_scope="mlir_only",
            registry=registry,
        )
        if should_admit:
            assert res.verdict == "ADMIT", delta
            assert res.stamped_bundle is not None
            ver = verify_artifacts(
                res.stamped_bundle.stamped_mlir_text,
                witness_text=res.stamped_bundle.stamped_witness_json,
            )
            assert ver.passed, (delta, ver.diagnostics)
        else:
            assert res.verdict == "REJECT", delta
            assert res.candidates_trace[0].stage == "stall", delta
            assert res.candidates_trace[0].reason == ErrorCode.STALL_PLUGIN_ERROR.value, delta


def test_m4c_r5b_mid_write_cli_failure_cleans_partial_and_siblings(
    admit_tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_module = importlib.import_module("qt_ltc.cli.main")
    tmp_path = admit_tmp
    base = _load_golden_module()
    circuit_path = tmp_path / "c.mlir"
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"
    out_dir = tmp_path / "nested" / "deeper" / "out_mid_write"

    circuit_path.write_text(VALID_MLIR.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(catalog_path, _catalog_json(base, _make_catalog(base)))
    _write_json(budget_path, _budget_json(base, candidates=[[9, 400]]))
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    real_replace = cli_module.os.replace

    def _failing_replace(src: Any, dst: Any) -> None:
        dst_path = Path(dst)
        if dst_path.name.endswith(".witness.json"):
            # Simulate a midway partial target write before OSError fires.
            dst_path.write_bytes(b'{"partial":')
            raise OSError("injected mid-write failure")
        real_replace(src, dst)

    monkeypatch.setattr(cli_module.os, "replace", _failing_replace)
    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    payload = cast(dict[str, Any], json.loads(captured.out))
    assert payload["verdict"] == "FAIL"
    assert payload["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert not out_dir.exists()
    assert not (tmp_path / "nested").exists()
    assert not any(path.name.endswith(".tmp") for path in tmp_path.iterdir())
    assert not (out_dir / f"{circuit_path.stem}.mlir").exists()
    assert not (out_dir / f"{circuit_path.stem}.witness.json").exists()


def test_m4c_r5c_pre_existing_outputs_preserved_on_mid_write_failure(
    admit_tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cli_module = importlib.import_module("qt_ltc.cli.main")
    tmp_path = admit_tmp
    base = _load_golden_module()
    circuit_path = tmp_path / "c.mlir"
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"
    out_dir = tmp_path / "out_preexisting"
    out_dir.mkdir()

    circuit_path.write_text(VALID_MLIR.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(catalog_path, _catalog_json(base, _make_catalog(base)))
    _write_json(budget_path, _budget_json(base, candidates=[[9, 400]]))
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    prior_mlir = b"# prior mlir output\n"
    prior_witness = b'{"prior": true}\n'
    mlir_target = out_dir / f"{circuit_path.stem}.mlir"
    witness_target = out_dir / f"{circuit_path.stem}.witness.json"
    mlir_target.write_bytes(prior_mlir)
    witness_target.write_bytes(prior_witness)

    real_replace = cli_module.os.replace
    failures = {"count": 0}

    def _one_shot_failing_replace(src: Any, dst: Any) -> None:
        dst_path = Path(dst)
        if dst_path.name.endswith(".witness.json") and failures["count"] == 0:
            failures["count"] += 1
            dst_path.write_bytes(b'{"partial":')
            raise OSError("injected mid-write failure")
        real_replace(src, dst)

    monkeypatch.setattr(cli_module.os, "replace", _one_shot_failing_replace)
    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 2
    payload = cast(dict[str, Any], json.loads(captured.out))
    assert payload["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert out_dir.exists()
    assert mlir_target.read_bytes() == prior_mlir
    assert witness_target.read_bytes() == prior_witness
    assert not any(path.name.endswith(".tmp") for path in out_dir.iterdir())
    assert not (out_dir / f"{circuit_path.stem}.ll").exists()
    assert not (out_dir / f"{circuit_path.stem}.bc").exists()


def test_m4c_r5c_temp_write_failure_preserves_existing_target(
    admit_tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cli_module = importlib.import_module("qt_ltc.cli.main")
    target = admit_tmp / "existing.mlir"
    target.write_bytes(b"prior bytes")
    real_write_bytes = Path.write_bytes

    def _failing_write_bytes(self: Path, data: bytes) -> int:
        if self.name.endswith(".tmp"):
            raise OSError("injected temp write failure")
        return real_write_bytes(self, data)

    monkeypatch.setattr(Path, "write_bytes", _failing_write_bytes)
    with pytest.raises(LtcError) as exc_info:
        cli_module._write_output_file(target, b"replacement bytes")
    assert exc_info.value.diagnostic.code == ErrorCode.CLI_IO_ERROR
    assert target.read_bytes() == b"prior bytes"
    assert not any(path.name.endswith(".tmp") for path in admit_tmp.iterdir())


def test_m4c_r5d_mlir_only_ignores_non_target_directory_paths(
    admit_tmp: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tmp_path = admit_tmp
    base = _load_golden_module()
    circuit_path = tmp_path / "c.mlir"
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"
    out_dir = tmp_path / "out_mlir_only_dirs"
    out_dir.mkdir()

    circuit_path.write_text(VALID_MLIR.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(catalog_path, _catalog_json(base, _make_catalog(base)))
    _write_json(budget_path, _budget_json(base, candidates=[[9, 400]]))
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    stem = circuit_path.stem
    ll_dir = out_dir / f"{stem}.ll"
    bc_dir = out_dir / f"{stem}.bc"
    ll_dir.mkdir()
    bc_dir.mkdir()

    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_dir),
            "--artifact-scope",
            "mlir_only",
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, captured.out
    payload = cast(dict[str, Any], json.loads(captured.out))
    assert payload["verdict"] == "ADMIT"
    files = cast(dict[str, Any], payload["files"])
    assert files["qir_ll"] is None
    assert files["qir_bc"] is None
    assert Path(cast(str, files["mlir"])).is_file()
    assert Path(cast(str, files["witness"])).is_file()
    assert ll_dir.is_dir()
    assert bc_dir.is_dir()


def test_m4c_r5d_reject_ignores_non_target_directory_paths(
    admit_tmp: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    tmp_path = admit_tmp
    base = _load_golden_module()
    circuit_path = tmp_path / "c.mlir"
    catalog_path = tmp_path / "catalog.json"
    budget_path = tmp_path / "reject_budget.json"
    policy_path = tmp_path / "policy.json"
    stall_path = tmp_path / "stall.json"
    out_dir = tmp_path / "out_reject_dirs"
    out_dir.mkdir()

    circuit_path.write_text(VALID_MLIR.read_text(encoding="utf-8"), encoding="utf-8")
    _write_json(catalog_path, _catalog_json(base, _make_catalog(base)))
    _write_json(budget_path, _budget_json(base, candidates=[[7, 150]]))
    _write_json(policy_path, _policy_json(base))
    _write_json(stall_path, _stall_json(base))

    stem = circuit_path.stem
    for suffix in (".mlir", ".ll", ".bc"):
        (out_dir / f"{stem}{suffix}").mkdir()

    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(circuit_path),
            "--catalog",
            str(catalog_path),
            "--budget",
            str(budget_path),
            "--policy",
            str(policy_path),
            "--stall",
            str(stall_path),
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 1, captured.out
    payload = cast(dict[str, Any], json.loads(captured.out))
    assert payload["verdict"] == "REJECT"
    assert payload["diagnostics"][0]["code"] == "ADMIT_NO_FEASIBLE_CANDIDATE"
    witness_path = Path(cast(str, payload["witness"]))
    assert witness_path == out_dir / f"{stem}.witness.json"
    assert witness_path.is_file()
    for suffix in (".mlir", ".ll", ".bc"):
        assert (out_dir / f"{stem}{suffix}").is_dir()
