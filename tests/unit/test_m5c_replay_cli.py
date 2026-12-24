from __future__ import annotations

import copy
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pytest

from qt_ltc.cli.main import main as cli_main
from qt_ltc.core import (
    ErrorCode,
    LtcError,
    canonicalize_mlir,
    compute_verified_ir_hash,
    compute_witness_hash,
    parse_mlir,
)
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.core.model import LqubitType, MlirBlock, MlirFunc, MlirModule, MlirOp, MlirRegion
from qt_ltc.sim import (
    BufferTickEvent,
    DefectEvent,
    HeavyTailLatencyModel,
    HeraldEvent,
    SimConfig,
    SyndromeShot,
    ZenodoDatasetMeta,
    load_b8_shots,
    load_json_weight_shots,
    load_latency_model,
    load_zenodo_meta,
    replay_zenodo_slice,
)
from qt_ltc.verifier import validate_sim_audit_log_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
SIM_FIXTURE_DIR = REPO_ROOT / "tests" / "fixtures" / "sim"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
SAMPLE_B8 = SIM_FIXTURE_DIR / "willow_schema_sample.b8"
SAMPLE_META = SIM_FIXTURE_DIR / "willow_schema_sample.meta.json"
SAMPLE_JSONL = SIM_FIXTURE_DIR / "syndrome_weights_sample.jsonl"
SAMPLE_LATENCY = SIM_FIXTURE_DIR / "latency_model_sample.json"


def _golden_texts() -> tuple[str, str]:
    return (
        GOLDEN_MLIR.read_text(encoding="utf-8"),
        GOLDEN_WITNESS.read_text(encoding="utf-8"),
    )


def _resign_mlir_witness(mlir_text: str, witness_text: str) -> tuple[str, str]:
    parsed = parse_mlir(mlir_text)
    signed = cast(dict[str, JsonValue], json.loads(witness_text))
    old_hash = str(signed["witness_hash"])
    signed["verified_ir_hash"] = compute_verified_ir_hash(parsed)
    signed["witness_hash"] = compute_witness_hash(signed)
    new_hash = str(signed["witness_hash"])
    assert mlir_text.count(old_hash) == 1
    return mlir_text.replace(old_hash, new_hash), json.dumps(signed)


def _two_component_bundle() -> tuple[str, str]:
    mlir_text, witness_text = _golden_texts()
    base = parse_mlir(mlir_text)
    q_ty = base.functions[0].params[0][1]
    assert isinstance(q_ty, LqubitType)

    def _op(res: str, operand: str, eps_suffix: float, cid: int) -> MlirOp:
        return MlirOp(
            op_name="ltc.patch_rotate",
            results=((res, q_ty),),
            operands=(operand,),
            attrs=(
                ("branch_class", "pauli_deferred"),
                ("component_id", cid),
                ("error_cost", 1.0e-6),
                ("eps_suffix", eps_suffix),
                ("latency_cyc", 25),
            ),
        )

    two_comp_fn = MlirFunc(
        sym_name="two_comp_replay",
        params=(("%q0", q_ty), ("%q1", q_ty)),
        result_types=(q_ty,),
        body=MlirRegion(
            blocks=(
                MlirBlock(
                    label="^entry",
                    args=(("%q0", q_ty), ("%q1", q_ty)),
                    ops=(
                        _op("%a", "%q0", 7.529e-5, 0),
                        _op("%b", "%q1", 1.0e-5, 1),
                        MlirOp(op_name="func.return", results=(), operands=("%b",), attrs=()),
                    ),
                ),
            )
        ),
    )
    mod: MlirModule = replace(base, functions=(two_comp_fn,))
    signed = copy.deepcopy(cast(dict[str, JsonValue], json.loads(witness_text)))
    signed["verified_ir_hash"] = compute_verified_ir_hash(mod)
    signed["witness_hash"] = compute_witness_hash(signed)
    stamped = replace(
        mod,
        admitted=replace(mod.admitted, witness_hash=str(signed["witness_hash"])),
    )
    return canonicalize_mlir(stamped, blank_witness_hash=False), json.dumps(signed)


@pytest.fixture
def sim_tmp() -> Iterator[Path]:
    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_m5c_") as raw:
            yield Path(raw)
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as raw:
            yield Path(raw)


def test_m5c_b8_lsb_unpacking_padding_bits_and_detector_rounds(sim_tmp: Path) -> None:
    tmp_path = sim_tmp
    # 11 detectors -> 2 bytes per shot; bits 11..15 are padding bits that MUST be ignored.
    # Explicit round map across 3 rounds.
    det_rounds = (0, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0)
    meta_path = tmp_path / "custom.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "dataset_name": "custom_11det",
                "provenance": "synthetic_zenodo_schema_sample",
                "code_distance": 3,
                "num_rounds": 3,
                "num_detectors": 11,
                "detector_rounds": list(det_rounds),
            }
        ),
        encoding="utf-8",
    )
    meta = load_zenodo_meta(meta_path)

    # Shot 0: bits {0, 2, 5, 10} set + padding bits {12, 14, 15} set!
    # byte0 = (1<<0) | (1<<2) | (1<<5) = 0x25; byte1 = (1<<2) | (1<<4) | (1<<6) | (1<<7) = 0xD4
    # Expected round counts from det_rounds[0]=0, [2]=1, [5]=1, [10]=0 -> (2, 2, 0).
    # Shot 1: bits {1, 3, 6, 9} set -> byte0 = 0x4A, byte1 = 0x02 -> rounds (1, 0, 3).
    b8_path = tmp_path / "custom.b8"
    b8_path.write_bytes(bytes([0x25, 0xD4, 0x4A, 0x02]))

    shots = load_b8_shots(b8_path, meta)
    assert len(shots) == 2
    assert shots[0].shot_index == 0
    assert shots[0].round_weights == (2, 2, 0)
    assert shots[1].shot_index == 1
    assert shots[1].round_weights == (1, 0, 3)

    sliced = load_b8_shots(b8_path, meta, shot_offset=1, max_shots=1)
    assert len(sliced) == 1
    assert sliced[0].shot_index == 1
    assert sliced[0].round_weights == (1, 0, 3)


def test_m5c_b8_and_jsonl_fail_closed_validation(sim_tmp: Path) -> None:
    tmp_path = sim_tmp
    meta = load_zenodo_meta(SAMPLE_META)

    # Truncated .b8 byte length
    trunc_b8 = tmp_path / "trunc.b8"
    trunc_b8.write_bytes(b"\x01\x02\x03")
    with pytest.raises(ValueError, match="divisible"):
        load_b8_shots(trunc_b8, meta)

    # Empty .b8
    empty_b8 = tmp_path / "empty.b8"
    empty_b8.write_bytes(b"")
    with pytest.raises(ValueError, match="empty"):
        load_b8_shots(empty_b8, meta)

    # Out-of-range shot_offset
    with pytest.raises(ValueError, match="shot_offset"):
        load_b8_shots(SAMPLE_B8, meta, shot_offset=16)

    # Non-divisible num_detectors without detector_rounds
    with pytest.raises(ValueError, match="divisible"):
        ZenodoDatasetMeta(
            dataset_name="bad",
            provenance="synthetic_zenodo_schema_sample",
            code_distance=3,
            num_rounds=4,
            num_detectors=10,
        )

    # detector_rounds length mismatch & range mismatch & bool coercion
    with pytest.raises(ValueError, match="length"):
        ZenodoDatasetMeta(
            dataset_name="bad_len",
            provenance="synthetic_zenodo_schema_sample",
            code_distance=3,
            num_rounds=2,
            num_detectors=4,
            detector_rounds=(0, 1, 0),
        )
    with pytest.raises(ValueError, match="out of range"):
        ZenodoDatasetMeta(
            dataset_name="bad_rng",
            provenance="synthetic_zenodo_schema_sample",
            code_distance=3,
            num_rounds=2,
            num_detectors=4,
            detector_rounds=(0, 1, 2, 0),
        )
    with pytest.raises(ValueError, match="plain integer"):
        load_zenodo_meta(
            {
                "dataset_name": "bad_bool",
                "provenance": "synthetic_zenodo_schema_sample",
                "code_distance": True,
                "num_rounds": 2,
                "num_detectors": 4,
            }
        )

    # Negative weights and empty JSONL fail closed
    bad_jsonl = tmp_path / "bad_weights.jsonl"
    bad_jsonl.write_text('{"weights": [1, -1, 0]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match=">= 0"):
        load_json_weight_shots(bad_jsonl)

    inconsistent_jsonl = tmp_path / "inconsistent.jsonl"
    inconsistent_jsonl.write_text('{"weights": [1, 2]}\n{"weights": [1]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="rounds"):
        load_json_weight_shots(inconsistent_jsonl)

    empty_jsonl = tmp_path / "empty.jsonl"
    empty_jsonl.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="empty"):
        load_json_weight_shots(empty_jsonl)


def test_m5c_heavy_tail_latency_model_survival_and_monte_carlo() -> None:
    mlir_text, _ = _golden_texts()
    module = parse_mlir(mlir_text)

    pareto_model = HeavyTailLatencyModel(
        p_tail=0.25,
        tail_dist="pareto",
        tail_scale_ns=1200.0,
        tail_alpha=2.1,
        weight_slope=0.05,
        w_nominal=4,
        warmup_shots=2,
        warmup_scale_ns=500.0,
    )
    lognorm_model = HeavyTailLatencyModel(
        p_tail=0.30,
        tail_dist="lognormal",
        tail_scale_ns=900.0,
        tail_sigma=0.85,
        weight_slope=0.03,
        w_nominal=3,
    )

    for model in (pareto_model, lognorm_model):
        base_steady = model.t_base_ns(
            t_io_ns=1220,
            t_dec0_ns=4100,
            t_dec_ns=6566,
            w=10,
            shot_index=5,
        )
        base_warm = model.t_base_ns(
            t_io_ns=1220,
            t_dec0_ns=4100,
            t_dec_ns=6566,
            w=10,
            shot_index=0,
        )
        assert base_warm >= base_steady
        assert (
            model.survival_prob(
                base_steady - 1.0, t_io_ns=1220, t_dec0_ns=4100, t_dec_ns=6566, w=10
            )
            == 1.0
        )
        assert model.survival_prob(
            base_steady, t_io_ns=1220, t_dec0_ns=4100, t_dec_ns=6566, w=10
        ) == pytest.approx(model.p_tail, abs=1e-12)

        # Convenience LUT-aware survival call with delta tuple
        sf_lut = model.survival_prob(
            20000.0,
            delta=(1,),
            w=10,
            profile=module.profile,
            template_lut=module.template_lut,
            shot_index=5,
        )
        assert 0.0 <= sf_lut <= 1.0

        # Empirical Monte Carlo alignment check (5,000 draws)
        rng = random.Random(4242)
        n_draws = 5000
        samples = [
            model.sample_latency_ns(
                rng, t_io_ns=1220, t_dec0_ns=4100, t_dec_ns=6566, w=10, shot_index=5
            )
            for _ in range(n_draws)
        ]
        for threshold in (base_steady + 500.0, base_steady + 2000.0, base_steady + 5000.0):
            emp_sf = sum(1 for val in samples if val > threshold) / float(n_draws)
            exact_sf = model.survival_prob(
                threshold, t_io_ns=1220, t_dec0_ns=4100, t_dec_ns=6566, w=10, shot_index=5
            )
            assert abs(emp_sf - exact_sf) <= 0.025

    # Invalid parameter rejection
    with pytest.raises(ValueError):
        HeavyTailLatencyModel(p_tail=1.1, tail_dist="pareto", tail_scale_ns=100.0, tail_alpha=2.0)
    with pytest.raises(ValueError):
        HeavyTailLatencyModel(p_tail=0.1, tail_dist="pareto", tail_scale_ns=100.0, tail_alpha=0.0)
    with pytest.raises(ValueError):
        HeavyTailLatencyModel(
            p_tail=0.1, tail_dist="lognormal", tail_scale_ns=100.0, tail_sigma=-1.0
        )
    with pytest.raises(ValueError):
        HeavyTailLatencyModel(
            p_tail=0.1, tail_dist="pareto", tail_scale_ns=math.nan, tail_alpha=2.0
        )
    with pytest.raises(ValueError):
        HeavyTailLatencyModel.from_dict(
            {"p_tail": True, "tail_dist": "pareto", "tail_scale_ns": 1.0, "tail_alpha": 2.0}
        )
    with pytest.raises(ValueError):
        HeavyTailLatencyModel.from_dict(
            {
                "p_tail": 0.1,
                "tail_dist": "pareto",
                "tail_scale_ns": 1.0,
                "tail_alpha": 2.0,
                "extra": 1,
            }
        )


def test_m5c_replay_zenodo_slice_b8_and_jsonl() -> None:
    mlir_text, witness_text = _golden_texts()
    meta = load_zenodo_meta(SAMPLE_META)
    assert meta.provenance == "synthetic_zenodo_schema_sample"
    shots = load_b8_shots(SAMPLE_B8, meta)
    assert len(shots) == 16
    model = load_latency_model(SAMPLE_LATENCY)

    summary = replay_zenodo_slice(
        mlir_text,
        witness_text,
        shots,
        model,
        dataset_name=meta.dataset_name,
        provenance=meta.provenance,
        config=SimConfig(branch_policy="seeded", seed=7),
        seed=7,
    )
    assert summary.shots_replayed == 16
    assert summary.shots_invariant_violation == 0
    assert summary.shots_passed + summary.shots_aborted == 16
    assert summary.tier_incident_totals["tier2"] >= 2
    lat = summary.latency_summary_ns
    assert lat["count"] == 16 * 9
    assert lat["min"] <= lat["p50"] <= lat["p95"] <= lat["p99"] <= lat["max"]
    for audit in summary.audit_logs:
        assert validate_sim_audit_log_schema(audit) is None

    # JSONL loader + replay path
    jmeta, jshots = load_json_weight_shots(SAMPLE_JSONL)
    assert len(jshots) == 4
    jsummary = replay_zenodo_slice(
        mlir_text,
        witness_text,
        jshots,
        model,
        dataset_name=jmeta.dataset_name,
        provenance=jmeta.provenance,
        seed=3,
    )
    assert jsummary.shots_replayed == 4
    assert jsummary.shots_invariant_violation == 0
    assert jsummary.tier_incident_totals["tier2"] >= 1


def test_m5c_cli_sim_exit_codes_and_atomic_out(
    sim_tmp: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    tmp_path = sim_tmp
    mlir_text, witness_text = _golden_texts()

    # 1. Single-shot clean CLI run -> exit 0 & valid audit schema
    single_out = tmp_path / "single.json"
    rc = cli_main(
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--out",
            str(single_out),
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    single_payload = json.loads(single_out.read_text(encoding="utf-8"))
    assert json.loads(captured.out) == single_payload
    assert validate_sim_audit_log_schema(single_payload) is None
    assert single_payload["verdict"] == "PASS"

    # 2. Multi-shot replay hitting Tier-4 component abort (headroom exhausted under sustained heavy tail) -> still exit 0!
    abort_latency = tmp_path / "abort_latency.json"
    abort_latency.write_text(
        json.dumps(
            {
                "p_tail": 1.0,
                "tail_dist": "pareto",
                "tail_scale_ns": 50000.0,
                "tail_alpha": 1.5,
            }
        ),
        encoding="utf-8",
    )
    # Use a low-latency model override on shot 1 cleanly? No, use overweight shot 0 (950 rounds of w=21 > w_cut=20)
    # and clean shot 1 with p_tail=0.0 so latency model exercises exact weight-threshold Tier-4 abort vs PASS mix.
    abort_latency_det = tmp_path / "abort_latency_det.json"
    abort_latency_det.write_text(
        json.dumps({"p_tail": 0.0, "tail_dist": "pareto", "tail_scale_ns": 1.0, "tail_alpha": 2.0}),
        encoding="utf-8",
    )
    abort_jsonl = tmp_path / "abort_weights.jsonl"
    # On golden bundle (resid_tmpl d_eps_drop=1.1e-5, eps_max=1.0e-2), ~903 late rounds exhaust headroom -> Tier-4 ABORTED.
    heavy_weights = [21] * 950
    clean_weights = [1] * 950
    abort_jsonl.write_text(
        json.dumps({"shot_index": 0, "weights": heavy_weights})
        + "\n"
        + json.dumps({"shot_index": 1, "weights": clean_weights})
        + "\n",
        encoding="utf-8",
    )
    abort_out = tmp_path / "abort_replay.json"
    rc_abort = cli_main(
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--replay",
            str(abort_jsonl),
            "--latency-model",
            str(abort_latency_det),
            "--shots",
            "2",
            "--seed",
            "11",
            "--out",
            str(abort_out),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_abort == 0
    abort_payload = json.loads(abort_out.read_text(encoding="utf-8"))
    assert abort_payload["shots_replayed"] == 2
    assert abort_payload["shots_aborted"] == 1
    assert abort_payload["shots_passed"] == 1
    assert abort_payload["shots_invariant_violation"] == 0
    verdicts_by_shot = [item["verdict"] for item in abort_payload["audit_logs"]]
    assert verdicts_by_shot == ["ABORTED", "PASS"]
    assert abort_payload["audit_logs"][1]["total_cycles"] == 950
    for audit in abort_payload["audit_logs"]:
        assert audit["guard_violations"] == []

    # Also test heavy-tail latency alone (p_tail=1.0, scale=50us, w=0) exhausting headroom -> ABORTED & exit 0
    tail_jsonl = tmp_path / "tail_weights.jsonl"
    tail_jsonl.write_text(
        json.dumps({"shot_index": 0, "weights": [0] * 950}) + "\n", encoding="utf-8"
    )
    tail_out = tmp_path / "tail_replay.json"
    rc_tail = cli_main(
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--replay",
            str(tail_jsonl),
            "--latency-model",
            str(abort_latency),
            "--shots",
            "1",
            "--seed",
            "11",
            "--out",
            str(tail_out),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_tail == 0
    tail_payload = json.loads(tail_out.read_text(encoding="utf-8"))
    assert tail_payload["shots_aborted"] == 1
    assert tail_payload["shots_invariant_violation"] == 0
    assert tail_payload["audit_logs"][0]["verdict"] == "ABORTED"

    # 3. Failed input contract verification (tampered witness) -> exit 1
    bad_witness_data = json.loads(witness_text)
    bad_witness_data["verified_ir_hash"] = "sha256:" + "0" * 64
    tampered_witness = tmp_path / "tampered.witness.json"
    tampered_witness.write_text(json.dumps(bad_witness_data), encoding="utf-8")
    assert (
        cli_main(["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(tampered_witness), "--json"])
        == 1
    )
    capsys.readouterr()

    # Schema-valid REJECT witness -> exit 1
    reject_witness_data = cast(dict[str, JsonValue], json.loads(witness_text))
    reject_witness_data["verdict"] = "REJECT"
    reject_witness_data["verified_ir_hash"] = None
    reject_witness_data["verified_qir_hash"] = None
    reject_witness_data["selected"] = None
    reject_witness_data["selected_objective_value"] = None
    reject_witness_data["witness_hash"] = compute_witness_hash(reject_witness_data)
    reject_witness = tmp_path / "reject.witness.json"
    reject_witness.write_text(json.dumps(reject_witness_data), encoding="utf-8")
    assert (
        cli_main(["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(reject_witness), "--json"]) == 1
    )
    capsys.readouterr()
    assert (
        cli_main(
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(reject_witness),
                "--replay",
                str(SAMPLE_JSONL),
                "--json",
            ]
        )
        == 1
    )
    capsys.readouterr()

    # 4. CLI / I/O / schema / config errors -> exit 2
    # Missing --replay-meta for .b8
    assert (
        cli_main(
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(SAMPLE_B8),
                "--json",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Malformed .b8
    trunc_b8 = tmp_path / "bad.b8"
    trunc_b8.write_bytes(b"\x01\x02")
    assert (
        cli_main(
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(trunc_b8),
                "--replay-meta",
                str(SAMPLE_META),
                "--json",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Malformed witness JSON -> exit 2
    malformed_witness = tmp_path / "malformed.witness.json"
    malformed_witness.write_text("{not valid json", encoding="utf-8")
    assert (
        cli_main(["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(malformed_witness), "--json"])
        == 2
    )
    capsys.readouterr()

    # --shots > 1 without --replay -> exit 2
    assert (
        cli_main(
            ["sim", "--ir", str(GOLDEN_MLIR), "--witness", str(GOLDEN_WITNESS), "--shots", "2"]
        )
        == 2
    )
    capsys.readouterr()

    # SIM_UNSUPPORTED_SEAM_MODE (refill_seam_batch) -> exit 2 on CLI & LtcError on replay
    refill_raw = mlir_text.replace(
        'batch_commit = "full_seam_batch"', 'batch_commit = "refill_seam_batch"'
    )
    stamped_refill_mlir, stamped_refill_witness = _resign_mlir_witness(refill_raw, witness_text)
    refill_mlir = tmp_path / "refill.mlir"
    refill_witness = tmp_path / "refill.witness.json"
    refill_mlir.write_text(stamped_refill_mlir, encoding="utf-8")
    refill_witness.write_text(stamped_refill_witness, encoding="utf-8")
    assert (
        cli_main(["sim", "--ir", str(refill_mlir), "--witness", str(refill_witness), "--json"]) == 2
    )
    refill_cli_out = json.loads(capsys.readouterr().out)
    assert refill_cli_out["diagnostics"][0]["code"] == ErrorCode.SIM_UNSUPPORTED_SEAM_MODE.value
    with pytest.raises(LtcError) as exc_info:
        replay_zenodo_slice(
            stamped_refill_mlir,
            stamped_refill_witness,
            load_b8_shots(SAMPLE_B8, load_zenodo_meta(SAMPLE_META), max_shots=1),
            load_latency_model(SAMPLE_LATENCY),
        )
    assert exc_info.value.diagnostic.code is ErrorCode.SIM_UNSUPPORTED_SEAM_MODE

    # 5. Atomic --out preserves pre-existing target bytes on os.replace OSError
    protected_out = tmp_path / "protected.json"
    sentinel_bytes = b'{"sentinel": "keep_me"}\n'
    protected_out.write_bytes(sentinel_bytes)

    def _boom_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated atomic rename failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    rc_err = cli_main(
        [
            "sim",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--out",
            str(protected_out),
            "--json",
        ]
    )
    capsys.readouterr()
    assert rc_err == 2
    assert protected_out.read_bytes() == sentinel_bytes


def test_m5c_healthy_long_shot_advances_cycles_and_hazard() -> None:
    """Finding 1: healthy syndrome rounds past planned_end_cycle=72 must advance cycles and debit hazard."""
    mlir_text, witness_text = _golden_texts()
    zero_tail = HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
    )

    short_summary = replay_zenodo_slice(
        mlir_text,
        witness_text,
        [SyndromeShot(shot_index=0, round_weights=(1,) * 9)],
        zero_tail,
    )
    assert short_summary.shots_passed == 1
    assert short_summary.latency_summary_ns["count"] == 9
    short_audit = short_summary.audit_logs[0]
    assert short_audit["total_cycles"] == 72
    short_summary_obj = cast(dict[str, Any], short_audit["summary"])
    assert short_summary_obj["accumulated_hazards"] == pytest.approx(7.529e-5, abs=1e-12)

    long_summary = replay_zenodo_slice(
        mlir_text,
        witness_text,
        [SyndromeShot(shot_index=0, round_weights=(1,) * 950)],
        zero_tail,
    )
    assert long_summary.shots_passed == 1
    assert long_summary.shots_invariant_violation == 0
    assert long_summary.latency_summary_ns["count"] == 950
    long_audit = long_summary.audit_logs[0]
    assert long_audit["verdict"] == "PASS"
    assert long_audit["total_cycles"] == 950
    expected_long_hazard = 7.529e-5 + (950 - 72) * (50.0 * 3.8e-9)
    long_summary_obj = cast(dict[str, Any], long_audit["summary"])
    assert long_summary_obj["accumulated_hazards"] == pytest.approx(expected_long_hazard, abs=1e-12)


def test_m5c_numeric_overflow_fail_closed(
    sim_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Finding 2: huge JSON ints / infinite base latency fail closed with ValueError or CLI exit 2."""
    tmp_path = sim_tmp
    huge_int = 10**400

    with pytest.raises(ValueError, match="overflows"):
        HeavyTailLatencyModel(
            p_tail=cast(Any, huge_int),
            tail_dist="pareto",
            tail_scale_ns=1.0,
            tail_alpha=2.0,
        )
    with pytest.raises(ValueError, match="overflows"):
        HeavyTailLatencyModel(
            p_tail=0.1,
            tail_dist="pareto",
            tail_scale_ns=cast(Any, huge_int),
            tail_alpha=2.0,
        )

    model = HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
        weight_slope=1e308,
        w_nominal=0,
    )
    with pytest.raises(ValueError, match="overflows"):
        model.t_base_ns(huge_int, 0, 0, 0)
    with pytest.raises(ValueError, match="overflows"):
        model.t_base_ns(1220, 4100, 6566, 10)

    # CLI with huge JSON integer in --latency-model -> clean exit 2 (never raw OverflowError)
    huge_lat = tmp_path / "huge_int_latency.json"
    huge_lat.write_text(
        json.dumps(
            {
                "p_tail": huge_int,
                "tail_dist": "pareto",
                "tail_scale_ns": 1.0,
                "tail_alpha": 2.0,
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(SAMPLE_JSONL),
                "--latency-model",
                str(huge_lat),
                "--json",
            ]
        )
        == 2
    )
    huge_cli = json.loads(capsys.readouterr().out)
    assert huge_cli["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

    # CLI with extreme finite weight_slope triggering inf t_base_ns on replay -> clean exit 2
    extreme_slope_lat = tmp_path / "extreme_slope_latency.json"
    extreme_slope_lat.write_text(
        json.dumps(
            {
                "p_tail": 0.0,
                "tail_dist": "pareto",
                "tail_scale_ns": 1.0,
                "tail_alpha": 2.0,
                "weight_slope": 1e308,
                "w_nominal": 0,
            }
        ),
        encoding="utf-8",
    )
    assert (
        cli_main(
            [
                "sim",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--replay",
                str(SAMPLE_JSONL),
                "--latency-model",
                str(extreme_slope_lat),
                "--json",
            ]
        )
        == 2
    )
    slope_cli = json.loads(capsys.readouterr().out)
    assert slope_cli["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value


def test_m5c_multicomponent_post_horizon_attribution() -> None:
    """Remaining finding: all active components receive post-horizon on-time & late replay events."""
    two_mlir, two_witness = _two_component_bundle()
    zero_tail = HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
    )

    # 1. Healthy 950-round shot beyond planned_horizon=50: under ADR-018, the module pays
    #    both ops' discrete error_cost (2 * 1e-6) plus one physical-cycle debit per round
    #    (50 planned cycles 0..49 + 900 explicit replay VerdictOntimeEvents 50..949 = 950 cycles).
    healthy_rep = replay_zenodo_slice(
        two_mlir,
        two_witness,
        [SyndromeShot(shot_index=0, round_weights=(1,) * 950)],
        zero_tail,
    )
    assert healthy_rep.shots_passed == 1
    assert healthy_rep.shots_invariant_violation == 0
    audit = healthy_rep.audit_logs[0]
    assert audit["total_cycles"] == 950
    comps = cast(list[dict[str, Any]], audit["final_component_states"])
    assert [c["component_id"] for c in comps] == [0, 1]
    expected_eps = 1.0e-2 - 2.0e-6 - 950.0 * 1.9e-7
    for comp in comps:
        assert comp["state"] == "RUNNING"
        assert comp["eps_remaining"] == pytest.approx(expected_eps, abs=1e-12)
    assert comps[0]["eps_remaining"] == pytest.approx(comps[1]["eps_remaining"], abs=1e-15)

    # 2. Post-horizon overweight burst (w=21 > w_cut=20 at cycles 52..54): ADR-018 emits one
    #    VerdictLateEvent per trace round routed to replay_owner_cid=0 (3 Tier-2 incidents, not 6);
    #    50 planned cycles + 2 post-horizon ontime (50..51) + 3 late bursts (52..54) = 52*1.9e-7 + 3*1.1e-5.
    weights = [1] * 52 + [21, 21, 21]
    burst_rep = replay_zenodo_slice(
        two_mlir,
        two_witness,
        [SyndromeShot(shot_index=0, round_weights=tuple(weights))],
        zero_tail,
    )
    assert burst_rep.shots_passed == 1
    assert burst_rep.shots_invariant_violation == 0
    assert burst_rep.tier_incident_totals["tier2"] == 3
    b_audit = burst_rep.audit_logs[0]
    assert b_audit["total_cycles"] == 55
    b_comps = cast(list[dict[str, Any]], b_audit["final_component_states"])
    expected_burst_eps = 1.0e-2 - 2.0e-6 - 52.0 * 1.9e-7 - 3.0 * 1.1e-5
    assert b_comps[0]["state"] == "DEGRADED"
    assert b_comps[1]["state"] == "RUNNING"
    for comp in b_comps:
        assert comp["eps_remaining"] == pytest.approx(expected_burst_eps, abs=1e-12)
    incidents = cast(list[dict[str, Any]], b_audit["incidents"])
    assert sorted((inc["cycle"], inc["component_id"]) for inc in incidents) == [
        (52, 0),
        (53, 0),
        (54, 0),
    ]


def test_m5c_base_stress_events_component_validation() -> None:
    """Fail closed on undeclared component_id while permitting declared components & global events."""
    mlir_text, witness_text = _golden_texts()
    two_mlir, two_witness = _two_component_bundle()
    zero_tail = HeavyTailLatencyModel(
        p_tail=0.0,
        tail_dist="pareto",
        tail_scale_ns=1.0,
        tail_alpha=2.0,
    )
    short_shot = [SyndromeShot(shot_index=0, round_weights=(1,) * 9)]

    # 1. Negative: undeclared component_id=1 on single-component golden fixture fails immediately
    with pytest.raises(ValueError, match="undeclared component_id=1"):
        replay_zenodo_slice(
            mlir_text,
            witness_text,
            short_shot,
            zero_tail,
            base_stress_events=[
                (
                    10,
                    DefectEvent(
                        cycle=10,
                        component_id=1,
                        delta_new=(1,),
                        fault_class="data",
                        slot_phase="ISOLATED",
                        slot_id=501,
                    ),
                )
            ],
        )

    # 2. Positive: global/buffer events (component_id absent/None) succeed on single-component fixture
    buf_rep = replay_zenodo_slice(
        mlir_text,
        witness_text,
        short_shot,
        zero_tail,
        base_stress_events=[
            (0, HeraldEvent(cycle=0, f0=0.985, slot_id=77)),
            (1, BufferTickEvent(cycle=1)),
        ],
    )
    assert buf_rep.shots_passed == 1
    assert buf_rep.shots_invariant_violation == 0
    buf_audit = buf_rep.audit_logs[0]
    assert cast(dict[str, Any], buf_audit["summary"])["pairs_heralded"] == 1

    # 3. Positive: declared component_id=0 on single-component fixture succeeds with full horizon attribution
    c0_rep = replay_zenodo_slice(
        mlir_text,
        witness_text,
        [SyndromeShot(shot_index=0, round_weights=(1,) * 80)],
        zero_tail,
        base_stress_events=[
            (
                10,
                DefectEvent(
                    cycle=10,
                    component_id=0,
                    delta_new=(1,),
                    fault_class="data",
                    slot_phase="ISOLATED",
                    slot_id=502,
                ),
            )
        ],
    )
    assert c0_rep.shots_passed == 1
    assert c0_rep.tier_incident_totals["tier1"] == 1
    assert c0_rep.audit_logs[0]["total_cycles"] == 80

    # 4. Positive: declared component_id=1 on two-component module succeeds (2*1e-6 error + 80 cycles once)
    c1_rep = replay_zenodo_slice(
        two_mlir,
        two_witness,
        [SyndromeShot(shot_index=0, round_weights=(1,) * 80)],
        zero_tail,
        base_stress_events=[
            (
                10,
                DefectEvent(
                    cycle=10,
                    component_id=1,
                    delta_new=(1,),
                    fault_class="data",
                    slot_phase="ISOLATED",
                    slot_id=503,
                ),
            )
        ],
    )
    assert c1_rep.shots_passed == 1
    assert c1_rep.shots_invariant_violation == 0
    assert c1_rep.tier_incident_totals["tier1"] == 1
    c1_audit = c1_rep.audit_logs[0]
    assert c1_audit["total_cycles"] == 80
    comps = cast(list[dict[str, Any]], c1_audit["final_component_states"])
    expected_eps = 1.0e-2 - 2.0e-6 - 80.0 * 1.9e-7
    for comp in comps:
        assert comp["eps_remaining"] == pytest.approx(expected_eps, abs=1e-12)


_HASHSEED_REPLAY_SCRIPT = """
import sys
from pathlib import Path
from qt_ltc.core import sha256_jcs
from qt_ltc.sim import (
    SimConfig,
    load_b8_shots,
    load_latency_model,
    load_zenodo_meta,
    replay_zenodo_slice,
)

mlir = Path("tests/fixtures/valid/distributed_t_gadget_tail.mlir").read_text(encoding="utf-8")
witness = Path("tests/fixtures/valid/distributed_t_gadget_tail.witness.json").read_text(encoding="utf-8")
meta = load_zenodo_meta("tests/fixtures/sim/willow_schema_sample.meta.json")
shots = load_b8_shots("tests/fixtures/sim/willow_schema_sample.b8", meta, max_shots=8)
model = load_latency_model("tests/fixtures/sim/latency_model_sample.json")
summary = replay_zenodo_slice(
    mlir,
    witness,
    shots,
    model,
    dataset_name=meta.dataset_name,
    provenance=meta.provenance,
    config=SimConfig(branch_policy="seeded", seed=7),
    seed=7,
)
sys.stdout.write(sha256_jcs(summary.to_dict()))
"""


@pytest.mark.determinism
def test_m5c_replay_determinism_across_pythonhashseed() -> None:
    digests: list[str] = []
    for hash_seed in ("0", "1", "42", "random"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONIOENCODING"] = "utf-8"
        completed = subprocess.run(
            [sys.executable, "-c", _HASHSEED_REPLAY_SCRIPT],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=True,
        )
        digest = completed.stdout.strip()
        assert digest.startswith("sha256:")
        digests.append(digest)
    assert len(set(digests)) == 1
    _sample: dict[str, JsonValue] = {"digests": cast(list[JsonValue], list(digests))}
    assert len(cast(list[JsonValue], _sample["digests"])) == 4
