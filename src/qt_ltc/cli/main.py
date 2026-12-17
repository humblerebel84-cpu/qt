from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from qt_ltc.core.errors import ErrorCode, LtcError, VerificationResult
from qt_ltc.qir.bitcode_bridge import normalize_bitcode_to_ir
from qt_ltc.verifier.engine import verify_artifacts

_BITCODE_MAGIC_HEADERS = (b"BC\xc0\xde", b"\xde\xc0\x17\x0b")


def _result_to_json(result: VerificationResult) -> str:
    payload = {
        "verdict": "PASS" if result.passed else "FAIL",
        "computed_ir_hash": result.computed_ir_hash,
        "computed_qir_hash": result.computed_qir_hash,
        "computed_witness_hash": result.computed_witness_hash,
        "diagnostics": [
            {
                "code": d.code.value,
                "invariant": d.invariant,
                "message": d.message,
                "location": d.location,
                "expected": d.expected,
                "actual": d.actual,
            }
            for d in result.diagnostics
        ],
    }
    return json.dumps(payload, indent=2)


def _read_bytes_safe(path: Path, label: str) -> bytes:
    try:
        return path.read_bytes()
    except OSError as exc:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Failed to read {label} file {path}: {exc}",
            location=str(path),
        ) from exc


def _read_text_safe(path: Path, label: str) -> str:
    raw = _read_bytes_safe(path, label)
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"{label} file {path} is not valid UTF-8 text: {exc}",
            location=str(path),
        ) from exc


def _emit_io_error(exc: LtcError, *, as_json: bool) -> int:
    if as_json:
        res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
        sys.stdout.write(_result_to_json(res) + "\n")
    else:
        for diag in exc.diagnostics:
            sys.stderr.write(f"error: [{diag.code.value}] {diag.message}\n")
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qt-ltc",
        description="Logical Timing Contract (ltc v1.0) verifier and admission toolchain.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    verify_cmd = sub.add_parser(
        "verify",
        help="Verify ltc v1.0 MLIR, optional QIR (.ll or .bc), and witness JSON against V1-V10c.",
    )
    verify_cmd.add_argument("--ir", required=True, type=Path, help="Path to ltc v1.0 .mlir file")
    verify_cmd.add_argument(
        "--witness",
        required=False,
        type=Path,
        default=None,
        help="Path to ltc v1.0 .witness.json bundle",
    )
    verify_cmd.add_argument(
        "--qir",
        required=False,
        type=Path,
        default=None,
        help="Optional path to lowered QIR .ll or .bc file",
    )
    verify_cmd.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON verification output",
    )

    synth_cmd = sub.add_parser(
        "synth-lut",
        help="Synthesize hardware-only template_lut JSON via Stim SI1000 and PyMatching v2.",
    )
    synth_cmd.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="Path to hardware profile JSON matching schemas/profile_fingerprint.schema.json",
    )
    synth_cmd.add_argument(
        "--templates",
        required=False,
        default="clean,bulk_1_data",
        help="Comma-separated template kinds (clean,bulk_1_data,edge_1_data,corner_1_data)",
    )
    synth_cmd.add_argument(
        "--rounds",
        required=False,
        type=int,
        default=None,
        help="QEC rounds per simulated shot (defaults to profile.d)",
    )
    synth_cmd.add_argument(
        "--shots",
        required=False,
        type=int,
        default=10000,
        help="Monte Carlo shot count per template (default: 10000)",
    )
    synth_cmd.add_argument(
        "--alpha-cut",
        required=False,
        type=float,
        default=1e-5,
        dest="alpha_cut",
        help="Tail quantile parameter for w_cut (default: 1e-5)",
    )
    synth_cmd.add_argument(
        "--seed",
        required=False,
        type=int,
        default=0,
        help="Deterministic base RNG seed for Stim sampler (default: 0)",
    )
    synth_cmd.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output path for schema-validated template_lut JSON",
    )
    synth_cmd.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON synthesis diagnostics to stdout",
    )
    return parser


def _run_synth_lut(args: argparse.Namespace) -> int:
    from qt_ltc.physics.circuits import TemplateKind
    from qt_ltc.physics.lut_synth import profile_from_mapping, synthesize_template_lut

    profile_path: Path = args.profile
    out_path: Path = args.out
    as_json: bool = args.as_json

    if not profile_path.is_file():
        err = LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"--profile file not found: {profile_path}",
            location=str(profile_path),
        )
        return _emit_io_error(err, as_json=as_json)

    allowed_kinds: dict[str, TemplateKind] = {
        "clean": "clean",
        "bulk_1_data": "bulk_1_data",
        "edge_1_data": "edge_1_data",
        "corner_1_data": "corner_1_data",
    }
    raw_tokens = [tok.strip() for tok in str(args.templates).split(",") if tok.strip()]
    if not raw_tokens:
        err = LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            "--templates must contain at least one valid template kind",
        )
        return _emit_io_error(err, as_json=as_json)

    selected_kinds: list[TemplateKind] = []
    for tok in raw_tokens:
        kind = allowed_kinds.get(tok)
        if kind is None:
            err = LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"Unsupported template kind {tok!r}; allowed: {sorted(allowed_kinds)}",
                actual=tok,
            )
            return _emit_io_error(err, as_json=as_json)
        selected_kinds.append(kind)

    try:
        profile_text = _read_text_safe(profile_path, "--profile")
    except LtcError as exc:
        return _emit_io_error(exc, as_json=as_json)

    try:
        raw_profile = json.loads(profile_text)
    except json.JSONDecodeError as exc:
        res = VerificationResult(
            passed=False,
            diagnostics=(
                LtcError.create(
                    ErrorCode.SCHEMA_VALIDATION_FAILED,
                    "SCHEMA",
                    f"Malformed profile JSON: {exc}",
                    location=str(profile_path),
                ).diagnostic,
            ),
        )
        _emit_result(res, as_json=as_json)
        return 1

    if not isinstance(raw_profile, dict):
        res = VerificationResult(
            passed=False,
            diagnostics=(
                LtcError.create(
                    ErrorCode.SCHEMA_VALIDATION_FAILED,
                    "SCHEMA",
                    "Profile JSON top-level value must be an object",
                    location=str(profile_path),
                ).diagnostic,
            ),
        )
        _emit_result(res, as_json=as_json)
        return 1

    try:
        profile = profile_from_mapping(raw_profile)
        synth_res = synthesize_template_lut(
            profile,
            templates=selected_kinds,
            rounds=args.rounds,
            shots=args.shots,
            alpha_cut=args.alpha_cut,
            seed=args.seed,
        )
    except LtcError as exc:
        if exc.diagnostic.code == ErrorCode.CLI_IO_ERROR:
            return _emit_io_error(exc, as_json=as_json)
        res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
        _emit_result(res, as_json=as_json)
        return 1

    out_bytes = (json.dumps(synth_res.payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(out_bytes)
    except OSError as exc:
        err = LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Failed to write --out LUT file {out_path}: {exc}",
            location=str(out_path),
        )
        return _emit_io_error(err, as_json=as_json)

    if as_json:
        summary = {
            "verdict": "PASS",
            "out": str(out_path),
            "template_lut_sym": synth_res.template_lut_sym,
            "stats": [
                {
                    "id": s.id,
                    "kind": s.kind,
                    "d_eff": s.d_eff,
                    "shots": s.shots,
                    "rounds": s.rounds,
                    "interior_cycles": s.interior_cycles,
                    "k_fail": s.k_fail,
                    "k_raw_fail": s.k_raw_fail,
                    "n_tail": s.n_tail,
                    "k_tail_fail": s.k_tail_fail,
                    "used_tail_fallback": s.used_tail_fallback,
                    "w_cut_clamped": s.w_cut_clamped,
                    "p_cyc": s.p_cyc,
                    "w_cut": s.w_cut,
                    "d_eps_drop": s.d_eps_drop,
                    "t_dec_ns": s.t_dec_ns,
                }
                for s in synth_res.stats
            ],
            "warnings": list(synth_res.warnings),
        }
        sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    else:
        sys.stdout.write(f"SYNTHESIZED {out_path} ({len(synth_res.entries)} templates)\n")
        for s in synth_res.stats:
            sys.stderr.write(
                f"  id={s.id} kind={s.kind} d_eff={s.d_eff} shots={s.shots} "
                f"k_fail={s.k_fail} k_raw_fail={s.k_raw_fail} "
                f"p_cyc={s.p_cyc:.3e} w_cut={s.w_cut} d_eps_drop={s.d_eps_drop:.3e} "
                f"t_dec_ns={s.t_dec_ns}\n"
            )
        for w in synth_res.warnings:
            sys.stderr.write(f"  warning: {w}\n")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify":
        ir_path: Path = args.ir
        witness_path: Path | None = args.witness
        qir_path: Path | None = args.qir

        for label, path in (("--ir", ir_path), ("--witness", witness_path), ("--qir", qir_path)):
            if path is not None and not path.is_file():
                err = LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"{label} file not found: {path}",
                    location=str(path),
                )
                return _emit_io_error(err, as_json=args.as_json)

        try:
            mlir_text = _read_text_safe(ir_path, "--ir")
            witness_text = (
                _read_text_safe(witness_path, "--witness") if witness_path is not None else None
            )
            qir_text: str | None = None
            if qir_path is not None:
                raw_qir = _read_bytes_safe(qir_path, "--qir")
                is_bitcode = (
                    raw_qir.startswith(_BITCODE_MAGIC_HEADERS) or qir_path.suffix.lower() == ".bc"
                )
                if is_bitcode:
                    try:
                        qir_text = normalize_bitcode_to_ir(raw_qir)
                    except LtcError as exc:
                        result = VerificationResult(passed=False, diagnostics=exc.diagnostics)
                        _emit_result(result, as_json=args.as_json)
                        return 1
                else:
                    try:
                        qir_text = raw_qir.decode("utf-8")
                    except UnicodeDecodeError as exc:
                        raise LtcError.create(
                            ErrorCode.CLI_IO_ERROR,
                            "CLI_IO",
                            f"--qir file {qir_path} is not valid UTF-8 text: {exc}",
                            location=str(qir_path),
                        ) from exc
        except LtcError as exc:
            return _emit_io_error(exc, as_json=args.as_json)

        result = verify_artifacts(mlir_text, witness_text=witness_text, qir_text=qir_text)
        _emit_result(result, as_json=args.as_json)
        if not result.passed and any(d.code == ErrorCode.CLI_IO_ERROR for d in result.diagnostics):
            return 2
        return 0 if result.passed else 1

    if args.command == "synth-lut":
        return _run_synth_lut(args)

    return 2


def _emit_result(result: VerificationResult, *, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(_result_to_json(result) + "\n")
    elif result.passed:
        sys.stdout.write("PASS\n")
    else:
        sys.stdout.write("FAIL\n")
        for diag in result.diagnostics:
            sys.stdout.write(f"  [{diag.code.value}] ({diag.invariant}) {diag.message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
