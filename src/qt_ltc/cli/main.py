from __future__ import annotations

import argparse
import contextlib
import errno
import io
import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO, cast

if TYPE_CHECKING:
    from _typeshed import SupportsWrite

from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError, VerificationResult
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import (
    CleanDecodeRow,
    ErrorBudget,
    MlirModule,
    ProfileFingerprint,
    RendezvousPolicy,
    StallModel,
    TemplateEntry,
)
from qt_ltc.core.versioning import (
    CONTRACT_VERSIONS,
    DEFAULT_CONTRACT_VERSION,
    ContractVersion,
    VersionMarker,
    check_contract_version_markers,
    detect_json_version_markers,
    detect_mlir_version_markers,
    detect_qir_version_markers,
    slice1a_unenabled_error,
)
from qt_ltc.qir.bitcode_bridge import normalize_bitcode_to_ir
from qt_ltc.verifier.engine import (
    validate_hardware_map_v2_schema,
    validate_witness_bundle_v2_schema,
    verify_artifacts,
)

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


def _reconfigure_text_stream(stream: TextIO) -> None:
    if isinstance(stream, io.TextIOWrapper):
        try:
            stream.reconfigure(encoding="utf-8", errors="strict", newline="\n")
        except (AttributeError, OSError, ValueError):
            return


def _configure_stdio_utf8_lf() -> None:
    """Force UTF-8 + Unix LF on stdout/stderr across Windows consoles and pipes."""
    _reconfigure_text_stream(sys.stdout)
    _reconfigure_text_stream(sys.stderr)


def _silence_broken_pipe_fd(stream: object) -> None:
    fileno = getattr(stream, "fileno", None)
    if not callable(fileno):
        return
    try:
        fd = fileno()
    except (AttributeError, io.UnsupportedOperation, OSError, ValueError):
        return
    if not isinstance(fd, int) or isinstance(fd, bool) or fd < 0:
        return
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return
    try:
        os.dup2(devnull_fd, fd)
    except OSError:
        return
    finally:
        with contextlib.suppress(OSError):
            os.close(devnull_fd)


def _write_text_stream(stream: SupportsWrite[str], text: str) -> None:
    normalized = text.replace("\r\n", "\n")
    try:
        utf8_bytes = normalized.encode("utf-8")
        safe_text = normalized
    except UnicodeEncodeError:
        utf8_bytes = normalized.encode("utf-8", errors="backslashreplace")
        safe_text = utf8_bytes.decode("utf-8")
    try:
        enc = getattr(stream, "encoding", None)
        buf = getattr(stream, "buffer", None)
        if (
            isinstance(enc, str)
            and enc.lower().replace("-", "") != "utf8"
            and hasattr(buf, "write")
        ):
            raw_buf = cast(Any, buf)
            raw_buf.write(utf8_bytes)
            flush_buf = getattr(raw_buf, "flush", None)
            if callable(flush_buf):
                flush_buf()
            return
        stream.write(safe_text)
        flush_stream = getattr(stream, "flush", None)
        if callable(flush_stream):
            flush_stream()
    except BrokenPipeError:
        _silence_broken_pipe_fd(stream)
    except OSError as exc:
        if getattr(exc, "errno", None) in (errno.EPIPE, errno.EINVAL, errno.EBADF):
            _silence_broken_pipe_fd(stream)
            return
        raise
    except ValueError:
        return


class _SafeArgumentParser(argparse.ArgumentParser):
    """ArgumentParser routing help and error messages safely across closed pipes."""

    def _print_message(self, message: str, file: SupportsWrite[str] | None = None) -> None:
        if not message:
            return
        target: SupportsWrite[str] = file if file is not None else sys.stderr
        _write_text_stream(target, message)


def _write_stdout(text: str) -> None:
    _write_text_stream(sys.stdout, text)


def _write_stderr(text: str) -> None:
    _write_text_stream(sys.stderr, text)


def _emit_io_error(exc: LtcError, *, as_json: bool) -> int:
    if as_json:
        res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
        _write_stdout(_result_to_json(res) + "\n")
    else:
        for diag in exc.diagnostics:
            _write_stderr(f"error: [{diag.code.value}] {diag.message}\n")
    return 2


def _emit_frontend_error(
    code: str,
    message: str,
    *,
    location: str | None,
    as_json: bool,
) -> int:
    if as_json:
        payload = {
            "verdict": "FAIL",
            "computed_ir_hash": None,
            "computed_qir_hash": None,
            "computed_witness_hash": None,
            "diagnostics": [
                {
                    "code": code,
                    "invariant": code,
                    "message": message,
                    "location": location,
                    "expected": None,
                    "actual": None,
                }
            ],
        }
        _write_stdout(json.dumps(payload, indent=2) + "\n")
    else:
        _write_stderr(f"error: {message}\n")
    return 2


def _add_contract_version_arg(parser: _SafeArgumentParser) -> None:
    parser.add_argument(
        "--contract-version",
        choices=CONTRACT_VERSIONS,
        default=DEFAULT_CONTRACT_VERSION,
        dest="contract_version",
        help="Logical Timing Contract version (default: 1.0; opt-in 2.0).",
    )


def _emit_version_error(exc: LtcError, *, as_json: bool) -> int:
    res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
    _emit_result(res, as_json=as_json)
    return 1


def _emit_v2_error(exc: LtcError, *, as_json: bool) -> int:
    res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
    _emit_result(res, as_json=as_json)
    if any(d.code == ErrorCode.CLI_IO_ERROR for d in exc.diagnostics):
        return 2
    return 1


def _try_json_markers_v1(path: Path | None) -> tuple[VersionMarker, ...]:
    """Peek at a JSON file in v1.0 mode using legacy-permissive parsing so non-finite constants cannot mask v2 markers."""
    if path is None or not path.is_file():
        return ()
    try:
        text = path.read_text(encoding="utf-8")
        raw: Any = json.loads(text)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        OverflowError,
        RecursionError,
    ):
        return ()
    return detect_json_version_markers(raw, source=str(path))


def _try_replay_json_markers_v1(path: Path | None) -> tuple[VersionMarker, ...]:
    """Peek at a .json or .jsonl replay file in v1.0 mode using legacy-permissive parsing."""
    if path is None or not path.is_file():
        return ()
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ()
    try:
        raw: Any = json.loads(text)
    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError):
        markers: list[VersionMarker] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rec: Any = json.loads(stripped)
            except (json.JSONDecodeError, ValueError, OverflowError, RecursionError):
                continue
            markers.extend(detect_json_version_markers(rec, source=f"{path}:{idx}"))
        return tuple(markers)
    return detect_json_version_markers(raw, source=str(path))


def _read_json_v2_any(path: Path, label: str) -> Any:
    """Parse a JSON file in v2.0 mode, mapping syntax, non-finite, and nesting errors to SCHEMA_VALIDATION_FAILED."""
    text = _read_text_safe(path, label)
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
        raise _schema_error(
            f"Malformed {label} JSON: {exc}",
            location=str(path),
        ) from exc


def _read_replay_json_v2(path: Path) -> list[Any]:
    """Parse a .json or .jsonl replay file strictly (rejecting non-finite constants)."""
    text = _read_text_safe(path, "--replay")
    if path.suffix.lower() == ".jsonl":
        items: list[Any] = []
        for idx, line in enumerate(text.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                items.append(json.loads(stripped, parse_constant=_reject_json_constant))
            except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
                raise _schema_error(
                    f"Malformed --replay JSONL line {idx}: {exc}",
                    location=f"{path}:{idx}",
                ) from exc
        return items
    try:
        loaded: Any = json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
        raise _schema_error(
            f"Malformed --replay JSON: {exc}",
            location=str(path),
        ) from exc
    return [loaded]


def _build_parser() -> _SafeArgumentParser:
    parser = _SafeArgumentParser(
        prog="qt-ltc",
        description="Logical Timing Contract (ltc v1.0) verifier and admission toolchain.",
    )
    sub = parser.add_subparsers(dest="command", required=True, parser_class=_SafeArgumentParser)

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
    _add_contract_version_arg(verify_cmd)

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

    admit_cmd = sub.add_parser(
        "admit",
        help="Run the three-pass admission sweep and emit stamped MLIR/QIR/witness outputs.",
    )
    admit_cmd.add_argument(
        "--circuit",
        required=True,
        type=Path,
        help="Path to an ltc v1.0 MLIR circuit DAG (.mlir)",
    )
    admit_cmd.add_argument(
        "--catalog",
        required=True,
        type=Path,
        help="Path to host-side profile_catalog JSON (profile + template_lut per distance)",
    )
    admit_cmd.add_argument(
        "--budget",
        required=True,
        type=Path,
        help="Path to error_budget JSON override",
    )
    admit_cmd.add_argument(
        "--policy",
        required=True,
        type=Path,
        help="Path to rendezvous_policy JSON override",
    )
    admit_cmd.add_argument(
        "--stall",
        required=True,
        type=Path,
        help="Path to stall_model JSON override",
    )
    admit_cmd.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        dest="out_dir",
        help="Output directory for stamped .mlir, .ll/.bc, and .witness.json artifacts",
    )
    admit_cmd.add_argument(
        "--artifact-scope",
        required=False,
        choices=("mlir_only", "mlir_and_qir"),
        default="mlir_and_qir",
        dest="artifact_scope",
        help="Artifact scope (default: mlir_and_qir)",
    )
    admit_cmd.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON admission output",
    )
    _add_contract_version_arg(admit_cmd)

    sim_cmd = sub.add_parser(
        "sim",
        help="Run the discrete-event runtime supervisor simulator or offline Zenodo replay.",
    )
    sim_cmd.add_argument(
        "--ir",
        required=True,
        type=Path,
        help="Path to admitted ltc v1.0 .mlir file",
    )
    sim_cmd.add_argument(
        "--witness",
        required=True,
        type=Path,
        help="Path to matching .witness.json bundle",
    )
    sim_cmd.add_argument(
        "--replay",
        required=False,
        type=Path,
        default=None,
        help="Optional syndrome replay file (.b8 with --replay-meta, or .json/.jsonl)",
    )
    sim_cmd.add_argument(
        "--replay-meta",
        required=False,
        type=Path,
        default=None,
        dest="replay_meta",
        help="Sidecar metadata JSON required for binary .b8 replay files",
    )
    sim_cmd.add_argument(
        "--latency-model",
        required=False,
        type=Path,
        default=None,
        dest="latency_model",
        help="Optional HeavyTailLatencyModel JSON configuration",
    )
    sim_cmd.add_argument(
        "--cultivation-model",
        required=False,
        type=Path,
        default=None,
        dest="cultivation_model",
        help="Optional CultivationModel JSON configuration",
    )
    sim_cmd.add_argument(
        "--stress-events",
        required=False,
        type=Path,
        default=None,
        dest="stress_events",
        help="Optional ltc_stress_trace_v1 JSON file of scheduled stress events",
    )
    sim_cmd.add_argument(
        "--shots",
        required=False,
        type=int,
        default=1,
        help="Number of shots to replay when --replay is supplied (default: 1)",
    )
    sim_cmd.add_argument(
        "--shot-offset",
        required=False,
        type=int,
        default=0,
        dest="shot_offset",
        help="Zero-based starting shot index for --replay (default: 0)",
    )
    sim_cmd.add_argument(
        "--branch-policy",
        required=False,
        choices=("worst_case", "seeded"),
        default="worst_case",
        dest="branch_policy",
        help="CFG branch selection policy (default: worst_case)",
    )
    sim_cmd.add_argument(
        "--seed",
        required=False,
        type=int,
        default=0,
        help="Deterministic seed for simulator and latency sampling (default: 0)",
    )
    sim_cmd.add_argument(
        "--max-cycles",
        required=False,
        type=int,
        default=None,
        dest="max_cycles",
        help="Optional maximum simulation horizon in cycles",
    )
    sim_cmd.add_argument(
        "--out",
        required=False,
        type=Path,
        default=None,
        help="Optional output path for JSON audit log or replay summary",
    )
    sim_cmd.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON output to stdout",
    )
    _add_contract_version_arg(sim_cmd)

    compile_cmd = sub.add_parser(
        "compile",
        help="Lower pbc_circuit_v1 JSON or constrained OpenQASM 2/3.0 with hardware_map_v1 to raw LTC MLIR.",
    )
    compile_src = compile_cmd.add_mutually_exclusive_group(required=True)
    compile_src.add_argument(
        "--pbc",
        type=Path,
        default=None,
        help="Path to pbc_circuit_v1 JSON file",
    )
    compile_src.add_argument(
        "--qasm",
        type=Path,
        default=None,
        help="Path to constrained OpenQASM 2 Clifford+T source file",
    )
    compile_src.add_argument(
        "--qasm3",
        type=Path,
        default=None,
        help="Path to constrained OpenQASM 3.0 Clifford+T source file",
    )
    compile_cmd.add_argument(
        "--hw-map",
        required=True,
        type=Path,
        dest="hw_map",
        help="Path to hardware_map_v1 JSON configuration",
    )
    compile_cmd.add_argument(
        "--out-dir",
        required=True,
        type=Path,
        dest="out_dir",
        help="Output directory for lowered MLIR, PBC, stress trace, and admission configs",
    )
    compile_cmd.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit structured JSON compile output to stdout",
    )
    _add_contract_version_arg(compile_cmd)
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
        _write_stdout(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    else:
        _write_stdout(f"SYNTHESIZED {out_path} ({len(synth_res.entries)} templates)\n")
        for s in synth_res.stats:
            _write_stderr(
                f"  id={s.id} kind={s.kind} d_eff={s.d_eff} shots={s.shots} "
                f"k_fail={s.k_fail} k_raw_fail={s.k_raw_fail} "
                f"p_cyc={s.p_cyc:.3e} w_cut={s.w_cut} d_eps_drop={s.d_eps_drop:.3e} "
                f"t_dec_ns={s.t_dec_ns}\n"
            )
        for w in synth_res.warnings:
            _write_stderr(f"  warning: {w}\n")

    return 0


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted")


def _schema_error(
    message: str,
    *,
    location: str,
    expected: str | None = None,
    actual: str | None = None,
) -> LtcError:
    return LtcError.create(
        ErrorCode.SCHEMA_VALIDATION_FAILED,
        "SCHEMA",
        message,
        location=location,
        expected=expected,
        actual=actual,
    )


def _read_json_any(path: Path, label: str) -> Any:
    text = _read_text_safe(path, label)
    try:
        return json.loads(text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
        raise _schema_error(
            f"Malformed {label} JSON: {exc}",
            location=str(path),
        ) from exc


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    raw: Any = _read_json_any(path, label)
    if not isinstance(raw, dict):
        raise _schema_error(
            f"{label} JSON top-level value must be an object",
            location=str(path),
            expected="object",
            actual=type(raw).__name__,
        )
    return cast(dict[str, Any], raw)


def _expect_mapping(value: object, *, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise _schema_error(
            "Expected a JSON object",
            location=location,
            expected="object",
            actual=type(value).__name__,
        )
    return cast(Mapping[str, Any], value)


def _expect_list(value: object, *, location: str) -> list[Any]:
    if not isinstance(value, list):
        raise _schema_error(
            "Expected a JSON array",
            location=location,
            expected="array",
            actual=type(value).__name__,
        )
    return value


def _expect_str(value: object, *, location: str) -> str:
    if not isinstance(value, str):
        raise _schema_error(
            "Expected a string",
            location=location,
            expected="string",
            actual=type(value).__name__,
        )
    return value


def _safe_repr(value: object) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value.bit_length() > 128:
        return f"<int bit_length={value.bit_length()}>"
    return repr(value)


def _expect_int(value: object, *, location: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise _schema_error(
            "Expected an integer",
            location=location,
            expected="integer",
            actual=_safe_repr(value),
        )
    return value


def _expect_float(value: object, *, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _schema_error(
            "Expected a number",
            location=location,
            expected="number",
            actual=_safe_repr(value),
        )
    try:
        fval = float(value)
    except (OverflowError, ValueError) as exc:
        raise _schema_error(
            "Number exceeds finite IEEE-754 float64 range",
            location=location,
            expected="finite IEEE-754 number",
            actual=_safe_repr(value),
        ) from exc
    if not (fval == fval and fval not in (float("inf"), float("-inf"))):
        raise _schema_error(
            "Number must be finite",
            location=location,
            expected="finite number",
            actual=_safe_repr(value),
        )
    return fval


def _reject_unknown_keys(
    obj: Mapping[str, Any],
    *,
    allowed: frozenset[str],
    location: str,
) -> None:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        raise _schema_error(
            f"Unknown field(s) {unknown!r} in {location}",
            location=location,
            expected=f"subset of {sorted(allowed)}",
            actual=repr(unknown),
        )


def _require_key(obj: Mapping[str, Any], key: str, *, location: str) -> Any:
    if key not in obj:
        raise _schema_error(
            f"Missing required field {key!r}",
            location=f"{location}.{key}",
        )
    return obj[key]


def _unwrap_override(raw: dict[str, Any], *, key: str, location: str) -> Mapping[str, Any]:
    if set(raw) == {key}:
        inner = raw[key]
        return _expect_mapping(inner, location=location)
    return raw


_PROFILE_KEYS = frozenset(
    {
        "profile_hash",
        "machine",
        "d",
        "ctrl_fw",
        "dec_fw",
        "p_phys",
        "tau_se_ns",
        "t_io_ns",
        "t_dec0_ns",
        "D_hw_max_cyc",
        "lambda_fault_per_cyc",
        "n_detect_cyc",
        "t_solve_wc_ns",
        "barrier_set",
        "t_dec_table",
    }
)
_TEMPLATE_KEYS = frozenset({"id", "kind", "d_eff", "w_cut", "p_cyc", "d_eps_drop", "t_dec_ns"})


def _parse_profile(raw: object, *, location: str) -> ProfileFingerprint:
    obj = _expect_mapping(raw, location=location)
    _reject_unknown_keys(obj, allowed=_PROFILE_KEYS, location=location)
    raw_table = _expect_list(
        _require_key(obj, "t_dec_table", location=location),
        location=f"{location}.t_dec_table",
    )
    rows: list[CleanDecodeRow] = []
    for idx, row_raw in enumerate(raw_table):
        row = _expect_list(row_raw, location=f"{location}.t_dec_table[{idx}]")
        if len(row) != 3:
            raise _schema_error(
                "t_dec_table row must have exactly 3 elements",
                location=f"{location}.t_dec_table[{idx}]",
                expected="[d_clean, w_cut_clean, t_dec_ns]",
                actual=str(len(row)),
            )
        rows.append(
            CleanDecodeRow(
                d_clean=_expect_int(row[0], location=f"{location}.t_dec_table[{idx}][0]"),
                w_cut_clean=_expect_int(row[1], location=f"{location}.t_dec_table[{idx}][1]"),
                t_dec_ns=_expect_int(row[2], location=f"{location}.t_dec_table[{idx}][2]"),
            )
        )
    raw_barriers = _expect_list(
        _require_key(obj, "barrier_set", location=location),
        location=f"{location}.barrier_set",
    )
    barriers = tuple(
        _expect_str(item, location=f"{location}.barrier_set[{idx}]")
        for idx, item in enumerate(raw_barriers)
    )
    return ProfileFingerprint(
        profile_hash=_expect_str(
            _require_key(obj, "profile_hash", location=location),
            location=f"{location}.profile_hash",
        ),
        machine=_expect_str(
            _require_key(obj, "machine", location=location),
            location=f"{location}.machine",
        ),
        d=_expect_int(
            _require_key(obj, "d", location=location),
            location=f"{location}.d",
        ),
        ctrl_fw=_expect_str(
            _require_key(obj, "ctrl_fw", location=location),
            location=f"{location}.ctrl_fw",
        ),
        dec_fw=_expect_str(
            _require_key(obj, "dec_fw", location=location),
            location=f"{location}.dec_fw",
        ),
        p_phys=_expect_float(
            _require_key(obj, "p_phys", location=location),
            location=f"{location}.p_phys",
        ),
        tau_se_ns=_expect_int(
            _require_key(obj, "tau_se_ns", location=location),
            location=f"{location}.tau_se_ns",
        ),
        t_io_ns=_expect_int(
            _require_key(obj, "t_io_ns", location=location),
            location=f"{location}.t_io_ns",
        ),
        t_dec0_ns=_expect_int(
            _require_key(obj, "t_dec0_ns", location=location),
            location=f"{location}.t_dec0_ns",
        ),
        D_hw_max_cyc=_expect_int(
            _require_key(obj, "D_hw_max_cyc", location=location),
            location=f"{location}.D_hw_max_cyc",
        ),
        lambda_fault_per_cyc=_expect_float(
            _require_key(obj, "lambda_fault_per_cyc", location=location),
            location=f"{location}.lambda_fault_per_cyc",
        ),
        n_detect_cyc=_expect_int(
            _require_key(obj, "n_detect_cyc", location=location),
            location=f"{location}.n_detect_cyc",
        ),
        t_solve_wc_ns=_expect_int(
            _require_key(obj, "t_solve_wc_ns", location=location),
            location=f"{location}.t_solve_wc_ns",
        ),
        barrier_set=barriers,
        t_dec_table=tuple(sorted(rows, key=lambda r: r.d_clean)),
    )


def _parse_template_entry(raw: object, *, location: str) -> TemplateEntry:
    obj = _expect_mapping(raw, location=location)
    _reject_unknown_keys(obj, allowed=_TEMPLATE_KEYS, location=location)
    return TemplateEntry(
        id=_expect_int(_require_key(obj, "id", location=location), location=f"{location}.id"),
        kind=_expect_str(_require_key(obj, "kind", location=location), location=f"{location}.kind"),
        d_eff=_expect_int(
            _require_key(obj, "d_eff", location=location), location=f"{location}.d_eff"
        ),
        w_cut=_expect_int(
            _require_key(obj, "w_cut", location=location), location=f"{location}.w_cut"
        ),
        p_cyc=_expect_float(
            _require_key(obj, "p_cyc", location=location), location=f"{location}.p_cyc"
        ),
        d_eps_drop=_expect_float(
            _require_key(obj, "d_eps_drop", location=location),
            location=f"{location}.d_eps_drop",
        ),
        t_dec_ns=_expect_int(
            _require_key(obj, "t_dec_ns", location=location),
            location=f"{location}.t_dec_ns",
        ),
    )


def _around_lut_payload(
    obj: Mapping[str, Any],
    *,
    location: str,
) -> tuple[str, tuple[TemplateEntry, ...]]:
    sym_raw: object = obj.get("template_lut_sym")
    lut_raw: object = obj.get("template_lut", obj.get("lut"))
    if lut_raw is None:
        raise _schema_error(
            "Catalog entry requires template_lut",
            location=f"{location}.template_lut",
        )
    entries_raw: object
    if isinstance(lut_raw, Mapping):
        lut_obj = _expect_mapping(lut_raw, location=f"{location}.template_lut")
        _reject_unknown_keys(
            lut_obj,
            allowed=frozenset({"template_lut_sym", "template_lut"}),
            location=f"{location}.template_lut",
        )
        if sym_raw is None:
            sym_raw = lut_obj.get("template_lut_sym")
        entries_raw = _require_key(lut_obj, "template_lut", location=f"{location}.template_lut")
    else:
        entries_raw = lut_raw
    entries_list = _expect_list(entries_raw, location=f"{location}.template_lut")
    entries = tuple(
        _parse_template_entry(item, location=f"{location}.template_lut[{idx}]")
        for idx, item in enumerate(entries_list)
    )
    if sym_raw is None:
        raise _schema_error(
            "Catalog entry requires template_lut_sym",
            location=f"{location}.template_lut_sym",
        )
    sym = _expect_str(sym_raw, location=f"{location}.template_lut_sym")
    return sym, entries


def _parse_catalog_entry(raw: object, *, location: str) -> Any:
    from qt_ltc.admission import CatalogEntry

    obj = _expect_mapping(raw, location=location)
    allowed = frozenset({"d", "profile", "template_lut", "template_lut_sym", "lut"})
    _reject_unknown_keys(obj, allowed=allowed, location=location)
    profile_raw = _require_key(obj, "profile", location=location)
    profile = _parse_profile(profile_raw, location=f"{location}.profile")
    if "d" in obj:
        entry_d = _expect_int(obj["d"], location=f"{location}.d")
        if entry_d != profile.d:
            raise _schema_error(
                "Catalog entry d does not match profile.d",
                location=f"{location}.d",
                expected=str(profile.d),
                actual=str(entry_d),
            )
    sym, entries = _around_lut_payload(obj, location=location)
    return CatalogEntry(profile=profile, template_lut=entries, template_lut_sym=sym)


def _parse_catalog(raw: Any, *, location: str) -> Any:
    from qt_ltc.admission import build_profile_catalog

    payload: object = raw
    if isinstance(raw, dict):
        for wrapper in (
            "profile_catalog",
            "catalog",
            "entries_by_d",
            "entries",
        ):
            if (
                wrapper in raw
                and isinstance(raw[wrapper], (dict, list))
                and all(k in {wrapper, "schema_version", "ltc_version"} for k in raw)
            ):
                payload = raw[wrapper]
                break
    if isinstance(payload, dict):
        mapping: dict[int, Any] = {}
        for key, value in payload.items():
            try:
                parsed_key = int(key)
            except (TypeError, ValueError) as exc:
                raise _schema_error(
                    f"Catalog key {key!r} must be an integer distance",
                    location=location,
                    expected="integer distance key",
                    actual=repr(key),
                ) from exc
            if str(parsed_key) != key:
                raise _schema_error(
                    f"Catalog key {key!r} must be a canonical integer distance string",
                    location=location,
                    expected="canonical integer key",
                    actual=repr(key),
                )
            mapping[parsed_key] = _parse_catalog_entry(value, location=f"{location}[{key}]")
        return build_profile_catalog(mapping)
    if isinstance(payload, list):
        entries = [
            _parse_catalog_entry(item, location=f"{location}[{idx}]")
            for idx, item in enumerate(payload)
        ]
        return build_profile_catalog(entries)
    raise _schema_error(
        "Catalog JSON must be an object keyed by distance or an array of entries",
        location=location,
        expected="object or array",
        actual=type(payload).__name__,
    )


_BUDGET_KEYS = frozenset(
    {"eps_max", "alpha_cut", "beta_fault", "sweep_objective", "sweep_candidates"}
)
_POLICY_KEYS = frozenset(
    {
        "hash",
        "select",
        "batch_commit",
        "distill_trigger",
        "watermark_pairs",
        "f0_nominal",
        "f_cross",
        "f_discard",
        "tau_coh_us",
        "decay_model",
        "link_rate_hz",
    }
)
_STALL_KEYS = frozenset(
    {"mode", "W_max_cyc", "gamma_timeout", "gamma_stall", "plugin_id", "contention_group"}
)


def _parse_budget(raw: dict[str, Any], *, base: ErrorBudget, location: str) -> ErrorBudget:
    obj = _unwrap_override(raw, key="budget", location=location)
    _reject_unknown_keys(obj, allowed=_BUDGET_KEYS, location=location)
    eps_max = (
        _expect_float(obj["eps_max"], location=f"{location}.eps_max")
        if "eps_max" in obj
        else base.eps_max
    )
    alpha_cut = (
        _expect_float(obj["alpha_cut"], location=f"{location}.alpha_cut")
        if "alpha_cut" in obj
        else base.alpha_cut
    )
    beta_fault = (
        _expect_float(obj["beta_fault"], location=f"{location}.beta_fault")
        if "beta_fault" in obj
        else base.beta_fault
    )
    sweep_objective: Any = base.sweep_objective
    if "sweep_objective" in obj:
        sweep_objective = _expect_str(
            obj["sweep_objective"], location=f"{location}.sweep_objective"
        )
    sweep_candidates: tuple[tuple[int, int], ...] = base.sweep_candidates
    if "sweep_candidates" in obj:
        raw_candidates = _expect_list(
            obj["sweep_candidates"], location=f"{location}.sweep_candidates"
        )
        parsed_candidates: list[tuple[int, int]] = []
        for idx, pair_raw in enumerate(raw_candidates):
            pair = _expect_list(pair_raw, location=f"{location}.sweep_candidates[{idx}]")
            if len(pair) != 2:
                raise _schema_error(
                    "sweep_candidates entry must have exactly 2 elements",
                    location=f"{location}.sweep_candidates[{idx}]",
                    expected="[d, pool]",
                    actual=str(len(pair)),
                )
            parsed_candidates.append(
                (
                    _expect_int(pair[0], location=f"{location}.sweep_candidates[{idx}][0]"),
                    _expect_int(pair[1], location=f"{location}.sweep_candidates[{idx}][1]"),
                )
            )
        sweep_candidates = tuple(parsed_candidates)
    return ErrorBudget(
        eps_max=eps_max,
        alpha_cut=alpha_cut,
        beta_fault=beta_fault,
        sweep_objective=cast(Any, sweep_objective),
        sweep_candidates=sweep_candidates,
    )


def _parse_policy(
    raw: dict[str, Any], *, base: RendezvousPolicy, location: str
) -> RendezvousPolicy:
    obj = _unwrap_override(raw, key="policy", location=location)
    _reject_unknown_keys(obj, allowed=_POLICY_KEYS, location=location)
    return replace(
        base,
        select=(
            cast(Any, _expect_str(obj["select"], location=f"{location}.select"))
            if "select" in obj
            else base.select
        ),
        batch_commit=(
            cast(
                Any,
                _expect_str(obj["batch_commit"], location=f"{location}.batch_commit"),
            )
            if "batch_commit" in obj
            else base.batch_commit
        ),
        distill_trigger=(
            cast(
                Any,
                _expect_str(obj["distill_trigger"], location=f"{location}.distill_trigger"),
            )
            if "distill_trigger" in obj
            else base.distill_trigger
        ),
        watermark_pairs=(
            _expect_int(obj["watermark_pairs"], location=f"{location}.watermark_pairs")
            if "watermark_pairs" in obj
            else base.watermark_pairs
        ),
        f0_nominal=(
            _expect_float(obj["f0_nominal"], location=f"{location}.f0_nominal")
            if "f0_nominal" in obj
            else base.f0_nominal
        ),
        f_cross=(
            _expect_float(obj["f_cross"], location=f"{location}.f_cross")
            if "f_cross" in obj
            else base.f_cross
        ),
        f_discard=(
            _expect_float(obj["f_discard"], location=f"{location}.f_discard")
            if "f_discard" in obj
            else base.f_discard
        ),
        tau_coh_us=(
            _expect_float(obj["tau_coh_us"], location=f"{location}.tau_coh_us")
            if "tau_coh_us" in obj
            else base.tau_coh_us
        ),
        decay_model=(
            cast(
                Any,
                _expect_str(obj["decay_model"], location=f"{location}.decay_model"),
            )
            if "decay_model" in obj
            else base.decay_model
        ),
        link_rate_hz=(
            _expect_float(obj["link_rate_hz"], location=f"{location}.link_rate_hz")
            if "link_rate_hz" in obj
            else base.link_rate_hz
        ),
    )


def _parse_stall(raw: dict[str, Any], *, base: StallModel, location: str) -> StallModel:
    obj: Mapping[str, Any] = _unwrap_override(raw, key="stall_model", location=location)
    if set(obj) == {"stall"}:
        obj = _expect_mapping(obj["stall"], location=location)
    _reject_unknown_keys(obj, allowed=_STALL_KEYS, location=location)
    w_max: Any = base.W_max_cyc
    if "W_max_cyc" in obj:
        raw_w = obj["W_max_cyc"]
        w_max = None if raw_w is None else _expect_int(raw_w, location=f"{location}.W_max_cyc")
    gamma_timeout: Any = base.gamma_timeout
    if "gamma_timeout" in obj:
        raw_gt = obj["gamma_timeout"]
        gamma_timeout = (
            None if raw_gt is None else _expect_float(raw_gt, location=f"{location}.gamma_timeout")
        )
    gamma_stall: Any = base.gamma_stall
    if "gamma_stall" in obj:
        raw_gs = obj["gamma_stall"]
        gamma_stall = (
            None if raw_gs is None else _expect_float(raw_gs, location=f"{location}.gamma_stall")
        )
    return StallModel(
        mode=(
            cast(Any, _expect_str(obj["mode"], location=f"{location}.mode"))
            if "mode" in obj
            else base.mode
        ),
        W_max_cyc=w_max,
        gamma_timeout=gamma_timeout,
        gamma_stall=gamma_stall,
        plugin_id=(
            _expect_str(obj["plugin_id"], location=f"{location}.plugin_id")
            if "plugin_id" in obj
            else base.plugin_id
        ),
        contention_group=(
            _expect_str(obj["contention_group"], location=f"{location}.contention_group")
            if "contention_group" in obj
            else base.contention_group
        ),
    )


def _emit_admit_exception(exc: LtcError, *, as_json: bool) -> int:
    res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
    _emit_result(res, as_json=as_json)
    if any(d.code == ErrorCode.CLI_IO_ERROR for d in exc.diagnostics):
        return 2
    return 1


def _diagnostics_payload(diagnostics: Sequence[Diagnostic]) -> list[dict[str, Any]]:
    return [
        {
            "code": d.code.value,
            "invariant": d.invariant,
            "message": d.message,
            "location": d.location,
            "expected": d.expected,
            "actual": d.actual,
        }
        for d in diagnostics
    ]


def _safe_unlink(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        return


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    """Write payload through a sibling temp file; never truncate an existing target."""
    temp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path.write_bytes(payload)
        os.replace(temp_path, path)
    except OSError:
        _safe_unlink(temp_path)
        raise


def _write_output_file(path: Path, payload: bytes, *, context: str = "admission") -> None:
    try:
        _atomic_write_bytes(path, payload)
    except OSError as exc:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Failed to write {context} output {path}: {exc}",
            location=str(path),
        ) from exc


def _snapshot_output(path: Path) -> bytes | None:
    """Return prior bytes for an output path, or None when it does not exist."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Failed to snapshot existing admission output {path}: {exc}",
            location=str(path),
        ) from exc


def _restore_outputs(
    prior: Mapping[Path, bytes | None],
    attempted: Sequence[Path],
) -> None:
    """Roll attempted outputs back to their pre-run bytes (or remove new files)."""
    for path in attempted:
        previous = prior.get(path)
        if previous is None:
            _safe_unlink(path)
            continue
        try:
            _atomic_write_bytes(path, previous)
        except OSError:
            continue


def _nearest_existing_ancestor(path: Path) -> Path | None:
    current = path
    while True:
        try:
            if current.exists():
                return current
        except OSError:
            return None
        parent = current.parent
        if parent == current:
            return None
        current = parent


def _safe_prune_empty_dirs(start: Path, anchor: Path | None) -> None:
    """Remove empty directories created below a pre-existing anchor."""
    current = start
    while anchor is not None and current != anchor:
        try:
            current.rmdir()
        except OSError:
            return
        parent = current.parent
        if parent == current:
            return
        current = parent


def _run_admit(args: argparse.Namespace) -> int:
    from qt_ltc.admission import run_admission_gate

    circuit_path: Path = args.circuit
    catalog_path: Path = args.catalog
    budget_path: Path = args.budget
    policy_path: Path = args.policy
    stall_path: Path = args.stall
    out_dir: Path = args.out_dir
    as_json: bool = args.as_json
    artifact_scope = cast(Any, args.artifact_scope)
    contract_version = cast(ContractVersion, args.contract_version)

    try:
        for label, path in (
            ("--circuit", circuit_path),
            ("--catalog", catalog_path),
            ("--budget", budget_path),
            ("--policy", policy_path),
            ("--stall", stall_path),
        ):
            if not path.is_file():
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"{label} file not found: {path}",
                    location=str(path),
                )
        circuit_text = _read_text_safe(circuit_path, "--circuit")
        if contract_version == "2.0":
            catalog_raw_v2 = _read_json_v2_any(catalog_path, "--catalog")
            budget_raw_v2 = _read_json_v2_any(budget_path, "--budget")
            policy_raw_v2 = _read_json_v2_any(policy_path, "--policy")
            stall_raw_v2 = _read_json_v2_any(stall_path, "--stall")
            markers_v2: list[VersionMarker] = []
            markers_v2.extend(detect_mlir_version_markers(circuit_text, source=str(circuit_path)))
            for m_path, m_obj in (
                (catalog_path, catalog_raw_v2),
                (budget_path, budget_raw_v2),
                (policy_path, policy_raw_v2),
                (stall_path, stall_raw_v2),
            ):
                markers_v2.extend(detect_json_version_markers(m_obj, source=str(m_path)))
            check_contract_version_markers("2.0", markers_v2)
            raise slice1a_unenabled_error("admit", target_slice="Slice 1B")

        markers_v1: list[VersionMarker] = []
        markers_v1.extend(detect_mlir_version_markers(circuit_text, source=str(circuit_path)))
        for p_v1 in (catalog_path, budget_path, policy_path, stall_path):
            markers_v1.extend(_try_json_markers_v1(p_v1))
        check_contract_version_markers("1.0", markers_v1)

        catalog_raw = _read_json_any(catalog_path, "--catalog")
        budget_raw = _read_json_object(budget_path, "--budget")
        policy_raw = _read_json_object(policy_path, "--policy")
        stall_raw = _read_json_object(stall_path, "--stall")
    except LtcError as exc:
        if contract_version == "2.0":
            return _emit_v2_error(exc, as_json=as_json)
        return _emit_admit_exception(exc, as_json=as_json)

    try:
        module: MlirModule = parse_mlir(circuit_text)
        catalog = _parse_catalog(catalog_raw, location="catalog")
        module = replace(
            module,
            budget=_parse_budget(budget_raw, base=module.budget, location="budget"),
            policy=_parse_policy(policy_raw, base=module.policy, location="policy"),
            stall_model=_parse_stall(stall_raw, base=module.stall_model, location="stall"),
        )
        result = run_admission_gate(
            module,
            catalog,
            artifact_scope=artifact_scope,
        )
    except LtcError as exc:
        return _emit_admit_exception(exc, as_json=as_json)

    stem = circuit_path.stem or "admitted"
    mlir_path = out_dir / f"{stem}.mlir"
    ll_path = out_dir / f"{stem}.ll"
    bc_path = out_dir / f"{stem}.bc"
    witness_path = out_dir / f"{stem}.witness.json"
    out_dir_existed = out_dir.exists()
    out_dir_anchor = out_dir if out_dir_existed else _nearest_existing_ancestor(out_dir)
    prior_outputs: dict[Path, bytes | None] = {}
    attempted_paths: list[Path] = []

    if not (result.passed and result.stamped_bundle is not None):
        target_paths: tuple[Path, ...] = (witness_path,)
    elif result.artifact_scope == "mlir_only":
        target_paths = (mlir_path, witness_path)
    else:
        target_paths = (mlir_path, ll_path, bc_path, witness_path)

    try:
        for candidate in target_paths:
            prior_outputs[candidate] = _snapshot_output(candidate)
        if result.passed and result.stamped_bundle is not None:
            bundle = result.stamped_bundle
            post_verify = verify_artifacts(
                bundle.stamped_mlir_text,
                witness_text=bundle.stamped_witness_json,
                qir_text=bundle.stamped_qir_text,
            )
            if not post_verify.passed:
                raise LtcError(
                    Diagnostic(
                        code=ErrorCode.WITNESS_POSTCONDITION_FAILED,
                        invariant="ADMISSION_WITNESS",
                        message="CLI admit self-verification failed",
                    ),
                    extra_diagnostics=post_verify.diagnostics,
                )

            attempted_paths.append(mlir_path)
            _write_output_file(mlir_path, bundle.stamped_mlir_text.encode("utf-8"))
            attempted_paths.append(witness_path)
            _write_output_file(witness_path, bundle.stamped_witness_json.encode("utf-8"))
            wrote_ll = False
            wrote_bc = False
            if bundle.stamped_qir_text is not None:
                attempted_paths.append(ll_path)
                _write_output_file(ll_path, bundle.stamped_qir_text.encode("utf-8"))
                wrote_ll = True
            if bundle.stamped_qir_bitcode is not None:
                attempted_paths.append(bc_path)
                _write_output_file(bc_path, bundle.stamped_qir_bitcode)
                wrote_bc = True

            if as_json:
                payload: dict[str, Any] = {
                    "verdict": "ADMIT",
                    "artifact_scope": result.artifact_scope,
                    "selected_d": result.selected_d,
                    "selected_pool": result.selected_pool,
                    "selected_objective_value": result.selected_objective_value,
                    "witness_hash": bundle.witness_hash,
                    "verified_ir_hash": bundle.verified_ir_hash,
                    "verified_qir_hash": bundle.verified_qir_hash,
                    "files": {
                        "mlir": str(mlir_path),
                        "qir_ll": str(ll_path) if wrote_ll else None,
                        "qir_bc": str(bc_path) if wrote_bc else None,
                        "witness": str(witness_path),
                    },
                    "passes": [
                        cast(dict[str, Any], item).get("name")
                        for item in cast(list[Any], result.witness.get("passes", []))
                    ],
                }
                _write_stdout(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
            else:
                _write_stdout(
                    f"ADMIT d={result.selected_d} pool={result.selected_pool} "
                    f"witness_hash={bundle.witness_hash}\n"
                )
            return 0

        reject_witness = dict(result.witness)
        reject_json = json.dumps(reject_witness, indent=2, ensure_ascii=False) + "\n"
        attempted_paths.append(witness_path)
        _write_output_file(witness_path, reject_json.encode("utf-8"))
        if as_json:
            reject_payload: dict[str, Any] = {
                "verdict": "REJECT",
                "artifact_scope": result.artifact_scope,
                "witness_hash": reject_witness.get("witness_hash"),
                "witness": str(witness_path),
                "diagnostics": _diagnostics_payload(result.diagnostics),
            }
            _write_stdout(json.dumps(reject_payload, indent=2, ensure_ascii=False) + "\n")
        else:
            _write_stdout("REJECT\n")
            for diag in result.diagnostics:
                _write_stdout(f"  [{diag.code.value}] ({diag.invariant}) {diag.message}\n")
        return 1
    except (LtcError, OSError) as exc:
        _restore_outputs(prior_outputs, attempted_paths)
        if not out_dir_existed:
            _safe_prune_empty_dirs(out_dir, out_dir_anchor)
        if isinstance(exc, OSError):
            err = LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"Failed to write admission outputs under {out_dir}: {exc}",
                location=str(out_dir),
            )
            return _emit_admit_exception(err, as_json=as_json)
        return _emit_admit_exception(exc, as_json=as_json)


def _emit_sim_error(exc: LtcError, *, as_json: bool) -> int:
    cli_config_codes = frozenset(
        {
            ErrorCode.CLI_IO_ERROR,
            ErrorCode.SCHEMA_VALIDATION_FAILED,
            ErrorCode.SIM_UNSUPPORTED_SEAM_MODE,
        }
    )
    if any(d.code in cli_config_codes for d in exc.diagnostics):
        return _emit_io_error(exc, as_json=as_json)
    res = VerificationResult(passed=False, diagnostics=exc.diagnostics)
    _emit_result(res, as_json=as_json)
    return 1


def _run_sim(args: argparse.Namespace) -> int:
    from qt_ltc.cli.stress_trace import load_stress_trace_file
    from qt_ltc.sim.simulator import simulate
    from qt_ltc.sim.types import (
        CultivationModel,
        ScheduledStressEvent,
        SimConfig,
        load_cultivation_model,
    )
    from qt_ltc.sim.zenodo_replay import (
        HeavyTailLatencyModel,
        load_b8_shots,
        load_json_weight_shots,
        load_latency_model,
        load_zenodo_meta,
        replay_zenodo_slice,
    )

    ir_path: Path = args.ir
    witness_path: Path = args.witness
    replay_path: Path | None = args.replay
    replay_meta_path: Path | None = args.replay_meta
    latency_model_path: Path | None = args.latency_model
    cultivation_model_path: Path | None = args.cultivation_model
    stress_events_path: Path | None = args.stress_events
    shots_count: int = args.shots
    shot_offset: int = args.shot_offset
    branch_policy = cast(Any, args.branch_policy)
    seed: int = args.seed
    max_cycles: int | None = args.max_cycles
    out_path: Path | None = args.out
    as_json: bool = args.as_json
    contract_version = cast(ContractVersion, args.contract_version)

    try:
        for label, path in (
            ("--ir", ir_path),
            ("--witness", witness_path),
            ("--replay", replay_path),
            ("--replay-meta", replay_meta_path),
            ("--latency-model", latency_model_path),
            ("--cultivation-model", cultivation_model_path),
            ("--stress-events", stress_events_path),
        ):
            if path is not None and not path.is_file():
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"{label} file not found: {path}",
                    location=str(path),
                )
        if shots_count < 1:
            raise LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"--shots must be >= 1, got {shots_count}",
            )
        if shot_offset < 0:
            raise LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"--shot-offset must be >= 0, got {shot_offset}",
            )
        if max_cycles is not None and max_cycles < 0:
            raise LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"--max-cycles must be >= 0, got {max_cycles}",
            )
        if replay_path is None:
            if replay_meta_path is not None:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    "--replay-meta requires --replay",
                )
            if shots_count != 1 or shot_offset != 0:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    "--shots and --shot-offset require --replay",
                )

        mlir_text = _read_text_safe(ir_path, "--ir")
        if contract_version == "2.0":
            witness_raw_v2 = _read_json_v2_any(witness_path, "--witness")
            sim_markers_v2: list[VersionMarker] = []
            sim_markers_v2.extend(detect_mlir_version_markers(mlir_text, source=str(ir_path)))
            sim_markers_v2.extend(
                detect_json_version_markers(witness_raw_v2, source=str(witness_path))
            )
            for opt_label, opt_path in (
                ("--replay-meta", replay_meta_path),
                ("--latency-model", latency_model_path),
                ("--cultivation-model", cultivation_model_path),
                ("--stress-events", stress_events_path),
            ):
                if opt_path is not None:
                    opt_obj = _read_json_v2_any(opt_path, opt_label)
                    sim_markers_v2.extend(
                        detect_json_version_markers(opt_obj, source=str(opt_path))
                    )
            if replay_path is not None and replay_path.suffix.lower() != ".b8":
                for replay_obj in _read_replay_json_v2(replay_path):
                    sim_markers_v2.extend(
                        detect_json_version_markers(replay_obj, source=str(replay_path))
                    )
            check_contract_version_markers("2.0", sim_markers_v2)
            if not isinstance(witness_raw_v2, dict):
                raise _schema_error(
                    "Witness JSON top-level value must be an object",
                    location=str(witness_path),
                    expected="object",
                    actual=type(witness_raw_v2).__name__,
                )
            wit_v2_diag = validate_witness_bundle_v2_schema(cast(dict[str, object], witness_raw_v2))
            if wit_v2_diag is not None:
                raise LtcError(wit_v2_diag)
            raise slice1a_unenabled_error("sim", target_slice="Slice 1C")

        sim_markers_v1: list[VersionMarker] = []
        sim_markers_v1.extend(detect_mlir_version_markers(mlir_text, source=str(ir_path)))
        for p_opt in (
            witness_path,
            replay_meta_path,
            latency_model_path,
            cultivation_model_path,
            stress_events_path,
        ):
            sim_markers_v1.extend(_try_json_markers_v1(p_opt))
        if replay_path is not None and replay_path.suffix.lower() != ".b8":
            sim_markers_v1.extend(_try_replay_json_markers_v1(replay_path))
        check_contract_version_markers("1.0", sim_markers_v1)

        witness_text = _read_text_safe(witness_path, "--witness")
        try:
            witness_obj = json.loads(witness_text)
        except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
            raise LtcError.create(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "CLI_SCHEMA",
                f"Malformed witness JSON in {witness_path}: {exc}",
                location=str(witness_path),
            ) from exc
        if not isinstance(witness_obj, dict):
            raise LtcError.create(
                ErrorCode.SCHEMA_VALIDATION_FAILED,
                "CLI_SCHEMA",
                "Witness JSON top-level value must be an object",
                location=str(witness_path),
            )

        if latency_model_path is not None:
            try:
                latency_model = load_latency_model(latency_model_path)
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                OverflowError,
            ) as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Invalid --latency-model configuration {latency_model_path}: {exc}",
                    location=str(latency_model_path),
                ) from exc
        else:
            latency_model = HeavyTailLatencyModel(
                p_tail=0.0,
                tail_dist="pareto",
                tail_scale_ns=1.0,
                tail_alpha=2.0,
            )

        cultivation_model: CultivationModel | None = None
        if cultivation_model_path is not None:
            try:
                cultivation_model = load_cultivation_model(cultivation_model_path)
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                OverflowError,
                RecursionError,
            ) as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Invalid --cultivation-model configuration {cultivation_model_path}: {exc}",
                    location=str(cultivation_model_path),
                ) from exc

        sim_cfg = SimConfig(branch_policy=branch_policy, seed=seed)

        scheduled_stress_events: tuple[ScheduledStressEvent, ...] = ()
        if stress_events_path is not None:
            try:
                parsed_events = load_stress_trace_file(stress_events_path)
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                TypeError,
                OverflowError,
                RecursionError,
            ) as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Invalid --stress-events input {stress_events_path}: {exc}",
                    location=str(stress_events_path),
                ) from exc
            scheduled_stress_events = tuple(
                ScheduledStressEvent(cycle=ev.cycle, event=ev) for ev in parsed_events
            )

        if replay_path is None:
            sim_result = simulate(
                mlir_text,
                witness_text,
                stress_events=scheduled_stress_events,
                config=sim_cfg,
                max_cycles=max_cycles,
                cultivation_model=cultivation_model,
            )
            audit_payload = sim_result.to_audit_log()
            out_text = json.dumps(audit_payload, indent=2, ensure_ascii=False) + "\n"
            out_bytes = out_text.encode("utf-8")
            if out_path is not None:
                try:
                    _atomic_write_bytes(out_path, out_bytes)
                except OSError as exc:
                    raise LtcError.create(
                        ErrorCode.CLI_IO_ERROR,
                        "CLI_IO",
                        f"Failed to write simulation output {out_path}: {exc}",
                        location=str(out_path),
                    ) from exc
            if as_json:
                _write_stdout(out_text)
            else:
                _write_stdout(
                    f"{sim_result.verdict} total_cycles={sim_result.total_cycles} "
                    f"incidents={len(sim_result.incidents)} "
                    f"guard_violations={len(sim_result.guard_violations)}\n"
                )
            return 0 if sim_result.verdict in ("PASS", "ABORTED") else 1

        if replay_path.suffix.lower() == ".b8":
            if replay_meta_path is None:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    "--replay-meta is required when --replay specifies a .b8 file",
                    location=str(replay_path),
                )
            try:
                meta = load_zenodo_meta(replay_meta_path)
                shots = load_b8_shots(
                    replay_path,
                    meta,
                    shot_offset=shot_offset,
                    max_shots=shots_count,
                )
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                OverflowError,
            ) as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Invalid .b8 replay input {replay_path}: {exc}",
                    location=str(replay_path),
                ) from exc
        else:
            if replay_meta_path is not None:
                try:
                    _ = load_zenodo_meta(replay_meta_path)
                except (
                    OSError,
                    UnicodeDecodeError,
                    json.JSONDecodeError,
                    ValueError,
                    OverflowError,
                ) as exc:
                    raise LtcError.create(
                        ErrorCode.CLI_IO_ERROR,
                        "CLI_IO",
                        f"Invalid --replay-meta {replay_meta_path}: {exc}",
                        location=str(replay_meta_path),
                    ) from exc
            try:
                meta, shots = load_json_weight_shots(
                    replay_path,
                    shot_offset=shot_offset,
                    max_shots=shots_count,
                )
            except (
                OSError,
                UnicodeDecodeError,
                json.JSONDecodeError,
                ValueError,
                OverflowError,
            ) as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Invalid weight-trace replay input {replay_path}: {exc}",
                    location=str(replay_path),
                ) from exc

        replay_summary = replay_zenodo_slice(
            mlir_text,
            witness_text,
            shots,
            latency_model,
            dataset_name=meta.dataset_name,
            provenance=meta.provenance,
            config=sim_cfg,
            seed=seed,
            max_cycles=max_cycles,
            cultivation_model=cultivation_model,
            base_stress_events=scheduled_stress_events,
        )
        summary_dict = replay_summary.to_dict()
        out_text = json.dumps(summary_dict, indent=2, ensure_ascii=False) + "\n"
        out_bytes = out_text.encode("utf-8")
        if out_path is not None:
            try:
                _atomic_write_bytes(out_path, out_bytes)
            except OSError as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Failed to write replay output {out_path}: {exc}",
                    location=str(out_path),
                ) from exc
        if as_json:
            _write_stdout(out_text)
        else:
            _write_stdout(
                f"REPLAY {replay_summary.dataset_name} "
                f"shots={replay_summary.shots_replayed} "
                f"passed={replay_summary.shots_passed} "
                f"aborted={replay_summary.shots_aborted} "
                f"invariant_violations={replay_summary.shots_invariant_violation}\n"
            )
        return 0 if replay_summary.shots_invariant_violation == 0 else 1
    except LtcError as exc:
        if contract_version == "2.0":
            return _emit_v2_error(exc, as_json=as_json)
        if any(d.code == ErrorCode.VERSION_UNSUPPORTED for d in exc.diagnostics):
            return _emit_version_error(exc, as_json=as_json)
        return _emit_sim_error(exc, as_json=as_json)
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        err = LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Simulation configuration error: {exc}",
        )
        return _emit_io_error(err, as_json=as_json)


def _run_compile(args: argparse.Namespace) -> int:
    from qt_ltc.frontend import (
        FrontendError,
        compile_pbc_to_ltc,
        compile_qasm2_to_ltc,
        load_hardware_map_file,
        load_pbc_circuit_file,
        load_qasm3_file,
        lower_qasm3_to_pbc,
    )

    pbc_path: Path | None = args.pbc
    qasm_path: Path | None = args.qasm
    qasm3_path: Path | None = args.qasm3
    hw_map_path: Path = args.hw_map
    out_dir: Path = args.out_dir
    as_json: bool = args.as_json
    contract_version = cast(ContractVersion, args.contract_version)

    try:
        for label, path in (
            ("--pbc", pbc_path),
            ("--qasm", qasm_path),
            ("--qasm3", qasm3_path),
            ("--hw-map", hw_map_path),
        ):
            if path is not None and not path.is_file():
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"{label} file not found: {path}",
                    location=str(path),
                )

        if contract_version == "2.0":
            hw_map_raw_v2 = _read_json_v2_any(hw_map_path, "--hw-map")
            compile_markers_v2: list[VersionMarker] = list(
                detect_json_version_markers(hw_map_raw_v2, source=str(hw_map_path))
            )
            if pbc_path is not None:
                pbc_raw_v2 = _read_json_v2_any(pbc_path, "--pbc")
                compile_markers_v2.extend(
                    detect_json_version_markers(pbc_raw_v2, source=str(pbc_path))
                )
            elif qasm_path is not None:
                _ = _read_text_safe(qasm_path, "--qasm")
            else:
                assert qasm3_path is not None
                _ = _read_text_safe(qasm3_path, "--qasm3")
            check_contract_version_markers("2.0", compile_markers_v2)
            if not isinstance(hw_map_raw_v2, dict):
                raise _schema_error(
                    "--hw-map JSON top-level value must be an object",
                    location=str(hw_map_path),
                    expected="object",
                    actual=type(hw_map_raw_v2).__name__,
                )
            hw_v2_diags = validate_hardware_map_v2_schema(cast(dict[str, object], hw_map_raw_v2))
            if hw_v2_diags:
                raise LtcError(hw_v2_diags[0], extra_diagnostics=hw_v2_diags[1:])
            raise slice1a_unenabled_error("compile", target_slice="Slice 1B")

        compile_markers_v1: list[VersionMarker] = []
        compile_markers_v1.extend(_try_json_markers_v1(hw_map_path))
        compile_markers_v1.extend(_try_json_markers_v1(pbc_path))
        check_contract_version_markers("1.0", compile_markers_v1)

        hw_map = load_hardware_map_file(hw_map_path)
        if pbc_path is not None:
            pbc_circuit = load_pbc_circuit_file(pbc_path)
            artifacts = compile_pbc_to_ltc(pbc_circuit, hw_map)
            stem = pbc_circuit.circuit_name
        elif qasm_path is not None:
            qasm_text = _read_text_safe(qasm_path, "--qasm")
            stem = qasm_path.stem
            artifacts = compile_qasm2_to_ltc(qasm_text, hw_map, circuit_name=stem)
        else:
            assert qasm3_path is not None
            stem = qasm3_path.stem
            qasm3_program = load_qasm3_file(qasm3_path)
            qasm3_circuit, _ = lower_qasm3_to_pbc(
                qasm3_program,
                circuit_name=stem,
                num_components=hw_map.num_components,
            )
            artifacts = compile_pbc_to_ltc(
                qasm3_circuit,
                hw_map,
                manifest_source_provenance="qasm3_lowered",
            )
    except LtcError as exc:
        if contract_version == "2.0":
            return _emit_v2_error(exc, as_json=as_json)
        if any(d.code == ErrorCode.VERSION_UNSUPPORTED for d in exc.diagnostics):
            return _emit_version_error(exc, as_json=as_json)
        return _emit_io_error(exc, as_json=as_json)
    except FrontendError as exc:
        if isinstance(exc.__cause__, (OSError, UnicodeDecodeError, json.JSONDecodeError)):
            err = LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                str(exc),
                location=exc.location,
            )
            return _emit_io_error(err, as_json=as_json)
        return _emit_frontend_error(
            exc.code,
            str(exc),
            location=exc.location,
            as_json=as_json,
        )
    except (
        OSError,
        UnicodeDecodeError,
        ValueError,
        TypeError,
        OverflowError,
        RecursionError,
    ) as exc:
        err = LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Frontend compile error: {exc}",
        )
        return _emit_io_error(err, as_json=as_json)

    raw_mlir_path = out_dir / f"{stem}_raw.mlir"
    pbc_out_path = out_dir / f"{stem}.pbc.json"
    stress_out_path = out_dir / f"{stem}_stress_trace.json"
    catalog_out_path = out_dir / f"{stem}_catalog.json"
    budget_out_path = out_dir / f"{stem}_budget.json"
    policy_out_path = out_dir / f"{stem}_policy.json"
    stall_out_path = out_dir / f"{stem}_stall.json"
    manifest_out_path = out_dir / f"{stem}_manifest.json"

    output_specs: tuple[tuple[Path, str], ...] = (
        (raw_mlir_path, artifacts.raw_mlir_text),
        (pbc_out_path, artifacts.pbc_json_text),
        (stress_out_path, artifacts.stress_trace_json_text),
        (catalog_out_path, artifacts.catalog_json_text),
        (budget_out_path, artifacts.budget_json_text),
        (policy_out_path, artifacts.policy_json_text),
        (stall_out_path, artifacts.stall_json_text),
        (manifest_out_path, artifacts.manifest_json_text),
    )
    out_dir_existed = out_dir.exists()
    out_dir_anchor = out_dir if out_dir_existed else _nearest_existing_ancestor(out_dir)
    prior_outputs: dict[Path, bytes | None] = {}
    attempted_paths: list[Path] = []
    try:
        for path, _ in output_specs:
            prior_outputs[path] = _snapshot_output(path)
        for path, text in output_specs:
            attempted_paths.append(path)
            _write_output_file(path, text.encode("utf-8"), context="compile")
    except (LtcError, OSError) as exc:
        _restore_outputs(prior_outputs, attempted_paths)
        if not out_dir_existed:
            _safe_prune_empty_dirs(out_dir, out_dir_anchor)
        if isinstance(exc, OSError):
            err = LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"Failed to write compile outputs under {out_dir}: {exc}",
                location=str(out_dir),
            )
            return _emit_io_error(err, as_json=as_json)
        return _emit_io_error(exc, as_json=as_json)

    summary_payload: dict[str, Any] = {
        "status": "COMPILE_OK",
        "circuit_name": stem,
        "provenance": artifacts.manifest_dict["provenance"],
        "source_provenance": artifacts.manifest_dict["source_provenance"],
        "raw_mlir_sha256": artifacts.manifest_dict["raw_mlir_sha256"],
        "pbc_json_sha256": artifacts.manifest_dict["pbc_json_sha256"],
        "stress_trace_sha256": artifacts.manifest_dict["stress_trace_sha256"],
        "files": {
            "raw_mlir": str(raw_mlir_path),
            "pbc": str(pbc_out_path),
            "stress_trace": str(stress_out_path),
            "catalog": str(catalog_out_path),
            "budget": str(budget_out_path),
            "policy": str(policy_out_path),
            "stall": str(stall_out_path),
            "manifest": str(manifest_out_path),
        },
    }
    if as_json:
        _write_stdout(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n")
    else:
        _write_stdout(
            f"COMPILE {stem} provenance={artifacts.manifest_dict['provenance']} "
            f"required_pool={artifacts.manifest_dict['required_pool']}\n"
        )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8_lf()
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "verify":
        ir_path: Path = args.ir
        witness_path: Path | None = args.witness
        qir_path: Path | None = args.qir
        contract_version = cast(ContractVersion, args.contract_version)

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

            verify_markers: list[VersionMarker] = []
            verify_markers.extend(detect_mlir_version_markers(mlir_text, source=str(ir_path)))
            if qir_text is not None and qir_path is not None:
                verify_markers.extend(detect_qir_version_markers(qir_text, source=str(qir_path)))

            if contract_version == "2.0":
                witness_obj_v2: Any = None
                if witness_text is not None and witness_path is not None:
                    try:
                        witness_obj_v2 = json.loads(
                            witness_text, parse_constant=_reject_json_constant
                        )
                    except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
                        raise _schema_error(
                            f"Malformed witness JSON: {exc}",
                            location=str(witness_path),
                        ) from exc
                    verify_markers.extend(
                        detect_json_version_markers(witness_obj_v2, source=str(witness_path))
                    )
                check_contract_version_markers("2.0", verify_markers)
                if witness_text is not None and witness_path is not None:
                    if not isinstance(witness_obj_v2, dict):
                        raise _schema_error(
                            "Witness JSON top-level value must be an object",
                            location=str(witness_path),
                            expected="object",
                            actual=type(witness_obj_v2).__name__,
                        )
                    wit_diag = validate_witness_bundle_v2_schema(
                        cast(dict[str, object], witness_obj_v2)
                    )
                    if wit_diag is not None:
                        raise LtcError(wit_diag)
                raise slice1a_unenabled_error("verify", target_slice="Slice 1B")

            if witness_path is not None:
                verify_markers.extend(_try_json_markers_v1(witness_path))
            check_contract_version_markers("1.0", verify_markers)
        except LtcError as exc:
            if contract_version == "2.0":
                return _emit_v2_error(exc, as_json=args.as_json)
            if any(d.code == ErrorCode.VERSION_UNSUPPORTED for d in exc.diagnostics):
                return _emit_version_error(exc, as_json=args.as_json)
            return _emit_io_error(exc, as_json=args.as_json)

        result = verify_artifacts(mlir_text, witness_text=witness_text, qir_text=qir_text)
        _emit_result(result, as_json=args.as_json)
        if not result.passed and any(d.code == ErrorCode.CLI_IO_ERROR for d in result.diagnostics):
            return 2
        return 0 if result.passed else 1

    if args.command == "synth-lut":
        return _run_synth_lut(args)

    if args.command == "admit":
        return _run_admit(args)

    if args.command == "sim":
        return _run_sim(args)

    if args.command == "compile":
        return _run_compile(args)

    return 2


def _emit_result(result: VerificationResult, *, as_json: bool) -> None:
    if as_json:
        _write_stdout(_result_to_json(result) + "\n")
    elif result.passed:
        _write_stdout("PASS\n")
    else:
        _write_stdout("FAIL\n")
        for diag in result.diagnostics:
            _write_stdout(f"  [{diag.code.value}] ({diag.invariant}) {diag.message}\n")


if __name__ == "__main__":
    raise SystemExit(main())
