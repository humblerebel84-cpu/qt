from __future__ import annotations

import argparse
import copy
import json
from collections.abc import Sequence
from pathlib import Path
from typing import cast

from qt_ltc.cli.main import (
    _BITCODE_MAGIC_HEADERS,
    _add_contract_version_arg,
    _atomic_write_bytes,
    _configure_stdio_utf8_lf,
    _diagnostics_payload,
    _read_bytes_safe,
    _SafeArgumentParser,
    _write_stderr,
    _write_stdout,
)
from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import JsonValue, canonicalize_jcs, sha256_bytes
from qt_ltc.core.versioning import (
    V1_QIR_PROJECTION_VERSION,
    V2_QIR_PROJECTION_VERSION,
    ContractVersion,
    check_contract_version_markers,
    detect_qir_version_markers,
    slice1a_unenabled_error,
)
from qt_ltc.qir.bitcode_bridge import normalize_bitcode_to_ir
from qt_ltc.qir.projector import extract_qir_bundle, projection_to_dict
from qt_ltc.verifier import validate_qir_projection_schema


def _build_parser() -> _SafeArgumentParser:
    parser = _SafeArgumentParser(
        prog="qir-canonical",
        description=(
            "Project textual LLVM IR (.ll) or LLVM bitcode (.bc) via "
            "qir_ltc_projection_jcs_v1 into deterministic RFC 8785 JCS JSON and SHA-256."
        ),
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        default=None,
        help="Path to lowered QIR .ll or .bc file",
    )
    parser.add_argument(
        "--input",
        dest="input_flag",
        type=Path,
        default=None,
        help="Alternative flag form for path to lowered QIR .ll or .bc file",
    )
    parser.add_argument(
        "--strip-witness-hash",
        action="store_true",
        dest="strip_witness_hash",
        help="Force !qir.ltc.admitted[11] to '' prior to canonicalization (V10b verified_qir_hash)",
    )
    parser.add_argument(
        "--hash-only",
        action="store_true",
        dest="hash_only",
        help="Emit only the sha256:<64-hex> digest (or include it in --json envelope)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write canonical JCS projection (or digest when --hash-only) atomically to path",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit deterministic structured JSON output to stdout",
    )
    _add_contract_version_arg(parser)
    return parser


def _emit_error(
    exc: LtcError,
    *,
    as_json: bool,
    contract_version: ContractVersion = "1.0",
) -> int:
    is_cli_io = any(d.code == ErrorCode.CLI_IO_ERROR for d in exc.diagnostics)
    canon_label = (
        V2_QIR_PROJECTION_VERSION if contract_version == "2.0" else V1_QIR_PROJECTION_VERSION
    )
    if as_json:
        payload: dict[str, object] = {
            "status": "FAIL",
            "qir_canonicalization": canon_label,
            "diagnostics": _diagnostics_payload(exc.diagnostics),
        }
        _write_stdout(json.dumps(payload, indent=2, ensure_ascii=True) + "\n")
    else:
        for diag in exc.diagnostics:
            _write_stderr(f"error: [{diag.code.value}] {diag.message}\n")
    return 2 if is_cli_io else 1


def _resolve_input_path(args: argparse.Namespace) -> Path:
    pos: Path | None = args.input_path
    flag: Path | None = args.input_flag
    if pos is not None and flag is not None:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            "Specify input path either positionally or via --input, not both",
        )
    chosen = pos if pos is not None else flag
    if chosen is None:
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            "Missing required QIR input file path (pass <path> or --input <path>)",
        )
    if not chosen.is_file():
        raise LtcError.create(
            ErrorCode.CLI_IO_ERROR,
            "CLI_IO",
            f"Input file not found: {chosen}",
            location=str(chosen),
        )
    return chosen


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8_lf()
    parser = _build_parser()
    args = parser.parse_args(argv)
    as_json: bool = bool(args.as_json)
    strip_witness_hash: bool = bool(args.strip_witness_hash)
    hash_only: bool = bool(args.hash_only)
    out_path: Path | None = args.out
    contract_version = cast(ContractVersion, args.contract_version)

    try:
        in_path = _resolve_input_path(args)
        if out_path is not None and out_path.resolve() == in_path.resolve():
            raise LtcError.create(
                ErrorCode.CLI_IO_ERROR,
                "CLI_IO",
                f"Refusing to overwrite QIR input file in-place via --out: {out_path}",
                location=str(out_path),
            )
        raw_bytes = _read_bytes_safe(in_path, "QIR input")
        is_bitcode = raw_bytes.startswith(_BITCODE_MAGIC_HEADERS) or in_path.suffix.lower() == ".bc"
        if is_bitcode:
            llvm_text = normalize_bitcode_to_ir(raw_bytes)
        else:
            try:
                llvm_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"QIR input file {in_path} is not valid UTF-8 text: {exc}",
                    location=str(in_path),
                ) from exc

        qir_markers = detect_qir_version_markers(llvm_text, source=str(in_path))
        check_contract_version_markers(contract_version, qir_markers)
        if contract_version == "2.0":
            raise slice1a_unenabled_error("qir-canonical", target_slice="Slice 1B")

        bundle = extract_qir_bundle(llvm_text)
        base_projection = projection_to_dict(bundle.projection)
        schema_diag = validate_qir_projection_schema(base_projection)
        if schema_diag is not None:
            raise LtcError(schema_diag)

        if strip_witness_hash:
            out_projection = base_projection
            qir_canon_name = "qir_ltc_projection_jcs_v1"
        else:
            out_projection = copy.deepcopy(base_projection)
            meta_obj = cast(dict[str, JsonValue], out_projection["module_metadata"])
            admitted_list = cast(list[JsonValue], meta_obj["admitted"])
            admitted_list[11] = bundle.stamped_witness_hash
            stamped_diag = validate_qir_projection_schema(
                out_projection, allow_stamped_witness_hash=True
            )
            if stamped_diag is not None:
                raise LtcError(stamped_diag)
            qir_canon_name = "qir_ltc_projection_jcs_v1_stamped"

        canonical_jcs_bytes = canonicalize_jcs(out_projection)
        qir_hash = sha256_bytes(canonical_jcs_bytes)

        file_text = (qir_hash if hash_only else canonical_jcs_bytes.decode("utf-8")) + "\n"
        if out_path is not None:
            try:
                _atomic_write_bytes(out_path, file_text.encode("utf-8"))
            except OSError as exc:
                raise LtcError.create(
                    ErrorCode.CLI_IO_ERROR,
                    "CLI_IO",
                    f"Failed to write canonical QIR output {out_path}: {exc}",
                    location=str(out_path),
                ) from exc

        if as_json:
            payload: dict[str, JsonValue] = {
                "status": "PASS",
                "qir_canonicalization": qir_canon_name,
                "strip_witness_hash": strip_witness_hash,
                "stamped_witness_hash": bundle.stamped_witness_hash,
                "qir_hash": qir_hash,
                "projection": out_projection,
            }
            _write_stdout(json.dumps(payload, indent=2, ensure_ascii=True) + "\n")
        elif out_path is None:
            _write_stdout(file_text)
        elif hash_only:
            _write_stdout(qir_hash + "\n")
        return 0
    except LtcError as exc:
        return _emit_error(exc, as_json=as_json, contract_version=contract_version)


if __name__ == "__main__":
    raise SystemExit(main())
