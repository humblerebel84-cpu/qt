from __future__ import annotations

import importlib.resources
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError

from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError, VerificationResult
from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import MlirModule
from qt_ltc.verifier.checks_static import check_static_invariants
from qt_ltc.verifier.checks_witness import check_witness_invariants

if TYPE_CHECKING:
    from qt_ltc.qir.model import QirModuleBundle

_MAX_VALIDATOR_CACHE = 8
_VALIDATOR_CACHE: dict[str, Draft202012Validator] = {}


def _compile_validator(digest: str, raw_text: str) -> Draft202012Validator:
    cached = _VALIDATOR_CACHE.get(digest)
    if cached is not None:
        return cached
    raw: Any = json.loads(raw_text)
    Draft202012Validator.check_schema(raw)
    validator = Draft202012Validator(raw)
    if len(_VALIDATOR_CACHE) >= _MAX_VALIDATOR_CACHE:
        oldest_key = next(iter(_VALIDATOR_CACHE))
        del _VALIDATOR_CACHE[oldest_key]
    _VALIDATOR_CACHE[digest] = validator
    return validator


def _load_schema_validator(
    schema_name: str,
    explicit_path: Path | None,
) -> Draft202012Validator:
    if explicit_path is not None:
        raw_text = explicit_path.read_text(encoding="utf-8")
    else:
        repo_file = Path(__file__).resolve().parents[3] / "schemas" / schema_name
        if repo_file.is_file():
            raw_text = repo_file.read_text(encoding="utf-8")
        else:
            raw_text = (
                importlib.resources.files("qt_ltc._schemas")
                .joinpath(schema_name)
                .read_text(encoding="utf-8")
            )
    digest = sha256_bytes(raw_text.encode("utf-8"))
    return _compile_validator(digest, raw_text)


def _validate_with_schema(
    payload: Any,
    *,
    schema_name: str,
    explicit_path: Path | None,
    root_loc: str,
) -> Diagnostic | None:
    try:
        validator = _load_schema_validator(schema_name, explicit_path)
    except (OSError, ModuleNotFoundError, TypeError) as exc:
        return Diagnostic(
            code=ErrorCode.CLI_IO_ERROR,
            invariant="IO",
            message=f"Failed to read schema {schema_name!r}: {exc}",
            location=root_loc,
        )
    except (SchemaError, json.JSONDecodeError, ValueError) as exc:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message=f"Invalid schema {schema_name!r}: {exc}",
            location=root_loc,
        )

    try:
        validator.validate(payload)
    except ValidationError as exc:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message=exc.message,
            location=".".join(str(p) for p in exc.path) or root_loc,
        )
    except (SchemaError, ValueError) as exc:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message=f"Schema evaluation failed for {schema_name!r}: {exc}",
            location=root_loc,
        )
    return None


def validate_witness_bundle_schema(
    witness: Mapping[str, JsonValue],
    *,
    schema_path: Path | None = None,
) -> Diagnostic | None:
    """Validate a witness bundle dictionary against witness_bundle.schema.json."""
    return _validate_with_schema(
        witness,
        schema_name="witness_bundle.schema.json",
        explicit_path=schema_path,
        root_loc="witness",
    )


def validate_sim_audit_log_schema(
    audit_log: Mapping[str, JsonValue],
    *,
    schema_path: Path | None = None,
) -> Diagnostic | None:
    """Validate a simulator audit log dictionary against sim_audit_log.schema.json."""
    return _validate_with_schema(
        audit_log,
        schema_name="sim_audit_log.schema.json",
        explicit_path=schema_path,
        root_loc="sim_audit_log",
    )


def _extract_witness_k_merges(witness: Mapping[str, JsonValue] | None) -> int | None:
    if witness is None:
        return None
    selected = witness.get("selected")
    if not isinstance(selected, Mapping):
        return None
    stall_verdict = selected.get("stall_verdict")
    if not isinstance(stall_verdict, Mapping):
        return None
    k_merges = stall_verdict.get("K_merges")
    if isinstance(k_merges, int) and not isinstance(k_merges, bool):
        return k_merges
    return None


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted")


def verify_parsed(
    module: MlirModule,
    *,
    witness: Mapping[str, JsonValue] | None = None,
    qir_bundle: QirModuleBundle | None = None,
    schema_path: Path | None = None,
) -> VerificationResult:
    """Verify V1-V9 (and V10a/b/c when witness is supplied) on parsed artifacts."""
    diags: list[Diagnostic] = []

    if qir_bundle is not None:
        from qt_ltc.qir.projector import projection_to_dict

        qir_diag = _validate_with_schema(
            projection_to_dict(qir_bundle.projection),
            schema_name="qir_projection.schema.json",
            explicit_path=None,
            root_loc="qir.$",
        )
        if qir_diag is not None:
            diags.append(qir_diag)
            return VerificationResult(passed=False, diagnostics=tuple(diags))

    if witness is not None:
        wit_diag = _validate_with_schema(
            witness,
            schema_name="witness_bundle.schema.json",
            explicit_path=schema_path,
            root_loc="$",
        )
        if wit_diag is not None:
            diags.append(wit_diag)
            return VerificationResult(passed=False, diagnostics=tuple(diags))

    witness_k_merges = _extract_witness_k_merges(witness)
    diags.extend(
        check_static_invariants(
            module,
            qir_bundle=qir_bundle,
            witness_k_merges=witness_k_merges,
        )
    )

    computed_ir_hash: str | None = None
    computed_qir_hash: str | None = None
    computed_witness_hash: str | None = None

    if witness is not None:
        try:
            wit_outcome = check_witness_invariants(module, witness, qir_bundle=qir_bundle)
        except LtcError as exc:
            diags.extend(exc.diagnostics)
        else:
            diags.extend(wit_outcome.diagnostics)
            computed_ir_hash = wit_outcome.computed_ir_hash
            computed_qir_hash = wit_outcome.computed_qir_hash
            computed_witness_hash = wit_outcome.computed_witness_hash

    return VerificationResult(
        passed=len(diags) == 0,
        diagnostics=tuple(diags),
        computed_ir_hash=computed_ir_hash,
        computed_qir_hash=computed_qir_hash,
        computed_witness_hash=computed_witness_hash,
    )


def verify_artifacts(
    mlir_text: str,
    *,
    witness_text: str | None = None,
    qir_text: str | None = None,
    schema_path: Path | None = None,
) -> VerificationResult:
    """Parse textual MLIR, optional QIR .ll, and optional witness JSON and verify V1-V10c."""
    try:
        module = parse_mlir(mlir_text)
    except LtcError as exc:
        return VerificationResult(passed=False, diagnostics=exc.diagnostics)

    qir_bundle: QirModuleBundle | None = None
    if qir_text is not None:
        from qt_ltc.qir.projector import extract_qir_bundle

        try:
            qir_bundle = extract_qir_bundle(qir_text)
        except LtcError as exc:
            return VerificationResult(passed=False, diagnostics=exc.diagnostics)

    witness_obj: Mapping[str, JsonValue] | None = None
    if witness_text is not None:
        try:
            loaded: Any = json.loads(witness_text, parse_constant=_reject_json_constant)
        except (json.JSONDecodeError, ValueError) as exc:
            return VerificationResult(
                passed=False,
                diagnostics=(
                    Diagnostic(
                        code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                        invariant="SCHEMA",
                        message=f"Malformed witness JSON: {exc}",
                    ),
                ),
            )
        if not isinstance(loaded, dict):
            return VerificationResult(
                passed=False,
                diagnostics=(
                    Diagnostic(
                        code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                        invariant="SCHEMA",
                        message="Witness JSON top-level value must be an object",
                    ),
                ),
            )
        witness_obj = cast(Mapping[str, JsonValue], loaded)

    return verify_parsed(
        module,
        witness=witness_obj,
        qir_bundle=qir_bundle,
        schema_path=schema_path,
    )


def verify_files(
    ir_path: Path,
    *,
    witness_path: Path | None = None,
    qir_path: Path | None = None,
    schema_path: Path | None = None,
) -> VerificationResult:
    """Read MLIR, optional QIR .ll, and optional witness JSON files and verify V1-V10c."""
    try:
        mlir_text = ir_path.read_text(encoding="utf-8")
        witness_text = (
            witness_path.read_text(encoding="utf-8") if witness_path is not None else None
        )
        qir_text = qir_path.read_text(encoding="utf-8") if qir_path is not None else None
    except (OSError, UnicodeDecodeError) as exc:
        return VerificationResult(
            passed=False,
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.CLI_IO_ERROR,
                    invariant="IO",
                    message=f"Failed to read artifact file: {exc}",
                ),
            ),
        )
    return verify_artifacts(
        mlir_text,
        witness_text=witness_text,
        qir_text=qir_text,
        schema_path=schema_path,
    )
