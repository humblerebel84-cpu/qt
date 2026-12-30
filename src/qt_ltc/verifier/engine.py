from __future__ import annotations

import importlib.resources
import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from jsonschema import Draft202012Validator, validators
from jsonschema.exceptions import SchemaError, ValidationError
from referencing.exceptions import Unresolvable as ReferencingUnresolvable

from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError, VerificationResult
from qt_ltc.core.jcs_hash import JsonValue, sha256_bytes
from qt_ltc.core.mlir_parser import parse_mlir
from qt_ltc.core.model import MlirModule
from qt_ltc.verifier.checks_static import check_static_invariants
from qt_ltc.verifier.checks_witness import check_witness_invariants

if TYPE_CHECKING:
    from qt_ltc.qir.model import QirModuleBundle

_MAX_VALIDATOR_CACHE = 16
_VALIDATOR_CACHE: dict[str, Draft202012Validator] = {}


def _is_plain_json_integer(_checker: object, instance: object) -> bool:
    return isinstance(instance, int) and not isinstance(instance, bool)


_STRICT_INT_TYPE_CHECKER = Draft202012Validator.TYPE_CHECKER.redefine(
    "integer", _is_plain_json_integer
)
_STRICT_INT_VALIDATOR_CLS: type[Draft202012Validator] = cast(
    type[Draft202012Validator],
    cast(Any, validators).extend(Draft202012Validator, type_checker=_STRICT_INT_TYPE_CHECKER),
)


def _compile_validator(
    digest: str,
    raw_text: str,
    *,
    strict_int: bool = False,
) -> Draft202012Validator:
    cache_key = f"strict:{digest}" if strict_int else digest
    cached = _VALIDATOR_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw: Any = json.loads(raw_text)
    Draft202012Validator.check_schema(raw)
    validator_cls: type[Draft202012Validator] = (
        _STRICT_INT_VALIDATOR_CLS if strict_int else Draft202012Validator
    )
    validator = validator_cls(raw)
    if len(_VALIDATOR_CACHE) >= _MAX_VALIDATOR_CACHE:
        oldest_key = next(iter(_VALIDATOR_CACHE))
        del _VALIDATOR_CACHE[oldest_key]
    _VALIDATOR_CACHE[cache_key] = validator
    return validator


def _load_schema_text(schema_name: str, explicit_path: Path | None) -> str:
    if explicit_path is not None:
        return explicit_path.read_text(encoding="utf-8")
    repo_file = Path(__file__).resolve().parents[3] / "schemas" / schema_name
    if repo_file.is_file():
        return repo_file.read_text(encoding="utf-8")
    return (
        importlib.resources.files("qt_ltc._schemas")
        .joinpath(schema_name)
        .read_text(encoding="utf-8")
    )


def _load_schema_validator(
    schema_name: str,
    explicit_path: Path | None,
    *,
    strict_int: bool = False,
) -> Draft202012Validator:
    raw_text = _load_schema_text(schema_name, explicit_path)
    digest = sha256_bytes(raw_text.encode("utf-8"))
    return _compile_validator(digest, raw_text, strict_int=strict_int)


def _load_stamped_qir_validator(explicit_path: Path | None) -> Draft202012Validator:
    raw_text = _load_schema_text("qir_projection.schema.json", explicit_path)
    raw_obj: Any = json.loads(raw_text)
    if isinstance(raw_obj, dict):
        props = raw_obj.get("properties")
        if isinstance(props, dict):
            meta = props.get("module_metadata")
            if isinstance(meta, dict):
                meta_props = meta.get("properties")
                if isinstance(meta_props, dict):
                    admitted = meta_props.get("admitted")
                    if isinstance(admitted, dict):
                        items = admitted.get("prefixItems")
                        if isinstance(items, list) and len(items) == 12:
                            items[11] = {
                                "anyOf": [
                                    {"const": ""},
                                    {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
                                ]
                            }
    stamped_text = json.dumps(raw_obj, sort_keys=True, separators=(",", ":"))
    digest = sha256_bytes(stamped_text.encode("utf-8"))
    return _compile_validator(digest, stamped_text)


def _load_stamped_qir_v2_validator(explicit_path: Path | None) -> Draft202012Validator:
    raw_text = _load_schema_text("qir_projection_v2.schema.json", explicit_path)
    raw_obj: Any = json.loads(raw_text)
    if isinstance(raw_obj, dict):
        props = raw_obj.get("properties")
        if isinstance(props, dict):
            meta = props.get("module_metadata")
            if isinstance(meta, dict):
                meta_props = meta.get("properties")
                if isinstance(meta_props, dict):
                    admitted = meta_props.get("admitted_v2")
                    if isinstance(admitted, dict):
                        items = admitted.get("prefixItems")
                        if isinstance(items, list) and len(items) == 9:
                            items[8] = {
                                "anyOf": [
                                    {"const": ""},
                                    {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$"},
                                ]
                            }
    stamped_text = json.dumps(raw_obj, sort_keys=True, separators=(",", ":"))
    digest = sha256_bytes(stamped_text.encode("utf-8"))
    return _compile_validator(digest, stamped_text, strict_int=True)


def _validate_with_schema(
    payload: Any,
    *,
    schema_name: str,
    explicit_path: Path | None,
    root_loc: str,
    validator_override: Draft202012Validator | None = None,
    strict_int: bool = False,
) -> Diagnostic | None:
    try:
        validator = (
            validator_override
            if validator_override is not None
            else _load_schema_validator(schema_name, explicit_path, strict_int=strict_int)
        )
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
    except (SchemaError, ValueError, ReferencingUnresolvable) as exc:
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


def _find_nonfinite_float_path(value: object, location: str) -> str | None:
    stack: list[tuple[object, str]] = [(value, location)]
    while stack:
        node, loc = stack.pop()
        if isinstance(node, float) and not math.isfinite(node):
            return loc
        if isinstance(node, Mapping):
            children = [(item, f"{loc}.{key}" if loc else str(key)) for key, item in node.items()]
            stack.extend(reversed(children))
        elif isinstance(node, (list, tuple)):
            children = [(item, f"{loc}[{idx}]") for idx, item in enumerate(node)]
            stack.extend(reversed(children))
    return None


def _validate_finite_schema(
    payload: Mapping[str, object],
    *,
    schema_name: str,
    explicit_path: Path | None,
    root_loc: str,
    nonfinite_message: str,
) -> tuple[Diagnostic, ...]:
    bad_loc = _find_nonfinite_float_path(payload, root_loc)
    if bad_loc is not None:
        return (
            Diagnostic(
                code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                invariant="SCHEMA",
                message=nonfinite_message,
                location=bad_loc,
            ),
        )
    diag = _validate_with_schema(
        payload,
        schema_name=schema_name,
        explicit_path=explicit_path,
        root_loc=root_loc,
    )
    return () if diag is None else (diag,)


def validate_stress_trace_schema(
    payload: Mapping[str, object],
    *,
    schema_path: Path | None = None,
) -> tuple[Diagnostic, ...]:
    """Validate a stress-trace dictionary against sim_stress_trace.schema.json."""
    return _validate_finite_schema(
        payload,
        schema_name="sim_stress_trace.schema.json",
        explicit_path=schema_path,
        root_loc="sim_stress_trace",
        nonfinite_message="Non-finite float value is forbidden in stress trace",
    )


def validate_pbc_circuit_schema(
    payload: Mapping[str, object],
    *,
    schema_path: Path | None = None,
) -> tuple[Diagnostic, ...]:
    """Validate a PBC circuit dictionary against pbc_circuit.schema.json."""
    return _validate_finite_schema(
        payload,
        schema_name="pbc_circuit.schema.json",
        explicit_path=schema_path,
        root_loc="pbc_circuit",
        nonfinite_message="Non-finite float value is forbidden in PBC circuit",
    )


def validate_hardware_map_schema(
    payload: Mapping[str, object],
    *,
    schema_path: Path | None = None,
) -> tuple[Diagnostic, ...]:
    """Validate a hardware-map dictionary against hardware_map.schema.json."""
    base_diags = _validate_finite_schema(
        payload,
        schema_name="hardware_map.schema.json",
        explicit_path=schema_path,
        root_loc="hardware_map",
        nonfinite_message="Non-finite float value is forbidden in hardware map",
    )
    if any(d.message == "Non-finite float value is forbidden in hardware map" for d in base_diags):
        return base_diags

    diags = list(base_diags)
    if isinstance(payload, Mapping):
        target_d = payload.get("target_distance")
        seam_d = payload.get("seam_d")
        for field_name, raw_val in (("target_distance", target_d), ("seam_d", seam_d)):
            if isinstance(raw_val, float):
                diags.append(
                    Diagnostic(
                        code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                        invariant="SCHEMA",
                        message=(
                            f"hardware_map.{field_name} must be an integer, not float {raw_val!r}"
                        ),
                        location=f"hardware_map.{field_name}",
                    )
                )
        target_is_finite_real = not isinstance(target_d, bool) and (
            isinstance(target_d, int) or (isinstance(target_d, float) and math.isfinite(target_d))
        )
        seam_is_finite_real = not isinstance(seam_d, bool) and (
            isinstance(seam_d, int) or (isinstance(seam_d, float) and math.isfinite(seam_d))
        )
        if target_is_finite_real and seam_is_finite_real and seam_d != target_d:
            diags.append(
                Diagnostic(
                    code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                    invariant="SCHEMA",
                    message=(
                        f"hardware_map.seam_d ({seam_d}) must equal target_distance ({target_d})"
                    ),
                    location="hardware_map.seam_d",
                )
            )
    return tuple(diags)


def validate_hardware_map_v2_schema(
    payload: Mapping[str, object],
    *,
    schema_path: Path | None = None,
) -> tuple[Diagnostic, ...]:
    """Validate a hardware_map_v2 dictionary against hardware_map_v2.schema.json."""
    bad_float_loc = _find_nonfinite_float_path(payload, "hardware_map_v2")
    if bad_float_loc is not None:
        return (
            Diagnostic(
                code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                invariant="SCHEMA",
                message="Non-finite float value is forbidden in hardware_map_v2",
                location=bad_float_loc,
            ),
        )
    diag = _validate_with_schema(
        payload,
        schema_name="hardware_map_v2.schema.json",
        explicit_path=schema_path,
        root_loc="hardware_map_v2",
        strict_int=True,
    )
    diags = [] if diag is None else [diag]
    if isinstance(payload, Mapping):
        target_d = payload.get("target_distance")
        seam_d = payload.get("seam_d")
        target_ok = isinstance(target_d, int) and not isinstance(target_d, bool)
        seam_ok = isinstance(seam_d, int) and not isinstance(seam_d, bool)
        if target_ok and seam_ok and seam_d != target_d:
            diags.append(
                Diagnostic(
                    code=ErrorCode.SCHEMA_VALIDATION_FAILED,
                    invariant="SCHEMA",
                    message=(
                        f"hardware_map_v2.seam_d ({seam_d}) must equal target_distance ({target_d})"
                    ),
                    location="hardware_map_v2.seam_d",
                )
            )
    return tuple(diags)


def validate_witness_bundle_v2_schema(
    witness: Mapping[str, object],
    *,
    schema_path: Path | None = None,
) -> Diagnostic | None:
    """Validate a witness_bundle_v2 dictionary against witness_bundle_v2.schema.json."""
    bad_float_loc = _find_nonfinite_float_path(witness, "witness_v2")
    if bad_float_loc is not None:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message="Non-finite float value is forbidden in witness_bundle_v2",
            location=bad_float_loc,
        )
    return _validate_with_schema(
        witness,
        schema_name="witness_bundle_v2.schema.json",
        explicit_path=schema_path,
        root_loc="witness_v2",
        strict_int=True,
    )


def validate_qir_projection_v2_schema(
    projection: Mapping[str, object],
    *,
    schema_path: Path | None = None,
    allow_stamped_witness_hash: bool = False,
) -> Diagnostic | None:
    """Validate a QIR projection v2 dictionary against qir_projection_v2.schema.json."""
    bad_float_loc = _find_nonfinite_float_path(projection, "qir_v2.$")
    if bad_float_loc is not None:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message="Non-finite float value is forbidden in qir_projection_v2",
            location=bad_float_loc,
        )
    if not allow_stamped_witness_hash:
        return _validate_with_schema(
            projection,
            schema_name="qir_projection_v2.schema.json",
            explicit_path=schema_path,
            root_loc="qir_v2.$",
            strict_int=True,
        )
    try:
        override = _load_stamped_qir_v2_validator(schema_path)
    except (OSError, ModuleNotFoundError, TypeError) as exc:
        return Diagnostic(
            code=ErrorCode.CLI_IO_ERROR,
            invariant="IO",
            message=f"Failed to read schema 'qir_projection_v2.schema.json': {exc}",
            location="qir_v2.$",
        )
    except (SchemaError, json.JSONDecodeError, ValueError) as exc:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message=f"Invalid schema 'qir_projection_v2.schema.json': {exc}",
            location="qir_v2.$",
        )
    return _validate_with_schema(
        projection,
        schema_name="qir_projection_v2.schema.json",
        explicit_path=schema_path,
        root_loc="qir_v2.$",
        validator_override=override,
        strict_int=True,
    )


def validate_qir_projection_schema(
    projection: Mapping[str, JsonValue],
    *,
    schema_path: Path | None = None,
    allow_stamped_witness_hash: bool = False,
) -> Diagnostic | None:
    """Validate a QIR projection dictionary against qir_projection.schema.json."""
    if not allow_stamped_witness_hash:
        return _validate_with_schema(
            projection,
            schema_name="qir_projection.schema.json",
            explicit_path=schema_path,
            root_loc="qir.$",
        )
    try:
        override = _load_stamped_qir_validator(schema_path)
    except (OSError, ModuleNotFoundError, TypeError) as exc:
        return Diagnostic(
            code=ErrorCode.CLI_IO_ERROR,
            invariant="IO",
            message=f"Failed to read schema 'qir_projection.schema.json': {exc}",
            location="qir.$",
        )
    except (SchemaError, json.JSONDecodeError, ValueError) as exc:
        return Diagnostic(
            code=ErrorCode.SCHEMA_VALIDATION_FAILED,
            invariant="SCHEMA",
            message=f"Invalid schema 'qir_projection.schema.json': {exc}",
            location="qir.$",
        )
    return _validate_with_schema(
        projection,
        schema_name="qir_projection.schema.json",
        explicit_path=schema_path,
        root_loc="qir.$",
        validator_override=override,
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
        except (json.JSONDecodeError, ValueError, OverflowError, RecursionError) as exc:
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
