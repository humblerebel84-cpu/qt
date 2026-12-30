from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue, canonicalize_jcs, sha256_bytes

type ContractVersion = Literal["1.0", "2.0"]

CONTRACT_VERSIONS: tuple[ContractVersion, ...] = ("1.0", "2.0")
DEFAULT_CONTRACT_VERSION: ContractVersion = "1.0"

V1_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        "hardware_map_v1",
        "pbc_circuit_v1",
        "ltc_stress_trace_v1",
    }
)
V2_SCHEMA_VERSIONS: frozenset[str] = frozenset(
    {
        "hardware_map_v2",
        "pbc_circuit_v2",
        "ltc_stress_trace_v2",
        "study_report_v2",
    }
)

V1_IR_CANONICALIZATION = "mlir_generic_canonical_ssa_v1"
V2_IR_CANONICALIZATION = "mlir_generic_canonical_ssa_v2"
V1_QIR_PROJECTION_VERSION = "qir_ltc_projection_jcs_v1"
V2_QIR_PROJECTION_VERSION = "qir_ltc_projection_jcs_v2"
V2_WITNESS_CANONICALIZATION = "rfc8785_jcs_omit_witness_hash_v2"

# Domain-separation prefixes (RFC §1.4 & ADR-023). Never modify v1.0 behavior.
V2_IR_HASH_DOMAIN: bytes = b"qt-ltc:ir:v2\x00"
V2_QIR_HASH_DOMAIN: bytes = b"qt-ltc:qir:v2\x00"
V2_WITNESS_HASH_DOMAIN: bytes = b"qt-ltc:witness:v2\x00"

V1_CULTIVATION_RNG_PREFIX = "qt-ltc:cultivation:v1"
V2_CULTIVATION_RNG_PREFIX = "qt-ltc:cultivation:v2"
V2_REPLAY_LATENCY_RNG_PREFIX = "qt-ltc:replay_latency:v2"
V2_BRANCH_RNG_PREFIX = "qt-ltc:branch:v2"

_V2_MLIR_MARKERS: frozenset[str] = frozenset(
    {
        "ltc.component_inputs_v2",
        "ltc.budget_defaults_v2",
        "ltc.components",
    }
)
_V2_MLIR_ATTR_TYPES: frozenset[str] = frozenset(
    {
        "#ltc.admitted_contract_v2",
        "#ltc.component_input_v2",
        "#ltc.component_contract_v2",
        "#ltc.watermark_policy",
        "#ltc.sync_gap",
        "#ltc.suffix_entry",
    }
)
_V2_QIR_NAMED_NODES: frozenset[str] = frozenset(
    {
        "!qir.ltc.admitted_v2",
        "!qir.ltc.components",
    }
)


@dataclass(frozen=True, slots=True)
class VersionMarker:
    """Single detected contract-version marker inside an input artifact."""

    source: str
    field: str
    raw_value: str
    version: str


def digest_to_u64_be(digest: bytes) -> int:
    """Extract an unsigned 64-bit integer from the first 8 digest bytes (big-endian)."""
    if len(digest) < 8:
        raise ValueError(f"Digest must contain at least 8 bytes, got {len(digest)}")
    return int.from_bytes(digest[:8], "big")


def sha256_domain_bytes(domain: bytes, payload: bytes) -> str:
    """Compute lowercase 'sha256:<64 hex>' over ``domain + payload``."""
    return sha256_bytes(domain + payload)


def compute_v2_verified_ir_hash(canonical_mlir_bytes: bytes) -> str:
    """Compute v2.0 verified_ir_hash with mandatory qt-ltc:ir:v2\\0 domain separation."""
    return sha256_domain_bytes(V2_IR_HASH_DOMAIN, canonical_mlir_bytes)


def compute_v2_verified_qir_hash(canonical_qir_jcs_bytes: bytes) -> str:
    """Compute v2.0 verified_qir_hash with mandatory qt-ltc:qir:v2\\0 domain separation."""
    return sha256_domain_bytes(V2_QIR_HASH_DOMAIN, canonical_qir_jcs_bytes)


def compute_v2_witness_hash(witness: Mapping[str, JsonValue]) -> str:
    """Compute v2.0 witness_hash = sha256(b'qt-ltc:witness:v2\\0' + jcs(witness \\ {'witness_hash'}))."""
    unsigned: dict[str, JsonValue] = {
        key: val for key, val in witness.items() if key != "witness_hash"
    }
    return sha256_domain_bytes(V2_WITNESS_HASH_DOMAIN, canonicalize_jcs(unsigned))


def _check_nonneg_safe_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > MAX_SAFE_INT:
        raise ValueError(f"{name} must be an integer in [0, {MAX_SAFE_INT}], got {value!r}")


def _check_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be a plain int, got {value!r}")


def _derive_seed_u64(domain_string: str) -> int:
    digest = hashlib.sha256(domain_string.encode("ascii")).digest()
    return digest_to_u64_be(digest)


def derive_v2_cultivation_seed(
    seed: int,
    shot_index: int,
    component_id: int,
    op_index: int,
) -> int:
    """Derive v2.0 ADR-021 cultivation RNG seed (big-endian uint64, RFC §1.4)."""
    _check_int(seed, "seed")
    _check_nonneg_safe_int(shot_index, "shot_index")
    _check_nonneg_safe_int(component_id, "component_id")
    _check_nonneg_safe_int(op_index, "op_index")
    return _derive_seed_u64(
        f"{V2_CULTIVATION_RNG_PREFIX}:{seed}:{shot_index}:{component_id}:{op_index}"
    )


def derive_v2_replay_latency_seed(
    seed: int,
    shot_index: int,
    channel_cid: int,
) -> int:
    """Derive v2.0 replay shot-latency RNG seed (big-endian uint64, RFC §1.4)."""
    _check_int(seed, "seed")
    _check_nonneg_safe_int(shot_index, "shot_index")
    _check_nonneg_safe_int(channel_cid, "channel_cid")
    return _derive_seed_u64(f"{V2_REPLAY_LATENCY_RNG_PREFIX}:{seed}:{shot_index}:{channel_cid}")


def derive_v2_branch_seed(
    seed: int,
    func_sym: str,
    decision_index: int,
) -> int:
    """Derive v2.0 seeded-branch RNG seed (big-endian uint64, RFC §1.4)."""
    _check_int(seed, "seed")
    _check_nonneg_safe_int(decision_index, "decision_index")
    if not isinstance(func_sym, str) or not func_sym or not func_sym.isascii():
        raise ValueError(f"func_sym must be a non-empty ASCII string, got {func_sym!r}")
    return _derive_seed_u64(f"{V2_BRANCH_RNG_PREFIX}:{seed}:{func_sym}:{decision_index}")


def _classify_ltc_version(raw: object) -> str:
    if raw == "1.0":
        return "1.0"
    if raw == "2.0":
        return "2.0"
    return "unsupported"


def detect_json_version_markers(payload: object, *, source: str) -> tuple[VersionMarker, ...]:
    """Extract contract-version markers from a parsed JSON object (RFC §1.3)."""
    if not isinstance(payload, Mapping):
        return ()
    markers: list[VersionMarker] = []

    if "ltc_version" in payload:
        raw_ltc = payload["ltc_version"]
        markers.append(
            VersionMarker(
                source=source,
                field="ltc_version",
                raw_value=repr(raw_ltc) if not isinstance(raw_ltc, str) else raw_ltc,
                version=_classify_ltc_version(raw_ltc),
            )
        )

    if "projection_version" in payload:
        raw_proj = payload["projection_version"]
        if raw_proj == V1_QIR_PROJECTION_VERSION:
            ver = "1.0"
        elif raw_proj == V2_QIR_PROJECTION_VERSION:
            ver = "2.0"
        else:
            ver = "unsupported"
        markers.append(
            VersionMarker(
                source=source,
                field="projection_version",
                raw_value=repr(raw_proj) if not isinstance(raw_proj, str) else raw_proj,
                version=ver,
            )
        )

    meta = payload.get("module_metadata")
    if isinstance(meta, Mapping) and "version" in meta:
        raw_meta_ver = meta["version"]
        markers.append(
            VersionMarker(
                source=source,
                field="module_metadata.version",
                raw_value=(
                    repr(raw_meta_ver) if not isinstance(raw_meta_ver, str) else raw_meta_ver
                ),
                version=_classify_ltc_version(raw_meta_ver),
            )
        )

    if "sim_version" in payload:
        raw_sim = payload["sim_version"]
        markers.append(
            VersionMarker(
                source=source,
                field="sim_version",
                raw_value=repr(raw_sim) if not isinstance(raw_sim, str) else raw_sim,
                version=_classify_ltc_version(raw_sim),
            )
        )

    if "schema_version" in payload:
        raw_schema = payload["schema_version"]
        if isinstance(raw_schema, str) and raw_schema in V1_SCHEMA_VERSIONS:
            schema_ver = "1.0"
        elif isinstance(raw_schema, str) and raw_schema in V2_SCHEMA_VERSIONS:
            schema_ver = "2.0"
        else:
            schema_ver = "unsupported"
        markers.append(
            VersionMarker(
                source=source,
                field="schema_version",
                raw_value=repr(raw_schema) if not isinstance(raw_schema, str) else raw_schema,
                version=schema_ver,
            )
        )

    return tuple(markers)


def _scan_quoted_string(text: str, start: int) -> tuple[str, int]:
    """Read a double-quoted string literal starting at ``start`` (must be '\"')."""
    chars: list[str] = []
    idx = start + 1
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch == "\\" and idx + 1 < n:
            nxt = text[idx + 1]
            if nxt == "n":
                chars.append("\n")
            elif nxt == "t":
                chars.append("\t")
            else:
                chars.append(nxt)
            idx += 2
            continue
        if ch == '"':
            return "".join(chars), idx + 1
        chars.append(ch)
        idx += 1
    return "".join(chars), n


def _skip_ws_and_comments(text: str, idx: int, comment_prefix: str) -> int:
    n = len(text)
    plen = len(comment_prefix)
    while idx < n:
        ch = text[idx]
        if ch in " \t\r\n":
            idx += 1
            continue
        if text.startswith(comment_prefix, idx):
            nl = text.find("\n", idx + plen)
            idx = n if nl == -1 else nl + 1
            continue
        break
    return idx


def _is_ident_char(ch: str, *, allow_dot: bool, allow_bang: bool, allow_hash: bool) -> bool:
    if ch.isalnum() or ch == "_":
        return True
    if allow_dot and ch == ".":
        return True
    if allow_bang and ch == "!":
        return True
    return bool(allow_hash and ch == "#")


def detect_mlir_version_markers(mlir_text: str, *, source: str) -> tuple[VersionMarker, ...]:
    """Scan MLIR text (without regex) for contract-version markers (RFC §1.3, §2.2)."""
    markers: list[VersionMarker] = []
    n = len(mlir_text)
    idx = 0
    while idx < n:
        idx = _skip_ws_and_comments(mlir_text, idx, "//")
        if idx >= n:
            break
        ch = mlir_text[idx]
        if ch == '"':
            _, idx = _scan_quoted_string(mlir_text, idx)
            continue
        if ch == "#" or ch.isalpha() or ch == "_":
            start = idx
            idx += 1
            while idx < n and _is_ident_char(
                mlir_text[idx], allow_dot=True, allow_bang=False, allow_hash=False
            ):
                idx += 1
            tok = mlir_text[start:idx]
            if tok == "ltc.version":
                look = _skip_ws_and_comments(mlir_text, idx, "//")
                if look < n and mlir_text[look] == "=":
                    look = _skip_ws_and_comments(mlir_text, look + 1, "//")
                    if look < n and mlir_text[look] == '"':
                        raw_val, after_str = _scan_quoted_string(mlir_text, look)
                        markers.append(
                            VersionMarker(
                                source=source,
                                field="ltc.version",
                                raw_value=raw_val,
                                version=_classify_ltc_version(raw_val),
                            )
                        )
                        idx = after_str
                        continue
            elif tok in _V2_MLIR_MARKERS or tok in _V2_MLIR_ATTR_TYPES:
                markers.append(
                    VersionMarker(
                        source=source,
                        field=tok,
                        raw_value=tok,
                        version="2.0",
                    )
                )
            elif tok == "#ltc.admitted_contract":
                markers.append(
                    VersionMarker(
                        source=source,
                        field=tok,
                        raw_value=tok,
                        version="1.0",
                    )
                )
            continue
        idx += 1
    return tuple(markers)


def _scan_md_tuple_first_atom(text: str, idx: int) -> tuple[str | None, str | None, int]:
    """Scan ``!{ ... }`` returning ``(string_val, ref_val, next_idx)`` for its single atom."""
    n = len(text)
    if idx + 1 >= n or text[idx : idx + 2] != "!{":
        return None, None, idx
    pos = _skip_ws_and_comments(text, idx + 2, ";")
    str_val: str | None = None
    ref_val: str | None = None
    if pos < n and text[pos] == "!" and pos + 1 < n:
        if text[pos + 1] == '"':
            str_val, pos = _scan_quoted_string(text, pos + 1)
        elif text[pos + 1].isdigit():
            ref_start = pos
            pos += 2
            while pos < n and text[pos].isdigit():
                pos += 1
            ref_val = text[ref_start:pos]
    pos = _skip_ws_and_comments(text, pos, ";")
    if pos < n and text[pos] == "}":
        return str_val, ref_val, pos + 1
    return None, None, pos


def detect_qir_version_markers(llvm_text: str, *, source: str) -> tuple[VersionMarker, ...]:
    """Scan LLVM/QIR text (without regex) for contract-version markers (RFC §1.3, §2.2)."""
    numbered_strings: dict[str, str] = {}
    pending_refs: list[str] = []
    markers: list[VersionMarker] = []
    n = len(llvm_text)
    idx = 0
    while idx < n:
        idx = _skip_ws_and_comments(llvm_text, idx, ";")
        if idx >= n:
            break
        ch = llvm_text[idx]
        if ch == '"':
            _, idx = _scan_quoted_string(llvm_text, idx)
            continue
        if ch == "!":
            start = idx
            idx += 1
            while idx < n and _is_ident_char(
                llvm_text[idx], allow_dot=True, allow_bang=False, allow_hash=False
            ):
                idx += 1
            tok = llvm_text[start:idx]
            if tok == "!qir.ltc.version":
                look = _skip_ws_and_comments(llvm_text, idx, ";")
                if look < n and llvm_text[look] == "=":
                    look = _skip_ws_and_comments(llvm_text, look + 1, ";")
                    str_val, ref_val, after = _scan_md_tuple_first_atom(llvm_text, look)
                    if str_val is not None:
                        markers.append(
                            VersionMarker(
                                source=source,
                                field="!qir.ltc.version",
                                raw_value=str_val,
                                version=_classify_ltc_version(str_val),
                            )
                        )
                        idx = after
                        continue
                    if ref_val is not None:
                        pending_refs.append(ref_val)
                        idx = after
                        continue
            elif tok in _V2_QIR_NAMED_NODES:
                markers.append(
                    VersionMarker(
                        source=source,
                        field=tok,
                        raw_value=tok,
                        version="2.0",
                    )
                )
            elif tok == "!qir.ltc.admitted":
                markers.append(
                    VersionMarker(
                        source=source,
                        field=tok,
                        raw_value=tok,
                        version="1.0",
                    )
                )
            elif len(tok) > 1 and tok[1:].isdigit():
                look = _skip_ws_and_comments(llvm_text, idx, ";")
                if look < n and llvm_text[look] == "=":
                    look = _skip_ws_and_comments(llvm_text, look + 1, ";")
                    if llvm_text.startswith("distinct", look):
                        after_d = look + len("distinct")
                        if after_d < n and llvm_text[after_d] in " \t\r\n":
                            look = _skip_ws_and_comments(llvm_text, after_d, ";")
                    str_val, _, after = _scan_md_tuple_first_atom(llvm_text, look)
                    if str_val is not None:
                        numbered_strings[tok] = str_val
                        idx = after
                        continue
            continue
        idx += 1

    for ref in pending_refs:
        resolved = numbered_strings.get(ref)
        if resolved is None:
            markers.append(
                VersionMarker(
                    source=source,
                    field="!qir.ltc.version",
                    raw_value=ref,
                    version="unsupported",
                )
            )
        else:
            markers.append(
                VersionMarker(
                    source=source,
                    field="!qir.ltc.version",
                    raw_value=resolved,
                    version=_classify_ltc_version(resolved),
                )
            )
    return tuple(markers)


def check_contract_version_markers(
    expected_version: ContractVersion,
    markers: Sequence[VersionMarker],
) -> None:
    """Fail closed with VERSION_UNSUPPORTED on any mismatched or mixed version markers."""
    for marker in markers:
        if marker.version != expected_version:
            if expected_version == "1.0" and marker.version == "2.0":
                msg = (
                    f"Detected ltc v2.0 marker {marker.field}={marker.raw_value!r} in "
                    f"{marker.source} while running with --contract-version 1.0; "
                    "pass --contract-version 2.0 explicitly"
                )
            elif expected_version == "2.0" and marker.version == "1.0":
                msg = (
                    f"Detected ltc v1.0 marker {marker.field}={marker.raw_value!r} in "
                    f"{marker.source} while running with --contract-version 2.0; "
                    "cross-version artifact mixing is prohibited"
                )
            else:
                msg = (
                    f"Unsupported contract version marker {marker.field}={marker.raw_value!r} in "
                    f"{marker.source} (expected ltc {expected_version})"
                )
            raise LtcError.create(
                ErrorCode.VERSION_UNSUPPORTED,
                "VERSION_DISPATCH",
                msg,
                location=marker.source,
                expected=expected_version,
                actual=marker.raw_value,
            )


def slice1a_unenabled_error(command: str, *, target_slice: str) -> LtcError:
    """Transitional Slice 1A fail-closed VERSION_UNSUPPORTED shim for v2.0 execution stages."""
    return LtcError.create(
        ErrorCode.VERSION_UNSUPPORTED,
        "VERSION_DISPATCH",
        (
            f"ltc v2.0 execution for '{command}' is not yet enabled in Slice 1A; "
            f"this transitional shim is replaced in {target_slice}"
        ),
        expected="1.0 (Slice 1A)",
        actual=f"2.0 (pending {target_slice})",
    )
