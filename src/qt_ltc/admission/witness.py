from __future__ import annotations

import copy
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import JsonValue, compute_witness_hash
from qt_ltc.core.mlir_printer import canonicalize_mlir, compute_verified_ir_hash
from qt_ltc.core.model import ArtifactScope, MlirModule
from qt_ltc.qir.bitcode_bridge import assemble_to_bitcode, verify_llvm_ir
from qt_ltc.qir.emitter import emit_qir_from_mlir
from qt_ltc.qir.projector import compute_verified_qir_hash
from qt_ltc.verifier.engine import verify_artifacts

_FROZEN_HASH_SPEC: dict[str, JsonValue] = {
    "algorithm": "sha256",
    "witness_canonicalization": "rfc8785_jcs_omit_witness_hash",
    "ir_canonicalization": "mlir_generic_canonical_ssa_v1",
    "qir_canonicalization": "qir_ltc_projection_jcs_v1",
    "blank_witness_hash_literal": "",
}


@dataclass(frozen=True, slots=True)
class StampedArtifactBundle:
    """Outputs of the normative 5-step acyclic witness assembly sequence."""

    artifact_scope: ArtifactScope
    verified_ir_hash: str
    verified_qir_hash: str | None
    witness_hash: str
    stamped_mlir_text: str
    stamped_qir_text: str | None
    stamped_qir_bitcode: bytes | None
    stamped_witness: dict[str, JsonValue]
    stamped_witness_json: str


def assemble_and_stamp_artifacts(
    module: MlirModule,
    witness_template: Mapping[str, JsonValue],
    *,
    artifact_scope: ArtifactScope = "mlir_and_qir",
) -> StampedArtifactBundle:
    """Execute the 5-step acyclic witness assembly and stamping pipeline (SPEC Section 10.1).

    Step 1: Compute verified_ir_hash over canonical pre-stamp MLIR (witness_hash="").
    Step 2: Lower to QIR via llvmlite, verify via llvmlite.binding, and compute verified_qir_hash
            over qir_ltc_projection_jcs_v1 (admitted[11]=""), or None for mlir_only.
    Step 3: Assemble unsigned witness JSON containing both digests (without witness_hash).
    Step 4: Compute witness_hash = sha256(jcs(unsigned_witness)).
    Step 5: Stamp witness_hash into witness JSON, canonical MLIR, and lowered QIR (+ .bc),
            then run verify_artifacts() as a hard post-condition before returning.
    """
    template_copy = copy.deepcopy(dict(witness_template))
    verdict = template_copy.get("verdict")
    if verdict != "ADMIT":
        raise LtcError.create(
            ErrorCode.WITNESS_POSTCONDITION_FAILED,
            "ADMISSION_WITNESS",
            f"Cannot stamp witness bundle with verdict={verdict!r} (expected 'ADMIT')",
            expected="ADMIT",
            actual=str(verdict),
        )

    # Step 1: Pre-stamp MLIR digest (blank witness_hash="" forced inside compute_verified_ir_hash)
    verified_ir_hash = compute_verified_ir_hash(module)

    # Step 2: Pre-stamp QIR lowering + LLVM verification + projection digest
    verified_qir_hash: str | None = None
    if artifact_scope == "mlir_and_qir":
        prestamp_qir = verify_llvm_ir(emit_qir_from_mlir(module, blank_witness_hash=True))
        verified_qir_hash = compute_verified_qir_hash(prestamp_qir)

    # Step 3: Assemble unsigned witness (omit witness_hash)
    unsigned_witness: dict[str, JsonValue] = {
        key: val for key, val in template_copy.items() if key != "witness_hash"
    }
    unsigned_witness["ltc_version"] = "1.0"
    unsigned_witness["artifact_scope"] = artifact_scope
    unsigned_witness["hash_spec"] = copy.deepcopy(_FROZEN_HASH_SPEC)
    unsigned_witness["verified_ir_hash"] = verified_ir_hash
    unsigned_witness["verified_qir_hash"] = verified_qir_hash
    selected_obj = unsigned_witness.get("selected")
    if isinstance(selected_obj, dict):
        selected_obj["resid_tmpl_id"] = module.resid_tmpl_id

    # Step 4: Compute witness_hash over unsigned canonical JCS payload
    witness_hash = compute_witness_hash(unsigned_witness)

    # Step 5: Stamp witness_hash across witness JSON, MLIR, and QIR (+ bitcode)
    stamped_witness: dict[str, JsonValue] = dict(unsigned_witness)
    stamped_witness["witness_hash"] = witness_hash

    stamped_module = replace(
        module,
        admitted=replace(module.admitted, witness_hash=witness_hash),
    )
    stamped_mlir_text = canonicalize_mlir(stamped_module, blank_witness_hash=False)

    stamped_qir_text: str | None = None
    stamped_qir_bitcode: bytes | None = None
    if artifact_scope == "mlir_and_qir":
        raw_stamped_qir = emit_qir_from_mlir(stamped_module, blank_witness_hash=False)
        stamped_qir_text = verify_llvm_ir(raw_stamped_qir)
        stamped_qir_bitcode = assemble_to_bitcode(stamped_qir_text)

    stamped_witness_json = json.dumps(stamped_witness, indent=2, ensure_ascii=False) + "\n"

    post_res = verify_artifacts(
        stamped_mlir_text,
        witness_text=stamped_witness_json,
        qir_text=stamped_qir_text,
    )
    if not post_res.passed:
        summary = "; ".join(f"{d.code.value}: {d.message}" for d in post_res.diagnostics)
        raise LtcError.create(
            ErrorCode.WITNESS_POSTCONDITION_FAILED,
            "ADMISSION_WITNESS",
            f"Stamped witness bundle failed post-condition verification: {summary}",
        )

    return StampedArtifactBundle(
        artifact_scope=artifact_scope,
        verified_ir_hash=verified_ir_hash,
        verified_qir_hash=verified_qir_hash,
        witness_hash=witness_hash,
        stamped_mlir_text=stamped_mlir_text,
        stamped_qir_text=stamped_qir_text,
        stamped_qir_bitcode=stamped_qir_bitcode,
        stamped_witness=stamped_witness,
        stamped_witness_json=stamped_witness_json,
    )
