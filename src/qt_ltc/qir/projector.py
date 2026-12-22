from __future__ import annotations

import math
from collections import Counter
from typing import cast

from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.jcs_hash import JsonValue, sha256_jcs
from qt_ltc.qir.llvm_parser import (
    MdAtom,
    MdTuple,
    RawLlvmBlock,
    RawLlvmFunc,
    RawLlvmInst,
    RawLlvmModule,
    parse_llvm_ir,
)
from qt_ltc.qir.model import (
    QirBlock,
    QirFunc,
    QirInstruction,
    QirLtcTag,
    QirModuleBundle,
    QirProjection,
)

_REQUIRED_NAMED_MD = (
    "!qir.ltc.version",
    "!qir.ltc.profile",
    "!qir.ltc.admitted",
    "!qir.ltc.policy",
    "!qir.ltc.stall",
    "!qir.ltc.envelope",
    "!qir.ltc.lut",
)


def _missing_md(msg: str) -> LtcError:
    return LtcError.create(ErrorCode.QIR_MISSING_METADATA, "QIR_METADATA", msg)


def _deref_tuple(
    raw_tuple: MdTuple,
    numbered: dict[str, MdTuple],
    named: dict[str, MdTuple],
    name: str,
) -> MdTuple:
    if len(raw_tuple) == 1 and isinstance(raw_tuple[0], tuple) and raw_tuple[0][0] == "mdref":
        ref = raw_tuple[0][1]
        if ref in numbered:
            return numbered[ref]
        if ref in named:
            return named[ref]
        raise _missing_md(f"Metadata reference {ref!r} in {name} is undefined")
    return raw_tuple


def _resolve_scalar(atom: MdAtom, ctx: str) -> JsonValue:
    if isinstance(atom, tuple):
        raise _missing_md(f"Unexpected nested metadata reference {atom[1]!r} in {ctx}")
    return atom


def _extract_module_metadata(
    raw: RawLlvmModule,
) -> tuple[dict[str, JsonValue], str, tuple[JsonValue, ...], tuple[JsonValue, ...]]:
    for req in _REQUIRED_NAMED_MD:
        if req not in raw.named_metadata:
            raise _missing_md(f"Required named metadata node {req!r} is missing")

    version_t = _deref_tuple(
        raw.named_metadata["!qir.ltc.version"],
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.version",
    )
    if len(version_t) != 1 or not isinstance(version_t[0], str):
        raise _missing_md("!qir.ltc.version must contain a single version string")
    version_str = version_t[0]
    if version_str != "1.0":
        raise LtcError.create(
            ErrorCode.VERSION_UNSUPPORTED,
            "QIR_VERSION",
            f"Unsupported QIR ltc version {version_str!r} (expected '1.0')",
        )

    profile_t = _deref_tuple(
        raw.named_metadata["!qir.ltc.profile"],
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.profile",
    )
    if len(profile_t) != 6:
        raise _missing_md(f"!qir.ltc.profile must have 6 slots, got {len(profile_t)}")
    profile_list: list[JsonValue] = [_resolve_scalar(x, "!qir.ltc.profile") for x in profile_t]

    admitted_t = _deref_tuple(
        raw.named_metadata["!qir.ltc.admitted"],
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.admitted",
    )
    if len(admitted_t) != 12:
        raise _missing_md(f"!qir.ltc.admitted must have exact 12-slot arity, got {len(admitted_t)}")
    admitted_raw: list[JsonValue] = [_resolve_scalar(x, "!qir.ltc.admitted") for x in admitted_t]
    stamped_hash = admitted_raw[11]
    if not isinstance(stamped_hash, str):
        raise _missing_md("!qir.ltc.admitted[11] (witness_hash) must be a string")

    # Force slot [11] to blank "" prior to JCS hashing (SPEC Section 9.2E)
    admitted_projected: list[JsonValue] = [*admitted_raw[:11], ""]

    policy_t = _deref_tuple(
        raw.named_metadata["!qir.ltc.policy"],
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.policy",
    )
    if len(policy_t) != 10:
        raise _missing_md(f"!qir.ltc.policy must have 10 slots, got {len(policy_t)}")
    policy_list: list[JsonValue] = [_resolve_scalar(x, "!qir.ltc.policy") for x in policy_t]

    stall_t = _deref_tuple(
        raw.named_metadata["!qir.ltc.stall"],
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.stall",
    )
    if len(stall_t) != 6:
        raise _missing_md(f"!qir.ltc.stall must have 6 slots, got {len(stall_t)}")
    stall_list: list[JsonValue] = [_resolve_scalar(x, "!qir.ltc.stall") for x in stall_t]

    envelope_t = _deref_tuple(
        raw.named_metadata["!qir.ltc.envelope"],
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.envelope",
    )
    if len(envelope_t) != 6:
        raise _missing_md(f"!qir.ltc.envelope must have 6 slots, got {len(envelope_t)}")

    classes_ref = envelope_t[3]
    if not isinstance(classes_ref, tuple) or classes_ref[0] != "mdref":
        raise _missing_md("!qir.ltc.envelope[3] must reference a classes metadata tuple")
    classes_raw = _deref_tuple(
        (classes_ref,),
        raw.numbered_metadata,
        raw.named_metadata,
        "!qir.ltc.classes",
    )
    classes_strs: list[str] = []
    for item in classes_raw:
        if not isinstance(item, str):
            raise _missing_md("!qir.ltc.classes elements must be strings")
        classes_strs.append(item)
    classes_strs.sort(key=lambda s: s.encode("utf-8"))
    classes_sorted: list[JsonValue] = [*classes_strs]

    envelope_list: list[JsonValue] = [
        _resolve_scalar(envelope_t[0], "!qir.ltc.envelope[0]"),
        _resolve_scalar(envelope_t[1], "!qir.ltc.envelope[1]"),
        _resolve_scalar(envelope_t[2], "!qir.ltc.envelope[2]"),
        classes_sorted,
        _resolve_scalar(envelope_t[4], "!qir.ltc.envelope[4]"),
        _resolve_scalar(envelope_t[5], "!qir.ltc.envelope[5]"),
    ]

    lut_refs = raw.named_metadata["!qir.ltc.lut"]
    if not lut_refs:
        raise _missing_md("!qir.ltc.lut must contain at least one template entry")
    lut_entries: list[dict[str, JsonValue]] = []
    seen_tmpl_ids: set[int] = set()
    for entry_ref in lut_refs:
        entry_t = _deref_tuple(
            (entry_ref,),
            raw.numbered_metadata,
            raw.named_metadata,
            "!qir.ltc.lut",
        )
        if len(entry_t) != 7:
            raise _missing_md(f"Template LUT entry must have 7 fields, got {len(entry_t)}")
        t_id = _resolve_scalar(entry_t[0], "tmpl.id")
        if not isinstance(t_id, int) or isinstance(t_id, bool):
            raise _missing_md("Template LUT entry id must be an integer")
        if t_id in seen_tmpl_ids:
            raise LtcError.create(
                ErrorCode.V2_DUPLICATE_TEMPLATE_ID,
                "V2",
                f"Duplicate template LUT id={t_id} in !qir.ltc.lut",
                location=f"qir.lut[{t_id}]",
                actual=str(t_id),
            )
        seen_tmpl_ids.add(t_id)
        lut_entries.append(
            {
                "id": t_id,
                "kind": _resolve_scalar(entry_t[1], "tmpl.kind"),
                "d_eff": _resolve_scalar(entry_t[2], "tmpl.d_eff"),
                "w_cut": _resolve_scalar(entry_t[3], "tmpl.w_cut"),
                "p_cyc": _resolve_scalar(entry_t[4], "tmpl.p_cyc"),
                "d_eps_drop": _resolve_scalar(entry_t[5], "tmpl.d_eps_drop"),
                "t_dec_ns": _resolve_scalar(entry_t[6], "tmpl.t_dec_ns"),
            }
        )
    lut_entries.sort(key=lambda d: cast(int, d["id"]))

    module_metadata: dict[str, JsonValue] = {
        "version": version_str,
        "profile": profile_list,
        "admitted": admitted_projected,
        "policy": policy_list,
        "stall": stall_list,
        "envelope": envelope_list,
        "template_lut": cast(list[JsonValue], lut_entries),
    }
    return module_metadata, stamped_hash, tuple(profile_list), tuple(admitted_raw)


def _extract_ltc_tag(
    inst: RawLlvmInst,
    numbered: dict[str, MdTuple],
    named: dict[str, MdTuple],
) -> QirLtcTag | None:
    ltc_refs = {k: v for k, v in inst.metadata_refs if k.startswith("!ltc.")}
    if not ltc_refs:
        return None

    required = ("!ltc.branch", "!ltc.cyc", "!ltc.suffix", "!ltc.comp")
    for req in required:
        if req not in ltc_refs:
            raise _missing_md(f"Instruction with !ltc.* tags is missing required {req!r}")

    branch_t = _deref_tuple((("mdref", ltc_refs["!ltc.branch"]),), numbered, named, "!ltc.branch")
    cyc_t = _deref_tuple((("mdref", ltc_refs["!ltc.cyc"]),), numbered, named, "!ltc.cyc")
    suffix_t = _deref_tuple((("mdref", ltc_refs["!ltc.suffix"]),), numbered, named, "!ltc.suffix")
    comp_t = _deref_tuple((("mdref", ltc_refs["!ltc.comp"]),), numbered, named, "!ltc.comp")

    branch_vals: list[str | int] = []
    for elem in branch_t:
        if isinstance(elem, (str, int)) and not isinstance(elem, bool):
            branch_vals.append(elem)
        else:
            raise _missing_md(f"Invalid !ltc.branch element {elem!r}")

    if len(cyc_t) != 1 or not isinstance(cyc_t[0], int) or isinstance(cyc_t[0], bool):
        raise _missing_md("!ltc.cyc must contain a single integer")
    if (
        len(suffix_t) != 1
        or not isinstance(suffix_t[0], (int, float))
        or isinstance(suffix_t[0], bool)
    ):
        raise _missing_md("!ltc.suffix must contain a single float")
    try:
        suffix_val = float(suffix_t[0])
    except (OverflowError, ValueError) as exc:
        raise _missing_md("!ltc.suffix must be a finite float") from exc
    if not math.isfinite(suffix_val):
        raise _missing_md("!ltc.suffix must be a finite float")
    if len(comp_t) != 1 or not isinstance(comp_t[0], int) or isinstance(comp_t[0], bool):
        raise _missing_md("!ltc.comp must contain a single integer")

    return QirLtcTag(
        branch=tuple(branch_vals),
        cyc=cyc_t[0],
        suffix=suffix_val,
        comp=comp_t[0],
    )


def _block_successors(blk: RawLlvmBlock) -> tuple[str, ...]:
    if not blk.insts:
        return ()
    term = blk.insts[-1]
    if term.op in ("br", "br_cond"):
        return term.targets
    if term.op == "switch":
        assert term.switch_default is not None
        sorted_cases = sorted(term.switch_cases, key=lambda pair: pair[0])
        return (term.switch_default, *(dest for _, dest in sorted_cases))
    return ()


def _compute_rpo_blocks(func: RawLlvmFunc) -> tuple[list[RawLlvmBlock], dict[str, RawLlvmBlock]]:
    if not func.blocks:
        return [], {}
    by_label: dict[str, RawLlvmBlock] = {}
    for blk in func.blocks:
        if blk.label in by_label:
            raise LtcError.create(
                ErrorCode.PARSE_LLVM_SYNTAX,
                "QIR_CFG",
                f"Duplicate block label {blk.label!r} in function {func.name!r}",
                location=f"fn:{func.name}:{blk.label}",
            )
        by_label[blk.label] = blk

    for blk in func.blocks:
        for succ in _block_successors(blk):
            if succ not in by_label:
                raise LtcError.create(
                    ErrorCode.LTC_UNDEFINED_BLOCK,
                    "QIR_CFG",
                    f"Undefined CFG target block {succ!r} in function {func.name!r}",
                    location=f"fn:{func.name}:{blk.label}",
                )

    all_pred_counts: dict[str, Counter[str]] = {blk.label: Counter() for blk in func.blocks}
    for blk in func.blocks:
        for succ in _block_successors(blk):
            all_pred_counts[succ][blk.label] += 1

    for blk in func.blocks:
        for inst in blk.insts:
            if inst.op != "phi":
                continue
            if not inst.phi_in:
                raise LtcError.create(
                    ErrorCode.LTC_CFG_MALFORMED,
                    "QIR_CFG",
                    f"Empty phi instruction in block {blk.label!r} of function {func.name!r}",
                    location=f"fn:{func.name}:{blk.label}",
                )
            seen_vals: dict[str, str] = {}
            for pred, val in inst.phi_in:
                if pred not in by_label:
                    raise LtcError.create(
                        ErrorCode.LTC_UNDEFINED_BLOCK,
                        "QIR_CFG",
                        f"Undefined phi predecessor block {pred!r} in function {func.name!r}",
                        location=f"fn:{func.name}:{blk.label}",
                    )
                if all_pred_counts[blk.label][pred] == 0:
                    raise LtcError.create(
                        ErrorCode.LTC_CFG_MALFORMED,
                        "QIR_CFG",
                        f"Phi predecessor {pred!r} does not branch to {blk.label!r} in function {func.name!r}",
                        location=f"fn:{func.name}:{blk.label}",
                    )
                prev_val = seen_vals.get(pred)
                if prev_val is not None and prev_val != val:
                    raise LtcError.create(
                        ErrorCode.LTC_CFG_MALFORMED,
                        "QIR_CFG",
                        (
                            f"Conflicting phi values for predecessor {pred!r} in "
                            f"{blk.label!r} of function {func.name!r}"
                        ),
                        location=f"fn:{func.name}:{blk.label}",
                    )
                seen_vals[pred] = val
            phi_pred_counts = Counter(pred for pred, _ in inst.phi_in)
            expected_all = all_pred_counts[blk.label]
            if phi_pred_counts != expected_all:
                raise LtcError.create(
                    ErrorCode.LTC_CFG_MALFORMED,
                    "QIR_CFG",
                    (
                        f"Phi incoming predecessors {dict(phi_pred_counts)!r} do not match CFG "
                        f"predecessors {dict(expected_all)!r} for {blk.label!r} in function {func.name!r}"
                    ),
                    location=f"fn:{func.name}:{blk.label}",
                )

    visited: set[str] = set()
    postorder: list[RawLlvmBlock] = []

    def dfs(label: str) -> None:
        if label in visited:
            return
        visited.add(label)
        blk = by_label[label]
        for succ in _block_successors(blk):
            dfs(succ)
        postorder.append(blk)

    dfs(func.blocks[0].label)
    postorder.reverse()
    return postorder, by_label


def _project_function(
    func: RawLlvmFunc,
    numbered: dict[str, MdTuple],
    named: dict[str, MdTuple],
) -> QirFunc:
    rpo_blocks, _by_label = _compute_rpo_blocks(func)
    block_id_map = {blk.label: idx for idx, blk in enumerate(rpo_blocks)}
    reachable_pred_counts: dict[str, Counter[str]] = {blk.label: Counter() for blk in rpo_blocks}
    for blk in rpo_blocks:
        for succ in _block_successors(blk):
            reachable_pred_counts[succ][blk.label] += 1

    # Pass 1: assign canonical SSA names %0, %1, ... from params through RPO blocks
    ssa_map: dict[str, str] = {}
    next_ssa = 0
    param_types: list[str] = []
    for p_name, p_ty in func.params:
        ssa_map[p_name] = f"%{next_ssa}"
        next_ssa += 1
        param_types.append(p_ty)

    ordered_block_insts: list[tuple[int, list[RawLlvmInst]]] = []
    for blk in rpo_blocks:
        blk_id = block_id_map[blk.label]
        phis = [inst for inst in blk.insts if inst.op == "phi"]
        non_phis = [inst for inst in blk.insts if inst.op != "phi"]

        expected_reach = reachable_pred_counts[blk.label]
        for phi_inst in phis:
            phi_pred_counts = Counter(pred for pred, _ in phi_inst.phi_in)
            if phi_pred_counts != expected_reach:
                raise LtcError.create(
                    ErrorCode.LTC_CFG_MALFORMED,
                    "QIR_CFG",
                    (
                        f"Phi incoming predecessors {dict(phi_pred_counts)!r} do not match "
                        f"reachable predecessors {dict(expected_reach)!r} for {blk.label!r} "
                        f"in function {func.name!r}"
                    ),
                    location=f"fn:{func.name}:{blk.label}",
                )

        # Deterministic sort for multiple phis in one block by (ty, sorted incoming edges)
        def _phi_sort_key(phi_inst: RawLlvmInst) -> tuple[str, tuple[tuple[int, str], ...]]:
            ty = cast(str, phi_inst.attrs["ty"]) if phi_inst.attrs is not None else ""
            edges = tuple(
                sorted(
                    (block_id_map[pred], ssa_map.get(val, val))
                    for pred, val in phi_inst.phi_in
                    if pred in block_id_map
                )
            )
            return (ty, edges)

        phis.sort(key=_phi_sort_key)
        ordered = [*phis, *non_phis]
        for inst in ordered:
            if inst.res is not None:
                ssa_map[inst.res] = f"%{next_ssa}"
                next_ssa += 1
        ordered_block_insts.append((blk_id, ordered))

    # Pass 2: rewrite operands, phi edges, and branch/switch targets with canonical IDs
    qir_blocks: list[QirBlock] = []
    for blk_id, insts in ordered_block_insts:
        qir_ops: list[QirInstruction] = []
        for inst in insts:
            mapped_args = tuple(ssa_map.get(a, a) for a in inst.args)
            mapped_res = ssa_map[inst.res] if inst.res is not None else None
            ltc_tag = _extract_ltc_tag(inst, numbered, named)

            attrs: dict[str, JsonValue] | None
            if inst.op == "phi":
                ty = cast(str, inst.attrs["ty"]) if inst.attrs is not None else ""
                edges_list: list[JsonValue] = [
                    [pred_id, ssa_map.get(val, val)]
                    for pred_id, val in sorted(
                        (
                            (block_id_map[pred], val)
                            for pred, val in inst.phi_in
                            if pred in block_id_map
                        ),
                        key=lambda pair: pair[0],
                    )
                ]
                attrs = {"ty": ty, "in": edges_list}
            elif inst.op in ("br", "br_cond"):
                target_ids: list[JsonValue] = [block_id_map[t] for t in inst.targets]
                attrs = {"targets": target_ids}
            elif inst.op == "switch":
                assert inst.switch_default is not None
                ty = cast(str, inst.attrs["ty"]) if inst.attrs is not None else ""
                cases_list: list[JsonValue] = [
                    [c_val, block_id_map[dest]]
                    for c_val, dest in sorted(inst.switch_cases, key=lambda pair: pair[0])
                ]
                attrs = {
                    "ty": ty,
                    "default": block_id_map[inst.switch_default],
                    "cases": cases_list,
                }
            else:
                attrs = dict(inst.attrs) if inst.attrs is not None else None

            qir_ops.append(
                QirInstruction(
                    op=inst.op,
                    args=mapped_args,
                    attrs=attrs,
                    res=mapped_res,
                    ltc=ltc_tag,
                )
            )
        qir_blocks.append(QirBlock(id=blk_id, ops=tuple(qir_ops)))

    return QirFunc(
        name=func.name,
        params=tuple(param_types),
        blocks=tuple(qir_blocks),
    )


def extract_qir_bundle(llvm_ir_text: str) -> QirModuleBundle:
    """Parse textual LLVM IR, enforce default-deny allowlists, and extract QIR bundle."""
    raw = parse_llvm_ir(llvm_ir_text)
    module_metadata, stamped_hash, profile_tuple, admitted_tuple = _extract_module_metadata(raw)

    sorted_funcs = sorted(raw.functions, key=lambda f: f.name.encode("utf-8"))
    qir_funcs = tuple(
        _project_function(fn, raw.numbered_metadata, raw.named_metadata) for fn in sorted_funcs
    )
    if not qir_funcs:
        raise _missing_md("QIR module must define at least one function")

    projection = QirProjection(
        projection_version="qir_ltc_projection_jcs_v1",
        module_metadata=module_metadata,
        functions=qir_funcs,
    )
    return QirModuleBundle(
        projection=projection,
        stamped_witness_hash=stamped_hash,
        profile_tuple=profile_tuple,
        admitted_tuple=admitted_tuple,
    )


def project_qir_ir(llvm_ir_text: str) -> QirProjection:
    """Project textual LLVM IR into a canonical QirProjection dataclass."""
    return extract_qir_bundle(llvm_ir_text).projection


def projection_to_dict(projection: QirProjection) -> dict[str, JsonValue]:
    """Convert QirProjection into a plain JSON-compatible dict for schema check and JCS."""
    funcs_out: list[JsonValue] = []
    for fn in projection.functions:
        blocks_out: list[JsonValue] = []
        for blk in fn.blocks:
            ops_out: list[JsonValue] = []
            for inst in blk.ops:
                ltc_dict: JsonValue
                if inst.ltc is None:
                    ltc_dict = None
                else:
                    ltc_dict = {
                        "branch": list(inst.ltc.branch),
                        "cyc": inst.ltc.cyc,
                        "suffix": inst.ltc.suffix,
                        "comp": inst.ltc.comp,
                    }
                ops_out.append(
                    {
                        "op": inst.op,
                        "args": list(inst.args),
                        "attrs": inst.attrs,
                        "res": inst.res,
                        "ltc": ltc_dict,
                    }
                )
            blocks_out.append({"id": blk.id, "ops": ops_out})
        funcs_out.append(
            {
                "name": fn.name,
                "params": list(fn.params),
                "blocks": blocks_out,
            }
        )

    return {
        "projection_version": projection.projection_version,
        "module_metadata": projection.module_metadata,
        "functions": funcs_out,
    }


def compute_verified_qir_hash(llvm_ir_text: str) -> str:
    """Compute V10b verified_qir_hash = sha256(jcs(qir_ltc_projection_jcs_v1(qir, admitted[11]='')))."""
    projection = project_qir_ir(llvm_ir_text)
    return sha256_jcs(projection_to_dict(projection))
