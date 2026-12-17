from __future__ import annotations

import json
from dataclasses import dataclass

from qt_ltc.core.hexfloat import format_f64_hex
from qt_ltc.core.jcs_hash import sha256_bytes
from qt_ltc.core.model import (
    AdmittedContract,
    AttrValue,
    DefectEnvelope,
    ErrorBudget,
    FactorySlotType,
    LqubitType,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    ProfileFingerprint,
    RendezvousPolicy,
    StallModel,
    TemplateEntry,
)

_OP_I32_ATTRS = frozenset(
    {
        "component_id",
        "dst_d",
        "latency_cyc",
        "max_sink_cyc",
        "seam_d",
        "src_d",
    }
)


@dataclass(slots=True)
class _SsaCounter:
    next_id: int = 0

    def alloc(self) -> str:
        name = f"%{self.next_id}"
        self.next_id += 1
        return name


def _qstr(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _fmt_f64(value: float) -> str:
    return f"{format_f64_hex(value)} : f64"


def _fmt_i32(value: int) -> str:
    return f"{value} : i32"


def _fmt_i64(value: int) -> str:
    return f"{value} : i64"


def _fmt_dict_pairs(pairs: dict[str, str]) -> str:
    ordered = sorted(pairs.items(), key=lambda kv: kv[0].encode("utf-8"))
    return ", ".join(f"{k} = {v}" for k, v in ordered)


def _fmt_type(ty: LtcType) -> str:
    if isinstance(ty, str):
        return ty
    if isinstance(ty, LqubitType):
        return f"!ltc.lqubit<d = {ty.d}, family = {_qstr(ty.family)}, orient = {_qstr(ty.orient)}>"
    if isinstance(ty, FactorySlotType):
        return f"!ltc.factory_slot<kind = {_qstr(ty.kind)}, phase = {_qstr(ty.phase)}>"
    return f"!ltc.seam_batch<batch_size = {ty.batch_size}, d_s = {ty.d_s}, mode = {_qstr(ty.mode)}>"


def _fmt_profile(p: ProfileFingerprint) -> str:
    barriers = ", ".join(_qstr(b) for b in sorted(p.barrier_set, key=lambda s: s.encode("utf-8")))
    rows = sorted(p.t_dec_table, key=lambda r: r.d_clean)
    table_str = ", ".join(f"[{r.d_clean}, {r.w_cut_clean}, {r.t_dec_ns}]" for r in rows)
    fields = {
        "D_hw_max_cyc": _fmt_i32(p.D_hw_max_cyc),
        "barrier_set": f"[{barriers}]",
        "ctrl_fw": _qstr(p.ctrl_fw),
        "d": _fmt_i32(p.d),
        "dec_fw": _qstr(p.dec_fw),
        "lambda_fault_per_cyc": _fmt_f64(p.lambda_fault_per_cyc),
        "machine": _qstr(p.machine),
        "n_detect_cyc": _fmt_i32(p.n_detect_cyc),
        "p_phys": _fmt_f64(p.p_phys),
        "profile_hash": _qstr(p.profile_hash),
        "t_dec0_ns": _fmt_i64(p.t_dec0_ns),
        "t_dec_table": f"[{table_str}]",
        "t_io_ns": _fmt_i64(p.t_io_ns),
        "t_solve_wc_ns": _fmt_i64(p.t_solve_wc_ns),
        "tau_se_ns": _fmt_i64(p.tau_se_ns),
    }
    return f"#ltc.profile_fingerprint<{_fmt_dict_pairs(fields)}>"


def _fmt_envelope(e: DefectEnvelope) -> str:
    classes = ", ".join(_qstr(c) for c in sorted(e.classes, key=lambda s: s.encode("utf-8")))
    fields = {
        "c_max": _fmt_i32(e.c_max),
        "classes": f"[{classes}]",
        "k_max": _fmt_i32(e.k_max),
        "k_resid": _fmt_i32(e.k_resid),
        "reroute_mode": _qstr(e.reroute_mode),
        "template_scope": _qstr(e.template_scope),
    }
    return f"#ltc.defect_envelope<{_fmt_dict_pairs(fields)}>"


def _fmt_budget(b: ErrorBudget) -> str:
    cands = ", ".join(f"[{d}, {pool}]" for d, pool in b.sweep_candidates)
    fields = {
        "alpha_cut": _fmt_f64(b.alpha_cut),
        "beta_fault": _fmt_f64(b.beta_fault),
        "eps_max": _fmt_f64(b.eps_max),
        "sweep_candidates": f"[{cands}]",
        "sweep_objective": _qstr(b.sweep_objective),
    }
    return f"#ltc.error_budget<{_fmt_dict_pairs(fields)}>"


def _fmt_policy(p: RendezvousPolicy) -> str:
    fields = {
        "batch_commit": _qstr(p.batch_commit),
        "decay_model": _qstr(p.decay_model),
        "distill_trigger": _qstr(p.distill_trigger),
        "f0_nominal": _fmt_f64(p.f0_nominal),
        "f_cross": _fmt_f64(p.f_cross),
        "f_discard": _fmt_f64(p.f_discard),
        "link_rate_hz": _fmt_f64(p.link_rate_hz),
        "select": _qstr(p.select),
        "tau_coh_us": _fmt_f64(p.tau_coh_us),
        "watermark_pairs": _fmt_i32(p.watermark_pairs),
    }
    return f"#ltc.rendezvous_policy<{_fmt_dict_pairs(fields)}>"


def _fmt_stall_model(s: StallModel) -> str:
    fields = {
        "W_max_cyc": "#ltc.none" if s.W_max_cyc is None else _fmt_i32(s.W_max_cyc),
        "contention_group": _qstr(s.contention_group),
        "gamma_stall": "#ltc.none" if s.gamma_stall is None else _fmt_f64(s.gamma_stall),
        "gamma_timeout": "#ltc.none" if s.gamma_timeout is None else _fmt_f64(s.gamma_timeout),
        "mode": _qstr(s.mode),
        "plugin_id": _qstr(s.plugin_id),
    }
    return f"#ltc.stall_model<{_fmt_dict_pairs(fields)}>"


def _fmt_admitted(a: AdmittedContract, *, blank_witness_hash: bool) -> str:
    witness_str = "" if blank_witness_hash else a.witness_hash
    fields = {
        "D_buf_cyc": _fmt_i32(a.D_buf_cyc),
        "H_max_cyc": _fmt_i32(a.H_max_cyc),
        "M_max": _fmt_i32(a.M_max),
        "T_prog_cyc": _fmt_i64(a.T_prog_cyc),
        "admitted_d": _fmt_i32(a.admitted_d),
        "admitted_pool": _fmt_i32(a.admitted_pool),
        "eps_slack": _fmt_f64(a.eps_slack),
        "eps_wc": _fmt_f64(a.eps_wc),
        "profile_hash": _qstr(a.profile_hash),
        "spec_cap_cyc": _fmt_i32(a.spec_cap_cyc),
        "template_lut_sym": f"@{a.template_lut_sym}",
        "witness_hash": _qstr(witness_str),
    }
    return f"#ltc.admitted_contract<{_fmt_dict_pairs(fields)}>"


def _fmt_template_entry(t: TemplateEntry) -> str:
    fields = {
        "d_eff": _fmt_i32(t.d_eff),
        "d_eps_drop": _fmt_f64(t.d_eps_drop),
        "id": _fmt_i32(t.id),
        "kind": _qstr(t.kind),
        "p_cyc": _fmt_f64(t.p_cyc),
        "t_dec_ns": _fmt_i64(t.t_dec_ns),
        "w_cut": _fmt_i32(t.w_cut),
    }
    return f"#ltc.tmpl<{_fmt_dict_pairs(fields)}>"


def _fmt_op_attr_value(key: str, val: AttrValue) -> str:
    if val is None:
        return "#ltc.none"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return _fmt_i32(val) if key in _OP_I32_ATTRS else _fmt_i64(val)
    if isinstance(val, float):
        return _fmt_f64(val)
    if isinstance(val, str):
        if key == "branch_class":
            return f"#ltc.branch<{_qstr(val)}>"
        return _qstr(val)
    # Tuple of AttrValue or dict-like tuple of (str, AttrValue)
    if val:
        inner: dict[str, str] = {}
        is_kv_dict = True
        for entry in val:
            if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], str):
                inner[entry[0]] = _fmt_op_attr_value(entry[0], entry[1])
            else:
                is_kv_dict = False
                break
        if is_kv_dict:
            return "{" + _fmt_dict_pairs(inner) + "}"
    return "[" + ", ".join(_fmt_op_attr_value("", item) for item in val) + "]"


def _compute_rpo(region: MlirRegion) -> list[MlirBlock]:
    if not region.blocks:
        return []
    by_label = {blk.label: blk for blk in region.blocks}
    visited: set[str] = set()
    postorder: list[MlirBlock] = []

    def dfs(label: str) -> None:
        if label in visited or label not in by_label:
            return
        visited.add(label)
        blk = by_label[label]
        if blk.ops:
            for succ in blk.ops[-1].successors:
                dfs(succ)
        postorder.append(blk)

    dfs(region.blocks[0].label)
    postorder.reverse()
    return postorder


def _print_region(
    region: MlirRegion,
    ssa_map: dict[str, str],
    type_map: dict[str, LtcType],
    counter: _SsaCounter,
    indent: int,
) -> list[str]:
    rpo_blocks = _compute_rpo(region)
    block_label_map = {blk.label: f"^bb{idx}" for idx, blk in enumerate(rpo_blocks)}
    pad = " " * indent
    lines: list[str] = []

    # Assign block arguments upon entering each block in RPO order (true lexical
    # preorder encounter order per SPEC Section 9.1(7)).
    local_ssa = dict(ssa_map)
    local_types = dict(type_map)

    for blk in rpo_blocks:
        canon_lbl = block_label_map[blk.label]
        assigned_args: list[tuple[str, LtcType]] = []
        for orig_name, ty in blk.args:
            canon = counter.alloc()
            local_ssa[orig_name] = canon
            local_types[orig_name] = ty
            assigned_args.append((canon, ty))

        if assigned_args:
            args_str = ", ".join(f"{name}: {_fmt_type(ty)}" for name, ty in assigned_args)
            lines.append(f"{pad}{canon_lbl}({args_str}):")
        else:
            lines.append(f"{pad}{canon_lbl}:")

        for op in blk.ops:
            lines.extend(
                _print_op(
                    op,
                    local_ssa,
                    local_types,
                    block_label_map,
                    counter,
                    indent + 2,
                )
            )

    return lines


def _print_op(
    op: MlirOp,
    ssa_map: dict[str, str],
    type_map: dict[str, LtcType],
    block_label_map: dict[str, str],
    counter: _SsaCounter,
    indent: int,
) -> list[str]:
    pad = " " * indent

    # Map operands before defining op results
    canon_operands: list[str] = []
    operand_types: list[str] = []
    for operand in op.operands:
        canon_operands.append(ssa_map.get(operand, operand))
        op_ty = type_map.get(operand)
        operand_types.append(_fmt_type(op_ty) if op_ty is not None else "unknown")

    # Assign lexical preorder SSA names to op results
    canon_results: list[str] = []
    res_types: list[str] = []
    for orig_res, res_ty in op.results:
        canon = counter.alloc()
        ssa_map[orig_res] = canon
        type_map[orig_res] = res_ty
        canon_results.append(canon)
        res_types.append(_fmt_type(res_ty))

    lhs = f"{', '.join(canon_results)} = " if canon_results else ""
    ops_part = f"{_qstr(op.op_name)}({', '.join(canon_operands)})"

    succ_part = ""
    if op.successors:
        mapped_succs = [block_label_map.get(s, s) for s in op.successors]
        succ_part = f"[{', '.join(mapped_succs)}]"

    attrs_part = ""
    if op.attrs:
        formatted = {k: _fmt_op_attr_value(k, v) for k, v in op.attrs}
        attrs_part = " {" + _fmt_dict_pairs(formatted) + "}"

    sig_part = f" : ({', '.join(operand_types)}) -> ({', '.join(res_types)})"

    if not op.regions:
        return [f"{pad}{lhs}{ops_part}{succ_part}{attrs_part}{sig_part}"]

    # Multi-line generic op with nested regions traversed strictly in index order 0, 1, ...
    lines: list[str] = [f"{pad}{lhs}{ops_part}{succ_part} ("]
    for reg_idx, region in enumerate(op.regions):
        lines.append(f"{pad}  {{")
        lines.extend(_print_region(region, ssa_map, type_map, counter, indent + 4))
        comma = "," if reg_idx + 1 < len(op.regions) else ""
        lines.append(f"{pad}  }}{comma}")
    lines.append(f"{pad}){attrs_part}{sig_part}")
    return lines


def _print_template_lut(module: MlirModule) -> list[str]:
    sorted_entries = sorted(module.template_lut, key=lambda e: e.id)
    tmpl_list = ", ".join(_fmt_template_entry(e) for e in sorted_entries)
    attrs = {
        "sym_name": _qstr(module.template_lut_sym),
        "templates": f"[{tmpl_list}]",
    }
    return [f'  "ltc.template_lut"() {{{_fmt_dict_pairs(attrs)}}} : () -> ()']


def _print_func(func: MlirFunc) -> list[str]:
    param_tys = ", ".join(_fmt_type(ty) for _, ty in func.params)
    ret_tys = ", ".join(_fmt_type(ty) for ty in func.result_types)
    func_type = f"({param_tys}) -> ({ret_tys})"
    func_attrs = {
        "function_type": func_type,
        "sym_name": _qstr(func.sym_name),
    }

    counter = _SsaCounter()
    body_lines = _print_region(func.body, {}, {}, counter, indent=4)

    lines = ['  "func.func"() ({']
    lines.extend(body_lines)
    lines.append(f"  }}) {{{_fmt_dict_pairs(func_attrs)}}} : () -> ()")
    return lines


def canonicalize_mlir(module: MlirModule, *, blank_witness_hash: bool = True) -> str:
    """Serialize an MlirModule per mlir_generic_canonical_ssa_v1 (SPEC Section 9.1).

    Output encoding: UTF-8, Unix LF ('\\n'), zero comments, single trailing newline.
    """
    mod_attrs = {
        "ltc.active_patches": _fmt_i32(module.active_patches),
        "ltc.admitted": _fmt_admitted(module.admitted, blank_witness_hash=blank_witness_hash),
        "ltc.budget": _fmt_budget(module.budget),
        "ltc.envelope": _fmt_envelope(module.envelope),
        "ltc.policy": _fmt_policy(module.policy),
        "ltc.profile": _fmt_profile(module.profile),
        "ltc.resid_tmpl_id": _fmt_i32(module.resid_tmpl_id),
        "ltc.schedule_verified": "true" if module.schedule_verified else "false",
        "ltc.stall_model": _fmt_stall_model(module.stall_model),
        "ltc.version": _qstr(module.ltc_version),
    }

    # Sort all top-level symbol-bearing ops by (sym_name, op_name) UTF-8 byte order.
    top_items: list[tuple[tuple[bytes, bytes], list[str]]] = [
        (
            (module.template_lut_sym.encode("utf-8"), b"ltc.template_lut"),
            _print_template_lut(module),
        )
    ]
    for func in module.functions:
        top_items.append(
            (
                (func.sym_name.encode("utf-8"), b"func.func"),
                _print_func(func),
            )
        )
    top_items.sort(key=lambda item: item[0])

    lines: list[str] = ['"builtin.module"() ({']
    for _, item_lines in top_items:
        lines.extend(item_lines)
    lines.append(f"}}) {{{_fmt_dict_pairs(mod_attrs)}}} : () -> ()")
    return "\n".join(lines) + "\n"


def compute_verified_ir_hash(module: MlirModule) -> str:
    """Compute V10b verified_ir_hash = sha256(mlir_generic_canonical_ssa_v1(ir, witness_hash=''))."""
    canonical_text = canonicalize_mlir(module, blank_witness_hash=True)
    return sha256_bytes(canonical_text.encode("utf-8"))
