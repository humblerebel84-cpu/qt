from __future__ import annotations

import math
from typing import Any

from llvmlite import ir

from qt_ltc.core.constants import (
    ALLOWED_CFG_TERMINATORS,
    ALLOWED_CLIFFORD_GATES,
    ALLOWED_MLIR_OPS,
    llvm_type_kind,
    region_carrying_op_message,
    switch_case_bounds,
    unsupported_mlir_op_message,
)
from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError
from qt_ltc.core.model import (
    AttrValue,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
)
from qt_ltc.core.ssa_checks import validate_function_ssa_and_dominance

_I1 = ir.IntType(1)
_I32 = ir.IntType(32)
_I64 = ir.IntType(64)
_F64 = ir.DoubleType()
_VOID = ir.VoidType()
_PTR = ir.PointerType()
_I32_MIN = -(2**31)
_I32_MAX = 2**31 - 1


def _c_i32(value: int) -> Any:
    return ir.Constant(_I32, value)


def _c_i64(value: int) -> Any:
    return ir.Constant(_I64, value)


def _c_f64(value: float) -> Any:
    return ir.Constant(_F64, value)


def _lower_type(ty: LtcType) -> Any:
    kind = llvm_type_kind(ty)
    if kind == "ptr":
        return _PTR
    if kind == "i1":
        return _I1
    if kind == "i32":
        return _I32
    if kind == "i64":
        return _I64
    return _F64


def _req_int_attr(attrs: dict[str, AttrValue], key: str, op_name: str) -> int:
    val = attrs.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        if _I32_MIN <= val <= _I32_MAX:
            return val
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            (
                f"Operation {op_name!r} integer attribute {key!r} is outside i32 range "
                f"[{_I32_MIN}, {_I32_MAX}]: {val!r}"
            ),
        )
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "QIR_LOWER",
        f"Operation {op_name!r} missing required integer attribute {key!r}",
    )


def _req_float_attr(attrs: dict[str, AttrValue], key: str, op_name: str) -> float:
    val = attrs.get(key)
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            f"Operation {op_name!r} missing required float attribute {key!r}",
        )
    try:
        fval = float(val)
    except (OverflowError, ValueError) as exc:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            f"Operation {op_name!r} float attribute {key!r} is out of finite IEEE-754 range",
            actual=type(val).__name__,
        ) from exc
    if not math.isfinite(fval):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            f"Operation {op_name!r} float attribute {key!r} must be finite",
            expected="finite f64",
            actual=repr(fval),
        )
    return fval


def _req_str_attr(attrs: dict[str, AttrValue], key: str, op_name: str) -> str:
    val = attrs.get(key)
    if isinstance(val, str):
        return val
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "QIR_LOWER",
        f"Operation {op_name!r} missing required string attribute {key!r}",
    )


def _req_arity(op: MlirOp, *, operands: int, results: int) -> None:
    if len(op.operands) != operands or len(op.results) != results:
        raise LtcError.create(
            ErrorCode.LTC_OP_ARITY_MISMATCH,
            "QIR_LOWER",
            (
                f"Operation {op.op_name!r} expected {operands} operand(s) and "
                f"{results} result(s), got {len(op.operands)} and {len(op.results)}"
            ),
            expected=f"({operands}) -> ({results})",
            actual=f"({len(op.operands)}) -> ({len(op.results)})",
        )


def _lookup_val(val_map: dict[str, Any], name: str, ctx: str) -> Any:
    val = val_map.get(name)
    if val is None:
        raise LtcError.create(
            ErrorCode.LTC_UNDEFINED_SSA,
            "QIR_LOWER",
            f"Undefined SSA value {name!r} referenced in {ctx}",
        )
    return val


def _lookup_bb(bb_map: dict[str, Any], label: str, ctx: str) -> Any:
    bb = bb_map.get(label)
    if bb is None:
        raise LtcError.create(
            ErrorCode.LTC_UNDEFINED_BLOCK,
            "QIR_LOWER",
            f"Undefined target block {label!r} referenced in {ctx}",
        )
    return bb


def _expect_llvm_type(val: Any, expected_ty: Any, ctx: str) -> None:
    if val.type != expected_ty:
        raise LtcError.create(
            ErrorCode.LTC_OP_TYPE_MISMATCH,
            "QIR_LOWER",
            f"Type mismatch in {ctx}: expected {expected_ty}, got {val.type}",
            expected=str(expected_ty),
            actual=str(val.type),
        )


def _get_or_declare_runtime_fn(
    llvm_mod: Any,
    decls: dict[str, Any],
    name: str,
    ret_ty: Any,
    arg_tys: list[Any],
) -> Any:
    existing = decls.get(name)
    if existing is not None:
        return existing
    try:
        fn_ty = ir.FunctionType(ret_ty, arg_tys)
        fn = ir.Function(llvm_mod, fn_ty, name=name)
    except (TypeError, ValueError, AssertionError) as exc:
        raise LtcError.create(
            ErrorCode.QIR_UNLOWERABLE_OP,
            "QIR_LOWER",
            f"Failed to declare runtime function @{name}: {exc}",
        ) from exc
    decls[name] = fn
    return fn


def _attach_ltc_metadata(
    llvm_mod: Any,
    inst: Any,
    attrs: dict[str, AttrValue],
    op_name: str,
) -> None:
    branch_class = _req_str_attr(attrs, "branch_class", op_name)
    latency_cyc = _req_int_attr(attrs, "latency_cyc", op_name)
    eps_suffix = _req_float_attr(attrs, "eps_suffix", op_name)
    comp_id = _req_int_attr(attrs, "component_id", op_name)
    _req_float_attr(attrs, "error_cost", op_name)

    branch_ops: list[Any] = [branch_class]
    if branch_class == "clifford_sinkable":
        max_sink = _req_int_attr(attrs, "max_sink_cyc", op_name)
        branch_ops.append(_c_i32(max_sink))

    inst.set_metadata("ltc.branch", llvm_mod.add_metadata(branch_ops))
    inst.set_metadata("ltc.cyc", llvm_mod.add_metadata([_c_i32(latency_cyc)]))
    inst.set_metadata("ltc.suffix", llvm_mod.add_metadata([_c_f64(eps_suffix)]))
    inst.set_metadata("ltc.comp", llvm_mod.add_metadata([_c_i32(comp_id)]))


def _emit_module_metadata(
    llvm_mod: Any,
    module: MlirModule,
    *,
    blank_witness_hash: bool,
) -> None:
    p = module.profile
    a = module.admitted
    pol = module.policy
    s = module.stall_model
    e = module.envelope

    ver_md = llvm_mod.add_metadata([module.ltc_version])
    llvm_mod.add_named_metadata("qir.ltc.version", ver_md)

    prof_md = llvm_mod.add_metadata(
        [
            p.profile_hash,
            _c_i32(p.d),
            _c_i64(p.tau_se_ns),
            _c_i64(p.t_io_ns),
            _c_i64(p.t_dec0_ns),
            _c_i32(p.D_hw_max_cyc),
        ]
    )
    llvm_mod.add_named_metadata("qir.ltc.profile", prof_md)

    witness_slot = "" if blank_witness_hash else a.witness_hash
    admitted_md = llvm_mod.add_metadata(
        [
            a.profile_hash,
            _c_i32(a.admitted_d),
            _c_i32(a.admitted_pool),
            _c_i32(a.D_buf_cyc),
            _c_i32(a.H_max_cyc),
            _c_i32(a.spec_cap_cyc),
            _c_i64(a.T_prog_cyc),
            _c_i32(a.M_max),
            _c_f64(a.eps_wc),
            _c_f64(a.eps_slack),
            a.template_lut_sym,
            witness_slot,
        ]
    )
    llvm_mod.add_named_metadata("qir.ltc.admitted", admitted_md)

    policy_md = llvm_mod.add_metadata(
        [
            pol.select,
            pol.batch_commit,
            pol.distill_trigger,
            _c_i32(pol.watermark_pairs),
            _c_f64(pol.f0_nominal),
            _c_f64(pol.f_cross),
            _c_f64(pol.f_discard),
            _c_f64(pol.tau_coh_us),
            pol.decay_model,
            _c_f64(pol.link_rate_hz),
        ]
    )
    llvm_mod.add_named_metadata("qir.ltc.policy", policy_md)

    stall_md = llvm_mod.add_metadata(
        [
            s.mode,
            None if s.W_max_cyc is None else _c_i32(s.W_max_cyc),
            None if s.gamma_timeout is None else _c_f64(s.gamma_timeout),
            None if s.gamma_stall is None else _c_f64(s.gamma_stall),
            s.plugin_id,
            s.contention_group,
        ]
    )
    llvm_mod.add_named_metadata("qir.ltc.stall", stall_md)

    sorted_classes = sorted(e.classes, key=lambda c: c.encode("utf-8"))
    classes_md = llvm_mod.add_metadata(sorted_classes)
    env_md = llvm_mod.add_metadata(
        [
            _c_i32(e.k_max),
            _c_i32(e.k_resid),
            _c_i32(e.c_max),
            classes_md,
            e.reroute_mode,
            e.template_scope,
        ]
    )
    llvm_mod.add_named_metadata("qir.ltc.envelope", env_md)
    llvm_mod.add_named_metadata("qir.ltc.classes", classes_md)

    lut_named = llvm_mod.add_named_metadata("qir.ltc.lut")
    for entry in sorted(module.template_lut, key=lambda t: t.id):
        entry_md = llvm_mod.add_metadata(
            [
                _c_i32(entry.id),
                entry.kind,
                _c_i32(entry.d_eff),
                _c_i32(entry.w_cut),
                _c_f64(entry.p_cyc),
                _c_f64(entry.d_eps_drop),
                _c_i64(entry.t_dec_ns),
            ]
        )
        lut_named.add(entry_md)


def _collect_mlir_types(func: MlirFunc) -> dict[str, LtcType]:
    env: dict[str, LtcType] = dict(func.params)

    def walk_region(region: MlirRegion) -> None:
        for blk in region.blocks:
            for arg_name, arg_ty in blk.args:
                env[arg_name] = arg_ty
            for op in blk.ops:
                for res_name, res_ty in op.results:
                    env[res_name] = res_ty
                for sub in op.regions:
                    walk_region(sub)

    walk_region(func.body)
    return env


def _validate_branch_args(
    arg_names: tuple[str, ...],
    succ_blk: MlirBlock,
    val_map: dict[str, Any],
    mlir_types: dict[str, LtcType],
    ctx: str,
) -> None:
    if len(arg_names) != len(succ_blk.args):
        raise LtcError.create(
            ErrorCode.LTC_OP_ARITY_MISMATCH,
            "QIR_LOWER",
            (
                f"Branch {ctx} to {succ_blk.label} supplies {len(arg_names)} argument(s), "
                f"expected {len(succ_blk.args)}"
            ),
            expected=str(len(succ_blk.args)),
            actual=str(len(arg_names)),
        )
    for arg_name, (_, expected_ltc_ty) in zip(arg_names, succ_blk.args, strict=True):
        actual_ltc_ty = mlir_types.get(arg_name)
        if actual_ltc_ty != expected_ltc_ty:
            raise LtcError.create(
                ErrorCode.LTC_OP_TYPE_MISMATCH,
                "QIR_LOWER",
                (
                    f"Branch {ctx} to {succ_blk.label} argument {arg_name} type "
                    f"{actual_ltc_ty} mismatches target arg type {expected_ltc_ty}"
                ),
                expected=str(expected_ltc_ty),
                actual=str(actual_ltc_ty),
            )
        val = _lookup_val(val_map, arg_name, ctx)
        _expect_llvm_type(val, _lower_type(expected_ltc_ty), f"{ctx} -> {succ_blk.label}")


def _lower_op(
    llvm_mod: Any,
    decls: dict[str, Any],
    builder: Any,
    op: MlirOp,
    val_map: dict[str, Any],
    mlir_types: dict[str, LtcType],
    bb_map: dict[str, Any],
    block_by_label: dict[str, MlirBlock],
    cur_bb: Any,
    func_ret_ty: Any,
    pending_phis: list[tuple[str, tuple[str, ...], Any]],
) -> None:
    if op.op_name not in ALLOWED_MLIR_OPS:
        raise LtcError.create(
            ErrorCode.QIR_UNLOWERABLE_OP,
            "QIR_LOWER",
            unsupported_mlir_op_message(op.op_name),
        )
    if op.regions:
        raise LtcError.create(
            ErrorCode.QIR_UNLOWERABLE_OP,
            "QIR_LOWER",
            region_carrying_op_message(op.op_name),
        )

    attrs = dict(op.attrs)

    try:
        if op.op_name == "ltc.code_convert":
            _req_arity(op, operands=1, results=1)
            q_in = _lookup_val(val_map, op.operands[0], op.op_name)
            _expect_llvm_type(q_in, _PTR, op.op_name)
            src_d = _req_int_attr(attrs, "src_d", op.op_name)
            dst_d = _req_int_attr(attrs, "dst_d", op.op_name)
            callee = _get_or_declare_runtime_fn(
                llvm_mod, decls, "__quantum__ltc__code_convert", _VOID, [_PTR, _I32, _I32]
            )
            call = builder.call(callee, [q_in, _c_i32(src_d), _c_i32(dst_d)])
            _attach_ltc_metadata(llvm_mod, call, attrs, op.op_name)
            val_map[op.results[0][0]] = q_in
            return

        if op.op_name == "ltc.patch_rotate":
            _req_arity(op, operands=1, results=1)
            q_in = _lookup_val(val_map, op.operands[0], op.op_name)
            _expect_llvm_type(q_in, _PTR, op.op_name)
            callee = _get_or_declare_runtime_fn(
                llvm_mod, decls, "__quantum__ltc__patch_rotate", _VOID, [_PTR]
            )
            call = builder.call(callee, [q_in])
            _attach_ltc_metadata(llvm_mod, call, attrs, op.op_name)
            val_map[op.results[0][0]] = q_in
            return

        if op.op_name == "ltc.remote_seam_merge":
            _req_arity(op, operands=3, results=1)
            q_a = _lookup_val(val_map, op.operands[0], op.op_name)
            q_b = _lookup_val(val_map, op.operands[1], op.op_name)
            batch = _lookup_val(val_map, op.operands[2], op.op_name)
            _expect_llvm_type(q_a, _PTR, op.op_name)
            _expect_llvm_type(q_b, _PTR, op.op_name)
            _expect_llvm_type(batch, _PTR, op.op_name)
            seam_d = _req_int_attr(attrs, "seam_d", op.op_name)
            callee = _get_or_declare_runtime_fn(
                llvm_mod,
                decls,
                "__quantum__ltc__remote_seam_merge",
                _VOID,
                [_PTR, _PTR, _PTR, _I32],
            )
            call = builder.call(callee, [q_a, q_b, batch, _c_i32(seam_d)])
            _attach_ltc_metadata(llvm_mod, call, attrs, op.op_name)
            val_map[op.results[0][0]] = q_a
            return

        if op.op_name == "ltc.t_inject":
            _req_arity(op, operands=2, results=2)
            q_in = _lookup_val(val_map, op.operands[0], op.op_name)
            fac = _lookup_val(val_map, op.operands[1], op.op_name)
            _expect_llvm_type(q_in, _PTR, op.op_name)
            _expect_llvm_type(fac, _PTR, op.op_name)
            callee = _get_or_declare_runtime_fn(
                llvm_mod, decls, "__quantum__ltc__t_inject", _I1, [_PTR, _PTR]
            )
            m_name = op.results[1][0].lstrip("%")
            call = builder.call(callee, [q_in, fac], name=m_name)
            _attach_ltc_metadata(llvm_mod, call, attrs, op.op_name)
            val_map[op.results[0][0]] = q_in
            val_map[op.results[1][0]] = call
            return

        if op.op_name == "ltc.cond_clifford":
            _req_arity(op, operands=2, results=1)
            q_in = _lookup_val(val_map, op.operands[0], op.op_name)
            cond_bit = _lookup_val(val_map, op.operands[1], op.op_name)
            _expect_llvm_type(q_in, _PTR, op.op_name)
            _expect_llvm_type(cond_bit, _I1, op.op_name)
            gate = attrs.get("gate")
            if not isinstance(gate, str) or gate not in ALLOWED_CLIFFORD_GATES:
                raise LtcError.create(
                    ErrorCode.LTC_INVALID_GATE,
                    "QIR_LOWER",
                    f"Gate {gate!r} on ltc.cond_clifford is not in allowed Clifford set",
                    expected=str(sorted(ALLOWED_CLIFFORD_GATES)),
                    actual=str(gate),
                )
            callee = _get_or_declare_runtime_fn(
                llvm_mod, decls, f"__quantum__ltc__cond_{gate.lower()}", _VOID, [_PTR, _I1]
            )
            call = builder.call(callee, [q_in, cond_bit])
            _attach_ltc_metadata(llvm_mod, call, attrs, op.op_name)
            val_map[op.results[0][0]] = q_in
            return

        if op.op_name == "func.return":
            if op.results:
                raise LtcError.create(
                    ErrorCode.LTC_OP_ARITY_MISMATCH,
                    "QIR_LOWER",
                    "func.return cannot define SSA results",
                )
            if func_ret_ty == _VOID:
                if op.operands:
                    raise LtcError.create(
                        ErrorCode.LTC_OP_ARITY_MISMATCH,
                        "QIR_LOWER",
                        f"void func.return received {len(op.operands)} operand(s)",
                    )
                builder.ret_void()
                return
            if len(op.operands) != 1:
                raise LtcError.create(
                    ErrorCode.LTC_OP_ARITY_MISMATCH,
                    "QIR_LOWER",
                    f"Non-void func.return expected 1 operand, got {len(op.operands)}",
                )
            ret_val = _lookup_val(val_map, op.operands[0], op.op_name)
            _expect_llvm_type(ret_val, func_ret_ty, op.op_name)
            builder.ret(ret_val)
            return

        if op.op_name == "cf.br":
            if op.results or len(op.successors) != 1:
                raise LtcError.create(
                    ErrorCode.PARSE_MLIR_SYNTAX,
                    "QIR_LOWER",
                    "cf.br requires exactly 1 successor and 0 results",
                )
            succ_lbl = op.successors[0]
            succ_bb = _lookup_bb(bb_map, succ_lbl, op.op_name)
            succ_blk = block_by_label[succ_lbl]
            _validate_branch_args(op.operands, succ_blk, val_map, mlir_types, op.op_name)
            builder.branch(succ_bb)
            if op.operands:
                pending_phis.append((succ_lbl, op.operands, cur_bb))
            return

        if op.op_name == "cf.cond_br":
            if op.results or len(op.successors) != 2 or len(op.operands) < 1:
                raise LtcError.create(
                    ErrorCode.PARSE_MLIR_SYNTAX,
                    "QIR_LOWER",
                    "cf.cond_br requires 2 successors, >= 1 operand, and 0 results",
                )
            cond = _lookup_val(val_map, op.operands[0], op.op_name)
            _expect_llvm_type(cond, _I1, op.op_name)

            seg_sizes = attrs.get("operand_segment_sizes")
            if seg_sizes is None:
                if len(op.operands) != 1:
                    raise LtcError.create(
                        ErrorCode.LTC_OP_ARITY_MISMATCH,
                        "QIR_LOWER",
                        "cf.cond_br with branch operands requires operand_segment_sizes",
                    )
                n_true = 0
                n_false = 0
            else:
                if (
                    not isinstance(seg_sizes, tuple)
                    or len(seg_sizes) != 3
                    or not all(isinstance(x, int) and not isinstance(x, bool) for x in seg_sizes)
                ):
                    raise LtcError.create(
                        ErrorCode.PARSE_MLIR_SYNTAX,
                        "QIR_LOWER",
                        f"Invalid operand_segment_sizes on cf.cond_br: {seg_sizes!r}",
                    )
                seg0_raw, n_true_raw, n_false_raw = seg_sizes
                if (
                    not isinstance(seg0_raw, int)
                    or isinstance(seg0_raw, bool)
                    or not isinstance(n_true_raw, int)
                    or isinstance(n_true_raw, bool)
                    or not isinstance(n_false_raw, int)
                    or isinstance(n_false_raw, bool)
                ):
                    raise LtcError.create(
                        ErrorCode.PARSE_MLIR_SYNTAX,
                        "QIR_LOWER",
                        f"Invalid operand_segment_sizes on cf.cond_br: {seg_sizes!r}",
                    )
                seg0 = seg0_raw
                n_true = n_true_raw
                n_false = n_false_raw
                if (
                    seg0 != 1
                    or n_true < 0
                    or n_false < 0
                    or (1 + n_true + n_false) != len(op.operands)
                ):
                    raise LtcError.create(
                        ErrorCode.LTC_OP_ARITY_MISMATCH,
                        "QIR_LOWER",
                        f"cf.cond_br operand_segment_sizes {seg_sizes!r} mismatches {len(op.operands)} operand(s)",
                    )

            true_lbl, false_lbl = op.successors
            true_bb = _lookup_bb(bb_map, true_lbl, op.op_name)
            false_bb = _lookup_bb(bb_map, false_lbl, op.op_name)
            true_args = op.operands[1 : 1 + n_true]
            false_args = op.operands[1 + n_true :]

            _validate_branch_args(
                true_args, block_by_label[true_lbl], val_map, mlir_types, f"{op.op_name}[true]"
            )
            _validate_branch_args(
                false_args, block_by_label[false_lbl], val_map, mlir_types, f"{op.op_name}[false]"
            )
            if true_lbl == false_lbl and true_args != false_args:
                raise LtcError.create(
                    ErrorCode.QIR_UNLOWERABLE_OP,
                    "QIR_LOWER",
                    (
                        f"cf.cond_br to identical destination {true_lbl!r} with differing "
                        f"branch args {true_args} != {false_args} is unsupported in QIR lowering"
                    ),
                )

            builder.cbranch(cond, true_bb, false_bb)
            if true_args:
                pending_phis.append((true_lbl, true_args, cur_bb))
            if false_args:
                pending_phis.append((false_lbl, false_args, cur_bb))
            return

        if op.op_name == "cf.switch":
            if op.results or len(op.operands) != 1 or not op.successors:
                raise LtcError.create(
                    ErrorCode.PARSE_MLIR_SYNTAX,
                    "QIR_LOWER",
                    "cf.switch requires 1 operand, >= 1 successor, and 0 results",
                )
            val = _lookup_val(val_map, op.operands[0], op.op_name)
            if not isinstance(val.type, ir.IntType):
                raise LtcError.create(
                    ErrorCode.LTC_OP_TYPE_MISMATCH,
                    "QIR_LOWER",
                    f"cf.switch selector {op.operands[0]} must be an integer, got {val.type}",
                )
            case_vals_raw = attrs.get("case_values")
            case_vals: list[int] = []
            if case_vals_raw is not None:
                if not isinstance(case_vals_raw, tuple):
                    raise LtcError.create(
                        ErrorCode.PARSE_MLIR_SYNTAX,
                        "QIR_LOWER",
                        f"Invalid case_values on cf.switch: {case_vals_raw!r}",
                    )
                for cv in case_vals_raw:
                    if not isinstance(cv, int) or isinstance(cv, bool):
                        raise LtcError.create(
                            ErrorCode.PARSE_MLIR_SYNTAX,
                            "QIR_LOWER",
                            f"Invalid integer case value {cv!r} on cf.switch",
                        )
                    case_vals.append(cv)
            if len(op.successors) != 1 + len(case_vals):
                raise LtcError.create(
                    ErrorCode.LTC_OP_ARITY_MISMATCH,
                    "QIR_LOWER",
                    (
                        f"cf.switch successor count ({len(op.successors)}) mismatches "
                        f"1 + len(case_values) ({1 + len(case_vals)})"
                    ),
                )
            if len(set(case_vals)) != len(case_vals):
                raise LtcError.create(
                    ErrorCode.LTC_CFG_MALFORMED,
                    "QIR_LOWER",
                    f"Duplicate case values in cf.switch: {case_vals!r}",
                )
            lo, hi = switch_case_bounds(val.type.width)
            for cv in case_vals:
                if cv < lo or cv > hi:
                    raise LtcError.create(
                        ErrorCode.LTC_CFG_MALFORMED,
                        "QIR_LOWER",
                        f"cf.switch case value {cv} outside i{val.type.width} range [{lo}, {hi}]",
                        expected=f"[{lo}, {hi}]",
                        actual=str(cv),
                    )
            default_lbl = op.successors[0]
            default_bb = _lookup_bb(bb_map, default_lbl, op.op_name)
            _validate_branch_args(
                (), block_by_label[default_lbl], val_map, mlir_types, f"{op.op_name}[default]"
            )
            sw = builder.switch(val, default_bb)
            for case_val, dest_lbl in zip(case_vals, op.successors[1:], strict=True):
                dest_bb = _lookup_bb(bb_map, dest_lbl, op.op_name)
                _validate_branch_args(
                    (), block_by_label[dest_lbl], val_map, mlir_types, f"{op.op_name}[{case_val}]"
                )
                const_case = ir.Constant(val.type, case_val)
                if const_case.constant != case_val:
                    raise LtcError.create(
                        ErrorCode.LTC_CFG_MALFORMED,
                        "QIR_LOWER",
                        f"cf.switch case value {case_val} does not fit i{val.type.width}",
                    )
                sw.add_case(const_case, dest_bb)
            return
    except (TypeError, ValueError, AssertionError) as exc:
        raise LtcError.create(
            ErrorCode.QIR_UNLOWERABLE_OP,
            "QIR_LOWER",
            f"llvmlite lowering rejected {op.op_name!r}: {exc}",
        ) from exc

    raise LtcError.create(
        ErrorCode.QIR_UNLOWERABLE_OP,
        "QIR_LOWER",
        unsupported_mlir_op_message(op.op_name),
    )


def _validate_function_cfg_for_qir(func: MlirFunc) -> None:
    diags: list[Diagnostic] = []
    if not func.body.blocks:
        diags.append(
            Diagnostic(
                code=ErrorCode.QIR_UNLOWERABLE_OP,
                invariant="QIR_LOWER",
                message=f"Function @{func.sym_name} has zero blocks and cannot lower to QIR",
                location=f"@{func.sym_name}",
            )
        )
    else:
        seen_labels: set[str] = set()
        for blk in func.body.blocks:
            if blk.label in seen_labels:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.QIR_UNLOWERABLE_OP,
                        invariant="QIR_LOWER",
                        message=f"Function @{func.sym_name} contains duplicate block label {blk.label!r}",
                        location=f"@{func.sym_name}:{blk.label}",
                    )
                )
            seen_labels.add(blk.label)
            if not blk.ops:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.QIR_UNLOWERABLE_OP,
                        invariant="QIR_LOWER",
                        message=f"Block {blk.label!r} in @{func.sym_name} is empty",
                        location=f"@{func.sym_name}:{blk.label}",
                    )
                )
                continue
            for idx, op in enumerate(blk.ops):
                if op.op_name not in ALLOWED_MLIR_OPS:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.QIR_UNLOWERABLE_OP,
                            invariant="QIR_LOWER",
                            message=unsupported_mlir_op_message(op.op_name),
                            location=f"@{func.sym_name}:{blk.label}[{idx}]",
                            actual=op.op_name,
                        )
                    )
                elif op.regions:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.QIR_UNLOWERABLE_OP,
                            invariant="QIR_LOWER",
                            message=region_carrying_op_message(op.op_name),
                            location=f"@{func.sym_name}:{blk.label}[{idx}]",
                            actual=op.op_name,
                        )
                    )
            for idx, op in enumerate(blk.ops[:-1]):
                if op.op_name in ALLOWED_CFG_TERMINATORS:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.QIR_UNLOWERABLE_OP,
                            invariant="QIR_LOWER",
                            message=f"Terminator {op.op_name!r} in {blk.label!r} appears before end of block",
                            location=f"@{func.sym_name}:{blk.label}[{idx}]",
                        )
                    )
            if blk.ops[-1].op_name not in ALLOWED_CFG_TERMINATORS:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.QIR_UNLOWERABLE_OP,
                        invariant="QIR_LOWER",
                        message=(
                            f"Block {blk.label!r} in @{func.sym_name} ends with non-terminator "
                            f"{blk.ops[-1].op_name!r}"
                        ),
                        location=f"@{func.sym_name}:{blk.label}",
                    )
                )

        entry_label = func.body.blocks[0].label
        for blk in func.body.blocks:
            for idx, op in enumerate(blk.ops):
                if entry_label in op.successors:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.QIR_UNLOWERABLE_OP,
                            invariant="QIR_LOWER",
                            message=(
                                f"Branch to entry block {entry_label!r} in @{func.sym_name} is "
                                "unsupported in QIR lowering (entry block may not have predecessors)"
                            ),
                            location=f"@{func.sym_name}:{blk.label}[{idx}]",
                            actual=entry_label,
                        )
                    )

    diags.extend(validate_function_ssa_and_dominance(func))
    if diags:
        raise LtcError(diags[0], extra_diagnostics=tuple(diags[1:]))


def _lowering_block_order(func: MlirFunc) -> list[MlirBlock]:
    """Order reachable blocks in CFG RPO so dominating definitions lower before uses."""
    blocks = func.body.blocks
    if not blocks:
        return []
    by_label = {blk.label: blk for blk in blocks}
    visited: set[str] = set()
    postorder: list[str] = []

    def visit(label: str) -> None:
        if label in visited:
            return
        blk = by_label.get(label)
        if blk is None:
            return
        visited.add(label)
        if blk.ops:
            for succ in reversed(blk.ops[-1].successors):
                visit(succ)
        postorder.append(label)

    visit(blocks[0].label)
    ordered = [by_label[label] for label in reversed(postorder)]
    ordered.extend(blk for blk in blocks if blk.label not in visited)
    return ordered


def _emit_function(llvm_mod: Any, decls: dict[str, Any], func: MlirFunc) -> None:
    _validate_function_cfg_for_qir(func)
    if len(func.result_types) > 1:
        raise LtcError.create(
            ErrorCode.QIR_PROHIBITED_TYPE,
            "QIR_LOWER",
            f"Function @{func.sym_name} returns {len(func.result_types)} values (max 1 allowed in QIR)",
        )
    ret_ty = _VOID if not func.result_types else _lower_type(func.result_types[0])
    param_tys = [_lower_type(ty) for _, ty in func.params]
    try:
        fn_ty = ir.FunctionType(ret_ty, param_tys)
        llvm_fn = ir.Function(llvm_mod, fn_ty, name=func.sym_name)
    except (TypeError, ValueError, AssertionError) as exc:
        raise LtcError.create(
            ErrorCode.QIR_UNLOWERABLE_OP,
            "QIR_LOWER",
            f"Failed to declare function @{func.sym_name}: {exc}",
        ) from exc

    val_map: dict[str, Any] = {}
    mlir_types = _collect_mlir_types(func)
    for (p_name, _), arg in zip(func.params, llvm_fn.args, strict=True):
        arg.name = p_name.lstrip("%")
        val_map[p_name] = arg

    # Pass 1: Allocate basic blocks and LLVM phi placeholders for non-entry block arguments.
    bb_map: dict[str, Any] = {}
    block_by_label: dict[str, MlirBlock] = {}
    phi_nodes: dict[str, list[tuple[Any, Any]]] = {}

    for idx, blk in enumerate(func.body.blocks):
        bb_name = "entry" if idx == 0 and blk.label == "^entry" else blk.label.lstrip("^")
        bb = llvm_fn.append_basic_block(name=bb_name)
        bb_map[blk.label] = bb
        block_by_label[blk.label] = blk

        if idx == 0:
            if blk.args:
                if len(blk.args) != len(func.params):
                    raise LtcError.create(
                        ErrorCode.LTC_OP_ARITY_MISMATCH,
                        "QIR_LOWER",
                        f"Entry block of @{func.sym_name} arg count mismatches function params",
                    )
                for (arg_name, arg_ty), (_, param_ty), llvm_arg in zip(
                    blk.args, func.params, llvm_fn.args, strict=True
                ):
                    if arg_ty != param_ty:
                        raise LtcError.create(
                            ErrorCode.LTC_OP_TYPE_MISMATCH,
                            "QIR_LOWER",
                            f"Entry block arg {arg_name} type {arg_ty} mismatches param type {param_ty}",
                        )
                    val_map[arg_name] = llvm_arg
        elif blk.args:
            phi_builder = ir.IRBuilder(bb)
            blk_phis: list[tuple[Any, Any]] = []
            for arg_name, arg_ty in blk.args:
                llvm_ty = _lower_type(arg_ty)
                try:
                    phi = phi_builder.phi(llvm_ty, name=arg_name.lstrip("%"))
                except (TypeError, ValueError, AssertionError) as exc:
                    raise LtcError.create(
                        ErrorCode.QIR_UNLOWERABLE_OP,
                        "QIR_LOWER",
                        f"Failed to create phi for {arg_name}: {exc}",
                    ) from exc
                val_map[arg_name] = phi
                blk_phis.append((phi, llvm_ty))
            phi_nodes[blk.label] = blk_phis

    # Pass 2: Lower instructions inside each block and record branch incoming values.
    pending_phis: list[tuple[str, tuple[str, ...], Any]] = []
    for blk in _lowering_block_order(func):
        cur_bb = bb_map[blk.label]
        builder = ir.IRBuilder(cur_bb)
        for op in blk.ops:
            _lower_op(
                llvm_mod,
                decls,
                builder,
                op,
                val_map,
                mlir_types,
                bb_map,
                block_by_label,
                cur_bb,
                ret_ty,
                pending_phis,
            )

    # Pass 3: Wire phi incoming edges from all branches.
    for target_lbl, arg_names, pred_bb in pending_phis:
        target_phis = phi_nodes.get(target_lbl, [])
        if len(target_phis) != len(arg_names):
            raise LtcError.create(
                ErrorCode.LTC_OP_ARITY_MISMATCH,
                "QIR_LOWER",
                f"Branch incoming args ({len(arg_names)}) mismatch phi count ({len(target_phis)}) at {target_lbl}",
            )
        for (phi_node, expected_ty), arg_name in zip(target_phis, arg_names, strict=True):
            llvm_val = _lookup_val(val_map, arg_name, f"phi incoming for {target_lbl}")
            _expect_llvm_type(llvm_val, expected_ty, f"phi incoming for {target_lbl}")
            try:
                phi_node.add_incoming(llvm_val, pred_bb)
            except (TypeError, ValueError, AssertionError) as exc:
                raise LtcError.create(
                    ErrorCode.QIR_UNLOWERABLE_OP,
                    "QIR_LOWER",
                    f"Failed to add phi incoming value {arg_name}: {exc}",
                ) from exc


def emit_qir_from_mlir(
    module: MlirModule,
    *,
    blank_witness_hash: bool = False,
) -> str:
    """Lower a verified ltc v1.0 MlirModule into textual QIR LLVM IR via llvmlite 0.50."""
    llvm_mod = ir.Module(name="")
    decls: dict[str, Any] = {}
    seen_func_names: set[str] = set()

    for func in sorted(module.functions, key=lambda f: f.sym_name.encode("utf-8")):
        if func.sym_name in seen_func_names:
            raise LtcError.create(
                ErrorCode.QIR_UNLOWERABLE_OP,
                "QIR_LOWER",
                f"Duplicate function symbol @{func.sym_name} in module",
            )
        seen_func_names.add(func.sym_name)
        _emit_function(llvm_mod, decls, func)

    _emit_module_metadata(llvm_mod, module, blank_witness_hash=blank_witness_hash)
    return str(llvm_mod)
