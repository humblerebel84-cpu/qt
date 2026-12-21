from __future__ import annotations

import math
from typing import TYPE_CHECKING

from qt_ltc.core.constants import (
    ALLOWED_CFG_TERMINATORS,
    ALLOWED_CLIFFORD_GATES,
    ALLOWED_MLIR_OPS,
    CFG_BRANCH_OPS,
    compute_t_expire_cyc,
    is_valid_ltc_type,
    llvm_type_kind,
    region_carrying_op_message,
    switch_case_bounds,
    unsupported_mlir_op_message,
)
from qt_ltc.core.errors import Diagnostic, ErrorCode, LtcError
from qt_ltc.core.model import (
    AttrValue,
    DefectEnvelope,
    FactorySlotType,
    LqubitType,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    ProfileFingerprint,
    SeamBatchType,
    TemplateEntry,
)
from qt_ltc.core.ssa_checks import validate_function_ssa_and_dominance

if TYPE_CHECKING:
    from qt_ltc.qir.model import QirModuleBundle

_VALID_FAULT_CLASSES = frozenset({"ancilla", "coupler", "data"})
_STRUCTURAL_SUPPRESSION_CODES = frozenset(
    {
        ErrorCode.LTC_CFG_MALFORMED,
        ErrorCode.LTC_UNDEFINED_BLOCK,
        ErrorCode.LTC_DUPLICATE_SSA,
        ErrorCode.LTC_UNDEFINED_SSA,
    }
)
_INT_BIT_WIDTHS: dict[str, int] = {"i1": 1, "i8": 8, "i16": 16, "i32": 32, "i64": 64}
_V5_TOL = 1e-12
_V6_TOL = 1e-15


def _iter_region_ops(region: MlirRegion) -> list[MlirOp]:
    out: list[MlirOp] = []
    for blk in region.blocks:
        for op in blk.ops:
            out.append(op)
            for sub in op.regions:
                out.extend(_iter_region_ops(sub))
    return out


def _op_latency_or_zero(op: MlirOp) -> int:
    lat = _get_int_attr(_attr_map(op), "latency_cyc")
    return 0 if lat is None else lat


def _first_ltc_positions(
    blk: MlirBlock,
    by_label: dict[str, MlirBlock],
    reachable: set[str],
    visiting: set[str] | None = None,
) -> list[tuple[str, int]]:
    seen = set() if visiting is None else set(visiting)
    stack = [blk.label]
    found: list[tuple[str, int]] = []
    found_set: set[tuple[str, int]] = set()
    while stack:
        label = stack.pop()
        if label in seen or label not in reachable:
            continue
        seen.add(label)
        current = by_label.get(label)
        if current is None:
            continue
        found_idx: int | None = None
        for idx, op in enumerate(current.ops):
            if op.op_name.startswith("ltc."):
                found_idx = idx
                break
        if found_idx is not None:
            pos = (label, found_idx)
            if pos not in found_set:
                found_set.add(pos)
                found.append(pos)
            continue
        if current.ops and current.ops[-1].successors:
            for succ_lbl in reversed(current.ops[-1].successors):
                if succ_lbl not in seen:
                    stack.append(succ_lbl)
    return found


def _next_ltc_positions(
    blk: MlirBlock,
    idx: int,
    by_label: dict[str, MlirBlock],
    reachable: set[str],
) -> list[tuple[str, int]]:
    for next_idx in range(idx + 1, len(blk.ops)):
        if blk.ops[next_idx].op_name.startswith("ltc."):
            return [(blk.label, next_idx)]
    if blk.ops and blk.ops[-1].successors:
        out: list[tuple[str, int]] = []
        seen_pos: set[tuple[str, int]] = set()
        for succ_lbl in blk.ops[-1].successors:
            succ_blk = by_label.get(succ_lbl)
            if succ_blk is not None:
                for pos in _first_ltc_positions(succ_blk, by_label, reachable, {blk.label}):
                    if pos not in seen_pos:
                        seen_pos.add(pos)
                        out.append(pos)
        return out
    return []


def _ltc_postorder_positions(
    entry_positions: list[tuple[str, int]],
    by_label: dict[str, MlirBlock],
    reachable: set[str],
) -> list[tuple[str, int]]:
    """Iterative post-order traversal of reachable ltc op positions (cycle-safe)."""
    order: list[tuple[str, int]] = []
    active: set[tuple[str, int]] = set()
    visited: set[tuple[str, int]] = set()
    for start in entry_positions:
        if start in visited:
            continue
        stack: list[tuple[tuple[str, int], bool]] = [(start, False)]
        while stack:
            pos, expanded = stack.pop()
            if pos in visited:
                continue
            if expanded:
                active.discard(pos)
                visited.add(pos)
                order.append(pos)
                continue
            if pos in active:
                continue
            active.add(pos)
            stack.append((pos, True))
            blk = by_label.get(pos[0])
            if blk is None:
                continue
            for nxt in _next_ltc_positions(blk, pos[1], by_label, reachable):
                if nxt not in visited:
                    stack.append((nxt, False))
    return order


def compute_function_t_prog_cyc(func: MlirFunc) -> int:
    """Return longest reachable-path ltc.* latency in physical QEC cycles for one function."""
    blocks = func.body.blocks
    if not blocks:
        return 0
    reachable = _reachable_block_labels(func)
    by_label = {blk.label: blk for blk in blocks}
    entry_positions = _first_ltc_positions(blocks[0], by_label, reachable)
    if not entry_positions:
        return 0
    order = _ltc_postorder_positions(entry_positions, by_label, reachable)
    memo: dict[tuple[str, int], int] = {}
    for pos in order:
        blk = by_label[pos[0]]
        nexts = _next_ltc_positions(blk, pos[1], by_label, reachable)
        downstream = max((memo[nxt] for nxt in nexts if nxt in memo), default=0)
        memo[pos] = _op_latency_or_zero(blk.ops[pos[1]]) + downstream
    return max((memo[pos] for pos in entry_positions), default=0)


def compute_t_prog_cyc(funcs: tuple[MlirFunc, ...]) -> int:
    """Return total reachable longest-path program latency across functions."""
    return sum(compute_function_t_prog_cyc(func) for func in funcs)


def _is_barrier_op(op: MlirOp, barrier_set: frozenset[str]) -> bool:
    branch_class = _attr_map(op).get("branch_class")
    if branch_class == "hard_barrier":
        return True
    if isinstance(branch_class, str) and branch_class in barrier_set:
        return True
    return op.op_name in barrier_set


def _function_h_max_cyc(func: MlirFunc, barriers: frozenset[str]) -> int:
    blocks = func.body.blocks
    if not blocks:
        return 0
    reachable_blocks = _reachable_block_labels(func)
    by_label = {blk.label: blk for blk in blocks}
    entry_positions = _first_ltc_positions(blocks[0], by_label, reachable_blocks)
    if not entry_positions:
        return 0
    order = _ltc_postorder_positions(entry_positions, by_label, reachable_blocks)
    memo: dict[tuple[str, int], int] = {}
    for pos in order:
        blk = by_label[pos[0]]
        op = blk.ops[pos[1]]
        lat = _op_latency_or_zero(op)
        if _is_barrier_op(op, barriers):
            memo[pos] = lat
        else:
            nexts = _next_ltc_positions(blk, pos[1], by_label, reachable_blocks)
            downstream = max((memo[nxt] for nxt in nexts if nxt in memo), default=0)
            memo[pos] = lat + downstream
    return max(memo.values(), default=0)


def compute_h_max_cyc(funcs: tuple[MlirFunc, ...], barrier_set: tuple[str, ...]) -> int:
    """Return maximum reachable-path barrier horizon in cycles.

    Unreachable blocks and mutually exclusive branches are handled by longest-path
    DP over the CFG. A hard barrier terminates the current horizon after its own
    latency (matching ``compute_t_prog_cyc`` for barrier-free programs).
    """
    barriers = frozenset(barrier_set)
    return max((_function_h_max_cyc(func, barriers) for func in funcs), default=0)


def _collect_func_types(func: MlirFunc) -> dict[str, LtcType]:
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


def _attr_map(op: MlirOp) -> dict[str, AttrValue]:
    return dict(op.attrs)


def _get_int_attr(attrs: dict[str, AttrValue], key: str) -> int | None:
    val = attrs.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    return None


def _get_float_attr(attrs: dict[str, AttrValue], key: str) -> float | None:
    val = attrs.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        try:
            fval = float(val)
        except (OverflowError, ValueError):
            return None
        return fval if math.isfinite(fval) else None
    return None


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        fval = float(value)
    except (OverflowError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def compute_op_hazard(op: MlirOp, r_cyc_resid: float) -> float:
    """Compute exact ``latency_cyc * r_cyc_resid + error_cost`` with strict validation."""
    r_val = _finite_float(r_cyc_resid)
    if r_val is None or r_val < 0.0:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            f"r_cyc_resid must be finite and >= 0, got {r_cyc_resid!r}",
            expected="finite >= 0",
            actual=repr(r_cyc_resid),
        )
    attrs = _attr_map(op)
    lat_raw = attrs.get("latency_cyc")
    lat_val = _finite_float(lat_raw)
    if (
        isinstance(lat_raw, bool)
        or not isinstance(lat_raw, int)
        or lat_val is None
        or lat_val < 0.0
    ):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            (
                f"Operation {op.op_name!r} missing or invalid non-negative finite integer "
                "attribute 'latency_cyc'"
            ),
            expected="finite integer >= 0",
            actual=repr(lat_raw),
        )
    err_raw = attrs.get("error_cost")
    err_val = _finite_float(err_raw)
    if err_val is None or err_val < 0.0:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            (
                f"Operation {op.op_name!r} missing or invalid non-negative finite float "
                "attribute 'error_cost'"
            ),
            expected="finite float >= 0",
            actual=repr(err_raw),
        )
    hazard = lat_val * r_val + err_val
    if not math.isfinite(hazard):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "QIR_LOWER",
            f"Operation {op.op_name!r} produced non-finite op_hazard",
            expected="finite op_hazard",
            actual=repr(hazard),
        )
    return hazard


def compute_spec_cap_cyc(d_buf_cyc: int, h_max_cyc: int) -> int:
    """Return the V4 speculation cap ``min(d_buf_cyc, h_max_cyc)``."""
    return min(d_buf_cyc, h_max_cyc)


def compute_eps_wc(
    program_eps_suffix_entry: float,
    *,
    eps_max: float,
    eps_fault_events: float = 0.0,
    eps_tail_overflow: float = 0.0,
) -> tuple[float, float]:
    """Return ``(eps_wc, eps_slack)`` consistent with V5 conservation."""
    eps_wc = program_eps_suffix_entry + eps_fault_events + eps_tail_overflow
    return eps_wc, eps_max - eps_wc


def extract_merge_scalars(
    funcs: tuple[MlirFunc, ...],
    admitted_d: int,
) -> tuple[int, int, int]:
    """Extract ``(k_merges, required_pool, max_merge_end_cyc)`` matching V9 accumulation."""
    k_merges = 0
    required_pool = 0
    max_merge_end_cyc = 0
    for func in funcs:
        env = _collect_func_types(func)
        elapsed_cyc = 0
        for op in _iter_region_ops(func.body):
            attrs = _attr_map(op)
            lat = _get_int_attr(attrs, "latency_cyc") or 0
            if op.op_name == "ltc.remote_seam_merge":
                k_merges += 1
                seam_d = _get_int_attr(attrs, "seam_d") or admitted_d
                batch_ty = env.get(op.operands[2]) if len(op.operands) >= 3 else None
                if isinstance(batch_ty, SeamBatchType) and batch_ty.mode == "refill":
                    required_pool += 2 * seam_d - 1
                else:
                    required_pool += seam_d * (2 * seam_d - 1)
                explicit_start = _get_int_attr(attrs, "start_cyc") or _get_int_attr(
                    attrs, "last_merge_cyc"
                )
                merge_start = (
                    max(elapsed_cyc, explicit_start) if explicit_start is not None else elapsed_cyc
                )
                max_merge_end_cyc = max(max_merge_end_cyc, merge_start + seam_d)
            elapsed_cyc += lat
    return k_merges, required_pool, max_merge_end_cyc


def _append_required_attr_diag(
    func_sym: str,
    op_name: str,
    key: str,
    kind: str,
    actual: AttrValue | None,
    diags: list[Diagnostic],
) -> None:
    diags.append(
        Diagnostic(
            code=ErrorCode.PARSE_MLIR_SYNTAX,
            invariant="QIR_LOWER",
            message=f"Operation {op_name!r} missing required {kind} attribute {key!r}",
            location=f"@{func_sym}",
            expected=kind,
            actual=repr(actual),
        )
    )


def _check_ltc_op_attrs(
    func_sym: str,
    op: MlirOp,
    diags: list[Diagnostic],
    *,
    require_eps_suffix: bool = True,
) -> None:
    """Validate ltc.* attributes required for direct QIR lowering (emitter parity)."""
    attrs = _attr_map(op)
    op_name = op.op_name

    branch_class = attrs.get("branch_class")
    if not isinstance(branch_class, str):
        _append_required_attr_diag(func_sym, op_name, "branch_class", "string", branch_class, diags)

    latency = attrs.get("latency_cyc")
    if not (isinstance(latency, int) and not isinstance(latency, bool)) or latency < 0:
        _append_required_attr_diag(
            func_sym,
            op_name,
            "latency_cyc",
            "non-negative integer",
            latency,
            diags,
        )
    component_id = attrs.get("component_id")
    if not (isinstance(component_id, int) and not isinstance(component_id, bool)):
        _append_required_attr_diag(
            func_sym,
            op_name,
            "component_id",
            "integer",
            component_id,
            diags,
        )

    float_keys = ("error_cost", "eps_suffix") if require_eps_suffix else ("error_cost",)
    for key in float_keys:
        val = attrs.get(key)
        if (
            not (isinstance(val, (int, float)) and not isinstance(val, bool))
            or _finite_float(val) is None
            or (key == "error_cost" and val < 0.0)
        ):
            expected = "non-negative finite float" if key == "error_cost" else "finite float"
            _append_required_attr_diag(func_sym, op_name, key, expected, val, diags)

    if op_name == "ltc.code_convert":
        for key in ("src_d", "dst_d"):
            val = attrs.get(key)
            if not (isinstance(val, int) and not isinstance(val, bool)):
                _append_required_attr_diag(func_sym, op_name, key, "integer", val, diags)
    elif op_name == "ltc.remote_seam_merge":
        val = attrs.get("seam_d")
        if not (isinstance(val, int) and not isinstance(val, bool)):
            _append_required_attr_diag(func_sym, op_name, "seam_d", "integer", val, diags)

    if branch_class == "clifford_sinkable":
        val = attrs.get("max_sink_cyc")
        if not (isinstance(val, int) and not isinstance(val, bool)):
            _append_required_attr_diag(func_sym, op_name, "max_sink_cyc", "integer", val, diags)


def _validate_branch_args_static(
    func_sym: str,
    ctx: str,
    arg_names: tuple[str, ...],
    succ_blk: MlirBlock,
    env: dict[str, LtcType],
    diags: list[Diagnostic],
) -> None:
    """Mirror emitter branch argument arity/type validation using exact MLIR types."""
    if len(arg_names) != len(succ_blk.args):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                invariant="TYPING",
                message=(
                    f"Branch {ctx} to {succ_blk.label} supplies {len(arg_names)} argument(s), "
                    f"expected {len(succ_blk.args)}"
                ),
                location=f"@{func_sym}",
                expected=str(len(succ_blk.args)),
                actual=str(len(arg_names)),
            )
        )
        return

    for arg_name, (_, expected_ty) in zip(arg_names, succ_blk.args, strict=True):
        if arg_name not in env:
            continue
        actual_ty = env[arg_name]
        if actual_ty != expected_ty:
            actual_kind = (
                llvm_type_kind(actual_ty) if is_valid_ltc_type(actual_ty) else repr(actual_ty)
            )
            expected_kind = (
                llvm_type_kind(expected_ty) if is_valid_ltc_type(expected_ty) else repr(expected_ty)
            )
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"Branch {ctx} to {succ_blk.label} argument {arg_name} type "
                        f"{actual_ty} mismatches target arg type {expected_ty} "
                        f"(lowered LLVM kind {actual_kind} != {expected_kind})"
                    ),
                    location=f"@{func_sym}",
                    expected=str(expected_ty),
                    actual=str(actual_ty),
                )
            )


def _check_cf_br_op(
    func_sym: str,
    op: MlirOp,
    env: dict[str, LtcType],
    block_by_label: dict[str, MlirBlock],
    diags: list[Diagnostic],
) -> None:
    if op.results or len(op.successors) != 1:
        diags.append(
            Diagnostic(
                code=ErrorCode.PARSE_MLIR_SYNTAX,
                invariant="QIR_LOWER",
                message="cf.br requires exactly 1 successor and 0 results",
                location=f"@{func_sym}",
            )
        )
        return
    succ_blk = block_by_label.get(op.successors[0])
    if succ_blk is None:
        return
    _validate_branch_args_static(func_sym, op.op_name, op.operands, succ_blk, env, diags)


def _check_cf_cond_br_op(
    func_sym: str,
    op: MlirOp,
    env: dict[str, LtcType],
    block_by_label: dict[str, MlirBlock],
    diags: list[Diagnostic],
) -> None:
    if op.results or len(op.successors) != 2 or len(op.operands) < 1:
        diags.append(
            Diagnostic(
                code=ErrorCode.PARSE_MLIR_SYNTAX,
                invariant="QIR_LOWER",
                message="cf.cond_br requires 2 successors, >= 1 operand, and 0 results",
                location=f"@{func_sym}",
            )
        )
        return

    cond_name = op.operands[0]
    if cond_name in env:
        cond_ty = env[cond_name]
        cond_valid = is_valid_ltc_type(cond_ty)
        cond_kind = llvm_type_kind(cond_ty) if cond_valid else repr(cond_ty)
        if cond_valid and cond_kind != "i1":
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                    invariant="TYPING",
                    message=f"cf.cond_br condition {cond_name} must have type i1, got {cond_ty}",
                    location=f"@{func_sym}",
                    expected="i1",
                    actual=str(cond_ty),
                )
            )

    attrs = _attr_map(op)
    seg_sizes = attrs.get("operand_segment_sizes")
    n_true: int
    n_false: int
    if seg_sizes is None:
        if len(op.operands) != 1:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                    invariant="TYPING",
                    message="cf.cond_br with branch operands requires operand_segment_sizes",
                    location=f"@{func_sym}",
                    expected="1",
                    actual=str(len(op.operands)),
                )
            )
            return
        n_true = 0
        n_false = 0
    else:
        if not isinstance(seg_sizes, tuple) or len(seg_sizes) != 3:
            diags.append(
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message=f"Invalid operand_segment_sizes on cf.cond_br: {seg_sizes!r}",
                    location=f"@{func_sym}",
                )
            )
            return
        seg0_raw, n_true_raw, n_false_raw = seg_sizes
        if (
            not isinstance(seg0_raw, int)
            or isinstance(seg0_raw, bool)
            or not isinstance(n_true_raw, int)
            or isinstance(n_true_raw, bool)
            or not isinstance(n_false_raw, int)
            or isinstance(n_false_raw, bool)
        ):
            diags.append(
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message=f"Invalid operand_segment_sizes on cf.cond_br: {seg_sizes!r}",
                    location=f"@{func_sym}",
                )
            )
            return
        seg0 = seg0_raw
        n_true = n_true_raw
        n_false = n_false_raw
        if seg0 != 1 or n_true < 0 or n_false < 0 or (1 + n_true + n_false) != len(op.operands):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"cf.cond_br operand_segment_sizes {seg_sizes!r} mismatches "
                        f"{len(op.operands)} operand(s)"
                    ),
                    location=f"@{func_sym}",
                )
            )
            return

    true_lbl, false_lbl = op.successors
    true_blk = block_by_label.get(true_lbl)
    false_blk = block_by_label.get(false_lbl)
    if true_blk is None or false_blk is None:
        return

    true_args = op.operands[1 : 1 + n_true]
    false_args = op.operands[1 + n_true :]
    _validate_branch_args_static(func_sym, f"{op.op_name}[true]", true_args, true_blk, env, diags)
    _validate_branch_args_static(
        func_sym, f"{op.op_name}[false]", false_args, false_blk, env, diags
    )
    if true_lbl == false_lbl and true_args != false_args:
        diags.append(
            Diagnostic(
                code=ErrorCode.QIR_UNLOWERABLE_OP,
                invariant="QIR_LOWER",
                message=(
                    f"cf.cond_br to identical destination {true_lbl!r} with differing branch "
                    f"args {true_args} != {false_args} is unsupported in QIR lowering"
                ),
                location=f"@{func_sym}",
                expected=str(true_args),
                actual=str(false_args),
            )
        )


def _check_function_lowerability(
    func: MlirFunc,
    env: dict[str, LtcType],
    diags: list[Diagnostic],
) -> None:
    """Close verifier-vs-emitter lowerability gaps for functions and branch ops."""
    if len(func.result_types) > 1:
        diags.append(
            Diagnostic(
                code=ErrorCode.QIR_PROHIBITED_TYPE,
                invariant="QIR_LOWER",
                message=(
                    f"Function @{func.sym_name} returns {len(func.result_types)} values "
                    "(max 1 allowed in QIR)"
                ),
                location=f"@{func.sym_name}",
                expected="<= 1",
                actual=str(len(func.result_types)),
            )
        )

    if not func.body.blocks:
        return

    entry_blk = func.body.blocks[0]
    if entry_blk.args:
        if len(entry_blk.args) != len(func.params):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"Entry block of @{func.sym_name} arg count ({len(entry_blk.args)}) "
                        f"mismatches function param count ({len(func.params)})"
                    ),
                    location=f"@{func.sym_name}:{entry_blk.label}",
                    expected=str(len(func.params)),
                    actual=str(len(entry_blk.args)),
                )
            )
        else:
            for (arg_name, arg_ty), (_, param_ty) in zip(entry_blk.args, func.params, strict=True):
                if arg_ty != param_ty:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                            invariant="TYPING",
                            message=(
                                f"Entry block arg {arg_name} type {arg_ty} mismatches "
                                f"function param type {param_ty}"
                            ),
                            location=f"@{func.sym_name}:{entry_blk.label}",
                            expected=str(param_ty),
                            actual=str(arg_ty),
                        )
                    )

    block_by_label = {blk.label: blk for blk in func.body.blocks}
    entry_label = entry_blk.label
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
            if op.op_name == "cf.br":
                _check_cf_br_op(func.sym_name, op, env, block_by_label, diags)
            elif op.op_name == "cf.cond_br":
                _check_cf_cond_br_op(func.sym_name, op, env, block_by_label, diags)
            elif op.op_name == "cf.switch":
                _check_cf_switch_op(func.sym_name, op, env, block_by_label, diags)


def validate_resid_template(
    entries: tuple[TemplateEntry, ...],
    envelope: DefectEnvelope,
    profile: ProfileFingerprint,
    resid_tmpl_id: int,
) -> tuple[float | None, tuple[Diagnostic, ...]]:
    """Validate residual template binding and return its conservative p_cyc_resid value.

    Uses max(p_cyc) across any matching template_lut entries when duplicate IDs are present.
    """
    diags: list[Diagnostic] = []
    matching = [entry for entry in entries if entry.id == resid_tmpl_id]
    if not matching:
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_UNKNOWN_RESID_TMPL,
                invariant="V2",
                message=f"ltc.resid_tmpl_id={resid_tmpl_id} does not exist in template_lut",
                location="module.ltc.resid_tmpl_id",
                expected="valid id in template_lut",
                actual=str(resid_tmpl_id),
            )
        )
        return None, tuple(diags)

    if envelope.k_resid == 0:
        if resid_tmpl_id != 0 or any(e.d_eff != profile.d or e.kind != "clean" for e in matching):
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_RESID_TMPL,
                    invariant="V2",
                    message=(
                        "When k_resid == 0, ltc.resid_tmpl_id must be 0 pointing to clean "
                        f"template with d_eff == {profile.d}"
                    ),
                    location="module.ltc.resid_tmpl_id",
                    expected=f"id=0, kind='clean', d_eff={profile.d}",
                    actual=str(resid_tmpl_id),
                )
            )
    elif resid_tmpl_id == 0 or any(e.d_eff >= profile.d or e.kind == "clean" for e in matching):
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_INVALID_RESID_TMPL,
                invariant="V2",
                message=(
                    "When k_resid > 0, ltc.resid_tmpl_id must be non-zero pointing to degraded "
                    f"template with d_eff < {profile.d} and kind != 'clean'"
                ),
                location="module.ltc.resid_tmpl_id",
                expected=f"id!=0, kind!='clean', d_eff<{profile.d}",
                actual=str(resid_tmpl_id),
            )
        )

    matching_p_cycs = [_finite_float(e.p_cyc) for e in matching]
    if any(p_cyc is None or p_cyc <= 0.0 or p_cyc > 1.0 for p_cyc in matching_p_cycs):
        return None, tuple(diags)

    return max(p_cyc for p_cyc in matching_p_cycs if p_cyc is not None), tuple(diags)


def resolve_r_cyc_resid(module: MlirModule) -> tuple[float | None, tuple[Diagnostic, ...]]:
    """Validate ltc.active_patches / ltc.resid_tmpl_id and compute non-circular r_cyc_resid."""
    diags: list[Diagnostic] = []
    if module.active_patches <= 0:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_INVALID_ACTIVE_PATCHES,
                invariant="V1",
                message="ltc.active_patches must be a positive integer",
                location="module.ltc.active_patches",
                expected=">= 1",
                actual=str(module.active_patches),
            )
        )

    p_cyc_resid, resid_diags = validate_resid_template(
        module.template_lut,
        module.envelope,
        module.profile,
        module.resid_tmpl_id,
    )
    diags.extend(resid_diags)
    if module.active_patches <= 0 or p_cyc_resid is None:
        return None, tuple(diags)

    rate = _finite_float(module.active_patches)
    scaled = None if rate is None else _finite_float(rate * p_cyc_resid)
    if scaled is None:
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_INVALID_P_CYC,
                invariant="V2",
                message="Derived r_cyc_resid is non-finite",
                location="template_lut.resid_tmpl_id.p_cyc",
                expected="finite",
                actual=str(module.active_patches),
            )
        )
        return None, tuple(diags)
    return scaled, tuple(diags)


def compute_r_cyc_resid_rate(module: MlirModule) -> float | None:
    """Return valid non-circular residual cycle hazard rate, or None if invalid."""
    rate, diags = resolve_r_cyc_resid(module)
    if diags:
        return None
    return rate


def _check_v1(
    module: MlirModule,
    qir_bundle: QirModuleBundle | None,
    diags: list[Diagnostic],
) -> None:
    if module.admitted.profile_hash != module.profile.profile_hash:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_PROFILE_HASH_MISMATCH,
                invariant="V1",
                message="admitted.profile_hash does not match profile.profile_hash",
                expected=module.profile.profile_hash,
                actual=module.admitted.profile_hash,
            )
        )
    if module.admitted.admitted_d != module.profile.d:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_DISTANCE_MISMATCH,
                invariant="V1",
                message="admitted.admitted_d does not match profile.d",
                expected=str(module.profile.d),
                actual=str(module.admitted.admitted_d),
            )
        )
    if module.envelope.k_resid < 0 or module.envelope.k_resid > module.envelope.k_max:
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_INVALID_K_RESID,
                invariant="V1",
                message="envelope.k_resid must satisfy 0 <= k_resid <= k_max",
                expected=f"0 <= k_resid <= {module.envelope.k_max}",
                actual=str(module.envelope.k_resid),
            )
        )
    if len(module.envelope.classes) == 0 or any(
        c not in _VALID_FAULT_CLASSES for c in module.envelope.classes
    ):
        diags.append(
            Diagnostic(
                code=ErrorCode.V1_EMPTY_FAULT_CLASSES,
                invariant="V1",
                message="envelope.classes must be a non-empty subset of {ancilla, coupler, data}",
                actual=str(module.envelope.classes),
            )
        )

    if qir_bundle is not None:
        if qir_bundle.admitted_tuple[0] != qir_bundle.profile_tuple[0]:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V1_PROFILE_HASH_MISMATCH,
                    invariant="V1",
                    message="QIR !qir.ltc.admitted[0] does not match !qir.ltc.profile[0]",
                    expected=str(qir_bundle.profile_tuple[0]),
                    actual=str(qir_bundle.admitted_tuple[0]),
                )
            )
        if qir_bundle.admitted_tuple[1] != qir_bundle.profile_tuple[1]:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V1_DISTANCE_MISMATCH,
                    invariant="V1",
                    message="QIR !qir.ltc.admitted[1] does not match !qir.ltc.profile[1]",
                    expected=str(qir_bundle.profile_tuple[1]),
                    actual=str(qir_bundle.admitted_tuple[1]),
                )
            )


def validate_template_lut(
    entries: tuple[TemplateEntry, ...],
    profile: ProfileFingerprint,
) -> tuple[Diagnostic, ...]:
    """Validate V2 template LUT coverage, domains, and clean-baseline floors."""
    diags: list[Diagnostic] = []
    if not profile.t_dec_table:
        diags.append(
            Diagnostic(
                code=ErrorCode.V2_DEFF_BELOW_FLOOR,
                invariant="V2",
                message="profile.t_dec_table must not be empty",
            )
        )
        return tuple(diags)

    min_table_d = min(row.d_clean for row in profile.t_dec_table)
    d_floor = max(3, min_table_d)

    seen_ids: set[int] = set()
    reported_dup_ids: set[int] = set()
    for tmpl in entries:
        if tmpl.id in seen_ids and tmpl.id not in reported_dup_ids:
            reported_dup_ids.add(tmpl.id)
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_DUPLICATE_TEMPLATE_ID,
                    invariant="V2",
                    message=f"Duplicate template_lut id={tmpl.id}",
                    location=f"template_lut[{tmpl.id}]",
                    actual=str(tmpl.id),
                )
            )
        seen_ids.add(tmpl.id)
        w_cut_value: object = tmpl.w_cut
        if isinstance(w_cut_value, bool) or not isinstance(w_cut_value, int) or w_cut_value <= 0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_WCUT,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has non-positive w_cut",
                    location=f"template_lut[{tmpl.id}]",
                    expected="> 0",
                    actual=str(w_cut_value),
                )
            )
        p_cyc = _finite_float(tmpl.p_cyc)
        if p_cyc is None or p_cyc <= 0.0 or p_cyc > 1.0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_P_CYC,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has invalid p_cyc (must satisfy 0.0 < p_cyc <= 1.0)",
                    location=f"template_lut[{tmpl.id}].p_cyc",
                    expected="0.0 < p_cyc <= 1.0",
                    actual=str(tmpl.p_cyc),
                )
            )
        d_eps_drop = _finite_float(tmpl.d_eps_drop)
        if d_eps_drop is None or d_eps_drop < 0.0 or d_eps_drop > 1.0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_INVALID_D_EPS_DROP,
                    invariant="V2",
                    message=(
                        f"Template id={tmpl.id} ({tmpl.kind}) has invalid d_eps_drop "
                        "(must satisfy 0.0 <= d_eps_drop <= 1.0)"
                    ),
                    location=f"template_lut[{tmpl.id}].d_eps_drop",
                    expected="0.0 <= d_eps_drop <= 1.0",
                    actual=str(tmpl.d_eps_drop),
                )
            )
        if tmpl.t_dec_ns < 0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_TDEC_BELOW_BASELINE,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has negative t_dec_ns",
                    location=f"template_lut[{tmpl.id}]",
                    expected=">= 0",
                    actual=str(tmpl.t_dec_ns),
                )
            )
        if tmpl.d_eff < d_floor:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_DEFF_BELOW_FLOOR,
                    invariant="V2",
                    message=f"Template id={tmpl.id} ({tmpl.kind}) has d_eff below floor {d_floor}",
                    location=f"template_lut[{tmpl.id}]",
                    expected=f">= {d_floor}",
                    actual=str(tmpl.d_eff),
                )
            )
            continue

        floor_rows = [r for r in profile.t_dec_table if r.d_clean <= tmpl.d_eff]
        baseline_row = max(floor_rows, key=lambda r: r.d_clean)
        if tmpl.t_dec_ns >= 0 and tmpl.t_dec_ns < baseline_row.t_dec_ns:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V2_TDEC_BELOW_BASELINE,
                    invariant="V2",
                    message=(
                        f"Template id={tmpl.id} ({tmpl.kind}) t_dec_ns is below clean baseline "
                        f"at d={baseline_row.d_clean}"
                    ),
                    location=f"template_lut[{tmpl.id}]",
                    expected=f">= {baseline_row.t_dec_ns}",
                    actual=str(tmpl.t_dec_ns),
                )
            )
    return tuple(diags)


def _check_v2(module: MlirModule, diags: list[Diagnostic]) -> None:
    diags.extend(validate_template_lut(module.template_lut, module.profile))


def _is_nonneg_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 0


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val > 0


def compute_required_d_buf_cyc(
    profile: ProfileFingerprint,
    template_lut: tuple[TemplateEntry, ...],
) -> int:
    """Compute V3 required buffer depth ``max ceil((t_io + t_dec0 + t_dec) / tau_se)``."""
    if not template_lut:
        raise LtcError.create(
            ErrorCode.V3_DBUF_UNDERPROVISIONED,
            "V3",
            "template_lut must not be empty when computing required D_buf_cyc",
            location="template_lut",
            expected="non-empty tuple",
            actual="empty",
        )
    if not _is_pos_int(profile.tau_se_ns):
        raise LtcError.create(
            ErrorCode.V3_DBUF_UNDERPROVISIONED,
            "V3",
            "profile.tau_se_ns must be a positive integer",
            location="profile.tau_se_ns",
            expected="> 0",
            actual=repr(profile.tau_se_ns),
        )
    if not _is_nonneg_int(profile.t_io_ns):
        raise LtcError.create(
            ErrorCode.V3_DBUF_UNDERPROVISIONED,
            "V3",
            "profile.t_io_ns must be a non-negative integer",
            location="profile.t_io_ns",
            expected=">= 0",
            actual=repr(profile.t_io_ns),
        )
    if not _is_nonneg_int(profile.t_dec0_ns):
        raise LtcError.create(
            ErrorCode.V3_DBUF_UNDERPROVISIONED,
            "V3",
            "profile.t_dec0_ns must be a non-negative integer",
            location="profile.t_dec0_ns",
            expected=">= 0",
            actual=repr(profile.t_dec0_ns),
        )
    for idx, tmpl in enumerate(template_lut):
        if not _is_nonneg_int(tmpl.t_dec_ns):
            raise LtcError.create(
                ErrorCode.V3_DBUF_UNDERPROVISIONED,
                "V3",
                f"template_lut[{idx}].t_dec_ns must be a non-negative integer",
                location=f"template_lut[{idx}].t_dec_ns",
                expected=">= 0",
                actual=repr(tmpl.t_dec_ns),
            )
    return max(
        (profile.t_io_ns + profile.t_dec0_ns + tmpl.t_dec_ns + profile.tau_se_ns - 1)
        // profile.tau_se_ns
        for tmpl in template_lut
    )


def _check_v3(module: MlirModule, diags: list[Diagnostic]) -> None:
    p = module.profile
    tau_se_valid = (
        isinstance(p.tau_se_ns, int)
        and not isinstance(p.tau_se_ns, bool)
        and _finite_float(p.tau_se_ns) is not None
        and p.tau_se_ns > 0
    )
    if not tau_se_valid or not module.template_lut:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
                invariant="V3",
                message="Invalid tau_se_ns or empty template_lut for D_buf_cyc calculation",
            )
        )
        return

    # Exact integer ceiling avoids floating-point division drift: ceil(num / den)
    try:
        required_d_buf = compute_required_d_buf_cyc(p, module.template_lut)
    except LtcError as exc:
        diags.extend(exc.diagnostics)
        return
    if module.admitted.D_buf_cyc < required_d_buf:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_UNDERPROVISIONED,
                invariant="V3",
                message="admitted.D_buf_cyc underprovisions worst-case template decode latency",
                expected=f">= {required_d_buf}",
                actual=str(module.admitted.D_buf_cyc),
            )
        )
    if module.admitted.D_buf_cyc > p.D_hw_max_cyc:
        diags.append(
            Diagnostic(
                code=ErrorCode.V3_DBUF_EXCEEDS_HW_MAX,
                invariant="V3",
                message="admitted.D_buf_cyc exceeds profile.D_hw_max_cyc",
                expected=f"<= {p.D_hw_max_cyc}",
                actual=str(module.admitted.D_buf_cyc),
            )
        )


def _check_v4(module: MlirModule, diags: list[Diagnostic]) -> None:
    expected_cap = compute_spec_cap_cyc(module.admitted.D_buf_cyc, module.admitted.H_max_cyc)
    if module.admitted.spec_cap_cyc != expected_cap:
        diags.append(
            Diagnostic(
                code=ErrorCode.V4_SPECCAP_MISMATCH,
                invariant="V4",
                message="admitted.spec_cap_cyc must equal min(D_buf_cyc, H_max_cyc)",
                expected=str(expected_cap),
                actual=str(module.admitted.spec_cap_cyc),
            )
        )

    computed_h_max = compute_h_max_cyc(module.functions, module.profile.barrier_set)
    effective_cap = min(module.admitted.spec_cap_cyc, computed_h_max)
    for func in module.functions:
        for op in _iter_region_ops(func.body):
            if op.op_name == "ltc.cond_clifford":
                max_sink = _get_int_attr(_attr_map(op), "max_sink_cyc")
                if max_sink is not None and max_sink > effective_cap:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.V4_SINK_EXCEEDS_SPECCAP,
                            invariant="V4",
                            message="ltc.cond_clifford max_sink_cyc exceeds admitted.spec_cap_cyc",
                            location=f"@{func.sym_name}",
                            expected=f"<= {effective_cap}",
                            actual=str(max_sink),
                        )
                    )


def _check_v5(module: MlirModule, diags: list[Diagnostic]) -> None:
    eps_wc = module.admitted.eps_wc
    eps_slack = module.admitted.eps_slack
    eps_max = module.budget.eps_max
    finite_wc = _finite_float(eps_wc)
    finite_slack = _finite_float(eps_slack)
    finite_max = _finite_float(eps_max)
    if finite_wc is None or finite_slack is None or finite_max is None:
        diags.append(
            Diagnostic(
                code=ErrorCode.V5_BUDGET_NOT_CONSERVED,
                invariant="V5",
                message=(
                    "Budget fields admitted.eps_wc, admitted.eps_slack, and "
                    "budget.eps_max must be finite"
                ),
                expected="finite floats",
                actual=f"eps_wc={eps_wc!r}, eps_slack={eps_slack!r}, eps_max={eps_max!r}",
            )
        )
    else:
        computed_wc, _ = compute_eps_wc(finite_wc, eps_max=finite_max)
        total = computed_wc + finite_slack
        if abs(total - finite_max) > _V5_TOL:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V5_BUDGET_NOT_CONSERVED,
                    invariant="V5",
                    message="abs((eps_wc + eps_slack) - eps_max) exceeds 1e-12",
                    expected=f"{finite_max:.16g}",
                    actual=f"{total:.16g}",
                )
            )
    if finite_slack is not None and finite_slack < 0.0:
        diags.append(
            Diagnostic(
                code=ErrorCode.V5_NEGATIVE_SLACK,
                invariant="V5",
                message="admitted.eps_slack must be non-negative",
                expected=">= 0.0",
                actual=f"{finite_slack:.16g}",
            )
        )


def _matches_type_kind(ty: LtcType | None, expected: str) -> bool:
    if ty is None:
        return False
    if expected == "lqubit":
        return isinstance(ty, LqubitType)
    if expected == "factory_slot":
        return isinstance(ty, FactorySlotType)
    if expected == "seam_batch":
        return isinstance(ty, SeamBatchType)
    return ty == expected


def _check_op_sig(
    func_sym: str,
    op: MlirOp,
    env: dict[str, LtcType],
    expected_operands: tuple[str, ...],
    expected_results: tuple[str, ...],
    diags: list[Diagnostic],
) -> None:
    if len(op.operands) != len(expected_operands) or len(op.results) != len(expected_results):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                invariant="TYPING",
                message=(
                    f"{op.op_name} expected {len(expected_operands)} operand(s) and "
                    f"{len(expected_results)} result(s), got {len(op.operands)} and {len(op.results)}"
                ),
                location=f"@{func_sym}",
                expected=f"({len(expected_operands)}) -> ({len(expected_results)})",
                actual=f"({len(op.operands)}) -> ({len(op.results)})",
            )
        )
        return

    for idx, (operand_name, exp_kind) in enumerate(
        zip(op.operands, expected_operands, strict=True)
    ):
        if operand_name not in env:
            continue
        actual_ty = env[operand_name]
        if not _matches_type_kind(actual_ty, exp_kind):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"{op.op_name} operand {idx} ({operand_name}) expected {exp_kind}, "
                        f"got {actual_ty}"
                    ),
                    location=f"@{func_sym}",
                    expected=exp_kind,
                    actual=str(actual_ty),
                )
            )

    for idx, ((res_name, res_ty), exp_kind) in enumerate(
        zip(op.results, expected_results, strict=True)
    ):
        if not _matches_type_kind(res_ty, exp_kind):
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                    invariant="TYPING",
                    message=(
                        f"{op.op_name} result {idx} ({res_name}) expected {exp_kind}, got {res_ty}"
                    ),
                    location=f"@{func_sym}",
                    expected=exp_kind,
                    actual=str(res_ty),
                )
            )


def _check_cf_switch_op(
    func_sym: str,
    op: MlirOp,
    env: dict[str, LtcType],
    block_by_label: dict[str, MlirBlock],
    diags: list[Diagnostic],
) -> None:
    if op.results or len(op.operands) != 1 or not op.successors:
        diags.append(
            Diagnostic(
                code=ErrorCode.PARSE_MLIR_SYNTAX,
                invariant="QIR_LOWER",
                message=(
                    f"cf.switch in @{func_sym} requires 1 operand, >= 1 successor, and 0 results"
                ),
                location=f"@{func_sym}",
            )
        )
        return

    if op.operands[0] not in env:
        return
    sel_ty = env[op.operands[0]]
    if not isinstance(sel_ty, str) or sel_ty not in ("i1", "i32", "i64"):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                invariant="TYPING",
                message=(
                    f"cf.switch selector {op.operands[0]} must have lowerable integer type "
                    f"(i1, i32, i64), got {sel_ty!r}"
                ),
                location=f"@{func_sym}",
                expected="i1, i32, or i64",
                actual=str(sel_ty),
            )
        )
        return

    attrs = _attr_map(op)
    case_vals_raw = attrs.get("case_values")
    case_vals: list[int] = []
    if case_vals_raw is not None:
        if not isinstance(case_vals_raw, tuple):
            diags.append(
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="QIR_LOWER",
                    message=f"cf.switch case_values must be tuple of integers, got {case_vals_raw!r}",
                    location=f"@{func_sym}",
                )
            )
            return
        for cv in case_vals_raw:
            if not isinstance(cv, int) or isinstance(cv, bool):
                diags.append(
                    Diagnostic(
                        code=ErrorCode.PARSE_MLIR_SYNTAX,
                        invariant="QIR_LOWER",
                        message=f"cf.switch case value {cv!r} must be an integer",
                        location=f"@{func_sym}",
                    )
                )
                return
            case_vals.append(cv)

    if len(op.successors) != 1 + len(case_vals):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                invariant="TYPING",
                message=(
                    f"cf.switch successor count ({len(op.successors)}) mismatches "
                    f"1 + len(case_values) ({1 + len(case_vals)})"
                ),
                location=f"@{func_sym}",
                expected=str(1 + len(case_vals)),
                actual=str(len(op.successors)),
            )
        )
        return

    if len(set(case_vals)) != len(case_vals):
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=f"Duplicate case values in cf.switch: {case_vals!r}",
                location=f"@{func_sym}",
            )
        )

    lo, hi = switch_case_bounds(_INT_BIT_WIDTHS[sel_ty])
    for cv in case_vals:
        if cv < lo or cv > hi:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"cf.switch case value {cv} outside {sel_ty} range [{lo}, {hi}]",
                    location=f"@{func_sym}",
                    expected=f"[{lo}, {hi}]",
                    actual=str(cv),
                )
            )

    dest_ctxs: list[tuple[str, str]] = [(op.successors[0], "cf.switch[default]")]
    for case_val, dest_lbl in zip(case_vals, op.successors[1:], strict=True):
        dest_ctxs.append((dest_lbl, f"cf.switch[{case_val}]"))
    checked_labels: set[str] = set()
    for dest_lbl, ctx in dest_ctxs:
        if dest_lbl in checked_labels:
            continue
        checked_labels.add(dest_lbl)
        succ_blk = block_by_label.get(dest_lbl)
        if succ_blk is None:
            continue
        _validate_branch_args_static(func_sym, ctx, (), succ_blk, env, diags)


def _check_op_allowlist(module: MlirModule, diags: list[Diagnostic]) -> None:
    """Enforce the closed regionless MLIR op allowlist over function bodies."""
    for func in module.functions:
        for blk in func.body.blocks:
            for idx, op in enumerate(blk.ops):
                loc = f"@{func.sym_name}:{blk.label}[{idx}]"
                if op.op_name not in ALLOWED_MLIR_OPS:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.QIR_UNLOWERABLE_OP,
                            invariant="CFG",
                            message=unsupported_mlir_op_message(op.op_name),
                            location=loc,
                            actual=op.op_name,
                        )
                    )
                elif op.regions:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.QIR_UNLOWERABLE_OP,
                            invariant="CFG",
                            message=region_carrying_op_message(op.op_name),
                            location=loc,
                            actual=op.op_name,
                        )
                    )


def validate_op_allowlist(module: MlirModule) -> tuple[Diagnostic, ...]:
    """Return structured allowlist diagnostics for a module (shared verifier/Pass 3)."""
    diags: list[Diagnostic] = []
    _check_op_allowlist(module, diags)
    return tuple(diags)


def validate_hazard_preconditions(module: MlirModule) -> tuple[Diagnostic, ...]:
    """Validate V1/V2 plus structure/typing/SSA/gates/V7/V8 without eps_suffix."""
    diags: list[Diagnostic] = []
    _check_v1(module, None, diags)
    _check_v2(module, diags)
    _, resid_diags = validate_resid_template(
        module.template_lut,
        module.envelope,
        module.profile,
        module.resid_tmpl_id,
    )
    diags.extend(resid_diags)
    _check_op_allowlist(module, diags)
    _check_cfg_well_formedness(module, diags)
    _check_op_typing(module, diags, require_eps_suffix=False)
    _check_v7(module, diags)
    _check_v8(module, diags)
    return tuple(diags)


def _check_region_ops_typing(
    func_sym: str,
    func_result_types: tuple[LtcType, ...],
    region: MlirRegion,
    env: dict[str, LtcType],
    specs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]],
    diags: list[Diagnostic],
    *,
    require_eps_suffix: bool = True,
) -> None:
    for blk in region.blocks:
        for op in blk.ops:
            if op.op_name not in ALLOWED_MLIR_OPS:
                continue
            spec = specs.get(op.op_name)
            if spec is not None:
                _check_ltc_op_attrs(
                    func_sym,
                    op,
                    diags,
                    require_eps_suffix=require_eps_suffix,
                )
                _check_op_sig(func_sym, op, env, spec[0], spec[1], diags)
                if op.op_name == "ltc.cond_clifford":
                    gate = _attr_map(op).get("gate")
                    if not isinstance(gate, str) or gate not in ALLOWED_CLIFFORD_GATES:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_INVALID_GATE,
                                invariant="TYPING",
                                message=f"ltc.cond_clifford gate {gate!r} is not in allowed Clifford set",
                                location=f"@{func_sym}",
                                expected=str(sorted(ALLOWED_CLIFFORD_GATES)),
                                actual=str(gate),
                            )
                        )
            elif op.op_name == "func.return":
                if len(op.results) != 0 or len(op.operands) != len(func_result_types):
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.LTC_OP_ARITY_MISMATCH,
                            invariant="TYPING",
                            message=(
                                f"func.return in @{func_sym} expected "
                                f"{len(func_result_types)} operand(s), got {len(op.operands)}"
                            ),
                            location=f"@{func_sym}",
                            expected=str(len(func_result_types)),
                            actual=str(len(op.operands)),
                        )
                    )
                    continue
                for idx, (operand_name, exp_ty) in enumerate(
                    zip(op.operands, func_result_types, strict=True)
                ):
                    if operand_name not in env:
                        continue
                    actual_ty = env[operand_name]
                    if actual_ty != exp_ty:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                                invariant="TYPING",
                                message=(
                                    f"func.return operand {idx} ({operand_name}) type {actual_ty} "
                                    f"does not match function result type {exp_ty}"
                                ),
                                location=f"@{func_sym}",
                                expected=str(exp_ty),
                                actual=str(actual_ty),
                            )
                        )


def _check_function_type_validity(func: MlirFunc, diags: list[Diagnostic]) -> None:
    """Reject unsupported AST MLIR types fail-closed before any lowering/kind mapping."""
    func_loc = f"@{func.sym_name}"

    def _append_unsupported(context: str, ty: object, location: str) -> None:
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_OP_TYPE_MISMATCH,
                invariant="TYPING",
                message=f"{context} has unsupported LTC type {ty!r}",
                location=location,
                expected="lqubit, factory_slot, seam_batch, i1, i32, i64, or f64",
                actual=repr(ty),
            )
        )

    for param_name, param_ty in func.params:
        if not is_valid_ltc_type(param_ty):
            _append_unsupported(f"Function parameter {param_name}", param_ty, func_loc)
    for result_idx, result_ty in enumerate(func.result_types):
        if not is_valid_ltc_type(result_ty):
            _append_unsupported(f"Function result {result_idx}", result_ty, func_loc)

    def walk_region(region: MlirRegion) -> None:
        for blk in region.blocks:
            blk_loc = f"@{func.sym_name}:{blk.label}"
            for arg_name, arg_ty in blk.args:
                if not is_valid_ltc_type(arg_ty):
                    _append_unsupported(f"Block argument {arg_name}", arg_ty, blk_loc)
            for op_idx, op in enumerate(blk.ops):
                op_loc = f"@{func.sym_name}:{blk.label}[{op_idx}]"
                for res_name, res_ty in op.results:
                    if not is_valid_ltc_type(res_ty):
                        _append_unsupported(
                            f"Operation {op.op_name!r} result {res_name}", res_ty, op_loc
                        )
                for sub in op.regions:
                    walk_region(sub)

    walk_region(func.body)


def _check_op_typing(
    module: MlirModule,
    diags: list[Diagnostic],
    *,
    require_eps_suffix: bool = True,
) -> None:
    specs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
        "ltc.code_convert": (("lqubit",), ("lqubit",)),
        "ltc.patch_rotate": (("lqubit",), ("lqubit",)),
        "ltc.remote_seam_merge": (("lqubit", "lqubit", "seam_batch"), ("lqubit",)),
        "ltc.t_inject": (("lqubit", "factory_slot"), ("lqubit", "i1")),
        "ltc.cond_clifford": (("lqubit", "i1"), ("lqubit",)),
    }
    seen_func_names: set[str] = set()
    for func in module.functions:
        if func.sym_name in seen_func_names:
            diags.append(
                Diagnostic(
                    code=ErrorCode.QIR_UNLOWERABLE_OP,
                    invariant="QIR_LOWER",
                    message=f"Duplicate function symbol @{func.sym_name} in module",
                    location=f"@{func.sym_name}",
                    actual=func.sym_name,
                )
            )
        seen_func_names.add(func.sym_name)
        _check_function_type_validity(func, diags)
        diags.extend(validate_function_ssa_and_dominance(func))
        env = _collect_func_types(func)
        _check_region_ops_typing(
            func.sym_name,
            func.result_types,
            func.body,
            env,
            specs,
            diags,
            require_eps_suffix=require_eps_suffix,
        )
        _check_function_lowerability(func, env, diags)


def _check_region_cfg(
    region: MlirRegion,
    func_sym: str,
    context: str,
    diags: list[Diagnostic],
) -> None:
    if not region.blocks:
        diags.append(
            Diagnostic(
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                message=f"Region {context} in @{func_sym} must contain at least one block",
                location=f"@{func_sym}:{context}",
                expected=">= 1 block",
                actual="0",
            )
        )
        return

    seen_labels: set[str] = set()
    for blk in region.blocks:
        if blk.label in seen_labels:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"Duplicate block label {blk.label!r} in @{func_sym}:{context}",
                    location=f"@{func_sym}:{blk.label}",
                )
            )
        seen_labels.add(blk.label)

    block_labels = seen_labels
    for blk in region.blocks:
        if not blk.ops:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=f"Block {blk.label!r} in @{func_sym}:{context} is empty",
                    location=f"@{func_sym}:{blk.label}",
                    expected=">= 1 op",
                    actual="0",
                )
            )
            continue

        for idx, op in enumerate(blk.ops[:-1]):
            if op.op_name in ALLOWED_CFG_TERMINATORS:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                        message=(
                            f"Terminator op {op.op_name!r} at index {idx} in {blk.label!r} "
                            "must appear only at end of block"
                        ),
                        location=f"@{func_sym}:{blk.label}[{idx}]",
                    )
                )

        tail_op = blk.ops[-1]
        if tail_op.op_name not in ALLOWED_CFG_TERMINATORS:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    message=(
                        f"Block {blk.label!r} in @{func_sym}:{context} must end with one of "
                        f"{sorted(ALLOWED_CFG_TERMINATORS)}, got {tail_op.op_name!r}"
                    ),
                    location=f"@{func_sym}:{blk.label}",
                    expected=str(sorted(ALLOWED_CFG_TERMINATORS)),
                    actual=tail_op.op_name,
                )
            )

        for idx, op in enumerate(blk.ops):
            if op.op_name in CFG_BRANCH_OPS or op.successors:
                for succ in op.successors:
                    if succ not in block_labels:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_UNDEFINED_BLOCK,
                                invariant="CFG",
                                message=(
                                    f"Successor label {succ!r} on {op.op_name!r} does not exist "
                                    f"in @{func_sym}:{context}"
                                ),
                                location=f"@{func_sym}:{blk.label}[{idx}]",
                                actual=succ,
                            )
                        )


def _check_cfg_well_formedness(module: MlirModule, diags: list[Diagnostic]) -> None:
    for func in module.functions:
        _check_region_cfg(func.body, func.sym_name, "entry", diags)


def validate_cfg_well_formedness(module: MlirModule) -> tuple[Diagnostic, ...]:
    """Return structured CFG diagnostics for all blocks (including unreachable ones)."""
    diags: list[Diagnostic] = []
    _check_cfg_well_formedness(module, diags)
    return tuple(diags)


def _first_block_ltc_suffixes(blk: MlirBlock) -> list[float] | None:
    for op in blk.ops:
        if op.op_name.startswith("ltc."):
            s_val = _get_float_attr(_attr_map(op), "eps_suffix")
            return [s_val] if s_val is not None else []
    return None


def compute_block_entry_suffixes(
    blk: MlirBlock,
    by_label: dict[str, MlirBlock],
    exit_suffixes: list[float] | tuple[float, ...] = (0.0,),
    visiting: set[str] | None = None,
    memo: dict[tuple[str, tuple[float, ...]], list[float]] | None = None,
) -> list[float]:
    """Return downstream suffix candidates at block entry using existing eps_suffix attrs."""
    exit_list = [float(value) for value in exit_suffixes]
    exit_key = tuple(exit_list)
    blocked = set() if visiting is None else set(visiting)
    can_use_memo = not blocked and memo is not None

    direct = _first_block_ltc_suffixes(blk)
    if direct is not None:
        if can_use_memo and memo is not None:
            memo[(blk.label, exit_key)] = direct
        return list(direct)
    if can_use_memo and memo is not None:
        cached = memo.get((blk.label, exit_key))
        if cached is not None:
            return list(cached)
    if blk.label in blocked:
        return []

    local_results: dict[str, list[float]] = {}
    saw_cycle: dict[str, bool] = {blk.label: False}
    on_stack: set[str] = {blk.label}
    stack: list[tuple[str, int]] = [(blk.label, 0)]

    while stack:
        label, idx = stack[-1]
        cur_blk = by_label.get(label)
        succs = cur_blk.ops[-1].successors if (cur_blk is not None and cur_blk.ops) else ()
        if idx < len(succs):
            stack[-1] = (label, idx + 1)
            succ_lbl = succs[idx]
            if succ_lbl in local_results:
                if saw_cycle.get(succ_lbl, False):
                    saw_cycle[label] = True
                continue
            if succ_lbl in on_stack or succ_lbl in blocked:
                saw_cycle[label] = True
                continue
            if can_use_memo and memo is not None and (succ_lbl, exit_key) in memo:
                continue
            succ_blk = by_label.get(succ_lbl)
            if succ_blk is None:
                continue
            succ_direct = _first_block_ltc_suffixes(succ_blk)
            if succ_direct is not None:
                local_results[succ_lbl] = succ_direct
                saw_cycle[succ_lbl] = False
                if can_use_memo and memo is not None:
                    memo[(succ_lbl, exit_key)] = succ_direct
                continue
            on_stack.add(succ_lbl)
            saw_cycle[succ_lbl] = False
            stack.append((succ_lbl, 0))
        else:
            stack.pop()
            on_stack.discard(label)
            if succs:
                out_vals: list[float] = []
                for succ_lbl in succs:
                    if succ_lbl in local_results:
                        out_vals.extend(local_results[succ_lbl])
                    elif can_use_memo and memo is not None and (succ_lbl, exit_key) in memo:
                        out_vals.extend(memo[(succ_lbl, exit_key)])
                res = list(dict.fromkeys(out_vals))
            else:
                res = list(exit_list)
            local_results[label] = res
            if can_use_memo and memo is not None and not saw_cycle.get(label, False):
                memo[(label, exit_key)] = res

    return list(local_results.get(blk.label, []))


def _reachable_region_labels(region: MlirRegion) -> set[str]:
    blocks = region.blocks
    if not blocks:
        return set()
    by_label = {blk.label: blk for blk in blocks}
    reachable: set[str] = set()
    stack = [blocks[0].label]
    while stack:
        label = stack.pop()
        if label in reachable:
            continue
        reachable.add(label)
        blk = by_label.get(label)
        if blk is None or not blk.ops:
            continue
        for succ in blk.ops[-1].successors:
            if succ not in reachable:
                stack.append(succ)
    return reachable


def _reachable_block_labels(func: MlirFunc) -> set[str]:
    return _reachable_region_labels(func.body)


def compute_function_suffixes(
    func: MlirFunc,
    r_cyc_resid: float,
    *,
    exit_suffixes: tuple[float, ...] = (0.0,),
) -> dict[tuple[str, str, int], float]:
    """Synthesize exact backward-DAG ``eps_suffix`` values for every ltc.* op.

    Keys are ``(func.sym_name, block.label, op_index)``. Branch/switch joins use
    the maximum downstream suffix (matching V6's all-successor monotonicity
    requirement). Reachable cycles fail closed with ``ADMIT_UNBOUNDED_CFG_CYCLE``.
    """
    blocks = func.body.blocks
    by_label = {blk.label: blk for blk in blocks}
    reachable = _reachable_block_labels(func)
    exit_value = max(exit_suffixes) if exit_suffixes else 0.0
    suffixes: dict[tuple[str, str, int], float] = {}
    memo: dict[str, float] = {}
    visiting: set[str] = set()

    for root_blk in blocks:
        if root_blk.label in memo:
            continue
        visiting.add(root_blk.label)
        stack: list[tuple[str, int]] = [(root_blk.label, 0)]
        while stack:
            label, succ_idx = stack[-1]
            blk = by_label[label]
            succs = blk.ops[-1].successors if blk.ops else ()
            if succ_idx < len(succs):
                stack[-1] = (label, succ_idx + 1)
                succ_lbl = succs[succ_idx]
                if succ_lbl not in by_label or succ_lbl in memo:
                    continue
                if succ_lbl in visiting:
                    if succ_lbl in reachable:
                        raise LtcError.create(
                            ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE,
                            "CFG",
                            f"Reachable CFG cycle detected in @{func.sym_name}:{succ_lbl}",
                            location=f"@{func.sym_name}:{succ_lbl}",
                        )
                    continue
                visiting.add(succ_lbl)
                stack.append((succ_lbl, 0))
            else:
                stack.pop()
                succ_values = [memo.get(s, 0.0) for s in succs if s in by_label]
                downstream = max(succ_values) if succ_values else exit_value
                for idx in range(len(blk.ops) - 1, -1, -1):
                    op = blk.ops[idx]
                    if op.op_name.startswith("ltc."):
                        hazard = compute_op_hazard(op, r_cyc_resid)
                        suffix = hazard + downstream
                        if not math.isfinite(suffix):
                            raise LtcError.create(
                                ErrorCode.PARSE_MLIR_SYNTAX,
                                "QIR_LOWER",
                                f"Non-finite eps_suffix synthesized for {op.op_name!r}",
                                expected="finite eps_suffix",
                                actual=repr(suffix),
                            )
                        suffixes[(func.sym_name, blk.label, idx)] = suffix
                        downstream = suffix
                visiting.remove(label)
                memo[label] = downstream
    return suffixes


def compute_function_entry_suffix(
    func: MlirFunc,
    suffixes: dict[tuple[str, str, int], float],
    *,
    exit_suffix: float = 0.0,
) -> float:
    """Compute entry suffix from a synthesized suffix map, propagating through empty blocks."""
    blocks = func.body.blocks
    if not blocks:
        return exit_suffix
    by_label = {blk.label: blk for blk in blocks}
    reachable = _reachable_block_labels(func)
    memo: dict[str, float] = {}
    visiting: set[str] = {blocks[0].label}
    stack: list[tuple[str, int]] = [(blocks[0].label, 0)]

    while stack:
        label, succ_idx = stack[-1]
        blk = by_label[label]
        first_suffix: float | None = None
        for idx, op in enumerate(blk.ops):
            if op.op_name.startswith("ltc."):
                first_suffix = suffixes[(func.sym_name, blk.label, idx)]
                break
        if first_suffix is not None:
            stack.pop()
            visiting.discard(label)
            memo[label] = first_suffix
            continue

        succs = blk.ops[-1].successors if blk.ops else ()
        if succ_idx < len(succs):
            stack[-1] = (label, succ_idx + 1)
            succ_lbl = succs[succ_idx]
            if succ_lbl not in by_label or succ_lbl in memo:
                continue
            if succ_lbl in visiting:
                if succ_lbl in reachable:
                    raise LtcError.create(
                        ErrorCode.ADMIT_UNBOUNDED_CFG_CYCLE,
                        "CFG",
                        f"Reachable CFG cycle detected in @{func.sym_name}:{succ_lbl}",
                        location=f"@{func.sym_name}:{succ_lbl}",
                    )
                continue
            visiting.add(succ_lbl)
            stack.append((succ_lbl, 0))
        else:
            stack.pop()
            succ_vals = [memo.get(s, exit_suffix) for s in succs if s in by_label]
            value = max(succ_vals) if succ_vals else exit_suffix
            visiting.discard(label)
            memo[label] = value

    return memo[blocks[0].label]


def _check_region_v6(
    region: MlirRegion,
    func_sym: str,
    r_cyc_resid: float | None,
    exit_suffixes: list[float],
    diags: list[Diagnostic],
) -> None:
    by_label: dict[str, MlirBlock] = {blk.label: blk for blk in region.blocks}
    reachable = _reachable_region_labels(region)
    memo: dict[tuple[str, tuple[float, ...]], list[float]] = {}
    for blk in region.blocks:
        if blk.label not in reachable:
            continue
        if blk.ops and blk.ops[-1].successors:
            downstream: list[float] = []
            for succ_lbl in blk.ops[-1].successors:
                succ_blk = by_label.get(succ_lbl)
                if succ_blk is not None:
                    downstream.extend(
                        compute_block_entry_suffixes(succ_blk, by_label, exit_suffixes, set(), memo)
                    )
        else:
            downstream = list(exit_suffixes)

        for idx in range(len(blk.ops) - 1, -1, -1):
            op = blk.ops[idx]
            if op.op_name.startswith("ltc."):
                attrs = _attr_map(op)
                lat = _get_int_attr(attrs, "latency_cyc")
                err_cost = _get_float_attr(attrs, "error_cost")
                suffix_u = _get_float_attr(attrs, "eps_suffix")

                if suffix_u is None:
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.V6_SCHEDULE_UNVERIFIED,
                            invariant="V6",
                            message=f"Operation {op.op_name} is missing eps_suffix",
                            location=f"@{func_sym}:{blk.label}[{idx}]",
                        )
                    )
                    continue

                if r_cyc_resid is not None and lat is not None and err_cost is not None:
                    finite_lat = _finite_float(lat)
                    if finite_lat is None:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.V6_SUFFIX_NON_MONOTONE,
                                invariant="V6",
                                message=(
                                    f"latency_cyc on {op.op_name} cannot be represented as a "
                                    "finite hazard"
                                ),
                                location=f"@{func_sym}:{blk.label}[{idx}]",
                                expected="finite op_hazard <= eps_suffix",
                                actual=f"latency_cyc={lat!r}",
                            )
                        )
                    else:
                        try:
                            op_hazard = compute_op_hazard(op, r_cyc_resid)
                        except LtcError as exc:
                            diag = exc.diagnostic
                            diags.append(
                                Diagnostic(
                                    code=diag.code,
                                    invariant=diag.invariant,
                                    message=diag.message,
                                    location=f"@{func_sym}:{blk.label}[{idx}]",
                                    expected=diag.expected,
                                    actual=diag.actual,
                                )
                            )
                            op_hazard = None
                        if op_hazard is not None:
                            if not math.isfinite(op_hazard):
                                diags.append(
                                    Diagnostic(
                                        code=ErrorCode.V6_SUFFIX_NON_MONOTONE,
                                        invariant="V6",
                                        message=(
                                            f"op_hazard on {op.op_name} is non-finite and cannot "
                                            "satisfy eps_suffix monotonicity"
                                        ),
                                        location=f"@{func_sym}:{blk.label}[{idx}]",
                                        expected="finite op_hazard <= eps_suffix",
                                        actual=f"op_hazard={op_hazard!r}",
                                    )
                                )
                            else:
                                for suffix_v in downstream:
                                    required = op_hazard + suffix_v
                                    if suffix_u < required - _V6_TOL:
                                        diags.append(
                                            Diagnostic(
                                                code=ErrorCode.V6_SUFFIX_NON_MONOTONE,
                                                invariant="V6",
                                                message=(
                                                    f"eps_suffix on {op.op_name} violates backward "
                                                    "monotonicity "
                                                    "(eps_suffix[u] < op_hazard(u) + eps_suffix[v])"
                                                ),
                                                location=f"@{func_sym}:{blk.label}[{idx}]",
                                                expected=f">= {required:.16g}",
                                                actual=f"{suffix_u:.16g}",
                                            )
                                        )
                downstream = [suffix_u]


def _check_v6(
    module: MlirModule,
    r_cyc_resid: float | None,
    diags: list[Diagnostic],
    *,
    skip_cfg_walk: bool = False,
) -> None:
    if not module.schedule_verified:
        diags.append(
            Diagnostic(
                code=ErrorCode.V6_SCHEDULE_UNVERIFIED,
                invariant="V6",
                message="Module attribute ltc.schedule_verified must be true",
                expected="true",
                actual="false",
            )
        )

    if skip_cfg_walk:
        return

    for func in module.functions:
        _check_region_v6(func.body, func.sym_name, r_cyc_resid, [0.0], diags)


def _check_v7(module: MlirModule, diags: list[Diagnostic]) -> None:
    for func in module.functions:
        env = _collect_func_types(func)
        for op in _iter_region_ops(func.body):
            if op.op_name != "ltc.remote_seam_merge":
                continue
            if len(op.operands) < 3:
                continue

            ty_a = env.get(op.operands[0])
            ty_b = env.get(op.operands[1])
            ty_batch = env.get(op.operands[2])

            if (
                not isinstance(ty_a, LqubitType)
                or not isinstance(ty_b, LqubitType)
                or ty_a.family != ty_b.family
                or ty_a.d != ty_b.d
                or ty_a.orient != ty_b.orient
            ):
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V7_PATCH_TYPE_MISMATCH,
                        invariant="V7",
                        message="ltc.remote_seam_merge patch operands must share (family, d, orient)",
                        location=f"@{func.sym_name}",
                        expected=str(ty_a),
                        actual=str(ty_b),
                    )
                )

            seam_d = _get_int_attr(_attr_map(op), "seam_d")
            if not isinstance(ty_batch, SeamBatchType) or seam_d is None:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V7_SEAM_BATCH_TOO_SMALL,
                        invariant="V7",
                        message="ltc.remote_seam_merge requires a !ltc.seam_batch operand and seam_d",
                        location=f"@{func.sym_name}",
                    )
                )
                continue

            min_pairs = (
                seam_d * (2 * seam_d - 1) if ty_batch.mode == "full_batch" else (2 * seam_d - 1)
            )
            if ty_batch.batch_size < min_pairs or ty_batch.d_s != seam_d:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V7_SEAM_BATCH_TOO_SMALL,
                        invariant="V7",
                        message=(
                            f"Seam batch size {ty_batch.batch_size} is below minimum {min_pairs} "
                            f"for mode={ty_batch.mode!r}, seam_d={seam_d}"
                        ),
                        location=f"@{func.sym_name}",
                        expected=f">= {min_pairs}",
                        actual=str(ty_batch.batch_size),
                    )
                )


def _check_v8(module: MlirModule, diags: list[Diagnostic]) -> None:
    for func in module.functions:
        env = _collect_func_types(func)
        linear_slots = {
            name for name, ty in env.items() if isinstance(ty, (FactorySlotType, SeamBatchType))
        }
        use_counts: dict[str, int] = {name: 0 for name in linear_slots}
        for op in _iter_region_ops(func.body):
            for operand in op.operands:
                if operand in use_counts:
                    use_counts[operand] += 1

        for slot_name, count in sorted(use_counts.items()):
            if count > 1:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V8_SLOT_LINEARITY_VIOLATION,
                        invariant="V8",
                        message=f"Linear slot {slot_name} has use-count {count} (must be <= 1)",
                        location=f"@{func.sym_name}",
                        expected="<= 1",
                        actual=str(count),
                    )
                )


def _check_v9(
    module: MlirModule,
    r_cyc_resid: float | None,
    diags: list[Diagnostic],
    *,
    witness_k_merges: int | None = None,
    skip_cfg_hazard: bool = False,
) -> None:
    stall = module.stall_model

    k_merges_from_ir, required_pool, max_merge_end_cyc = extract_merge_scalars(
        module.functions, module.admitted.admitted_d
    )

    if witness_k_merges is not None and k_merges_from_ir > witness_k_merges:
        diags.append(
            Diagnostic(
                code=ErrorCode.V10C_FIELD_DRIFT,
                invariant="V10c",
                message=(
                    f"IR contains {k_merges_from_ir} ltc.remote_seam_merge op(s), exceeding "
                    f"witness.selected.stall_verdict.K_merges ({witness_k_merges})"
                ),
                location="witness.selected.stall_verdict.K_merges",
                expected=f">= {k_merges_from_ir}",
                actual=str(witness_k_merges),
            )
        )

    k_effective = max(k_merges_from_ir, witness_k_merges or 0)

    if stall.mode == "prefill":
        if module.admitted.admitted_pool < required_pool:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_PREFILL_POOL_INSUFFICIENT,
                    invariant="V9",
                    message="admitted_pool is smaller than total prefill seam-batch demand",
                    expected=f">= {required_pool}",
                    actual=str(module.admitted.admitted_pool),
                )
            )
        t_expire_cyc: int | None = None
        tau_se_ns = module.profile.tau_se_ns
        tau_se_valid = (
            isinstance(tau_se_ns, int)
            and not isinstance(tau_se_ns, bool)
            and _finite_float(tau_se_ns) is not None
            and tau_se_ns > 0
        )
        if tau_se_valid:
            t_expire_cyc = compute_t_expire_cyc(module.policy, tau_se_ns)
            if t_expire_cyc is None:
                policy = module.policy
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_PREFILL_TTL_EXCEEDED,
                        invariant="V9",
                        message=(
                            "Invalid policy parameters for comm-buffer T_expire_cyc calculation"
                        ),
                        location="module.ltc.policy",
                        expected=("tau_coh_us > 0, f0_nominal > 0.25, f_discard > 0.25, finite"),
                        actual=(
                            f"tau_coh_us={getattr(policy, 'tau_coh_us', None)!r}, "
                            f"f0_nominal={getattr(policy, 'f0_nominal', None)!r}, "
                            f"f_discard={getattr(policy, 'f_discard', None)!r}"
                        ),
                    )
                )
        else:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                    invariant="V9",
                    message="profile.tau_se_ns must be a positive integer for prefill TTL evaluation",
                    location="profile.tau_se_ns",
                    expected="positive int",
                    actual=repr(tau_se_ns),
                )
            )
        if (
            not skip_cfg_hazard
            and k_merges_from_ir > 0
            and t_expire_cyc is not None
            and max_merge_end_cyc > t_expire_cyc
        ):
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_PREFILL_TTL_EXCEEDED,
                    invariant="V9",
                    message=(
                        f"Prefill last merge end cycle ({max_merge_end_cyc}) exceeds "
                        f"comm-buffer T_expire_cyc ({t_expire_cyc})"
                    ),
                    expected=f"<= {t_expire_cyc}",
                    actual=str(max_merge_end_cyc),
                )
            )
    elif stall.mode == "timeout":
        gamma_timeout = stall.gamma_timeout
        if gamma_timeout is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_TIMEOUT_GAMMA_MISSING,
                    invariant="V9",
                    message="stall_model.gamma_timeout must not be null/none in timeout mode",
                )
            )
        else:
            finite_gamma = _finite_float(gamma_timeout)
            if finite_gamma is None or finite_gamma <= 0.0:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                        invariant="V9",
                        message=(
                            "stall_model.gamma_timeout must be finite and > 0 in timeout mode"
                        ),
                        location="stall_model.gamma_timeout",
                        expected="finite > 0",
                        actual=repr(gamma_timeout),
                    )
                )
        w_max_cyc = stall.W_max_cyc
        valid_w_max_cyc: int | None = None
        if w_max_cyc is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_TIMEOUT_WMAX_MISSING,
                    invariant="V9",
                    message="stall_model.W_max_cyc must be a positive integer in timeout mode",
                    expected="> 0",
                    actual=str(w_max_cyc),
                )
            )
        elif (
            isinstance(w_max_cyc, bool)
            or not isinstance(w_max_cyc, int)
            or _finite_float(w_max_cyc) is None
        ):
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                    invariant="V9",
                    message="stall_model.W_max_cyc must be a positive integer in timeout mode",
                    location="stall_model.W_max_cyc",
                    expected="positive int",
                    actual=repr(w_max_cyc),
                )
            )
        elif w_max_cyc <= 0:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_TIMEOUT_WMAX_MISSING,
                    invariant="V9",
                    message="stall_model.W_max_cyc must be a positive integer in timeout mode",
                    expected="> 0",
                    actual=str(w_max_cyc),
                )
            )
        else:
            valid_w_max_cyc = int(w_max_cyc)

        finite_slack = _finite_float(module.admitted.eps_slack)
        if finite_slack is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                    invariant="V9",
                    message="admitted.eps_slack must be finite for timeout hazard evaluation",
                    location="admitted.eps_slack",
                    expected="finite",
                    actual=repr(module.admitted.eps_slack),
                )
            )
        finite_r_cyc = None if r_cyc_resid is None else _finite_float(r_cyc_resid)
        if r_cyc_resid is not None and (finite_r_cyc is None or finite_r_cyc < 0.0):
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                    invariant="V9",
                    message=(
                        "Derived r_cyc_resid must be finite and non-negative for timeout "
                        "hazard evaluation"
                    ),
                    location="admitted.r_cyc_resid",
                    expected="finite >= 0",
                    actual=repr(r_cyc_resid),
                )
            )
            finite_r_cyc = None

        if (
            not skip_cfg_hazard
            and valid_w_max_cyc is not None
            and finite_slack is not None
            and finite_r_cyc is not None
        ):
            k_effective_float = _finite_float(k_effective)
            w_max_float = _finite_float(valid_w_max_cyc)
            wait_hazard = (
                None
                if k_effective_float is None or w_max_float is None
                else _finite_float(k_effective_float * w_max_float * finite_r_cyc)
            )
            if wait_hazard is None:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                        invariant="V9",
                        message="Deterministic timeout wait hazard is non-finite",
                        location="admitted.r_cyc_resid",
                        expected="finite",
                        actual=repr(r_cyc_resid),
                    )
                )
            elif wait_hazard > finite_slack + _V6_TOL:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_TIMEOUT_HAZARD_EXCEEDS_SLACK,
                        invariant="V9",
                        message="Deterministic timeout wait hazard K * W_max_cyc * r_cyc exceeds eps_slack",
                        expected=f"<= {finite_slack:.16g}",
                        actual=f"{wait_hazard:.16g}",
                    )
                )
    elif stall.mode == "correlated_queue_plugin":
        gamma_stall = stall.gamma_stall
        if gamma_stall is None:
            diags.append(
                Diagnostic(
                    code=ErrorCode.V9_PLUGIN_GAMMA_MISSING,
                    invariant="V9",
                    message="stall_model.gamma_stall must not be null/none in correlated_queue_plugin mode",
                )
            )
        else:
            finite_gamma_stall = _finite_float(gamma_stall)
            if finite_gamma_stall is None or finite_gamma_stall <= 0.0:
                diags.append(
                    Diagnostic(
                        code=ErrorCode.V9_STALL_CONTEXT_INVALID,
                        invariant="V9",
                        message=(
                            "stall_model.gamma_stall must be finite and > 0 in "
                            "correlated_queue_plugin mode"
                        ),
                        location="stall_model.gamma_stall",
                        expected="finite > 0",
                        actual=repr(gamma_stall),
                    )
                )


def check_static_invariants(
    module: MlirModule,
    *,
    qir_bundle: QirModuleBundle | None = None,
    witness_k_merges: int | None = None,
) -> tuple[Diagnostic, ...]:
    """Run deterministic invariants V1 through V9 over parsed MLIR (and optional QIR)."""
    diags: list[Diagnostic] = []

    if module.ltc_version != "1.0":
        diags.append(
            Diagnostic(
                code=ErrorCode.VERSION_UNSUPPORTED,
                invariant="VERSION",
                message=f"Unsupported ltc.version {module.ltc_version!r}",
                expected="1.0",
                actual=module.ltc_version,
            )
        )

    r_cyc_resid, resid_diags = resolve_r_cyc_resid(module)
    diags.extend(resid_diags)

    _check_op_allowlist(module, diags)
    _check_cfg_well_formedness(module, diags)
    _check_op_typing(module, diags)
    has_structural_defect = any(d.code in _STRUCTURAL_SUPPRESSION_CODES for d in diags)
    _check_v1(module, qir_bundle, diags)
    _check_v2(module, diags)
    _check_v3(module, diags)
    _check_v4(module, diags)
    _check_v5(module, diags)
    _check_v6(module, r_cyc_resid, diags, skip_cfg_walk=has_structural_defect)
    _check_v7(module, diags)
    _check_v8(module, diags)
    _check_v9(
        module,
        r_cyc_resid,
        diags,
        witness_k_merges=witness_k_merges,
        skip_cfg_hazard=has_structural_defect,
    )

    return tuple(diags)
