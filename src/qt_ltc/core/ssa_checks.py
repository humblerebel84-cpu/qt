from __future__ import annotations

from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.model import LtcType, MlirBlock, MlirFunc, MlirRegion


def _check_func_ssa_uniqueness(func: MlirFunc, diags: list[Diagnostic]) -> None:
    """Enforce a single function-wide unique SSA namespace across blocks and nested regions."""
    defined: set[str] = set()
    for p_name, _ in func.params:
        if p_name in defined:
            diags.append(
                Diagnostic(
                    code=ErrorCode.LTC_DUPLICATE_SSA,
                    invariant="TYPING",
                    message=f"Duplicate parameter SSA definition {p_name!r} in @{func.sym_name}",
                    location=f"@{func.sym_name}",
                    actual=p_name,
                )
            )
        defined.add(p_name)
    param_names = set(defined)

    def walk_region(region: MlirRegion, *, is_top_level: bool) -> None:
        for blk_idx, blk in enumerate(region.blocks):
            if is_top_level and blk_idx == 0:
                seen_entry: set[str] = set()
                for arg_name, _ in blk.args:
                    if arg_name in seen_entry or (
                        arg_name not in param_names and arg_name in defined
                    ):
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_DUPLICATE_SSA,
                                invariant="TYPING",
                                message=f"Duplicate SSA definition {arg_name!r} in @{func.sym_name}",
                                location=f"@{func.sym_name}:{blk.label}",
                                actual=arg_name,
                            )
                        )
                    seen_entry.add(arg_name)
                    defined.add(arg_name)
            else:
                for arg_name, _ in blk.args:
                    if arg_name in defined:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_DUPLICATE_SSA,
                                invariant="TYPING",
                                message=(
                                    f"Duplicate SSA definition {arg_name!r} in "
                                    f"@{func.sym_name}:{blk.label}"
                                ),
                                location=f"@{func.sym_name}:{blk.label}",
                                actual=arg_name,
                            )
                        )
                    defined.add(arg_name)

            for op_idx, op in enumerate(blk.ops):
                for res_name, _ in op.results:
                    if res_name in defined:
                        diags.append(
                            Diagnostic(
                                code=ErrorCode.LTC_DUPLICATE_SSA,
                                invariant="TYPING",
                                message=(
                                    f"Duplicate SSA definition {res_name!r} in "
                                    f"@{func.sym_name}:{blk.label}"
                                ),
                                location=f"@{func.sym_name}:{blk.label}[{op_idx}]",
                                actual=res_name,
                            )
                        )
                    defined.add(res_name)
                for sub in op.regions:
                    walk_region(sub, is_top_level=False)

    walk_region(func.body, is_top_level=True)


def _check_region_dominance(
    region: MlirRegion,
    outer_defined: set[str],
    func_sym: str,
    diags: list[Diagnostic],
    *,
    fallback_params: tuple[tuple[str, LtcType], ...] = (),
) -> None:
    """Verify SSA definition-before-use dominance over reachable and unreachable blocks."""
    if not region.blocks:
        return

    by_label = {blk.label: blk for blk in region.blocks}
    entry_lbl = region.blocks[0].label

    reachable_order: list[str] = []
    seen: set[str] = set()
    stack = [entry_lbl]
    while stack:
        lbl = stack.pop()
        if lbl in seen or lbl not in by_label:
            continue
        seen.add(lbl)
        reachable_order.append(lbl)
        blk = by_label[lbl]
        if blk.ops:
            for succ in reversed(blk.ops[-1].successors):
                if succ in by_label and succ not in seen:
                    stack.append(succ)

    preds: dict[str, list[str]] = {lbl: [] for lbl in reachable_order}
    for lbl in reachable_order:
        blk = by_label[lbl]
        if blk.ops:
            for succ in blk.ops[-1].successors:
                if succ in preds:
                    preds[succ].append(lbl)

    dom: dict[str, set[str]] = {
        lbl: ({entry_lbl} if lbl == entry_lbl else set(reachable_order)) for lbl in reachable_order
    }
    changed = True
    while changed:
        changed = False
        for lbl in reachable_order:
            if lbl == entry_lbl:
                continue
            p_list = preds[lbl]
            new_dom = (set.intersection(*(dom[p] for p in p_list)) if p_list else set()) | {lbl}
            if new_dom != dom[lbl]:
                dom[lbl] = new_dom
                changed = True

    def_block: dict[str, str] = {}
    for p_name, _ in fallback_params:
        def_block[p_name] = entry_lbl
    for blk in region.blocks:
        for a_name, _ in blk.args:
            def_block[a_name] = blk.label
        for op in blk.ops:
            for r_name, _ in op.results:
                def_block[r_name] = blk.label

    def check_block_ops(
        blk: MlirBlock,
        strict_dom_defs: set[str],
        *,
        is_entry: bool,
        allow_fallback_params: bool,
    ) -> None:
        local_defs: set[str] = set(outer_defined)
        if allow_fallback_params or (is_entry and not blk.args):
            local_defs.update(p_name for p_name, _ in fallback_params)
        local_defs.update(a_name for a_name, _ in blk.args)

        for idx, op in enumerate(blk.ops):
            for operand in op.operands:
                if operand not in local_defs and operand not in strict_dom_defs:
                    if operand in def_block:
                        msg = (
                            f"SSA value {operand} defined in {def_block[operand]} does not "
                            f"dominate its use in {blk.label}"
                        )
                    else:
                        msg = f"Undefined SSA operand {operand!r} referenced in @{func_sym}:{blk.label}"
                    diags.append(
                        Diagnostic(
                            code=ErrorCode.LTC_UNDEFINED_SSA,
                            invariant="TYPING",
                            message=msg,
                            location=f"@{func_sym}:{blk.label}[{idx}]",
                            actual=operand,
                        )
                    )
            for sub in op.regions:
                _check_region_dominance(
                    sub,
                    local_defs | strict_dom_defs,
                    func_sym,
                    diags,
                )
            local_defs.update(r_name for r_name, _ in op.results)

    for lbl in reachable_order:
        blk = by_label[lbl]
        strict_dom_defs = {
            name for name, d_lbl in def_block.items() if d_lbl in dom[lbl] and d_lbl != lbl
        }
        check_block_ops(
            blk, strict_dom_defs, is_entry=(lbl == entry_lbl), allow_fallback_params=False
        )

    # Invariant note (N2): allow_fallback_params=True on unreachable dead blocks relies on
    # _check_func_ssa_uniqueness forbidding any function-wide parameter shadowing, so
    # dead blocks cannot observe a live block's shadowed rebinding.
    for blk in region.blocks:
        if blk.label not in seen:
            check_block_ops(blk, set(), is_entry=False, allow_fallback_params=True)


def validate_function_ssa_and_dominance(func: MlirFunc) -> tuple[Diagnostic, ...]:
    """Validate function-wide SSA uniqueness and dominance across all reachable and dead blocks."""
    diags: list[Diagnostic] = []
    _check_func_ssa_uniqueness(func, diags)
    _check_region_dominance(
        func.body,
        set(),
        func.sym_name,
        diags,
        fallback_params=func.params,
    )
    return tuple(diags)
