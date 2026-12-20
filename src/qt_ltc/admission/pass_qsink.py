from __future__ import annotations

from dataclasses import replace

from qt_ltc.admission.pipeline import QsinkScheduleResult
from qt_ltc.core.errors import Diagnostic, ErrorCode
from qt_ltc.core.model import (
    AttrValue,
    MlirBlock,
    MlirModule,
    MlirOp,
    MlirRegion,
)

_MAX_SAFE_INT = 9007199254740991


def _attr_map(op: MlirOp) -> dict[str, AttrValue]:
    return dict(op.attrs)


def _op_latency(op: MlirOp) -> int | None:
    raw = _attr_map(op).get("latency_cyc")
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0 or raw > _MAX_SAFE_INT:
        return None
    return raw


def _is_barrier(op: MlirOp, barrier_set: frozenset[str]) -> bool:
    branch_class = _attr_map(op).get("branch_class")
    if branch_class == "hard_barrier":
        return True
    if isinstance(branch_class, str) and branch_class in barrier_set:
        return True
    return op.op_name in barrier_set


def _is_sinkable(op: MlirOp) -> bool:
    if op.op_name != "ltc.cond_clifford":
        return False
    return _attr_map(op).get("branch_class") == "clifford_sinkable"


def _ops_have_ssa_dependency(first: MlirOp, second: MlirOp) -> bool:
    first_results = {name for name, _ in first.results}
    second_operands = set(second.operands)
    if first_results.intersection(second_operands):
        return True
    first_operands = set(first.operands)
    second_results = {name for name, _ in second.results}
    return bool(first_operands.intersection(second_results))


def _strip_eps_suffix_region(region: MlirRegion) -> MlirRegion:
    new_blocks: list[MlirBlock] = []
    for block in region.blocks:
        new_ops: list[MlirOp] = []
        for op in block.ops:
            new_regions = tuple(_strip_eps_suffix_region(sub) for sub in op.regions)
            if op.op_name.startswith("ltc."):
                new_attrs = tuple((k, v) for k, v in op.attrs if k != "eps_suffix")
                new_ops.append(replace(op, attrs=new_attrs, regions=new_regions))
            elif new_regions != op.regions:
                new_ops.append(replace(op, regions=new_regions))
            else:
                new_ops.append(op)
        new_blocks.append(replace(block, ops=tuple(new_ops)))
    return replace(region, blocks=tuple(new_blocks))


def _strip_eps_suffix_module(module: MlirModule) -> MlirModule:
    new_funcs = tuple(
        replace(func, body=_strip_eps_suffix_region(func.body)) for func in module.functions
    )
    return replace(module, functions=new_funcs)


def _schedule_block(
    block: MlirBlock,
    *,
    func_sym: str,
    barrier_set: frozenset[str],
    d_buf_cyc: int,
    diagnostics: list[Diagnostic],
) -> tuple[MlirBlock, int, int]:
    ops = list(block.ops)
    candidate_indices = [
        idx for idx, op in enumerate(ops) if _is_sinkable(op) and not _is_barrier(op, barrier_set)
    ]
    moved_ops = 0
    max_distance = 0

    # Process right-to-left so moving a candidate right does not alter indices of
    # candidates still waiting to be considered to its left. Stable relative order of
    # clifford_sinkable ops is preserved by never crossing another sinkable op.
    for original_idx in reversed(candidate_indices):
        op = ops[original_idx]
        attrs = _attr_map(op)
        max_sink_raw = attrs.get("max_sink_cyc")
        if (
            isinstance(max_sink_raw, bool)
            or not isinstance(max_sink_raw, int)
            or max_sink_raw < 0
            or max_sink_raw > _MAX_SAFE_INT
        ):
            diagnostics.append(
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="TYPING",
                    message=(
                        "clifford_sinkable ltc.cond_clifford requires non-negative safe "
                        "integer max_sink_cyc"
                    ),
                    location=f"@{func_sym}:{block.label}[{original_idx}]",
                    expected="finite integer >= 0",
                    actual=repr(max_sink_raw),
                )
            )
            continue

        effective_cap = min(max_sink_raw, d_buf_cyc)
        idx = original_idx
        distance = 0
        while idx + 1 < len(ops):
            current = ops[idx]
            nxt = ops[idx + 1]
            if not nxt.op_name.startswith("ltc."):
                break
            if _is_barrier(nxt, barrier_set):
                break
            if _is_sinkable(nxt):
                break
            if _ops_have_ssa_dependency(current, nxt):
                break
            next_latency = _op_latency(nxt)
            if next_latency is None:
                break
            if distance + next_latency > effective_cap:
                break
            ops[idx], ops[idx + 1] = nxt, current
            idx += 1
            distance += next_latency
        if distance > 0:
            moved_ops += 1
            max_distance = max(max_distance, distance)

    return replace(block, ops=tuple(ops)), moved_ops, max_distance


def run_pass_qsink(
    module: MlirModule,
    *,
    d_buf_cyc: int,
    barrier_set: tuple[str, ...] | None = None,
) -> QsinkScheduleResult:
    """Execute Pass 2 (`ltc-qsink-schedule`) with D_buf_cyc and barrier hard caps.

    Sinkable ``ltc.cond_clifford`` operations are moved later within their basic block
    as long as SSA dependencies permit, they do not cross a barrier declared by the
    profile ``barrier_set`` (or branch class ``hard_barrier``), and the cumulative
    crossed latency stays within ``min(max_sink_cyc, D_buf_cyc)``.
    """
    module_obj: object = module
    if not isinstance(module_obj, MlirModule):
        return QsinkScheduleResult(
            scheduled_module=None,
            moved_ops=0,
            max_sink_distance_cyc=0,
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="ADMIT",
                    message="Pass 2 requires an MlirModule",
                    location="module",
                    expected="MlirModule",
                    actual=type(module_obj).__name__,
                ),
            ),
        )
    module = module_obj

    if (
        isinstance(d_buf_cyc, bool)
        or not isinstance(d_buf_cyc, int)
        or d_buf_cyc < 1
        or d_buf_cyc > _MAX_SAFE_INT
    ):
        return QsinkScheduleResult(
            scheduled_module=None,
            moved_ops=0,
            max_sink_distance_cyc=0,
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.V3_DBUF_TOO_SMALL,
                    invariant="V3",
                    message="Pass 2 requires a positive safe integer D_buf_cyc",
                    location="pass_qsink.d_buf_cyc",
                    expected=f"int in [1, {_MAX_SAFE_INT}]",
                    actual=repr(d_buf_cyc),
                ),
            ),
        )

    barriers_obj: object = module.profile.barrier_set if barrier_set is None else barrier_set
    if (
        not isinstance(barriers_obj, tuple)
        or len(barriers_obj) == 0
        or not all(isinstance(item, str) and item for item in barriers_obj)
    ):
        return QsinkScheduleResult(
            scheduled_module=None,
            moved_ops=0,
            max_sink_distance_cyc=0,
            diagnostics=(
                Diagnostic(
                    code=ErrorCode.PARSE_MLIR_SYNTAX,
                    invariant="ADMIT",
                    message="Pass 2 barrier_set must be a non-empty tuple of strings",
                    location="profile.barrier_set",
                    expected="non-empty tuple[str, ...]",
                    actual=repr(barriers_obj),
                ),
            ),
        )
    barriers = frozenset(barriers_obj)

    diagnostics: list[Diagnostic] = []
    new_funcs = []
    total_moved = 0
    max_distance = 0
    for func in module.functions:
        new_blocks = []
        for block in func.body.blocks:
            scheduled_block, moved, block_max = _schedule_block(
                block,
                func_sym=func.sym_name,
                barrier_set=barriers,
                d_buf_cyc=d_buf_cyc,
                diagnostics=diagnostics,
            )
            new_blocks.append(scheduled_block)
            total_moved += moved
            max_distance = max(max_distance, block_max)
        new_body = MlirRegion(blocks=tuple(new_blocks))
        new_funcs.append(replace(func, body=new_body))

    if diagnostics:
        return QsinkScheduleResult(
            scheduled_module=None,
            moved_ops=0,
            max_sink_distance_cyc=0,
            diagnostics=tuple(diagnostics),
        )

    scheduled_module = replace(module, functions=tuple(new_funcs))
    if total_moved > 0:
        scheduled_module = replace(
            _strip_eps_suffix_module(scheduled_module),
            schedule_verified=False,
        )
    return QsinkScheduleResult(
        scheduled_module=scheduled_module,
        moved_ops=total_moved,
        max_sink_distance_cyc=max_distance,
        diagnostics=(),
    )
