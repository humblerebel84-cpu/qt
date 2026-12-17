from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from qt_ltc.core.jcs_hash import JsonValue


@dataclass(frozen=True, slots=True)
class QirLtcTag:
    branch: tuple[str | int, ...]
    cyc: int
    suffix: float
    comp: int


@dataclass(frozen=True, slots=True)
class QirInstruction:
    op: str
    args: tuple[str, ...]
    attrs: dict[str, JsonValue] | None
    res: str | None
    ltc: QirLtcTag | None


@dataclass(frozen=True, slots=True)
class QirBlock:
    id: int
    ops: tuple[QirInstruction, ...]


@dataclass(frozen=True, slots=True)
class QirFunc:
    name: str
    params: tuple[str, ...]
    blocks: tuple[QirBlock, ...]


@dataclass(frozen=True, slots=True)
class QirProjection:
    projection_version: Literal["qir_ltc_projection_jcs_v1"]
    module_metadata: dict[str, JsonValue]
    functions: tuple[QirFunc, ...]


@dataclass(frozen=True, slots=True)
class QirModuleBundle:
    """Extracted QIR projection plus raw stamped witness_hash for V1/V10a/V10c."""

    projection: QirProjection
    stamped_witness_hash: str
    profile_tuple: tuple[JsonValue, ...]
    admitted_tuple: tuple[JsonValue, ...]
