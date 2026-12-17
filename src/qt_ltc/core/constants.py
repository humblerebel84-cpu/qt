from __future__ import annotations

ALLOWED_CLIFFORD_GATES: frozenset[str] = frozenset(
    {"I", "X", "Y", "Z", "H", "S", "Sdg", "SX", "SXdg"}
)

ALLOWED_LTC_CALLEES: frozenset[str] = frozenset(
    {
        "__quantum__ltc__code_convert",
        "__quantum__ltc__patch_rotate",
        "__quantum__ltc__remote_seam_merge",
        "__quantum__ltc__t_inject",
        *(f"__quantum__ltc__cond_{gate.lower()}" for gate in ALLOWED_CLIFFORD_GATES),
    }
)


def switch_case_bounds(bit_width: int) -> tuple[int, int]:
    """Return inclusive (min_val, max_val) representable losslessly for integer i<bit_width>."""
    if bit_width == 1:
        return (0, 1)
    half = 1 << (bit_width - 1)
    return (-half, half - 1)
