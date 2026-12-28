from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
from qt_ltc.frontend.qasm2 import _contiguous_qubit_components, _pbc_to_json_dict
from qt_ltc.frontend.types import (
    EpochBarrier,
    FrontendError,
    PbcCircuit,
    PbcCondCliffordOp,
    PbcOp,
    PbcPatchRotateOp,
    PbcRemoteSeamMergeOp,
    PbcTInjectOp,
)

MAX_QASM3_BYTES: int = 1_048_576
MAX_QASM3_TOKENS: int = 100_000
MAX_QASM3_STATEMENTS: int = 16_384
MAX_QASM3_REGISTER_SIZE: int = 4096
MAX_QASM3_TOTAL_QUBITS: int = 4096
MAX_QASM3_TOTAL_CBITS: int = 4096
MAX_QASM3_INT_DIGITS: int = 16
MAX_QASM3_BLOCK_DEPTH: int = 1

_SINGLE_QUBIT_CLIFFORD_MAP: dict[str, str] = {
    "id": "I",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "h": "H",
    "s": "S",
    "sdg": "Sdg",
    "sx": "SX",
    "sxdg": "SXdg",
}
_PAULI_GATES: frozenset[str] = frozenset({"id", "x", "y", "z"})
_SINKABLE_CLIFFORD_GATES: frozenset[str] = frozenset({"h", "s", "sdg", "sx", "sxdg"})
_NON_CLIFFORD_T_GATES: dict[str, str] = {"t": "S", "tdg": "Sdg"}
_SUPPORTED_SINGLE_QUBIT_GATES: frozenset[str] = frozenset(_SINGLE_QUBIT_CLIFFORD_MAP) | frozenset(
    _NON_CLIFFORD_T_GATES
)
_SUPPORTED_GATES: frozenset[str] = _SUPPORTED_SINGLE_QUBIT_GATES | frozenset({"cx"})

_UNSUPPORTED_KEYWORDS: frozenset[str] = frozenset(
    {
        "measure",
        "reset",
        "barrier",
        "qreg",
        "creg",
        "else",
        "for",
        "while",
        "switch",
        "break",
        "continue",
        "def",
        "gate",
        "defcal",
        "cal",
        "extern",
        "delay",
        "stretch",
        "duration",
        "box",
        "input",
        "output",
        "const",
        "let",
        "int",
        "uint",
        "float",
        "angle",
        "bool",
        "complex",
        "ctrl",
        "negctrl",
        "inv",
        "pow",
    }
)

_QASM3_RESERVED_WORDS: frozenset[str] = (
    frozenset(
        {
            "OPENQASM",
            "include",
            "qubit",
            "bit",
            "qreg",
            "creg",
            "if",
            "else",
            "for",
            "while",
            "switch",
            "case",
            "default",
            "break",
            "continue",
            "return",
            "def",
            "gate",
            "defcal",
            "cal",
            "extern",
            "measure",
            "reset",
            "barrier",
            "delay",
            "stretch",
            "duration",
            "box",
            "input",
            "output",
            "const",
            "let",
            "int",
            "uint",
            "float",
            "angle",
            "bool",
            "complex",
            "array",
            "ctrl",
            "negctrl",
            "inv",
            "pow",
            "true",
            "false",
        }
    )
    | _SUPPORTED_GATES
)

_UNSUPPORTED_PRED_OPS: frozenset[str] = frozenset(
    {"NEQ", "LT", "LE", "GT", "GE", "AND", "OR", "BANG"}
)


@dataclass(frozen=True, slots=True)
class Qasm3RegDecl:
    kind: Literal["qubit", "bit"]
    name: str
    is_array: bool
    size: int
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class Qasm3QubitRef:
    name: str
    index: int | None
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class Qasm3BitRef:
    name: str
    index: int | None
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class Qasm3GateStmt:
    gate: str
    qubits: tuple[Qasm3QubitRef, ...]
    line: int
    col: int


@dataclass(frozen=True, slots=True)
class Qasm3IfStmt:
    bit_ref: Qasm3BitRef
    predicate_literal: Literal["1", "true"]
    body: tuple[Qasm3GateStmt, ...]
    is_block: bool
    line: int
    col: int


type Qasm3Statement = Qasm3RegDecl | Qasm3GateStmt | Qasm3IfStmt


@dataclass(frozen=True, slots=True)
class Qasm3Program:
    version: Literal["3", "3.0"]
    include: str | None
    qubits: dict[str, tuple[bool, int]]
    bits: dict[str, tuple[bool, int]]
    statements: tuple[Qasm3Statement, ...]


type _TokKind = Literal[
    "IDENT",
    "INT",
    "REAL",
    "STRING",
    "ARROW",
    "EQEQ",
    "NEQ",
    "LE",
    "GE",
    "AND",
    "OR",
    "EQ",
    "AT",
    "BANG",
    "LT",
    "GT",
    "MINUS",
    "PUNCT",
    "EOF",
]


@dataclass(frozen=True, slots=True)
class _Token:
    kind: _TokKind
    value: str
    line: int
    col: int


def _loc(line: int, col: int) -> str:
    return f"line {line}, col {col}"


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_ascii_alpha(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_ascii_ident_start(ch: str) -> bool:
    return _is_ascii_alpha(ch) or ch == "_"


def _is_ascii_ident_char(ch: str) -> bool:
    return _is_ascii_alpha(ch) or _is_ascii_digit(ch) or ch == "_"


def _is_valid_ascii_ident(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and _is_ascii_ident_start(name[0])
        and all(_is_ascii_ident_char(ch) for ch in name)
    )


def _check_source_utf8_bytes(source: str) -> None:
    if not isinstance(source, str):
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"OpenQASM 3 source must be str, got {type(source).__name__}",
        )
    try:
        encoded_len = len(source.encode("utf-8"))
    except UnicodeEncodeError as exc:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"OpenQASM 3 source contains invalid Unicode surrogate: {exc}",
        ) from exc
    if encoded_len > MAX_QASM3_BYTES:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"OpenQASM 3 source exceeds MAX_QASM3_BYTES ({MAX_QASM3_BYTES}): {encoded_len} bytes",
        )


def _tokenize(source: str) -> list[_Token]:
    tokens: list[_Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    def advance(count: int = 1) -> None:
        nonlocal i, line, col
        for _ in range(count):
            ch = source[i]
            i += 1
            if ch == "\n":
                line += 1
                col = 1
            else:
                col += 1

    def emit(kind: _TokKind, value: str, tok_line: int, tok_col: int) -> None:
        if len(tokens) >= MAX_QASM3_TOKENS:
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Token count exceeds MAX_QASM3_TOKENS ({MAX_QASM3_TOKENS})",
                location=_loc(tok_line, tok_col),
            )
        tokens.append(_Token(kind, value, tok_line, tok_col))

    while i < n:
        ch = source[i]
        if ch in (" ", "\t", "\r", "\n"):
            advance()
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            advance(2)
            while i < n and source[i] != "\n":
                advance()
            continue

        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            start_line, start_col = line, col
            advance(2)
            closed = False
            while i + 1 < n:
                if source[i] == "*" and source[i + 1] == "/":
                    advance(2)
                    closed = True
                    break
                advance()
            if not closed:
                raise FrontendError(
                    "FRONTEND_PARSE_ERROR",
                    "Unterminated block comment",
                    location=_loc(start_line, start_col),
                )
            continue

        tok_line, tok_col = line, col

        if i + 1 < n:
            pair = source[i : i + 2]
            pair_kind: _TokKind | None = None
            if pair == "->":
                pair_kind = "ARROW"
            elif pair == "==":
                pair_kind = "EQEQ"
            elif pair == "!=":
                pair_kind = "NEQ"
            elif pair == "<=":
                pair_kind = "LE"
            elif pair == ">=":
                pair_kind = "GE"
            elif pair == "&&":
                pair_kind = "AND"
            elif pair == "||":
                pair_kind = "OR"
            if pair_kind is not None:
                emit(pair_kind, pair, tok_line, tok_col)
                advance(2)
                continue

        if ch == "=":
            emit("EQ", ch, tok_line, tok_col)
            advance()
            continue
        if ch == "@":
            emit("AT", ch, tok_line, tok_col)
            advance()
            continue
        if ch == "!":
            emit("BANG", ch, tok_line, tok_col)
            advance()
            continue
        if ch == "<":
            emit("LT", ch, tok_line, tok_col)
            advance()
            continue
        if ch == ">":
            emit("GT", ch, tok_line, tok_col)
            advance()
            continue
        if ch == "-":
            emit("MINUS", ch, tok_line, tok_col)
            advance()
            continue

        if ch in ";,[](){}:":
            emit("PUNCT", ch, tok_line, tok_col)
            advance()
            continue

        if ch == '"':
            advance()
            chars: list[str] = []
            closed = False
            while i < n:
                cur = source[i]
                if cur == "\n" or cur == "\r":
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        "Unterminated string literal",
                        location=_loc(tok_line, tok_col),
                    )
                if cur == "\\":
                    advance()
                    if i >= n:
                        raise FrontendError(
                            "FRONTEND_PARSE_ERROR",
                            "Unterminated escape sequence in string literal",
                            location=_loc(tok_line, tok_col),
                        )
                    esc = source[i]
                    if esc in ('"', "\\"):
                        chars.append(esc)
                    elif esc == "n":
                        chars.append("\n")
                    elif esc == "t":
                        chars.append("\t")
                    else:
                        raise FrontendError(
                            "FRONTEND_PARSE_ERROR",
                            f"Unsupported escape sequence '\\{esc}' in string literal",
                            location=_loc(line, col),
                        )
                    advance()
                    continue
                if cur == '"':
                    advance()
                    closed = True
                    break
                chars.append(cur)
                advance()
            if not closed:
                raise FrontendError(
                    "FRONTEND_PARSE_ERROR",
                    "Unterminated string literal",
                    location=_loc(tok_line, tok_col),
                )
            emit("STRING", "".join(chars), tok_line, tok_col)
            continue

        if _is_ascii_ident_start(ch):
            start = i
            while i < n and _is_ascii_ident_char(source[i]):
                advance()
            emit("IDENT", source[start:i], tok_line, tok_col)
            continue

        if _is_ascii_digit(ch):
            start = i
            while i < n and _is_ascii_digit(source[i]):
                advance()
            if i < n and source[i] == ".":
                advance()
                if i >= n or not _is_ascii_digit(source[i]):
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        "Malformed version or decimal literal",
                        location=_loc(tok_line, tok_col),
                    )
                while i < n and _is_ascii_digit(source[i]):
                    advance()
                emit("REAL", source[start:i], tok_line, tok_col)
            else:
                lit = source[start:i]
                if len(lit) > MAX_QASM3_INT_DIGITS:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Integer literal exceeds maximum length of {MAX_QASM3_INT_DIGITS} digits",
                        location=_loc(tok_line, tok_col),
                    )
                if int(lit) > MAX_SAFE_INT:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Integer literal {lit} exceeds MAX_SAFE_INT ({MAX_SAFE_INT})",
                        location=_loc(tok_line, tok_col),
                    )
                emit("INT", lit, tok_line, tok_col)
            continue

        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"Unexpected character {ch!r}",
            location=_loc(tok_line, tok_col),
        )

    tokens.append(_Token("EOF", "", line, col))
    return tokens


class _Qasm3Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._stmt_count = 0

    def _peek(self, offset: int = 0) -> _Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _expect(self, kind: _TokKind, value: str | None = None) -> _Token:
        tok = self._peek()
        if tok.kind != kind or (value is not None and tok.value != value):
            expected = f"{value!r}" if value is not None else kind
            got = "EOF" if tok.kind == "EOF" else f"{tok.value!r}"
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Expected {expected}, got {got}",
                location=_loc(tok.line, tok.col),
            )
        return self._advance()

    def _count_statement(self, line: int, col: int) -> None:
        self._stmt_count += 1
        if self._stmt_count > MAX_QASM3_STATEMENTS:
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Statement count exceeds MAX_QASM3_STATEMENTS ({MAX_QASM3_STATEMENTS})",
                location=_loc(line, col),
            )

    def _parse_optional_index(self) -> int | None:
        if self._peek().kind == "PUNCT" and self._peek().value == "[":
            self._advance()
            if self._peek().kind == "MINUS":
                minus_tok = self._advance()
                idx_tok = self._expect("INT")
                self._expect("PUNCT", "]")
                val = int(idx_tok.value)
                if val == 0:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        "Negative index '-0' is invalid",
                        location=_loc(minus_tok.line, minus_tok.col),
                    )
                return -val
            idx_tok = self._expect("INT")
            self._expect("PUNCT", "]")
            return int(idx_tok.value)
        return None

    def _validate_qubit_ref(
        self,
        ref: Qasm3QubitRef,
        qubits: dict[str, tuple[bool, int]],
        bits: dict[str, tuple[bool, int]],
    ) -> None:
        loc = _loc(ref.line, ref.col)
        if ref.name in bits:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Classical bit register {ref.name!r} cannot be used as a qubit operand",
                location=loc,
            )
        if ref.name not in qubits:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Undeclared quantum register {ref.name!r}",
                location=loc,
            )
        is_array, size = qubits[ref.name]
        if not is_array and ref.index is not None:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Scalar qubit {ref.name!r} cannot be indexed",
                location=loc,
            )
        if is_array and ref.index is None:
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Unindexed qubit array broadcast {ref.name!r} is unsupported in OpenQASM 3 subset",
                location=loc,
            )
        if is_array and ref.index is not None and (ref.index < 0 or ref.index >= size):
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Qubit index {ref.name}[{ref.index}] out of range [0, {size})",
                location=loc,
            )

    def _validate_bit_ref(
        self,
        ref: Qasm3BitRef,
        qubits: dict[str, tuple[bool, int]],
        bits: dict[str, tuple[bool, int]],
    ) -> None:
        loc = _loc(ref.line, ref.col)
        if ref.name in qubits:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Quantum register {ref.name!r} cannot be used in an 'if' classical condition",
                location=loc,
            )
        if ref.name not in bits:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Undeclared classical bit register {ref.name!r} in 'if'",
                location=loc,
            )
        is_array, size = bits[ref.name]
        if not is_array and ref.index is not None:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Scalar bit {ref.name!r} cannot be indexed",
                location=loc,
            )
        if is_array and ref.index is None:
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Unindexed bit array {ref.name!r} in 'if' is unsupported; index a single bit",
                location=loc,
            )
        if is_array and ref.index is not None and (ref.index < 0 or ref.index >= size):
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Bit index {ref.name}[{ref.index}] out of range [0, {size})",
                location=loc,
            )

    def _parse_single_if_clifford(
        self,
        qubits: dict[str, tuple[bool, int]],
        bits: dict[str, tuple[bool, int]],
    ) -> Qasm3GateStmt:
        tok = self._peek()
        if tok.kind == "PUNCT" and tok.value == "{":
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                "Nested '{' block is forbidden (MAX_QASM3_BLOCK_DEPTH = 1)",
                location=_loc(tok.line, tok.col),
            )
        if tok.kind != "IDENT":
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Expected single-qubit Clifford gate in 'if' body, got {tok.value!r}",
                location=_loc(tok.line, tok.col),
            )
        kw = tok.value
        if kw == "if":
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                "Nested 'if' statement is unsupported (MAX_QASM3_BLOCK_DEPTH = 1)",
                location=_loc(tok.line, tok.col),
            )
        if kw in ("qubit", "bit"):
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Declaration {kw!r} is forbidden inside an 'if' body (top-level only)",
                location=_loc(tok.line, tok.col),
            )
        if kw in _UNSUPPORTED_KEYWORDS:
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Statement {kw!r} is unsupported in the constrained OpenQASM 3 subset",
                location=_loc(tok.line, tok.col),
            )
        gate_tok = self._advance()
        if self._peek().kind == "PUNCT" and self._peek().value == "(":
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Parametric gate {gate_tok.value!r} is unsupported inside 'if'",
                location=_loc(gate_tok.line, gate_tok.col),
            )
        if gate_tok.value not in _SINGLE_QUBIT_CLIFFORD_MAP:
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                (
                    f"Gate {gate_tok.value!r} inside 'if' must be a single-qubit Clifford gate "
                    f"in {sorted(_SINGLE_QUBIT_CLIFFORD_MAP)}"
                ),
                location=_loc(gate_tok.line, gate_tok.col),
            )
        self._count_statement(gate_tok.line, gate_tok.col)
        q_tok = self._expect("IDENT")
        q_idx = self._parse_optional_index()
        if self._peek().kind == "PUNCT" and self._peek().value == ",":
            extra = self._peek()
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Single-qubit gate {gate_tok.value!r} expects exactly 1 operand",
                location=_loc(extra.line, extra.col),
            )
        self._expect("PUNCT", ";")
        q_ref = Qasm3QubitRef(q_tok.value, q_idx, q_tok.line, q_tok.col)
        self._validate_qubit_ref(q_ref, qubits, bits)
        return Qasm3GateStmt(gate_tok.value, (q_ref,), gate_tok.line, gate_tok.col)

    def _check_measurement_assignment_ahead(self) -> bool:
        # Look ahead past IDENT or IDENT [ INT ] for '='.
        offset = 1
        if self._peek(1).kind == "PUNCT" and self._peek(1).value == "[":
            if (
                self._peek(2).kind == "INT"
                and self._peek(3).kind == "PUNCT"
                and self._peek(3).value == "]"
            ):
                offset = 4
            else:
                return False
        return self._peek(offset).kind == "EQ"

    def _handle_assignment_ahead(self) -> None:
        tok = self._peek()
        offset = 1
        if self._peek(1).kind == "PUNCT" and self._peek(1).value == "[":
            offset = 4
        eq_tok = self._peek(offset)
        rhs_tok = self._peek(offset + 1)
        if rhs_tok.kind == "IDENT" and rhs_tok.value == "measure":
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                (
                    "Measurement assignment '= measure' is unsupported because the closed 5-op "
                    "ltc v1.0 dialect has no 'ltc.measure' op"
                ),
                location=_loc(tok.line, tok.col),
            )
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"Unexpected '=' in statement starting with {tok.value!r}",
            location=_loc(eq_tok.line, eq_tok.col),
        )

    def parse(self) -> Qasm3Program:
        header_tok = self._peek()
        if header_tok.kind != "IDENT" or header_tok.value != "OPENQASM":
            got = "EOF" if header_tok.kind == "EOF" else f"{header_tok.value!r}"
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Expected 'OPENQASM', got {got}",
                location=_loc(header_tok.line, header_tok.col),
            )
        self._advance()
        ver_tok = self._peek()
        if (ver_tok.kind == "INT" and ver_tok.value == "3") or (
            ver_tok.kind == "REAL" and ver_tok.value == "3.0"
        ):
            version: Literal["3", "3.0"] = "3" if ver_tok.value == "3" else "3.0"
        elif ver_tok.kind in ("INT", "REAL"):
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Only 'OPENQASM 3;' or 'OPENQASM 3.0;' is supported, got {ver_tok.value!r}",
                location=_loc(ver_tok.line, ver_tok.col),
            )
        else:
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Expected OPENQASM version '3' or '3.0', got {ver_tok.value!r}",
                location=_loc(ver_tok.line, ver_tok.col),
            )
        self._advance()
        self._expect("PUNCT", ";")

        include: str | None = None
        seen_include = False
        seen_non_include = False
        qubits: dict[str, tuple[bool, int]] = {}
        bits: dict[str, tuple[bool, int]] = {}
        total_qubits = 0
        total_cbits = 0
        statements: list[Qasm3Statement] = []

        while self._peek().kind != "EOF":
            tok = self._peek()
            if tok.kind != "IDENT":
                raise FrontendError(
                    "FRONTEND_PARSE_ERROR",
                    f"Expected statement keyword or gate identifier, got {tok.value!r}",
                    location=_loc(tok.line, tok.col),
                )

            kw = tok.value
            if kw == "include":
                self._advance()
                inc_tok = self._expect("STRING")
                self._expect("PUNCT", ";")
                if seen_include or seen_non_include:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        "include directive is permitted at most once immediately after header",
                        location=_loc(tok.line, tok.col),
                    )
                if inc_tok.value != "stdgates.inc":
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            f"Unsupported include {inc_tok.value!r}; "
                            "only 'stdgates.inc' is permitted"
                        ),
                        location=_loc(inc_tok.line, inc_tok.col),
                    )
                seen_include = True
                include = "stdgates.inc"
                continue

            seen_non_include = True

            if kw in ("qubit", "bit"):
                self._advance()
                reg_kind: Literal["qubit", "bit"] = "qubit" if kw == "qubit" else "bit"
                is_array = False
                size = 1
                size_tok = tok
                if self._peek().kind == "PUNCT" and self._peek().value == "[":
                    is_array = True
                    self._advance()
                    size_tok = self._expect("INT")
                    self._expect("PUNCT", "]")
                    size = int(size_tok.value)
                name_tok = self._expect("IDENT")
                if self._peek().kind == "EQ":
                    eq_tok = self._advance()
                    rhs_tok = self._peek()
                    if reg_kind == "bit" and rhs_tok.kind == "IDENT" and rhs_tok.value == "measure":
                        raise FrontendError(
                            "FRONTEND_UNSUPPORTED_QASM",
                            (
                                "Measurement initializer 'bit ... = measure ...' is unsupported "
                                "because the closed 5-op ltc v1.0 dialect has no 'ltc.measure' op"
                            ),
                            location=_loc(tok.line, tok.col),
                        )
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Unexpected '=' in {reg_kind} declaration {name_tok.value!r}",
                        location=_loc(eq_tok.line, eq_tok.col),
                    )
                self._expect("PUNCT", ";")
                if name_tok.value in _QASM3_RESERVED_WORDS:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Reserved keyword or gate name {name_tok.value!r} cannot be a register",
                        location=_loc(name_tok.line, name_tok.col),
                    )
                if size < 1 or size > MAX_QASM3_REGISTER_SIZE:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        (
                            f"{reg_kind} {name_tok.value!r} size must be in "
                            f"[1, {MAX_QASM3_REGISTER_SIZE}], got {size}"
                        ),
                        location=_loc(size_tok.line, size_tok.col),
                    )
                if name_tok.value in qubits or name_tok.value in bits:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Duplicate register declaration {name_tok.value!r}",
                        location=_loc(name_tok.line, name_tok.col),
                    )
                self._count_statement(tok.line, tok.col)
                if reg_kind == "qubit":
                    if total_qubits + size > MAX_QASM3_TOTAL_QUBITS:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            f"Total qubits exceed MAX_QASM3_TOTAL_QUBITS ({MAX_QASM3_TOTAL_QUBITS})",
                            location=_loc(size_tok.line, size_tok.col),
                        )
                    total_qubits += size
                    qubits[name_tok.value] = (is_array, size)
                else:
                    if total_cbits + size > MAX_QASM3_TOTAL_CBITS:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            f"Total cbits exceed MAX_QASM3_TOTAL_CBITS ({MAX_QASM3_TOTAL_CBITS})",
                            location=_loc(size_tok.line, size_tok.col),
                        )
                    total_cbits += size
                    bits[name_tok.value] = (is_array, size)
                statements.append(
                    Qasm3RegDecl(reg_kind, name_tok.value, is_array, size, tok.line, tok.col)
                )
                continue

            if kw == "if":
                self._advance()
                self._count_statement(tok.line, tok.col)
                self._expect("PUNCT", "(")
                if self._peek().kind == "BANG":
                    bang_tok = self._peek()
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        "Negated 'if (!...)' predicate is unsupported in OpenQASM 3 subset",
                        location=_loc(bang_tok.line, bang_tok.col),
                    )
                bname_tok = self._expect("IDENT")
                b_idx = self._parse_optional_index()
                op_tok = self._peek()
                if op_tok.kind in _UNSUPPORTED_PRED_OPS:
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        f"Unsupported predicate operator {op_tok.value!r} in 'if'",
                        location=_loc(op_tok.line, op_tok.col),
                    )
                if op_tok.kind == "PUNCT" and op_tok.value == ")":
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        "Bare boolean 'if' predicate is unsupported; use '== 1' or '== true'",
                        location=_loc(bname_tok.line, bname_tok.col),
                    )
                self._expect("EQEQ", "==")
                val_tok = self._peek()
                pred_lit: Literal["1", "true"]
                if val_tok.kind == "INT" and val_tok.value == "1":
                    pred_lit = "1"
                    self._advance()
                elif val_tok.kind == "IDENT" and val_tok.value == "true":
                    pred_lit = "true"
                    self._advance()
                elif val_tok.kind in ("INT", "REAL") or (
                    val_tok.kind == "IDENT" and val_tok.value == "false"
                ):
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            f"Unsupported comparison value {val_tok.value!r} in 'if'; "
                            "only '== 1' or '== true' is permitted"
                        ),
                        location=_loc(val_tok.line, val_tok.col),
                    )
                elif val_tok.kind == "MINUS":
                    self._advance()
                    mag_tok = self._peek()
                    if mag_tok.kind in ("INT", "REAL"):
                        raise FrontendError(
                            "FRONTEND_UNSUPPORTED_QASM",
                            (
                                f"Unsupported comparison value '-{mag_tok.value}' in 'if'; "
                                "only '== 1' or '== true' is permitted"
                            ),
                            location=_loc(val_tok.line, val_tok.col),
                        )
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Expected '1' or 'true' after '==', got {val_tok.value!r}",
                        location=_loc(val_tok.line, val_tok.col),
                    )
                else:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Expected '1' or 'true' after '==', got {val_tok.value!r}",
                        location=_loc(val_tok.line, val_tok.col),
                    )
                after_val = self._peek()
                if after_val.kind in _UNSUPPORTED_PRED_OPS:
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        f"Compound predicate operator {after_val.value!r} is unsupported in 'if'",
                        location=_loc(after_val.line, after_val.col),
                    )
                self._expect("PUNCT", ")")

                bit_ref = Qasm3BitRef(bname_tok.value, b_idx, bname_tok.line, bname_tok.col)
                self._validate_bit_ref(bit_ref, qubits, bits)

                body_stmts: list[Qasm3GateStmt] = []
                if self._peek().kind == "PUNCT" and self._peek().value == "{":
                    open_brace = self._advance()
                    is_block = True
                    while not (self._peek().kind == "PUNCT" and self._peek().value == "}"):
                        if self._peek().kind == "EOF":
                            eof_tok = self._peek()
                            raise FrontendError(
                                "FRONTEND_PARSE_ERROR",
                                "Unterminated '{' block in 'if' statement",
                                location=_loc(eof_tok.line, eof_tok.col),
                            )
                        body_stmts.append(self._parse_single_if_clifford(qubits, bits))
                    self._expect("PUNCT", "}")
                    if not body_stmts:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            "Empty 'if {}' block is invalid",
                            location=_loc(open_brace.line, open_brace.col),
                        )
                else:
                    is_block = False
                    body_stmts.append(self._parse_single_if_clifford(qubits, bits))

                statements.append(
                    Qasm3IfStmt(
                        bit_ref=bit_ref,
                        predicate_literal=pred_lit,
                        body=tuple(body_stmts),
                        is_block=is_block,
                        line=tok.line,
                        col=tok.col,
                    )
                )
                continue

            if kw in _UNSUPPORTED_KEYWORDS:
                if kw == "measure":
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            "Statement 'measure' is unsupported because the closed 5-op "
                            "ltc v1.0 dialect has no 'ltc.measure' op"
                        ),
                        location=_loc(tok.line, tok.col),
                    )
                if kw == "reset":
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            "Statement 'reset' is unsupported because the closed 5-op "
                            "ltc v1.0 dialect has no 'ltc.reset' op"
                        ),
                        location=_loc(tok.line, tok.col),
                    )
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Statement or modifier {kw!r} is unsupported in the constrained OpenQASM 3 subset",
                    location=_loc(tok.line, tok.col),
                )

            if self._check_measurement_assignment_ahead():
                self._handle_assignment_ahead()

            gate_tok = self._advance()
            if self._peek().kind == "PUNCT" and self._peek().value == "(":
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Parametric gate {gate_tok.value!r} is unsupported in OpenQASM 3 subset",
                    location=_loc(gate_tok.line, gate_tok.col),
                )
            if self._peek().kind == "AT":
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Gate modifier {gate_tok.value!r} '@' is unsupported in OpenQASM 3 subset",
                    location=_loc(gate_tok.line, gate_tok.col),
                )

            if gate_tok.value == "cx":
                self._count_statement(gate_tok.line, gate_tok.col)
                q0_tok = self._expect("IDENT")
                i0 = self._parse_optional_index()
                self._expect("PUNCT", ",")
                q1_tok = self._expect("IDENT")
                i1 = self._parse_optional_index()
                if self._peek().kind == "PUNCT" and self._peek().value == ",":
                    extra = self._peek()
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        "Gate 'cx' expects exactly 2 operands",
                        location=_loc(extra.line, extra.col),
                    )
                self._expect("PUNCT", ";")
                r0 = Qasm3QubitRef(q0_tok.value, i0, q0_tok.line, q0_tok.col)
                r1 = Qasm3QubitRef(q1_tok.value, i1, q1_tok.line, q1_tok.col)
                self._validate_qubit_ref(r0, qubits, bits)
                self._validate_qubit_ref(r1, qubits, bits)
                if (r0.name, r0.index) == (r1.name, r1.index):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Self-targeted cx on {r0.name}"
                        f"{'' if r0.index is None else f'[{r0.index}]'} is invalid",
                        location=_loc(gate_tok.line, gate_tok.col),
                    )
                statements.append(Qasm3GateStmt("cx", (r0, r1), gate_tok.line, gate_tok.col))
                continue

            if gate_tok.value in _SUPPORTED_SINGLE_QUBIT_GATES:
                self._count_statement(gate_tok.line, gate_tok.col)
                q0_tok = self._expect("IDENT")
                i0 = self._parse_optional_index()
                if self._peek().kind == "PUNCT" and self._peek().value == ",":
                    extra = self._peek()
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Single-qubit gate {gate_tok.value!r} expects exactly 1 operand",
                        location=_loc(extra.line, extra.col),
                    )
                self._expect("PUNCT", ";")
                r0 = Qasm3QubitRef(q0_tok.value, i0, q0_tok.line, q0_tok.col)
                self._validate_qubit_ref(r0, qubits, bits)
                statements.append(Qasm3GateStmt(gate_tok.value, (r0,), gate_tok.line, gate_tok.col))
                continue

            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                (
                    f"Gate or statement {gate_tok.value!r} is unsupported in the constrained "
                    "OpenQASM 3 subset"
                ),
                location=_loc(gate_tok.line, gate_tok.col),
            )

        if total_qubits < 1:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                "OpenQASM 3 program must declare at least one 'qubit'",
            )

        return Qasm3Program(
            version=version,
            include=include,
            qubits=qubits,
            bits=bits,
            statements=tuple(statements),
        )


def parse_qasm3(text: str) -> Qasm3Program:
    """Lex and parse the constrained acyclic OpenQASM 3.0 subset without regex."""
    _check_source_utf8_bytes(text)
    tokens = _tokenize(text)
    return _Qasm3Parser(tokens).parse()


def load_qasm3_file(path: Path | str) -> Qasm3Program:
    """Read at most MAX_QASM3_BYTES + 1 raw bytes, enforce byte cap before decode, and parse."""
    p = Path(path)
    try:
        with p.open("rb") as handle:
            raw_bytes = handle.read(MAX_QASM3_BYTES + 1)
    except OSError as exc:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"Failed to read OpenQASM 3 file {p}: {exc}",
            location=str(p),
        ) from exc
    if len(raw_bytes) > MAX_QASM3_BYTES:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"OpenQASM 3 file exceeds MAX_QASM3_BYTES ({MAX_QASM3_BYTES})",
            location=str(p),
        )
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"OpenQASM 3 file {p} is not valid UTF-8 text: {exc}",
            location=str(p),
        ) from exc
    return parse_qasm3(text)


def _validate_reg_map(
    reg_kind: Literal["qubit", "bit"],
    reg_map: object,
    seen_names: set[str],
    total_cap: int,
) -> int:
    if not isinstance(reg_map, dict):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"program.{reg_kind}s must be a dict, got {type(reg_map).__name__}",
        )
    total = 0
    for name, spec in reg_map.items():
        if not _is_valid_ascii_ident(name):
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"{reg_kind} name must be an ASCII identifier, got {name!r}",
            )
        if name in _QASM3_RESERVED_WORDS:
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Reserved keyword or gate name {name!r} cannot be a register",
            )
        if name in seen_names:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Duplicate register declaration {name!r}",
            )
        seen_names.add(name)
        if not isinstance(spec, tuple) or len(spec) != 2:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"program.{reg_kind}s[{name!r}] must be (is_array, size)",
            )
        is_array, size = spec
        if not isinstance(is_array, bool):
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"{reg_kind} {name!r} is_array must be bool, got {is_array!r}",
            )
        if not _is_plain_int(size) or size < 1 or size > MAX_QASM3_REGISTER_SIZE:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"{reg_kind} {name!r} size must be in [1, {MAX_QASM3_REGISTER_SIZE}], got {size!r}",
            )
        if is_array is False and size != 1:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Scalar {reg_kind} {name!r} must have size == 1, got {size}",
            )
        total += size
        if total > total_cap:
            cap_name = "MAX_QASM3_TOTAL_QUBITS" if reg_kind == "qubit" else "MAX_QASM3_TOTAL_CBITS"
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                f"Total {reg_kind}s exceed {cap_name} ({total_cap})",
            )
    return total


def _validate_ast_loc(line: object, col: object, context: str) -> None:
    if (
        not isinstance(line, int)
        or isinstance(line, bool)
        or not isinstance(col, int)
        or isinstance(col, bool)
        or line < 1
        or col < 1
    ):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"{context} line and col must be positive integers, got line={line!r}, col={col!r}",
        )


def _validate_ast_qubit_ref(
    ref: object,
    declared_qubits: dict[str, tuple[bool, int]],
    declared_bits: dict[str, tuple[bool, int]],
) -> None:
    if not isinstance(ref, Qasm3QubitRef):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected Qasm3QubitRef, got {type(ref).__name__}",
        )
    _validate_ast_loc(ref.line, ref.col, "Qasm3QubitRef")
    if not _is_valid_ascii_ident(ref.name):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Invalid qubit reference identifier {ref.name!r}",
        )
    if ref.name in declared_bits:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Classical bit register {ref.name!r} cannot be used as a qubit operand",
        )
    if ref.name not in declared_qubits:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Undeclared or used-before-declaration quantum register {ref.name!r}",
        )
    if ref.index is not None and not _is_plain_int(ref.index):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Qubit index must be plain int or None, got {ref.index!r}",
        )
    is_array, size = declared_qubits[ref.name]
    if not is_array and ref.index is not None:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Scalar qubit {ref.name!r} cannot be indexed",
        )
    if is_array and ref.index is None:
        raise FrontendError(
            "FRONTEND_UNSUPPORTED_QASM",
            f"Unindexed qubit array broadcast {ref.name!r} is unsupported in OpenQASM 3 subset",
        )
    if is_array and ref.index is not None and (ref.index < 0 or ref.index >= size):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Qubit index {ref.name}[{ref.index}] out of range [0, {size})",
        )


def _validate_ast_bit_ref(
    ref: object,
    declared_qubits: dict[str, tuple[bool, int]],
    declared_bits: dict[str, tuple[bool, int]],
) -> None:
    if not isinstance(ref, Qasm3BitRef):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected Qasm3BitRef, got {type(ref).__name__}",
        )
    _validate_ast_loc(ref.line, ref.col, "Qasm3BitRef")
    if not _is_valid_ascii_ident(ref.name):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Invalid bit reference identifier {ref.name!r}",
        )
    if ref.name in declared_qubits:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Quantum register {ref.name!r} cannot be used in an 'if' classical condition",
        )
    if ref.name not in declared_bits:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Undeclared or used-before-declaration classical bit register {ref.name!r}",
        )
    if ref.index is not None and not _is_plain_int(ref.index):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Bit index must be plain int or None, got {ref.index!r}",
        )
    is_array, size = declared_bits[ref.name]
    if not is_array and ref.index is not None:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Scalar bit {ref.name!r} cannot be indexed",
        )
    if is_array and ref.index is None:
        raise FrontendError(
            "FRONTEND_UNSUPPORTED_QASM",
            f"Unindexed bit array {ref.name!r} in 'if' is unsupported; index a single bit",
        )
    if is_array and ref.index is not None and (ref.index < 0 or ref.index >= size):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Bit index {ref.name}[{ref.index}] out of range [0, {size})",
        )


def _validate_qasm3_program(program: Qasm3Program) -> None:
    if not isinstance(program, Qasm3Program):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"Expected Qasm3Program, got {type(program).__name__}",
        )
    if program.version not in ("3", "3.0"):
        raise FrontendError(
            "FRONTEND_UNSUPPORTED_QASM",
            f"Only 'OPENQASM 3;' or 'OPENQASM 3.0;' is supported, got {program.version!r}",
        )
    if program.include is not None and program.include != "stdgates.inc":
        raise FrontendError(
            "FRONTEND_UNSUPPORTED_QASM",
            f"Unsupported include {program.include!r}; only 'stdgates.inc' is permitted",
        )
    if not isinstance(program.statements, tuple):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"program.statements must be a tuple, got {type(program.statements).__name__}",
        )

    seen_names: set[str] = set()
    total_qubits = _validate_reg_map("qubit", program.qubits, seen_names, MAX_QASM3_TOTAL_QUBITS)
    _validate_reg_map("bit", program.bits, seen_names, MAX_QASM3_TOTAL_CBITS)
    if total_qubits < 1:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "OpenQASM 3 program must declare at least one 'qubit'",
        )

    declared_qubits: dict[str, tuple[bool, int]] = {}
    declared_bits: dict[str, tuple[bool, int]] = {}
    qubit_decls_order: list[tuple[str, tuple[bool, int]]] = []
    bit_decls_order: list[tuple[str, tuple[bool, int]]] = []
    stmt_count = 0

    def inc_stmt() -> None:
        nonlocal stmt_count
        stmt_count += 1
        if stmt_count > MAX_QASM3_STATEMENTS:
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Statement count exceeds MAX_QASM3_STATEMENTS ({MAX_QASM3_STATEMENTS})",
            )

    for stmt in program.statements:
        if isinstance(stmt, Qasm3RegDecl):
            inc_stmt()
            _validate_ast_loc(stmt.line, stmt.col, "Qasm3RegDecl")
            if stmt.kind not in ("qubit", "bit"):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Unsupported register declaration kind {stmt.kind!r}",
                )
            if not _is_valid_ascii_ident(stmt.name):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"{stmt.kind} name must be an ASCII identifier, got {stmt.name!r}",
                )
            if stmt.name in _QASM3_RESERVED_WORDS:
                raise FrontendError(
                    "FRONTEND_PARSE_ERROR",
                    f"Reserved keyword or gate name {stmt.name!r} cannot be a register",
                )
            if not isinstance(stmt.is_array, bool):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"{stmt.kind} {stmt.name!r} is_array must be bool, got {stmt.is_array!r}",
                )
            if not _is_plain_int(stmt.size) or stmt.size < 1 or stmt.size > MAX_QASM3_REGISTER_SIZE:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    (
                        f"{stmt.kind} {stmt.name!r} size must be in "
                        f"[1, {MAX_QASM3_REGISTER_SIZE}], got {stmt.size!r}"
                    ),
                )
            if stmt.is_array is False and stmt.size != 1:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Scalar {stmt.kind} {stmt.name!r} must have size == 1, got {stmt.size}",
                )
            if stmt.name in declared_qubits or stmt.name in declared_bits:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Duplicate register declaration {stmt.name!r}",
                )
            spec = (stmt.is_array, stmt.size)
            if stmt.kind == "qubit":
                declared_qubits[stmt.name] = spec
                qubit_decls_order.append((stmt.name, spec))
            else:
                declared_bits[stmt.name] = spec
                bit_decls_order.append((stmt.name, spec))
        elif isinstance(stmt, Qasm3GateStmt):
            inc_stmt()
            _validate_ast_loc(stmt.line, stmt.col, "Qasm3GateStmt")
            if not isinstance(stmt.gate, str):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Qasm3GateStmt.gate must be str, got {type(stmt.gate).__name__}",
                )
            if stmt.gate == "cx":
                if not isinstance(stmt.qubits, tuple):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Gate 'cx' qubits must be a tuple, got {type(stmt.qubits).__name__}",
                    )
                if len(stmt.qubits) != 2:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Gate 'cx' expects exactly 2 operands, got {len(stmt.qubits)}",
                    )
                _validate_ast_qubit_ref(stmt.qubits[0], declared_qubits, declared_bits)
                _validate_ast_qubit_ref(stmt.qubits[1], declared_qubits, declared_bits)
                r0, r1 = stmt.qubits
                if (r0.name, r0.index) == (r1.name, r1.index):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Self-targeted cx on {r0.name} is invalid",
                    )
            elif stmt.gate in _SUPPORTED_SINGLE_QUBIT_GATES:
                if not isinstance(stmt.qubits, tuple):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        (
                            f"Single-qubit gate {stmt.gate!r} qubits must be a tuple, "
                            f"got {type(stmt.qubits).__name__}"
                        ),
                    )
                if len(stmt.qubits) != 1:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        (
                            f"Single-qubit gate {stmt.gate!r} expects exactly 1 operand, "
                            f"got {len(stmt.qubits)}"
                        ),
                    )
                _validate_ast_qubit_ref(stmt.qubits[0], declared_qubits, declared_bits)
            else:
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Gate {stmt.gate!r} is unsupported in the constrained OpenQASM 3 subset",
                )
        elif isinstance(stmt, Qasm3IfStmt):
            inc_stmt()
            _validate_ast_loc(stmt.line, stmt.col, "Qasm3IfStmt")
            if not isinstance(stmt.is_block, bool):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Qasm3IfStmt.is_block must be bool, got {stmt.is_block!r}",
                )
            if stmt.predicate_literal not in ("1", "true"):
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Unsupported predicate literal {stmt.predicate_literal!r} in 'if'",
                )
            _validate_ast_bit_ref(stmt.bit_ref, declared_qubits, declared_bits)
            if not isinstance(stmt.body, tuple) or not stmt.body:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    "Empty 'if {}' block is invalid",
                )
            if stmt.is_block is False and len(stmt.body) != 1:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    "Single-statement Qasm3IfStmt (is_block=False) must have len(body) == 1",
                )
            for raw_body_stmt in stmt.body:
                body_item: object = raw_body_stmt
                inc_stmt()
                if isinstance(body_item, Qasm3IfStmt):
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        "Nested 'if' statement is unsupported (MAX_QASM3_BLOCK_DEPTH = 1)",
                    )
                if isinstance(body_item, Qasm3RegDecl):
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        f"Declaration {body_item.kind!r} is forbidden inside an 'if' body",
                    )
                if not isinstance(body_item, Qasm3GateStmt):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Unsupported statement type {type(body_item).__name__!r} inside 'if' body",
                    )
                _validate_ast_loc(body_item.line, body_item.col, "Qasm3GateStmt")
                if not isinstance(body_item.gate, str):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Qasm3GateStmt.gate must be str, got {type(body_item.gate).__name__}",
                    )
                if body_item.gate not in _SINGLE_QUBIT_CLIFFORD_MAP:
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            f"Gate {body_item.gate!r} inside 'if' must be a single-qubit Clifford "
                            f"gate in {sorted(_SINGLE_QUBIT_CLIFFORD_MAP)}"
                        ),
                    )
                if not isinstance(body_item.qubits, tuple):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        (
                            f"Single-qubit gate {body_item.gate!r} qubits must be a tuple, "
                            f"got {type(body_item.qubits).__name__}"
                        ),
                    )
                if len(body_item.qubits) != 1:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        (
                            f"Single-qubit gate {body_item.gate!r} expects exactly 1 operand, "
                            f"got {len(body_item.qubits)}"
                        ),
                    )
                _validate_ast_qubit_ref(body_item.qubits[0], declared_qubits, declared_bits)
        else:
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Unsupported OpenQASM 3 statement type {type(stmt).__name__!r}",
            )

    if list(program.qubits.items()) != qubit_decls_order:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "program.qubits keys and order must match Qasm3RegDecl qubit statements exactly",
        )
    if list(program.bits.items()) != bit_decls_order:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "program.bits keys and order must match Qasm3RegDecl bit statements exactly",
        )


def lower_qasm3_to_pbc(
    program: Qasm3Program,
    *,
    circuit_name: str,
    num_components: int = 2,
    default_max_sink_cyc: int = 9,
) -> tuple[PbcCircuit, dict[str, JsonValue]]:
    """Lower a Qasm3Program into a PbcCircuit and pbc_circuit_v1 dict (no source_provenance)."""
    if not _is_valid_ascii_ident(circuit_name):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"circuit_name must match identifier [A-Za-z_][A-Za-z0-9_]*, got {circuit_name!r}",
        )
    if not _is_plain_int(num_components) or num_components < 1:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"num_components must be >= 1, got {num_components!r}",
        )
    if not _is_plain_int(default_max_sink_cyc) or default_max_sink_cyc < 0:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"default_max_sink_cyc must be >= 0, got {default_max_sink_cyc!r}",
        )

    _validate_qasm3_program(program)

    q_offsets: dict[str, int] = {}
    q_total = 0
    for name, (_, size) in program.qubits.items():
        q_offsets[name] = q_total
        q_total += size

    c_offsets: dict[str, int] = {}
    c_total = 0
    for name, (_, size) in program.bits.items():
        c_offsets[name] = c_total
        c_total += size

    qubit_components = _contiguous_qubit_components(q_total, num_components)
    ops: list[PbcOp] = []
    epoch_barriers: list[EpochBarrier] = []

    def resolve_qubit(ref: Qasm3QubitRef) -> int:
        return q_offsets[ref.name] + (0 if ref.index is None else ref.index)

    def resolve_bit(ref: Qasm3BitRef) -> int:
        return c_offsets[ref.name] + (0 if ref.index is None else ref.index)

    for stmt in program.statements:
        if isinstance(stmt, Qasm3GateStmt):
            if stmt.gate == "cx":
                ctrl = resolve_qubit(stmt.qubits[0])
                tgt = resolve_qubit(stmt.qubits[1])
                ops.append(
                    PbcRemoteSeamMergeOp(
                        op="remote_seam_merge",
                        control_qubit=ctrl,
                        target_qubit=tgt,
                        branch_class="hard_barrier",
                    )
                )
            elif stmt.gate in _NON_CLIFFORD_T_GATES:
                q = resolve_qubit(stmt.qubits[0])
                ops.append(PbcTInjectOp(op="t_inject", qubit=q, branch_class="hard_barrier"))
                ops.append(
                    PbcCondCliffordOp(
                        op="cond_clifford",
                        qubit=q,
                        gate=_NON_CLIFFORD_T_GATES[stmt.gate],
                        branch_class="hard_barrier",
                        cond_source="last_t_inject",
                    )
                )
            elif stmt.gate in _PAULI_GATES:
                q = resolve_qubit(stmt.qubits[0])
                ops.append(
                    PbcPatchRotateOp(
                        op="patch_rotate",
                        qubit=q,
                        branch_class="pauli_deferred",
                    )
                )
            elif stmt.gate in _SINKABLE_CLIFFORD_GATES:
                q = resolve_qubit(stmt.qubits[0])
                ops.append(
                    PbcPatchRotateOp(
                        op="patch_rotate",
                        qubit=q,
                        branch_class="clifford_sinkable",
                        max_sink_cyc=default_max_sink_cyc,
                    )
                )
        elif isinstance(stmt, Qasm3IfStmt):
            cbit = resolve_bit(stmt.bit_ref)
            seen_barrier_comps: set[int] = set()
            for body_stmt in stmt.body:
                q = resolve_qubit(body_stmt.qubits[0])
                comp_id = qubit_components[q]
                op_idx = len(ops)
                ops.append(
                    PbcCondCliffordOp(
                        op="cond_clifford",
                        qubit=q,
                        gate=_SINGLE_QUBIT_CLIFFORD_MAP[body_stmt.gate],
                        branch_class="hard_barrier",
                        cond_source="cbit",
                        cbit=cbit,
                    )
                )
                if comp_id not in seen_barrier_comps:
                    seen_barrier_comps.add(comp_id)
                    epoch_barriers.append(
                        EpochBarrier(
                            op_index=op_idx,
                            component_id=comp_id,
                            epoch_id=len(epoch_barriers) + 1,
                        )
                    )

    if not ops:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "OpenQASM 3 program contains zero lowerable quantum gate operations",
        )

    circuit = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name=circuit_name,
        num_qubits=q_total,
        num_cbits=c_total,
        qubit_components=qubit_components,
        ops=tuple(ops),
        epoch_barriers=tuple(epoch_barriers),
        source_provenance="pbc_direct",
    )
    pbc_dict = _pbc_to_json_dict(circuit)
    pbc_dict.pop("source_provenance", None)
    return circuit, pbc_dict


__all__ = [
    "MAX_QASM3_BLOCK_DEPTH",
    "MAX_QASM3_BYTES",
    "MAX_QASM3_INT_DIGITS",
    "MAX_QASM3_REGISTER_SIZE",
    "MAX_QASM3_STATEMENTS",
    "MAX_QASM3_TOKENS",
    "MAX_QASM3_TOTAL_CBITS",
    "MAX_QASM3_TOTAL_QUBITS",
    "Qasm3BitRef",
    "Qasm3GateStmt",
    "Qasm3IfStmt",
    "Qasm3Program",
    "Qasm3QubitRef",
    "Qasm3RegDecl",
    "Qasm3Statement",
    "load_qasm3_file",
    "lower_qasm3_to_pbc",
    "parse_qasm3",
]
