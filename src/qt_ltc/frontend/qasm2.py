from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from qt_ltc.core.jcs_hash import MAX_SAFE_INT, JsonValue
from qt_ltc.frontend.types import (
    EpochBarrier,
    FrontendError,
    PbcCircuit,
    PbcCondCliffordOp,
    PbcOp,
    PbcPatchRotateOp,
    PbcRemoteSeamMergeOp,
    PbcTInjectOp,
    QasmGateStmt,
    QasmIfStmt,
    QasmProgram,
    QasmRegDecl,
    QasmStatement,
)

MAX_QASM_INT_DIGITS: int = 16
MAX_QASM_REGISTER_SIZE: int = 4096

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


@dataclass(frozen=True, slots=True)
class _Token:
    kind: Literal["IDENT", "INT", "REAL", "STRING", "ARROW", "EQEQ", "PUNCT", "EOF"]
    value: str
    line: int
    col: int


def _loc(line: int, col: int) -> str:
    return f"line {line}, col {col}"


def _is_ascii_alpha(ch: str) -> bool:
    return ("A" <= ch <= "Z") or ("a" <= ch <= "z")


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_ascii_ident_start(ch: str) -> bool:
    return _is_ascii_alpha(ch) or ch == "_"


def _is_ascii_ident_char(ch: str) -> bool:
    return _is_ascii_alpha(ch) or _is_ascii_digit(ch) or ch == "_"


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

        tok_line, tok_col = line, col

        if ch == "-" and i + 1 < n and source[i + 1] == ">":
            tokens.append(_Token("ARROW", "->", tok_line, tok_col))
            advance(2)
            continue

        if ch == "=" and i + 1 < n and source[i + 1] == "=":
            tokens.append(_Token("EQEQ", "==", tok_line, tok_col))
            advance(2)
            continue

        if ch in ";,[](){}":
            tokens.append(_Token("PUNCT", ch, tok_line, tok_col))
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
            tokens.append(_Token("STRING", "".join(chars), tok_line, tok_col))
            continue

        if _is_ascii_ident_start(ch):
            start = i
            while i < n and _is_ascii_ident_char(source[i]):
                advance()
            tokens.append(_Token("IDENT", source[start:i], tok_line, tok_col))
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
                tokens.append(_Token("REAL", source[start:i], tok_line, tok_col))
            else:
                lit = source[start:i]
                if len(lit) > MAX_QASM_INT_DIGITS:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Integer literal exceeds maximum length of {MAX_QASM_INT_DIGITS} digits",
                        location=_loc(tok_line, tok_col),
                    )
                if int(lit) > MAX_SAFE_INT:
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Integer literal {lit} exceeds MAX_SAFE_INT ({MAX_SAFE_INT})",
                        location=_loc(tok_line, tok_col),
                    )
                tokens.append(_Token("INT", lit, tok_line, tok_col))
            continue

        raise FrontendError(
            "FRONTEND_PARSE_ERROR",
            f"Unexpected character {ch!r}",
            location=_loc(tok_line, tok_col),
        )

    tokens.append(_Token("EOF", "", line, col))
    return tokens


class _Qasm2Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self._tokens = tokens
        self._pos = 0

    def _peek(self) -> _Token:
        return self._tokens[self._pos]

    def _advance(self) -> _Token:
        tok = self._tokens[self._pos]
        self._pos += 1
        return tok

    def _expect(self, kind: str, value: str | None = None) -> _Token:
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

    def _parse_indexed_arg(self) -> tuple[str, int, int, int]:
        name_tok = self._expect("IDENT")
        self._expect("PUNCT", "[")
        idx_tok = self._expect("INT")
        self._expect("PUNCT", "]")
        return name_tok.value, int(idx_tok.value), name_tok.line, name_tok.col

    def parse(self) -> QasmProgram:
        header_tok = self._expect("IDENT", "OPENQASM")
        ver_tok = self._peek()
        if ver_tok.kind != "REAL" or ver_tok.value != "2.0":
            if ver_tok.kind in ("INT", "REAL"):
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Only 'OPENQASM 2.0;' is supported, got {ver_tok.value!r}",
                    location=_loc(ver_tok.line, ver_tok.col),
                )
            raise FrontendError(
                "FRONTEND_PARSE_ERROR",
                f"Expected OPENQASM version '2.0', got {ver_tok.value!r}",
                location=_loc(ver_tok.line, ver_tok.col),
            )
        self._advance()
        self._expect("PUNCT", ";")

        includes: list[str] = []
        qregs: dict[str, int] = {}
        cregs: dict[str, int] = {}
        statements: list[QasmStatement] = []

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
                if inc_tok.value != "qelib1.inc":
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        f"Unsupported include {inc_tok.value!r}; only 'qelib1.inc' is permitted",
                        location=_loc(inc_tok.line, inc_tok.col),
                    )
                includes.append(inc_tok.value)
                continue

            if kw in ("qreg", "creg"):
                self._advance()
                reg_kind: Literal["qreg", "creg"] = "qreg" if kw == "qreg" else "creg"
                name_tok = self._expect("IDENT")
                self._expect("PUNCT", "[")
                size_tok = self._expect("INT")
                self._expect("PUNCT", "]")
                self._expect("PUNCT", ";")
                size = int(size_tok.value)
                if size < 1 or size > MAX_QASM_REGISTER_SIZE:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        (
                            f"{reg_kind} {name_tok.value!r} size must be in "
                            f"[1, {MAX_QASM_REGISTER_SIZE}], got {size}"
                        ),
                        location=_loc(size_tok.line, size_tok.col),
                    )
                if name_tok.value in qregs or name_tok.value in cregs:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Duplicate register declaration {name_tok.value!r}",
                        location=_loc(name_tok.line, name_tok.col),
                    )
                if reg_kind == "qreg":
                    qregs[name_tok.value] = size
                else:
                    cregs[name_tok.value] = size
                statements.append(QasmRegDecl(reg_kind, name_tok.value, size, tok.line, tok.col))
                continue

            if kw in ("gate", "opaque", "reset"):
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Statement {kw!r} is unsupported in the constrained OpenQASM 2 Clifford+T subset",
                    location=_loc(tok.line, tok.col),
                )

            if kw in ("measure", "barrier"):
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    (
                        f"Statement {kw!r} is unsupported because the closed 5-op ltc v1.0 "
                        f"dialect has no 'ltc.{kw}' op; declare external control bits via 1-bit "
                        "'creg' inputs and use 't'/'tdg' for magic-state t_inject measurement "
                        "feed-forward"
                    ),
                    location=_loc(tok.line, tok.col),
                )

            if kw == "if":
                self._advance()
                self._expect("PUNCT", "(")
                cname_tok = self._expect("IDENT")
                self._expect("EQEQ")
                val_tok = self._expect("INT")
                self._expect("PUNCT", ")")
                gate_tok = self._expect("IDENT")
                if self._peek().kind == "PUNCT" and self._peek().value == "(":
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        f"Parametric gate {gate_tok.value!r} is unsupported in OpenQASM 2 Clifford+T subset",
                        location=_loc(gate_tok.line, gate_tok.col),
                    )
                if gate_tok.value not in _SINGLE_QUBIT_CLIFFORD_MAP:
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        f"Gate {gate_tok.value!r} inside 'if' must be a single-qubit Clifford gate in {sorted(_SINGLE_QUBIT_CLIFFORD_MAP)}",
                        location=_loc(gate_tok.line, gate_tok.col),
                    )
                qname, qidx, ql, qc = self._parse_indexed_arg()
                self._expect("PUNCT", ";")
                if cname_tok.value not in cregs:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Undeclared classical register {cname_tok.value!r} in 'if'",
                        location=_loc(cname_tok.line, cname_tok.col),
                    )
                if cregs[cname_tok.value] != 1:
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            f"Classical register {cname_tok.value!r} has width "
                            f"{cregs[cname_tok.value]}; 'ltc.cond_clifford' accepts only a "
                            "single positive i1 operand (declare a 1-bit creg)"
                        ),
                        location=_loc(cname_tok.line, cname_tok.col),
                    )
                cval = int(val_tok.value)
                if cval != 1:
                    raise FrontendError(
                        "FRONTEND_UNSUPPORTED_QASM",
                        (
                            f"Comparison value {cval} in 'if ({cname_tok.value} == {cval})' is "
                            "unsupported; 'ltc.cond_clifford' accepts only positive single-bit "
                            "equality '== 1' on an i1 operand"
                        ),
                        location=_loc(val_tok.line, val_tok.col),
                    )
                if qname not in qregs:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Undeclared quantum register {qname!r}",
                        location=_loc(ql, qc),
                    )
                if qidx < 0 or qidx >= qregs[qname]:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Qubit index {qname}[{qidx}] out of range [0, {qregs[qname]})",
                        location=_loc(ql, qc),
                    )
                statements.append(
                    QasmIfStmt(
                        creg=cname_tok.value,
                        value=cval,
                        gate=gate_tok.value,
                        qreg=qname,
                        qidx=qidx,
                        line=tok.line,
                        col=tok.col,
                    )
                )
                continue

            # Regular gate application
            gate_tok = self._advance()
            if self._peek().kind == "PUNCT" and self._peek().value == "(":
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Parametric gate {gate_tok.value!r} is unsupported in the constrained OpenQASM 2 Clifford+T subset",
                    location=_loc(gate_tok.line, gate_tok.col),
                )
            if gate_tok.value == "cx":
                q0, i0, l0, c0 = self._parse_indexed_arg()
                self._expect("PUNCT", ",")
                q1, i1, l1, c1 = self._parse_indexed_arg()
                self._expect("PUNCT", ";")
                for reg, idx, rl, rc in ((q0, i0, l0, c0), (q1, i1, l1, c1)):
                    if reg not in qregs:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            f"Undeclared quantum register {reg!r}",
                            location=_loc(rl, rc),
                        )
                    if idx < 0 or idx >= qregs[reg]:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            f"Qubit index {reg}[{idx}] out of range [0, {qregs[reg]})",
                            location=_loc(rl, rc),
                        )
                if (q0, i0) == (q1, i1):
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Self-targeted cx on {q0}[{i0}] is invalid",
                        location=_loc(gate_tok.line, gate_tok.col),
                    )
                statements.append(
                    QasmGateStmt("cx", ((q0, i0), (q1, i1)), gate_tok.line, gate_tok.col)
                )
                continue

            if gate_tok.value in _SUPPORTED_SINGLE_QUBIT_GATES:
                q0, i0, l0, c0 = self._parse_indexed_arg()
                if self._peek().kind == "PUNCT" and self._peek().value == ",":
                    extra_tok = self._peek()
                    raise FrontendError(
                        "FRONTEND_PARSE_ERROR",
                        f"Single-qubit gate {gate_tok.value!r} expects exactly 1 operand",
                        location=_loc(extra_tok.line, extra_tok.col),
                    )
                self._expect("PUNCT", ";")
                if q0 not in qregs:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Undeclared quantum register {q0!r}",
                        location=_loc(l0, c0),
                    )
                if i0 < 0 or i0 >= qregs[q0]:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Qubit index {q0}[{i0}] out of range [0, {qregs[q0]})",
                        location=_loc(l0, c0),
                    )
                statements.append(
                    QasmGateStmt(gate_tok.value, ((q0, i0),), gate_tok.line, gate_tok.col)
                )
                continue

            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Gate or statement {gate_tok.value!r} is unsupported in the constrained OpenQASM 2 Clifford+T subset",
                location=_loc(gate_tok.line, gate_tok.col),
            )

        if not qregs:
            raise FrontendError(
                "FRONTEND_VALIDATION_ERROR",
                "OpenQASM 2 program must declare at least one 'qreg'",
                location=_loc(header_tok.line, header_tok.col),
            )

        return QasmProgram(
            version="2.0",
            includes=tuple(includes),
            qregs=qregs,
            cregs=cregs,
            statements=tuple(statements),
        )


def parse_qasm2(text: str) -> QasmProgram:
    """Lex and parse the constrained acyclic OpenQASM 2 Clifford+T subset without regex."""
    tokens = _tokenize(text)
    return _Qasm2Parser(tokens).parse()


def _contiguous_qubit_components(num_qubits: int, num_components: int) -> tuple[int, ...]:
    c_eff = min(max(1, num_components), num_qubits)
    base, rem = divmod(num_qubits, c_eff)
    result: list[int] = []
    for cid in range(c_eff):
        count = base + (1 if cid < rem else 0)
        result.extend([cid] * count)
    return tuple(result)


def _pbc_to_json_dict(circuit: PbcCircuit) -> dict[str, JsonValue]:
    ops_list: list[JsonValue] = []
    for op in circuit.ops:
        if isinstance(op, PbcPatchRotateOp):
            entry: dict[str, JsonValue] = {
                "op": "patch_rotate",
                "qubit": op.qubit,
                "branch_class": op.branch_class,
            }
            if op.max_sink_cyc is not None:
                entry["max_sink_cyc"] = op.max_sink_cyc
            ops_list.append(entry)
        elif isinstance(op, PbcRemoteSeamMergeOp):
            entry = {
                "op": "remote_seam_merge",
                "control_qubit": op.control_qubit,
                "target_qubit": op.target_qubit,
                "branch_class": op.branch_class,
            }
            if op.seam_d is not None:
                entry["seam_d"] = op.seam_d
            if op.max_sink_cyc is not None:
                entry["max_sink_cyc"] = op.max_sink_cyc
            ops_list.append(entry)
        elif isinstance(op, PbcTInjectOp):
            entry = {
                "op": "t_inject",
                "qubit": op.qubit,
                "branch_class": op.branch_class,
            }
            if op.result_cbit is not None:
                entry["result_cbit"] = op.result_cbit
            if op.max_sink_cyc is not None:
                entry["max_sink_cyc"] = op.max_sink_cyc
            ops_list.append(entry)
        elif isinstance(op, PbcCondCliffordOp):
            entry = {
                "op": "cond_clifford",
                "qubit": op.qubit,
                "gate": op.gate,
                "cond_source": op.cond_source,
                "branch_class": op.branch_class,
            }
            if op.cbit is not None:
                entry["cbit"] = op.cbit
            if op.max_sink_cyc is not None:
                entry["max_sink_cyc"] = op.max_sink_cyc
            ops_list.append(entry)
        else:
            entry = {
                "op": "code_convert",
                "qubit": op.qubit,
                "src_d": op.src_d,
                "dst_d": op.dst_d,
                "dst_orient": op.dst_orient,
                "branch_class": op.branch_class,
            }
            if op.max_sink_cyc is not None:
                entry["max_sink_cyc"] = op.max_sink_cyc
            ops_list.append(entry)

    out: dict[str, JsonValue] = {
        "schema_version": circuit.schema_version,
        "circuit_name": circuit.circuit_name,
        "num_qubits": circuit.num_qubits,
        "num_cbits": circuit.num_cbits,
        "qubit_components": list(circuit.qubit_components),
        "ops": ops_list,
        "source_provenance": circuit.source_provenance,
    }
    if circuit.epoch_barriers:
        out["epoch_barriers"] = [
            {
                "op_index": b.op_index,
                "component_id": b.component_id,
                "epoch_id": b.epoch_id,
            }
            for b in circuit.epoch_barriers
        ]
    return out


def _is_plain_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_ascii_ident(name: object) -> bool:
    return (
        isinstance(name, str)
        and bool(name)
        and _is_ascii_ident_start(name[0])
        and all(_is_ascii_ident_char(ch) for ch in name)
    )


def _validate_qasm_program(program: QasmProgram) -> None:
    """Validate direct QasmProgram inputs before allocation or lowering."""
    if not isinstance(program.version, str) or program.version != "2.0":
        raise FrontendError(
            "FRONTEND_UNSUPPORTED_QASM",
            f"Only 'OPENQASM 2.0;' is supported, got {program.version!r}",
        )
    includes_raw: object = program.includes
    if isinstance(includes_raw, (str, bytes)) or not isinstance(includes_raw, tuple):
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            f"program.includes must be a tuple of include names, got {type(includes_raw).__name__}",
        )
    for inc in includes_raw:
        if not isinstance(inc, str) or inc != "qelib1.inc":
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Unsupported include {inc!r}; only 'qelib1.inc' is permitted",
            )
    if not program.qregs:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "OpenQASM 2 program must declare at least one 'qreg'",
        )

    seen_regs: set[str] = set()
    for reg_kind, regs in (("qreg", program.qregs), ("creg", program.cregs)):
        for reg_name, size in regs.items():
            if not _is_valid_ascii_ident(reg_name):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"{reg_kind} name must match ASCII identifier [A-Za-z_][A-Za-z0-9_]*, got {reg_name!r}",
                )
            if reg_name in seen_regs:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Duplicate register declaration {reg_name!r}",
                )
            seen_regs.add(reg_name)
            if not _is_plain_int(size) or size < 1 or size > MAX_QASM_REGISTER_SIZE:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"{reg_kind} {reg_name!r} size must be in [1, {MAX_QASM_REGISTER_SIZE}], got {size!r}",
                )

    seen_reg_decls: set[str] = set()
    for stmt in program.statements:
        if isinstance(stmt, QasmRegDecl):
            loc = _loc(stmt.line, stmt.col)
            if stmt.kind not in ("qreg", "creg"):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Unsupported register declaration kind {stmt.kind!r}",
                    location=loc,
                )
            if not _is_valid_ascii_ident(stmt.name):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"{stmt.kind} name must match ASCII identifier [A-Za-z_][A-Za-z0-9_]*, got {stmt.name!r}",
                    location=loc,
                )
            if not _is_plain_int(stmt.size) or stmt.size < 1 or stmt.size > MAX_QASM_REGISTER_SIZE:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"{stmt.kind} {stmt.name!r} size must be in [1, {MAX_QASM_REGISTER_SIZE}], got {stmt.size!r}",
                    location=loc,
                )
            if stmt.name in seen_reg_decls:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Duplicate register declaration {stmt.name!r}",
                    location=loc,
                )
            seen_reg_decls.add(stmt.name)
            target_map = program.qregs if stmt.kind == "qreg" else program.cregs
            other_map = program.cregs if stmt.kind == "qreg" else program.qregs
            if stmt.name in other_map:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Conflicting register declaration {stmt.kind} {stmt.name!r}",
                    location=loc,
                )
            if stmt.name not in target_map or target_map[stmt.name] != stmt.size:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    (
                        f"Register declaration {stmt.kind} {stmt.name}[{stmt.size}] "
                        f"does not match program.{stmt.kind}s"
                    ),
                    location=loc,
                )
        elif isinstance(stmt, QasmGateStmt):
            loc = _loc(stmt.line, stmt.col)
            if stmt.gate == "cx":
                if len(stmt.qubits) != 2:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Gate 'cx' expects exactly 2 operands, got {len(stmt.qubits)}",
                        location=loc,
                    )
                for reg, idx in stmt.qubits:
                    if reg not in program.qregs:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            f"Undeclared quantum register {reg!r}",
                            location=loc,
                        )
                    if not _is_plain_int(idx) or idx < 0 or idx >= program.qregs[reg]:
                        raise FrontendError(
                            "FRONTEND_VALIDATION_ERROR",
                            f"Qubit index {reg}[{idx}] out of range [0, {program.qregs[reg]})",
                            location=loc,
                        )
                if stmt.qubits[0] == stmt.qubits[1]:
                    q0, i0 = stmt.qubits[0]
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Self-targeted cx on {q0}[{i0}] is invalid",
                        location=loc,
                    )
            elif stmt.gate in _SUPPORTED_SINGLE_QUBIT_GATES:
                if len(stmt.qubits) != 1:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Single-qubit gate {stmt.gate!r} expects exactly 1 operand, got {len(stmt.qubits)}",
                        location=loc,
                    )
                reg, idx = stmt.qubits[0]
                if reg not in program.qregs:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Undeclared quantum register {reg!r}",
                        location=loc,
                    )
                if not _is_plain_int(idx) or idx < 0 or idx >= program.qregs[reg]:
                    raise FrontendError(
                        "FRONTEND_VALIDATION_ERROR",
                        f"Qubit index {reg}[{idx}] out of range [0, {program.qregs[reg]})",
                        location=loc,
                    )
            else:
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    f"Gate {stmt.gate!r} is unsupported in the constrained OpenQASM 2 Clifford+T subset",
                    location=loc,
                )
        elif isinstance(stmt, QasmIfStmt):
            loc = _loc(stmt.line, stmt.col)
            if stmt.gate not in _SINGLE_QUBIT_CLIFFORD_MAP:
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    (
                        f"Gate {stmt.gate!r} inside 'if' must be a single-qubit Clifford gate "
                        f"in {sorted(_SINGLE_QUBIT_CLIFFORD_MAP)}"
                    ),
                    location=loc,
                )
            if stmt.creg not in program.cregs:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Undeclared classical register {stmt.creg!r} in 'if'",
                    location=loc,
                )
            if program.cregs[stmt.creg] != 1:
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    (
                        f"Classical register {stmt.creg!r} has width {program.cregs[stmt.creg]}; "
                        "'ltc.cond_clifford' accepts only a single positive i1 operand"
                    ),
                    location=loc,
                )
            if not _is_plain_int(stmt.value) or stmt.value != 1:
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    (
                        f"Unsupported 'if ({stmt.creg} == {stmt.value})' predicate; "
                        "'ltc.cond_clifford' requires positive equality '== 1'"
                    ),
                    location=loc,
                )
            if stmt.qreg not in program.qregs:
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Undeclared quantum register {stmt.qreg!r}",
                    location=loc,
                )
            if (
                not _is_plain_int(stmt.qidx)
                or stmt.qidx < 0
                or stmt.qidx >= program.qregs[stmt.qreg]
            ):
                raise FrontendError(
                    "FRONTEND_VALIDATION_ERROR",
                    f"Qubit index {stmt.qreg}[{stmt.qidx}] out of range [0, {program.qregs[stmt.qreg]})",
                    location=loc,
                )
        else:
            raise FrontendError(
                "FRONTEND_UNSUPPORTED_QASM",
                f"Unsupported QASM statement type {type(stmt).__name__!r}",
            )


def lower_qasm2_to_pbc(
    program: QasmProgram,
    *,
    circuit_name: str,
    num_components: int = 2,
    default_max_sink_cyc: int = 9,
) -> tuple[PbcCircuit, dict[str, JsonValue]]:
    """Deterministically lower a parsed QasmProgram into a typed PbcCircuit and JSON dict."""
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

    _validate_qasm_program(program)

    q_offsets: dict[str, int] = {}
    q_total = 0
    for reg_name, size in program.qregs.items():
        q_offsets[reg_name] = q_total
        q_total += size

    c_offsets: dict[str, int] = {}
    c_total = 0
    for reg_name, size in program.cregs.items():
        c_offsets[reg_name] = c_total
        c_total += size

    if q_total < 1:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "QASM2 program has zero qubits",
        )

    qubit_components = _contiguous_qubit_components(q_total, num_components)
    ops: list[PbcOp] = []
    epoch_barriers: list[EpochBarrier] = []

    for stmt in program.statements:
        if isinstance(stmt, QasmGateStmt):
            if stmt.gate == "cx":
                ctrl = q_offsets[stmt.qubits[0][0]] + stmt.qubits[0][1]
                tgt = q_offsets[stmt.qubits[1][0]] + stmt.qubits[1][1]
                ops.append(
                    PbcRemoteSeamMergeOp(
                        op="remote_seam_merge",
                        control_qubit=ctrl,
                        target_qubit=tgt,
                        branch_class="hard_barrier",
                    )
                )
            elif stmt.gate in _NON_CLIFFORD_T_GATES:
                q = q_offsets[stmt.qubits[0][0]] + stmt.qubits[0][1]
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
                q = q_offsets[stmt.qubits[0][0]] + stmt.qubits[0][1]
                ops.append(
                    PbcPatchRotateOp(
                        op="patch_rotate",
                        qubit=q,
                        branch_class="pauli_deferred",
                    )
                )
            elif stmt.gate in _SINKABLE_CLIFFORD_GATES:
                q = q_offsets[stmt.qubits[0][0]] + stmt.qubits[0][1]
                ops.append(
                    PbcPatchRotateOp(
                        op="patch_rotate",
                        qubit=q,
                        branch_class="clifford_sinkable",
                        max_sink_cyc=default_max_sink_cyc,
                    )
                )
        elif isinstance(stmt, QasmIfStmt):
            if program.cregs.get(stmt.creg) != 1 or stmt.value != 1:
                raise FrontendError(
                    "FRONTEND_UNSUPPORTED_QASM",
                    (
                        f"Unsupported 'if ({stmt.creg} == {stmt.value})' predicate; "
                        "'ltc.cond_clifford' requires a 1-bit creg and positive equality '== 1'"
                    ),
                    location=_loc(stmt.line, stmt.col),
                )
            q = q_offsets[stmt.qreg] + stmt.qidx
            cbit = c_offsets[stmt.creg]
            op_idx = len(ops)
            ops.append(
                PbcCondCliffordOp(
                    op="cond_clifford",
                    qubit=q,
                    gate=_SINGLE_QUBIT_CLIFFORD_MAP[stmt.gate],
                    branch_class="hard_barrier",
                    cond_source="cbit",
                    cbit=cbit,
                )
            )
            epoch_barriers.append(
                EpochBarrier(
                    op_index=op_idx,
                    component_id=qubit_components[q],
                    epoch_id=len(epoch_barriers) + 1,
                )
            )

    if not ops:
        raise FrontendError(
            "FRONTEND_VALIDATION_ERROR",
            "OpenQASM 2 program contains zero lowerable quantum gate operations",
        )

    circuit = PbcCircuit(
        schema_version="pbc_circuit_v1",
        circuit_name=circuit_name,
        num_qubits=q_total,
        num_cbits=c_total,
        qubit_components=qubit_components,
        ops=tuple(ops),
        epoch_barriers=tuple(epoch_barriers),
        source_provenance="qasm2_lowered",
    )
    return circuit, _pbc_to_json_dict(circuit)


__all__ = [
    "MAX_QASM_INT_DIGITS",
    "MAX_QASM_REGISTER_SIZE",
    "lower_qasm2_to_pbc",
    "parse_qasm2",
]
