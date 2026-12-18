from __future__ import annotations

from dataclasses import dataclass

from qt_ltc.core.constants import ALLOWED_LTC_CALLEES
from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.hexfloat import format_f64_hex, parse_f64_literal
from qt_ltc.core.jcs_hash import JsonValue
from qt_ltc.qir.llvm_lexer import LlvmToken, LlvmTokenKind, tokenize_llvm

type MdAtom = str | int | float | tuple[str, str] | None
type MdTuple = tuple[MdAtom, ...]

_ALLOWED_INT_TYPES = frozenset({"i1", "i8", "i16", "i32", "i64"})
_ALLOWED_VALUE_TYPES = frozenset({"i1", "i8", "i16", "i32", "i64", "f64", "ptr"})
_KNOWN_PROHIBITED_TYPES = frozenset(
    {
        "half",
        "bfloat",
        "float",
        "fp128",
        "x86_fp80",
        "ppc_fp128",
        "token",
        "metadata",
        "x86_mmx",
        "x86_amx",
    }
)

_VALUE_KEYWORDS = frozenset({"true", "false", "null", "undef", "poison", "zeroinitializer"})
_PROHIBITED_CONSTANTS = frozenset({"undef", "poison", "zeroinitializer"})

_STRIP_CALL_PARAM_ATTRS = frozenset(
    {
        "signext",
        "zeroext",
        "noundef",
        "nonnull",
        "readonly",
        "nocapture",
        "nofree",
        "nosync",
        "willreturn",
        "tail",
    }
)

_INTEGER_WRAP_STRIP_FLAGS = frozenset({"nsw", "nuw"})
_PROHIBITED_POISON_FLAGS = frozenset({"exact", "disjoint", "samesign", "nneg"})
_PROHIBITED_FASTMATH_FLAGS = frozenset(
    {"fast", "nnan", "ninf", "nsz", "arcp", "contract", "afn", "reassoc"}
)
_ATOMIC_ORDERINGS = frozenset(
    {"unordered", "monotonic", "acquire", "release", "acq_rel", "seq_cst", "syncscope"}
)

_INT_ALU_OPS = frozenset(
    {
        "add",
        "sub",
        "mul",
        "udiv",
        "sdiv",
        "urem",
        "srem",
        "shl",
        "lshr",
        "ashr",
        "and",
        "or",
        "xor",
    }
)
_FLOAT_BIN_ALU_OPS = frozenset({"fadd", "fsub", "fmul", "fdiv"})
_SCALAR_CAST_OPS = frozenset({"zext", "sext", "trunc", "sitofp", "uitofp", "fptosi", "fptoui"})
_ICMP_PREDS = frozenset({"eq", "ne", "ugt", "uge", "ult", "ule", "sgt", "sge", "slt", "sle"})
_FCMP_PREDS = frozenset(
    {
        "false",
        "oeq",
        "ogt",
        "oge",
        "olt",
        "ole",
        "one",
        "ord",
        "ueq",
        "ugt",
        "uge",
        "ult",
        "ule",
        "une",
        "uno",
        "true",
    }
)

_LINKAGE_PREFIXES = frozenset(
    {
        "private",
        "internal",
        "external",
        "dso_local",
        "dso_preemptable",
        "unnamed_addr",
        "local_unnamed_addr",
        "hidden",
        "default",
        "protected",
    }
)

_NATURAL_ALIGN: dict[str, int] = {
    "i1": 1,
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "f64": 8,
    "ptr": 8,
}

_STRIPPED_INTRINSIC_PREFIXES = (
    "llvm.dbg.",
    "llvm.lifetime.",
    "llvm.experimental.noalias.",
)
_STRIPPED_INTRINSIC_EXACT = frozenset({"llvm.assume"})


@dataclass(frozen=True, slots=True)
class RawLlvmInst:
    op: str
    args: tuple[str, ...]
    attrs: dict[str, JsonValue] | None
    res: str | None
    metadata_refs: tuple[tuple[str, str], ...]
    phi_in: tuple[tuple[str, str], ...] = ()
    targets: tuple[str, ...] = ()
    switch_default: str | None = None
    switch_cases: tuple[tuple[int, str], ...] = ()


@dataclass(frozen=True, slots=True)
class RawLlvmBlock:
    label: str
    insts: tuple[RawLlvmInst, ...]


@dataclass(frozen=True, slots=True)
class RawLlvmFunc:
    name: str
    ret_ty: str
    params: tuple[tuple[str, str], ...]
    blocks: tuple[RawLlvmBlock, ...]


@dataclass(frozen=True, slots=True)
class RawLlvmModule:
    functions: tuple[RawLlvmFunc, ...]
    named_metadata: dict[str, MdTuple]
    numbered_metadata: dict[str, MdTuple]


def _is_arbitrary_int_type(name: str) -> bool:
    if len(name) < 2 or name[0] != "i":
        return False
    return all("0" <= ch <= "9" for ch in name[1:])


def _is_stripped_intrinsic(callee: str) -> bool:
    if callee in _STRIPPED_INTRINSIC_EXACT:
        return True
    return any(callee.startswith(prefix) for prefix in _STRIPPED_INTRINSIC_PREFIXES)


class _LlvmParser:
    def __init__(self, tokens: list[LlvmToken]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._opaque_types: set[str] = set()

    def _cur(self) -> LlvmToken:
        return self._tokens[self._pos]

    def _peek(self, offset: int = 1) -> LlvmToken:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> LlvmToken:
        tok = self._tokens[self._pos]
        if tok.kind != LlvmTokenKind.EOF:
            self._pos += 1
        return tok

    def _err(
        self,
        code: ErrorCode,
        msg: str,
        tok: LlvmToken | None = None,
        invariant: str = "QIR_ALLOWLIST",
    ) -> LtcError:
        t = self._cur() if tok is None else tok
        return LtcError.create(
            code,
            invariant,
            msg,
            location=f"line {t.line}, col {t.col}",
        )

    def _parse_f64_literal(self, literal: str, tok: LlvmToken) -> float:
        try:
            return parse_f64_literal(literal)
        except LtcError as exc:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                exc.diagnostic.message,
                tok,
                invariant="PARSE_LLVM",
            ) from exc

    def _expect(self, kind: LlvmTokenKind, expected_value: str | None = None) -> LlvmToken:
        tok = self._cur()
        if tok.kind != kind:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected {kind.value}, got {tok.kind.value} ({tok.value!r})",
                tok,
                invariant="PARSE_LLVM",
            )
        if expected_value is not None and tok.value != expected_value:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected {expected_value!r}, got {tok.value!r}",
                tok,
                invariant="PARSE_LLVM",
            )
        return self._advance()

    def parse_module(self) -> RawLlvmModule:
        functions: list[RawLlvmFunc] = []
        named_md: dict[str, MdTuple] = {}
        numbered_md: dict[str, MdTuple] = {}

        while self._cur().kind != LlvmTokenKind.EOF:
            tok = self._cur()

            # Stripped module headers: source_filename, target datalayout/triple
            if tok.kind == LlvmTokenKind.IDENT and tok.value == "source_filename":
                self._advance()
                self._expect(LlvmTokenKind.EQUAL)
                self._expect(LlvmTokenKind.STRING)
                continue
            if tok.kind == LlvmTokenKind.IDENT and tok.value == "target":
                self._advance()
                kind_tok = self._expect(LlvmTokenKind.IDENT)
                if kind_tok.value not in ("datalayout", "triple"):
                    raise self._err(
                        ErrorCode.PARSE_LLVM_SYNTAX,
                        f"Unexpected target directive {kind_tok.value!r}",
                        kind_tok,
                        invariant="PARSE_LLVM",
                    )
                self._expect(LlvmTokenKind.EQUAL)
                self._expect(LlvmTokenKind.STRING)
                continue

            # Prohibited module-level globals / aliases / ifunc / module asm
            if tok.kind == LlvmTokenKind.AT_IDENT:
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_GLOBAL,
                    f"Module-level global/alias {tok.value!r} is prohibited in ltc v1.0 QIR",
                    tok,
                )
            if tok.kind == LlvmTokenKind.IDENT and tok.value == "module":
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_GLOBAL,
                    "Module-level inline assembly ('module asm') is prohibited in ltc v1.0 QIR",
                    tok,
                )

            # Named opaque handle type declarations (LLVM 14 QIR compatibility): %Qubit = type opaque
            if tok.kind == LlvmTokenKind.PCT_IDENT:
                type_name = self._advance().value
                self._expect(LlvmTokenKind.EQUAL)
                self._expect(LlvmTokenKind.IDENT, "type")
                if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "opaque":
                    self._advance()
                    self._opaque_types.add(type_name)
                    continue
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_TYPE,
                    f"Non-opaque aggregate type definition {type_name!r} is prohibited",
                    self._cur(),
                )

            # External function declarations (omitted from projection; skip cleanly)
            if tok.kind == LlvmTokenKind.IDENT and tok.value == "declare":
                self._skip_declare()
                continue

            # Defined function bodies
            if tok.kind == LlvmTokenKind.IDENT and tok.value == "define":
                functions.append(self._parse_define())
                continue

            # Named or numbered metadata definitions
            if tok.kind == LlvmTokenKind.BANG_IDENT:
                self._parse_top_level_metadata(named_md, numbered_md)
                continue

            # Attribute groups (if unused, reject or skip only if referenced; parse strictly)
            if tok.kind == LlvmTokenKind.IDENT and tok.value == "attributes":
                self._skip_attribute_group()
                continue

            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Unexpected top-level token {tok.kind.value} ({tok.value!r})",
                tok,
                invariant="PARSE_LLVM",
            )

        return RawLlvmModule(
            functions=tuple(functions),
            named_metadata=named_md,
            numbered_metadata=numbered_md,
        )

    def _skip_declare(self) -> None:
        self._expect(LlvmTokenKind.IDENT, "declare")
        # Consume through matching closing ')' of parameter list and any trailing attrs on same line
        while self._cur().kind not in (LlvmTokenKind.LPAREN, LlvmTokenKind.EOF):
            self._advance()
        if self._cur().kind == LlvmTokenKind.LPAREN:
            depth = 0
            while self._cur().kind != LlvmTokenKind.EOF:
                if self._cur().kind == LlvmTokenKind.LPAREN:
                    depth += 1
                elif self._cur().kind == LlvmTokenKind.RPAREN:
                    depth -= 1
                    self._advance()
                    if depth == 0:
                        break
                    continue
                self._advance()
        # Consume optional trailing attributes on declare line (e.g. #0, unnamed_addr)
        while self._cur().kind in (LlvmTokenKind.HASH_IDENT, LlvmTokenKind.IDENT):
            if self._cur().value in (
                "define",
                "declare",
                "source_filename",
                "target",
                "module",
                "attributes",
            ):
                break
            self._advance()

    def _skip_attribute_group(self) -> None:
        self._expect(LlvmTokenKind.IDENT, "attributes")
        self._expect(LlvmTokenKind.HASH_IDENT)
        self._expect(LlvmTokenKind.EQUAL)
        self._skip_balanced(LlvmTokenKind.LBRACE, LlvmTokenKind.RBRACE)

    def _skip_balanced(self, open_k: LlvmTokenKind, close_k: LlvmTokenKind) -> None:
        self._expect(open_k)
        depth = 1
        while depth > 0:
            tok = self._cur()
            if tok.kind == LlvmTokenKind.EOF:
                raise self._err(
                    ErrorCode.PARSE_LLVM_SYNTAX,
                    f"Unterminated {open_k.value}",
                    tok,
                    invariant="PARSE_LLVM",
                )
            if tok.kind == open_k:
                depth += 1
            elif tok.kind == close_k:
                depth -= 1
            self._advance()

    def _parse_top_level_metadata(
        self,
        named_md: dict[str, MdTuple],
        numbered_md: dict[str, MdTuple],
    ) -> None:
        md_tok = self._expect(LlvmTokenKind.BANG_IDENT)
        self._expect(LlvmTokenKind.EQUAL)

        if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "distinct":
            self._advance()

        # Specialized debug metadata nodes (!DILocation(...), !DISubprogram(...), etc.)
        if (
            self._cur().kind == LlvmTokenKind.BANG_IDENT
            and self._peek(1).kind == LlvmTokenKind.LPAREN
        ):
            self._advance()
            self._skip_balanced(LlvmTokenKind.LPAREN, LlvmTokenKind.RPAREN)
            return

        md_tuple = self._parse_md_tuple()
        key = md_tok.value
        is_numbered = len(key) > 1 and all("0" <= ch <= "9" for ch in key[1:])
        if is_numbered:
            numbered_md[key] = md_tuple
        else:
            named_md[key] = md_tuple

    def _parse_md_tuple(self) -> MdTuple:
        self._expect(LlvmTokenKind.BANG)
        self._expect(LlvmTokenKind.LBRACE)
        items: list[MdAtom] = []
        while self._cur().kind != LlvmTokenKind.RBRACE:
            items.append(self._parse_md_element())
            if self._cur().kind == LlvmTokenKind.COMMA:
                self._advance()
        self._expect(LlvmTokenKind.RBRACE)
        return tuple(items)

    def _parse_md_element(self) -> MdAtom:
        tok = self._cur()

        # Metadata string: !"..."
        if tok.kind == LlvmTokenKind.BANG and self._peek(1).kind == LlvmTokenKind.STRING:
            self._advance()
            return self._advance().value

        # Metadata reference: !0, !qir.ltc.classes
        if tok.kind == LlvmTokenKind.BANG_IDENT:
            self._advance()
            return ("mdref", tok.value)

        # Bare null inside metadata tuple
        if tok.kind == LlvmTokenKind.IDENT and tok.value == "null":
            self._advance()
            return None

        # Typed constant inside metadata tuple (e.g., i32 9, i64 1000, double 6.4e-3)
        ty = self._parse_type(allow_void=False, context="metadata")
        val_tok = self._cur()
        if val_tok.kind == LlvmTokenKind.IDENT and val_tok.value == "null":
            self._advance()
            return None
        if ty in _ALLOWED_INT_TYPES:
            if val_tok.kind == LlvmTokenKind.INT:
                self._advance()
                return int(val_tok.value)
            if val_tok.kind == LlvmTokenKind.IDENT and val_tok.value in ("true", "false"):
                self._advance()
                return 1 if val_tok.value == "true" else 0
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected integer metadata operand for {ty}, got {val_tok.value!r}",
                val_tok,
                invariant="PARSE_LLVM",
            )
        if ty == "f64":
            if val_tok.kind in (LlvmTokenKind.FLOAT, LlvmTokenKind.INT):
                self._advance()
                return self._parse_f64_literal(val_tok.value, val_tok)
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected double metadata operand, got {val_tok.value!r}",
                val_tok,
                invariant="PARSE_LLVM",
            )
        raise self._err(
            ErrorCode.PARSE_LLVM_SYNTAX,
            f"Unsupported typed metadata operand {ty} {val_tok.value!r}",
            val_tok,
            invariant="PARSE_LLVM",
        )

    def _parse_define(self) -> RawLlvmFunc:
        self._expect(LlvmTokenKind.IDENT, "define")

        # Skip linkage/visibility keywords and allowlisted return attrs
        while self._cur().kind == LlvmTokenKind.IDENT and self._cur().value in _LINKAGE_PREFIXES:
            self._advance()

        self._consume_allowlisted_attrs_before_type()
        ret_ty = self._parse_type(allow_void=True, context="return")
        name_tok = self._expect(LlvmTokenKind.AT_IDENT)
        func_name = name_tok.value[1:]

        # Parameter list
        self._expect(LlvmTokenKind.LPAREN)
        params: list[tuple[str, str]] = []
        unnamed_idx = 0
        while self._cur().kind != LlvmTokenKind.RPAREN:
            if self._cur().kind == LlvmTokenKind.ELLIPSIS:
                raise self._err(
                    ErrorCode.QIR_INDIRECT_CALL,
                    f"Varargs function definition @{func_name} is prohibited",
                    self._cur(),
                )
            self._consume_allowlisted_attrs_before_type()
            p_ty = self._parse_type(allow_void=False, context="param")
            self._consume_allowlisted_attrs_after_type(is_call_arg=False)

            if self._cur().kind == LlvmTokenKind.PCT_IDENT:
                p_name = self._advance().value
            else:
                p_name = f"%{unnamed_idx}"
                unnamed_idx += 1
            params.append((p_name, p_ty))
            if self._cur().kind == LlvmTokenKind.COMMA:
                self._advance()
        self._expect(LlvmTokenKind.RPAREN)

        # Trailing function attributes before '{'
        while self._cur().kind != LlvmTokenKind.LBRACE:
            tok = self._cur()
            if tok.kind == LlvmTokenKind.IDENT and tok.value in _LINKAGE_PREFIXES:
                self._advance()
                continue
            if tok.kind == LlvmTokenKind.BANG_IDENT and tok.value == "!dbg":
                self._advance()
                self._expect(LlvmTokenKind.BANG_IDENT)
                continue
            if tok.kind == LlvmTokenKind.IDENT and tok.value in _STRIP_CALL_PARAM_ATTRS:
                self._advance()
                continue
            raise self._err(
                ErrorCode.QIR_PROHIBITED_ATTR,
                f"Prohibited function attribute {tok.value!r} on @{func_name}",
                tok,
            )

        self._expect(LlvmTokenKind.LBRACE)
        blocks = self._parse_function_blocks()
        self._expect(LlvmTokenKind.RBRACE)
        return RawLlvmFunc(
            name=func_name,
            ret_ty=ret_ty,
            params=tuple(params),
            blocks=tuple(blocks),
        )

    def _parse_function_blocks(self) -> list[RawLlvmBlock]:
        blocks: list[RawLlvmBlock] = []
        current_label: str | None = None
        current_insts: list[RawLlvmInst] = []

        while self._cur().kind != LlvmTokenKind.RBRACE:
            if self._cur().kind == LlvmTokenKind.EOF:
                raise self._err(
                    ErrorCode.PARSE_LLVM_SYNTAX,
                    "Unexpected EOF inside function body",
                    self._cur(),
                    invariant="PARSE_LLVM",
                )

            # LLVM 19+ DbgRecord attachment line: #dbg_value(...) / #dbg_declare(...)
            if self._cur().kind == LlvmTokenKind.HASH_IDENT and self._cur().value.startswith(
                "#dbg_"
            ):
                self._advance()
                self._skip_balanced(LlvmTokenKind.LPAREN, LlvmTokenKind.RPAREN)
                continue

            # Basic block header: <label>:
            if (
                self._cur().kind in (LlvmTokenKind.IDENT, LlvmTokenKind.INT, LlvmTokenKind.STRING)
                and self._peek(1).kind == LlvmTokenKind.COLON
            ):
                if current_label is not None:
                    blocks.append(RawLlvmBlock(label=current_label, insts=tuple(current_insts)))
                    current_insts = []
                current_label = self._advance().value
                self._advance()  # ':'
                continue

            if current_label is None:
                current_label = "entry"

            inst = self._parse_instruction()
            if inst is not None:
                current_insts.append(inst)

        if current_label is not None:
            blocks.append(RawLlvmBlock(label=current_label, insts=tuple(current_insts)))
        return blocks

    def _parse_instruction(self) -> RawLlvmInst | None:
        res_name: str | None = None
        if self._cur().kind == LlvmTokenKind.PCT_IDENT:
            res_name = self._advance().value
            self._expect(LlvmTokenKind.EQUAL)

        op_tok = self._cur()
        if op_tok.kind != LlvmTokenKind.IDENT:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected instruction opcode, got {op_tok.kind.value} ({op_tok.value!r})",
                op_tok,
                invariant="PARSE_LLVM",
            )

        # Handle tail / musttail / notail call prefixes
        if op_tok.value == "tail":
            self._advance()
            self._expect(LlvmTokenKind.IDENT, "call")
            return self._parse_call(res_name)
        if op_tok.value in ("musttail", "notail"):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_ATTR,
                f"Call marker {op_tok.value!r} is prohibited under default-deny",
                op_tok,
            )

        op = self._advance().value

        if op == "call":
            return self._parse_call(res_name)
        if op == "alloca":
            return self._parse_alloca(res_name)
        if op == "load":
            return self._parse_load(res_name)
        if op == "store":
            return self._parse_store(res_name)
        if op in _INT_ALU_OPS:
            return self._parse_int_alu(op, res_name)
        if op in _FLOAT_BIN_ALU_OPS:
            return self._parse_float_bin_alu(op, res_name)
        if op == "fneg":
            return self._parse_fneg(res_name)
        if op == "icmp":
            return self._parse_icmp(res_name)
        if op == "fcmp":
            return self._parse_fcmp(res_name)
        if op == "select":
            return self._parse_select(res_name)
        if op in _SCALAR_CAST_OPS:
            return self._parse_cast(op, res_name)
        if op == "phi":
            return self._parse_phi(res_name)
        if op == "br":
            return self._parse_br(res_name)
        if op == "switch":
            return self._parse_switch(res_name)
        if op == "ret":
            return self._parse_ret(res_name)

        raise self._err(
            ErrorCode.QIR_PROHIBITED_OPCODE,
            f"LLVM opcode {op!r} is not in the ltc v1.0 closed allowlist",
            op_tok,
        )

    def _parse_call(self, res_name: str | None) -> RawLlvmInst | None:
        # Reject fast-math flags on call
        if (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_FASTMATH_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_FASTMATH,
                f"Fast-math flag {self._cur().value!r} on call is prohibited",
                self._cur(),
            )

        # Allowlisted return attributes before return type
        self._consume_allowlisted_attrs_before_type()
        ret_ty = self._parse_type(allow_void=True, context="return")

        # Optional explicit function signature before callee: (t1, t2, ...)
        if self._cur().kind == LlvmTokenKind.LPAREN:
            self._advance()
            while self._cur().kind != LlvmTokenKind.RPAREN:
                if self._cur().kind == LlvmTokenKind.ELLIPSIS:
                    raise self._err(
                        ErrorCode.QIR_INDIRECT_CALL,
                        "Varargs call signature is prohibited",
                        self._cur(),
                    )
                self._parse_type(allow_void=False, context="param")
                if self._cur().kind == LlvmTokenKind.COMMA:
                    self._advance()
            self._expect(LlvmTokenKind.RPAREN)
            # Optional pointer star on LLVM 14 typed fn pointers
            if self._cur().kind == LlvmTokenKind.STAR:
                self._advance()

        callee_tok = self._cur()
        if callee_tok.kind == LlvmTokenKind.IDENT and callee_tok.value == "asm":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_GLOBAL,
                "Inline assembly call is prohibited in ltc v1.0 QIR",
                callee_tok,
            )
        if callee_tok.kind == LlvmTokenKind.PCT_IDENT:
            raise self._err(
                ErrorCode.QIR_INDIRECT_CALL,
                f"Indirect call through {callee_tok.value!r} is prohibited",
                callee_tok,
            )
        if callee_tok.kind != LlvmTokenKind.AT_IDENT:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected direct callee @name, got {callee_tok.value!r}",
                callee_tok,
                invariant="PARSE_LLVM",
            )
        callee = self._advance().value[1:]
        if not callee or any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in callee):
            raise self._err(
                ErrorCode.QIR_INVALID_CALLEE,
                f"Callee name {callee!r} contains prohibited whitespace or control characters",
                callee_tok,
            )
        if callee.startswith("__quantum__ltc__") and callee not in ALLOWED_LTC_CALLEES:
            raise self._err(
                ErrorCode.QIR_INVALID_CALLEE,
                f"Callee {callee!r} is not in the closed __quantum__ltc__* runtime ABI allowlist",
                callee_tok,
            )

        # Strip non-semantic debug/lifetime/alias hint intrinsics before SSA numbering
        if _is_stripped_intrinsic(callee):
            self._skip_balanced(LlvmTokenKind.LPAREN, LlvmTokenKind.RPAREN)
            self._consume_trailing_call_attrs_lenient()
            self._parse_trailing_metadata()
            return None

        self._expect(LlvmTokenKind.LPAREN)
        args: list[str] = []
        while self._cur().kind != LlvmTokenKind.RPAREN:
            self._consume_allowlisted_attrs_before_type()
            arg_ty = self._parse_type(allow_void=False, context="param")
            self._consume_allowlisted_attrs_after_type(is_call_arg=True)
            args.append(self._parse_operand(arg_ty))
            if self._cur().kind == LlvmTokenKind.COMMA:
                self._advance()
        self._expect(LlvmTokenKind.RPAREN)

        # Trailing call-site attributes (must be in strip allowlist)
        while self._cur().kind in (LlvmTokenKind.IDENT, LlvmTokenKind.HASH_IDENT):
            tok = self._cur()
            if tok.kind == LlvmTokenKind.HASH_IDENT:
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_ATTR,
                    f"Attribute group {tok.value!r} on call is prohibited under default-deny",
                    tok,
                )
            if tok.value in _STRIP_CALL_PARAM_ATTRS:
                self._advance()
                continue
            # Stop if this identifier starts the next instruction or block label
            if self._looks_like_stmt_start():
                break
            raise self._err(
                ErrorCode.QIR_PROHIBITED_ATTR,
                f"Call-site attribute {tok.value!r} is prohibited under default-deny",
                tok,
            )

        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="call",
            args=tuple(args),
            attrs={"callee": callee, "ret_ty": ret_ty},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _consume_trailing_call_attrs_lenient(self) -> None:
        while self._cur().kind in (LlvmTokenKind.IDENT, LlvmTokenKind.HASH_IDENT):
            if self._cur().kind == LlvmTokenKind.IDENT and self._looks_like_stmt_start():
                break
            self._advance()

    def _parse_alloca(self, res_name: str | None) -> RawLlvmInst:
        elem_ty = self._parse_type(allow_void=False, context="value")
        count_arg = "const:i32:1"
        align = _NATURAL_ALIGN[elem_ty]

        while self._cur().kind == LlvmTokenKind.COMMA:
            if self._peek(1).kind == LlvmTokenKind.BANG_IDENT:
                break
            self._advance()  # ','
            if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "align":
                self._advance()
                align = int(self._expect(LlvmTokenKind.INT).value)
            elif self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "addrspace":
                self._check_addrspace_clause()
            else:
                cnt_ty = self._parse_type(allow_void=False, context="value")
                count_arg = self._parse_operand(cnt_ty)

        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="alloca",
            args=(count_arg,),
            attrs={"ty": elem_ty, "align": align},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_load(self, res_name: str | None) -> RawLlvmInst:
        if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value in ("volatile", "atomic"):
            raise self._err(
                ErrorCode.QIR_VOLATILE_OR_ATOMIC_MEM,
                f"Memory qualifier {self._cur().value!r} on load is prohibited",
                self._cur(),
            )
        elem_ty = self._parse_type(allow_void=False, context="value")
        self._expect(LlvmTokenKind.COMMA)
        ptr_ty = self._parse_type(allow_void=False, context="value")
        if ptr_ty != "ptr":
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected pointer operand in load, got {ptr_ty!r}",
                invariant="PARSE_LLVM",
            )
        ptr_arg = self._parse_operand("ptr")

        align = _NATURAL_ALIGN[elem_ty]
        while self._cur().kind == LlvmTokenKind.COMMA:
            if self._peek(1).kind == LlvmTokenKind.BANG_IDENT:
                break
            self._advance()
            if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "align":
                self._advance()
                align = int(self._expect(LlvmTokenKind.INT).value)
            elif self._cur().kind == LlvmTokenKind.IDENT and self._cur().value in _ATOMIC_ORDERINGS:
                raise self._err(
                    ErrorCode.QIR_VOLATILE_OR_ATOMIC_MEM,
                    f"Atomic ordering {self._cur().value!r} on load is prohibited",
                    self._cur(),
                )
            else:
                raise self._err(
                    ErrorCode.PARSE_LLVM_SYNTAX,
                    f"Unexpected clause {self._cur().value!r} on load",
                    self._cur(),
                    invariant="PARSE_LLVM",
                )

        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="load",
            args=(ptr_arg,),
            attrs={"ty": elem_ty, "align": align},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_store(self, res_name: str | None) -> RawLlvmInst:
        if res_name is not None:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                "store instruction cannot define an SSA result",
                invariant="PARSE_LLVM",
            )
        if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value in ("volatile", "atomic"):
            raise self._err(
                ErrorCode.QIR_VOLATILE_OR_ATOMIC_MEM,
                f"Memory qualifier {self._cur().value!r} on store is prohibited",
                self._cur(),
            )
        val_ty = self._parse_type(allow_void=False, context="value")
        val_arg = self._parse_operand(val_ty)
        self._expect(LlvmTokenKind.COMMA)
        ptr_ty = self._parse_type(allow_void=False, context="value")
        if ptr_ty != "ptr":
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected pointer target in store, got {ptr_ty!r}",
                invariant="PARSE_LLVM",
            )
        ptr_arg = self._parse_operand("ptr")

        align = _NATURAL_ALIGN[val_ty]
        while self._cur().kind == LlvmTokenKind.COMMA:
            if self._peek(1).kind == LlvmTokenKind.BANG_IDENT:
                break
            self._advance()
            if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "align":
                self._advance()
                align = int(self._expect(LlvmTokenKind.INT).value)
            elif self._cur().kind == LlvmTokenKind.IDENT and self._cur().value in _ATOMIC_ORDERINGS:
                raise self._err(
                    ErrorCode.QIR_VOLATILE_OR_ATOMIC_MEM,
                    f"Atomic ordering {self._cur().value!r} on store is prohibited",
                    self._cur(),
                )
            else:
                raise self._err(
                    ErrorCode.PARSE_LLVM_SYNTAX,
                    f"Unexpected clause {self._cur().value!r} on store",
                    self._cur(),
                    invariant="PARSE_LLVM",
                )

        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="store",
            args=(val_arg, ptr_arg),
            attrs={"ty": val_ty, "align": align},
            res=None,
            metadata_refs=md_refs,
        )

    def _parse_int_alu(self, op: str, res_name: str | None) -> RawLlvmInst:
        while self._cur().kind == LlvmTokenKind.IDENT:
            val = self._cur().value
            if val in _INTEGER_WRAP_STRIP_FLAGS:
                self._advance()
                continue
            if val in _PROHIBITED_POISON_FLAGS:
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_POISON_FLAG,
                    f"Poison-generating flag {val!r} on {op} is prohibited",
                    self._cur(),
                )
            break
        ty = self._parse_type(allow_void=False, context="value")
        if ty not in _ALLOWED_INT_TYPES:
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Integer ALU {op} requires scalar integer type, got {ty!r}",
            )
        lhs = self._parse_operand(ty)
        self._expect(LlvmTokenKind.COMMA)
        rhs = self._parse_operand(ty)
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op=op,
            args=(lhs, rhs),
            attrs={"ty": ty},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_float_bin_alu(self, op: str, res_name: str | None) -> RawLlvmInst:
        while (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_FASTMATH_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_FASTMATH,
                f"Fast-math flag {self._cur().value!r} on {op} is prohibited (strict IEEE-754 required)",
                self._cur(),
            )
        ty = self._parse_type(allow_void=False, context="value")
        if ty != "f64":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Float ALU {op} requires double (f64), got {ty!r}",
            )
        lhs = self._parse_operand("f64")
        self._expect(LlvmTokenKind.COMMA)
        rhs = self._parse_operand("f64")
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op=op,
            args=(lhs, rhs),
            attrs={"ty": "f64"},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_fneg(self, res_name: str | None) -> RawLlvmInst:
        if (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_FASTMATH_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_FASTMATH,
                f"Fast-math flag {self._cur().value!r} on fneg is prohibited",
                self._cur(),
            )
        ty = self._parse_type(allow_void=False, context="value")
        if ty != "f64":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"fneg requires double (f64), got {ty!r}",
            )
        val = self._parse_operand("f64")
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="fneg",
            args=(val,),
            attrs={"ty": "f64"},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_icmp(self, res_name: str | None) -> RawLlvmInst:
        if (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_POISON_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_POISON_FLAG,
                f"Poison-generating flag {self._cur().value!r} on icmp is prohibited",
                self._cur(),
            )
        pred_tok = self._expect(LlvmTokenKind.IDENT)
        if pred_tok.value not in _ICMP_PREDS:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Invalid icmp predicate {pred_tok.value!r}",
                pred_tok,
                invariant="PARSE_LLVM",
            )
        ty = self._parse_type(allow_void=False, context="value")
        if ty not in _ALLOWED_INT_TYPES and ty != "ptr":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"icmp requires scalar integer or ptr type, got {ty!r}",
            )
        lhs = self._parse_operand(ty)
        self._expect(LlvmTokenKind.COMMA)
        rhs = self._parse_operand(ty)
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="icmp",
            args=(lhs, rhs),
            attrs={"pred": pred_tok.value, "ty": ty},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_fcmp(self, res_name: str | None) -> RawLlvmInst:
        if (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_FASTMATH_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_FASTMATH,
                f"Fast-math flag {self._cur().value!r} on fcmp is prohibited",
                self._cur(),
            )
        pred_tok = self._expect(LlvmTokenKind.IDENT)
        if pred_tok.value not in _FCMP_PREDS:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Invalid fcmp predicate {pred_tok.value!r}",
                pred_tok,
                invariant="PARSE_LLVM",
            )
        ty = self._parse_type(allow_void=False, context="value")
        if ty != "f64":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"fcmp requires double (f64), got {ty!r}",
            )
        lhs = self._parse_operand("f64")
        self._expect(LlvmTokenKind.COMMA)
        rhs = self._parse_operand("f64")
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="fcmp",
            args=(lhs, rhs),
            attrs={"pred": pred_tok.value, "ty": "f64"},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_select(self, res_name: str | None) -> RawLlvmInst:
        if (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_FASTMATH_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_FASTMATH,
                f"Fast-math flag {self._cur().value!r} on select is prohibited",
                self._cur(),
            )
        cond_ty = self._parse_type(allow_void=False, context="value")
        if cond_ty != "i1":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"select condition requires i1, got {cond_ty!r}",
            )
        cond = self._parse_operand("i1")
        self._expect(LlvmTokenKind.COMMA)
        t_ty = self._parse_type(allow_void=False, context="value")
        t_val = self._parse_operand(t_ty)
        self._expect(LlvmTokenKind.COMMA)
        f_ty = self._parse_type(allow_void=False, context="value")
        f_val = self._parse_operand(f_ty)
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="select",
            args=(cond, t_val, f_val),
            attrs={"ty": t_ty},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_cast(self, op: str, res_name: str | None) -> RawLlvmInst:
        while self._cur().kind == LlvmTokenKind.IDENT:
            val = self._cur().value
            if val in _PROHIBITED_POISON_FLAGS:
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_POISON_FLAG,
                    f"Poison-generating flag {val!r} on {op} is prohibited",
                    self._cur(),
                )
            if val in _INTEGER_WRAP_STRIP_FLAGS:
                self._advance()
                continue
            break
        src_ty = self._parse_type(allow_void=False, context="value")
        src_val = self._parse_operand(src_ty)
        self._expect(LlvmTokenKind.IDENT, "to")
        dst_ty = self._parse_type(allow_void=False, context="value")
        if src_ty == "ptr" or dst_ty == "ptr":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_OPCODE,
                f"Pointer cast via {op} ({src_ty} -> {dst_ty}) is prohibited",
            )
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op=op,
            args=(src_val,),
            attrs={"src_ty": src_ty, "dst_ty": dst_ty},
            res=res_name,
            metadata_refs=md_refs,
        )

    def _parse_phi(self, res_name: str | None) -> RawLlvmInst:
        if (
            self._cur().kind == LlvmTokenKind.IDENT
            and self._cur().value in _PROHIBITED_FASTMATH_FLAGS
        ):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_FASTMATH,
                f"Fast-math flag {self._cur().value!r} on phi is prohibited",
                self._cur(),
            )
        ty = self._parse_type(allow_void=False, context="value")
        incoming: list[tuple[str, str]] = []
        while self._cur().kind == LlvmTokenKind.LBRACKET:
            self._advance()
            val = self._parse_operand(ty)
            self._expect(LlvmTokenKind.COMMA)
            pred_tok = self._expect(LlvmTokenKind.PCT_IDENT)
            self._expect(LlvmTokenKind.RBRACKET)
            incoming.append((pred_tok.value[1:], val))
            if (
                self._cur().kind == LlvmTokenKind.COMMA
                and self._peek(1).kind == LlvmTokenKind.LBRACKET
            ):
                self._advance()
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="phi",
            args=(),
            attrs={"ty": ty},
            res=res_name,
            metadata_refs=md_refs,
            phi_in=tuple(incoming),
        )

    def _parse_br(self, res_name: str | None) -> RawLlvmInst:
        if res_name is not None:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                "br instruction cannot define an SSA result",
                invariant="PARSE_LLVM",
            )
        if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "label":
            self._advance()
            dest = self._expect(LlvmTokenKind.PCT_IDENT).value[1:]
            md_refs = self._parse_trailing_metadata()
            return RawLlvmInst(
                op="br",
                args=(),
                attrs=None,
                res=None,
                metadata_refs=md_refs,
                targets=(dest,),
            )

        cond_ty = self._parse_type(allow_void=False, context="value")
        if cond_ty != "i1":
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Conditional br requires i1 condition, got {cond_ty!r}",
            )
        cond = self._parse_operand("i1")
        self._expect(LlvmTokenKind.COMMA)
        self._expect(LlvmTokenKind.IDENT, "label")
        t_dest = self._expect(LlvmTokenKind.PCT_IDENT).value[1:]
        self._expect(LlvmTokenKind.COMMA)
        self._expect(LlvmTokenKind.IDENT, "label")
        f_dest = self._expect(LlvmTokenKind.PCT_IDENT).value[1:]
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="br_cond",
            args=(cond,),
            attrs=None,
            res=None,
            metadata_refs=md_refs,
            targets=(t_dest, f_dest),
        )

    def _parse_switch(self, res_name: str | None) -> RawLlvmInst:
        if res_name is not None:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                "switch instruction cannot define an SSA result",
                invariant="PARSE_LLVM",
            )
        ty = self._parse_type(allow_void=False, context="value")
        if ty not in _ALLOWED_INT_TYPES:
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"switch requires scalar integer type, got {ty!r}",
            )
        val = self._parse_operand(ty)
        self._expect(LlvmTokenKind.COMMA)
        self._expect(LlvmTokenKind.IDENT, "label")
        default_dest = self._expect(LlvmTokenKind.PCT_IDENT).value[1:]
        self._expect(LlvmTokenKind.LBRACKET)
        cases: list[tuple[int, str]] = []
        while self._cur().kind != LlvmTokenKind.RBRACKET:
            case_ty = self._parse_type(allow_void=False, context="value")
            if case_ty != ty:
                raise self._err(
                    ErrorCode.PARSE_LLVM_SYNTAX,
                    f"switch case type {case_ty!r} does not match switch type {ty!r}",
                    invariant="PARSE_LLVM",
                )
            case_val = int(self._expect(LlvmTokenKind.INT).value)
            self._expect(LlvmTokenKind.COMMA)
            self._expect(LlvmTokenKind.IDENT, "label")
            dest = self._expect(LlvmTokenKind.PCT_IDENT).value[1:]
            cases.append((case_val, dest))
        self._expect(LlvmTokenKind.RBRACKET)
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="switch",
            args=(val,),
            attrs={"ty": ty},
            res=None,
            metadata_refs=md_refs,
            switch_default=default_dest,
            switch_cases=tuple(cases),
        )

    def _parse_ret(self, res_name: str | None) -> RawLlvmInst:
        if res_name is not None:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                "ret instruction cannot define an SSA result",
                invariant="PARSE_LLVM",
            )
        if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "void":
            self._advance()
            md_refs = self._parse_trailing_metadata()
            return RawLlvmInst(
                op="ret",
                args=(),
                attrs=None,
                res=None,
                metadata_refs=md_refs,
            )
        ret_ty = self._parse_type(allow_void=False, context="value")
        ret_val = self._parse_operand(ret_ty)
        md_refs = self._parse_trailing_metadata()
        return RawLlvmInst(
            op="ret",
            args=(ret_val,),
            attrs=None,
            res=None,
            metadata_refs=md_refs,
        )

    def _parse_trailing_metadata(self) -> tuple[tuple[str, str], ...]:
        refs: list[tuple[str, str]] = []
        while (
            self._cur().kind == LlvmTokenKind.COMMA
            and self._peek(1).kind == LlvmTokenKind.BANG_IDENT
        ):
            self._advance()  # ','
            tag_tok = self._expect(LlvmTokenKind.BANG_IDENT)
            val_tok = self._expect(LlvmTokenKind.BANG_IDENT)
            if tag_tok.value == "!dbg":
                continue
            refs.append((tag_tok.value, val_tok.value))
        return tuple(refs)

    def _parse_type(self, *, allow_void: bool, context: str) -> str:
        tok = self._cur()

        # Aggregate & vector syntax: {...}, [...], <...>
        if tok.kind in (LlvmTokenKind.LBRACE, LlvmTokenKind.LBRACKET, LlvmTokenKind.LANGLE):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Aggregate or vector type starting with {tok.value!r} is prohibited",
                tok,
            )

        # Legacy typed opaque pointer handle: %Qubit* or %Qubit addrspace(N)*
        if tok.kind == LlvmTokenKind.PCT_IDENT:
            type_name = self._advance().value
            if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "addrspace":
                self._check_addrspace_clause()
            if self._cur().kind == LlvmTokenKind.STAR:
                while self._cur().kind == LlvmTokenKind.STAR:
                    self._advance()
                return "ptr"
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Non-pointer named type {type_name!r} is prohibited",
                tok,
            )

        if tok.kind != LlvmTokenKind.IDENT:
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Expected LLVM type, got {tok.kind.value} ({tok.value!r})",
                tok,
                invariant="PARSE_LLVM",
            )

        raw = self._advance().value

        if raw == "void":
            if not allow_void:
                raise self._err(
                    ErrorCode.QIR_VOID_NON_RETURN,
                    f"'void' is prohibited in {context} position (return-only)",
                    tok,
                )
            return "void"

        if raw == "ptr":
            if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "addrspace":
                self._check_addrspace_clause()
            return "ptr"

        if raw == "double":
            base = "f64"
        elif raw in _ALLOWED_INT_TYPES:
            base = raw
        elif raw in _KNOWN_PROHIBITED_TYPES or _is_arbitrary_int_type(raw):
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Type {raw!r} is not in the ltc v1.0 closed scalar+ptr allowlist",
                tok,
            )
        else:
            raise self._err(
                ErrorCode.QIR_PROHIBITED_TYPE,
                f"Unrecognized or prohibited LLVM type {raw!r}",
                tok,
            )

        # LLVM 14 typed scalar pointers: i8*, i64*, double addrspace(N)* -> normalize to "ptr"
        if self._cur().kind == LlvmTokenKind.IDENT and self._cur().value == "addrspace":
            self._check_addrspace_clause()
        if self._cur().kind == LlvmTokenKind.STAR:
            while self._cur().kind == LlvmTokenKind.STAR:
                self._advance()
            return "ptr"

        return base

    def _check_addrspace_clause(self) -> None:
        self._expect(LlvmTokenKind.IDENT, "addrspace")
        self._expect(LlvmTokenKind.LPAREN)
        num_tok = self._expect(LlvmTokenKind.INT)
        self._expect(LlvmTokenKind.RPAREN)
        if int(num_tok.value) != 0:
            raise self._err(
                ErrorCode.QIR_NONZERO_ADDRSPACE,
                f"Non-zero pointer address space addrspace({num_tok.value}) is prohibited",
                num_tok,
            )

    def _parse_operand(self, ty: str) -> str:
        tok = self._cur()

        if tok.kind == LlvmTokenKind.PCT_IDENT:
            return self._advance().value

        if tok.kind == LlvmTokenKind.AT_IDENT:
            raise self._err(
                ErrorCode.QIR_PROHIBITED_GLOBAL,
                f"Global symbol reference {tok.value!r} is prohibited in ltc v1.0 QIR",
                tok,
            )

        if tok.kind == LlvmTokenKind.IDENT:
            if tok.value in _PROHIBITED_CONSTANTS:
                raise self._err(
                    ErrorCode.QIR_PROHIBITED_CONSTANT,
                    f"Constant {tok.value!r} is prohibited in ltc v1.0 QIR",
                    tok,
                )
            if tok.value == "null":
                if ty != "ptr":
                    raise self._err(
                        ErrorCode.PARSE_LLVM_SYNTAX,
                        f"'null' constant is only valid for ptr, got {ty!r}",
                        tok,
                        invariant="PARSE_LLVM",
                    )
                self._advance()
                return "const:ptr:null"
            if tok.value in ("true", "false"):
                if ty != "i1":
                    raise self._err(
                        ErrorCode.PARSE_LLVM_SYNTAX,
                        f"Boolean literal {tok.value!r} requires i1, got {ty!r}",
                        tok,
                        invariant="PARSE_LLVM",
                    )
                self._advance()
                return "const:i1:1" if tok.value == "true" else "const:i1:0"

        if tok.kind == LlvmTokenKind.INT:
            self._advance()
            if ty in _ALLOWED_INT_TYPES:
                return f"const:{ty}:{int(tok.value)}"
            if ty == "f64":
                return f"const:f64:{format_f64_hex(self._parse_f64_literal(tok.value, tok))}"
            raise self._err(
                ErrorCode.PARSE_LLVM_SYNTAX,
                f"Integer literal {tok.value!r} invalid for type {ty!r}",
                tok,
                invariant="PARSE_LLVM",
            )

        if tok.kind == LlvmTokenKind.FLOAT:
            if ty != "f64":
                raise self._err(
                    ErrorCode.PARSE_LLVM_SYNTAX,
                    f"Float literal {tok.value!r} invalid for type {ty!r}",
                    tok,
                    invariant="PARSE_LLVM",
                )
            self._advance()
            fval = self._parse_f64_literal(tok.value, tok)
            return f"const:f64:{format_f64_hex(fval)}"

        raise self._err(
            ErrorCode.PARSE_LLVM_SYNTAX,
            f"Unexpected operand token {tok.kind.value} ({tok.value!r}) for type {ty!r}",
            tok,
            invariant="PARSE_LLVM",
        )

    def _is_type_start(self, tok: LlvmToken) -> bool:
        if tok.kind in (
            LlvmTokenKind.LBRACE,
            LlvmTokenKind.LBRACKET,
            LlvmTokenKind.LANGLE,
            LlvmTokenKind.PCT_IDENT,
        ):
            return True
        if tok.kind != LlvmTokenKind.IDENT:
            return False
        v = tok.value
        return (
            v in ("void", "ptr", "double")
            or v in _ALLOWED_INT_TYPES
            or v in _KNOWN_PROHIBITED_TYPES
            or _is_arbitrary_int_type(v)
        )

    def _consume_allowlisted_attrs_before_type(self) -> None:
        while self._cur().kind == LlvmTokenKind.IDENT and not self._is_type_start(self._cur()):
            tok = self._cur()
            if tok.value in _STRIP_CALL_PARAM_ATTRS:
                self._advance()
                continue
            raise self._err(
                ErrorCode.QIR_PROHIBITED_ATTR,
                f"Attribute {tok.value!r} is not in the ltc v1.0 closed strip allowlist",
                tok,
            )

    def _consume_allowlisted_attrs_after_type(self, *, is_call_arg: bool) -> None:
        while self._cur().kind == LlvmTokenKind.IDENT:
            tok = self._cur()
            if is_call_arg and tok.value in _VALUE_KEYWORDS:
                break
            if tok.value in _STRIP_CALL_PARAM_ATTRS:
                self._advance()
                continue
            raise self._err(
                ErrorCode.QIR_PROHIBITED_ATTR,
                f"Parameter attribute {tok.value!r} is not in the ltc v1.0 closed strip allowlist",
                tok,
            )

    def _looks_like_stmt_start(self) -> bool:
        tok = self._cur()
        if tok.kind != LlvmTokenKind.IDENT:
            return False
        if self._peek(1).kind == LlvmTokenKind.COLON:
            return True
        return tok.value in (
            "call",
            "tail",
            "musttail",
            "notail",
            "store",
            "br",
            "switch",
            "ret",
            "unreachable",
            "fence",
            "resume",
            "invoke",
            "indirectbr",
            "callbr",
        )


def parse_llvm_ir(source: str) -> RawLlvmModule:
    """Parse textual LLVM IR enforcing the default-deny ltc v1.0 QIR rules."""
    tokens = tokenize_llvm(source)
    return _LlvmParser(tokens).parse_module()
