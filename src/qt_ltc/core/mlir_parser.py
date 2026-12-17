from __future__ import annotations

from typing import Literal, cast

from qt_ltc.core.constants import switch_case_bounds
from qt_ltc.core.errors import ErrorCode, LtcError
from qt_ltc.core.hexfloat import parse_f64_literal
from qt_ltc.core.mlir_lexer import Token, TokenKind, tokenize_mlir
from qt_ltc.core.model import (
    AdmittedContract,
    AttrValue,
    CleanDecodeRow,
    DefectEnvelope,
    ErrorBudget,
    FactorySlotType,
    FaultClass,
    LqubitType,
    LtcType,
    MlirBlock,
    MlirFunc,
    MlirModule,
    MlirOp,
    MlirRegion,
    ProfileFingerprint,
    RendezvousPolicy,
    RerouteMode,
    SeamBatchType,
    SeamMode,
    StallMode,
    StallModel,
    SweepObjective,
    TemplateEntry,
)

type StructAttr = tuple[str, dict[str, AttrValue]]

_VALID_FAULT_CLASSES = frozenset({"ancilla", "coupler", "data"})
_VALID_REROUTE_MODES = frozenset({"relocate_clean", "deform_in_place"})
_VALID_STALL_MODES = frozenset({"prefill", "timeout", "correlated_queue_plugin"})
_VALID_SWEEP_OBJECTIVES = frozenset({"min_eps_wc", "min_t_prog", "min_t_prog_x_eps_wc"})
_VALID_SELECT_MODES = frozenset({"oldest_direct", "freshest_direct"})
_VALID_BATCH_COMMITS = frozenset({"full_seam_batch", "refill_seam_batch"})
_VALID_FAMILIES = frozenset({"rotated_surface", "q412"})
_VALID_ORIENTS = frozenset({"xz", "zx", "iso"})
_VALID_FACTORY_KINDS = frozenset({"magic_t", "magic_ccz"})
_VALID_FACTORY_PHASES = frozenset({"isolated", "merge_committed", "entangled"})
_INT_BIT_WIDTHS: dict[str, int] = {"i1": 1, "i32": 32, "i64": 64}
_VALID_SEAM_MODES = frozenset({"full_batch", "refill"})


class _MlirParser:
    def __init__(self, tokens: list[Token]) -> None:
        self._tokens = tokens
        self._pos = 0
        self._attr_aliases: dict[str, StructAttr] = {}
        self._type_aliases: dict[str, LtcType] = {}

    def _cur(self) -> Token:
        return self._tokens[self._pos]

    def _peek(self, offset: int = 1) -> Token:
        idx = self._pos + offset
        if idx >= len(self._tokens):
            return self._tokens[-1]
        return self._tokens[idx]

    def _advance(self) -> Token:
        tok = self._tokens[self._pos]
        if tok.kind != TokenKind.EOF:
            self._pos += 1
        return tok

    def _err(
        self,
        msg: str,
        tok: Token | None = None,
        code: ErrorCode = ErrorCode.PARSE_MLIR_SYNTAX,
        invariant: str = "PARSE_MLIR",
        *,
        expected: str | None = None,
        actual: str | None = None,
    ) -> LtcError:
        t = self._cur() if tok is None else tok
        return LtcError.create(
            code,
            invariant,
            msg,
            location=f"line {t.line}, col {t.col}",
            expected=expected,
            actual=actual,
        )

    def _expect(self, kind: TokenKind, expected_value: str | None = None) -> Token:
        tok = self._cur()
        if tok.kind != kind:
            raise self._err(f"Expected {kind.value}, got {tok.kind.value} ({tok.value!r})", tok)
        if expected_value is not None and tok.value != expected_value:
            raise self._err(f"Expected {expected_value!r}, got {tok.value!r}", tok)
        return self._advance()

    def _skip_optional_loc(self) -> None:
        while (
            self._cur().kind == TokenKind.IDENT
            and self._cur().value == "loc"
            and self._peek(1).kind == TokenKind.LPAREN
        ):
            self._advance()  # 'loc'
            self._advance()  # '('
            depth = 1
            while depth > 0:
                tok = self._cur()
                if tok.kind == TokenKind.EOF:
                    raise self._err("Unterminated loc(...) annotation", tok)
                if tok.kind == TokenKind.LPAREN:
                    depth += 1
                elif tok.kind == TokenKind.RPAREN:
                    depth -= 1
                self._advance()

    def parse_module(self) -> MlirModule:
        # Top-level attribute and type aliases
        while self._cur().kind in (TokenKind.HASH_IDENT, TokenKind.BANG_IDENT):
            if self._cur().kind == TokenKind.HASH_IDENT:
                alias_tok = self._advance()
                self._expect(TokenKind.EQUAL)
                struct_attr = self._parse_struct_attr()
                self._attr_aliases[alias_tok.value] = struct_attr
            else:
                alias_tok = self._advance()
                self._expect(TokenKind.EQUAL)
                self._type_aliases[alias_tok.value] = self._parse_type()

        # Root module header: generic "builtin.module"() ({ ... }) { ... } : () -> ()
        if self._cur().kind == TokenKind.STRING and self._cur().value == "builtin.module":
            self._advance()
            self._expect(TokenKind.LPAREN)
            self._expect(TokenKind.RPAREN)
            self._expect(TokenKind.LPAREN)
            self._expect(TokenKind.LBRACE)
            lut_sym, lut_entries, funcs = self._parse_generic_module_body()
            self._expect(TokenKind.RBRACE)
            self._expect(TokenKind.RPAREN)
            mod_attrs = self._parse_module_attr_dict()
            self._expect(TokenKind.COLON)
            self._expect(TokenKind.LPAREN)
            self._expect(TokenKind.RPAREN)
            self._expect(TokenKind.ARROW)
            self._expect(TokenKind.LPAREN)
            self._expect(TokenKind.RPAREN)
            self._skip_optional_loc()
        elif self._cur().kind == TokenKind.IDENT and self._cur().value in (
            "module",
            "builtin.module",
        ):
            self._advance()
            # Optional root sym_name (@foo) is stripped per mlir_generic_canonical_ssa_v1
            if self._cur().kind == TokenKind.AT_IDENT:
                self._advance()
            mod_attrs = {}
            if self._cur().kind == TokenKind.IDENT and self._cur().value == "attributes":
                self._advance()
                mod_attrs = self._parse_module_attr_dict()
            self._skip_optional_loc()
            self._expect(TokenKind.LBRACE)
            lut_sym, lut_entries, funcs = self._parse_module_body()
            self._expect(TokenKind.RBRACE)
            self._skip_optional_loc()
        else:
            raise self._err("Expected root 'module' or 'builtin.module' declaration")

        self._expect(TokenKind.EOF)
        return self._build_module(mod_attrs, lut_sym, lut_entries, funcs)

    def _parse_generic_module_body(
        self,
    ) -> tuple[str, tuple[TemplateEntry, ...], tuple[MlirFunc, ...]]:
        lut_sym: str | None = None
        lut_entries: tuple[TemplateEntry, ...] = ()
        funcs: list[MlirFunc] = []

        while self._cur().kind != TokenKind.RBRACE:
            tok = self._cur()
            if tok.kind == TokenKind.EOF:
                raise self._err("Unexpected EOF inside generic module body", tok)
            if tok.kind == TokenKind.STRING and tok.value == "ltc.template_lut":
                if lut_sym is not None:
                    raise self._err("Duplicate ltc.template_lut inside module", tok)
                lut_sym, lut_entries = self._parse_generic_template_lut()
                self._skip_optional_loc()
                continue
            if tok.kind == TokenKind.STRING and tok.value == "func.func":
                funcs.append(self._parse_generic_func())
                self._skip_optional_loc()
                continue
            raise self._err(
                f"Top-level generic op {tok.value!r} lacks a valid module symbol op declaration",
                tok,
                code=ErrorCode.PARSE_MLIR_NON_SYMBOL_TOP_OP,
            )

        if lut_sym is None:
            raise self._err("Module is missing required ltc.template_lut top-level operation")
        return lut_sym, lut_entries, tuple(funcs)

    def _parse_generic_template_lut(self) -> tuple[str, tuple[TemplateEntry, ...]]:
        self._expect(TokenKind.STRING, "ltc.template_lut")
        self._expect(TokenKind.LPAREN)
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.LBRACE)

        sym_name: str | None = None
        entries: list[TemplateEntry] = []
        while self._cur().kind != TokenKind.RBRACE:
            key = self._expect(TokenKind.IDENT).value
            self._expect(TokenKind.EQUAL)
            if key == "sym_name":
                sym_name = self._expect(TokenKind.STRING).value
            elif key == "templates":
                self._expect(TokenKind.LBRACKET)
                while self._cur().kind != TokenKind.RBRACKET:
                    attr_name, fields = self._parse_struct_attr()
                    if attr_name != "#ltc.tmpl":
                        raise self._err(f"Expected #ltc.tmpl in templates, got {attr_name!r}")
                    entries.append(
                        TemplateEntry(
                            id=_req_int(fields, "id", "#ltc.tmpl"),
                            kind=_req_str(fields, "kind", "#ltc.tmpl"),
                            d_eff=_req_int(fields, "d_eff", "#ltc.tmpl"),
                            w_cut=_req_int(fields, "w_cut", "#ltc.tmpl"),
                            p_cyc=_req_float(fields, "p_cyc", "#ltc.tmpl"),
                            d_eps_drop=_req_float(fields, "d_eps_drop", "#ltc.tmpl"),
                            t_dec_ns=_req_int(fields, "t_dec_ns", "#ltc.tmpl"),
                        )
                    )
                    if self._cur().kind == TokenKind.COMMA:
                        self._advance()
                self._expect(TokenKind.RBRACKET)
            else:
                _ = self._parse_attr_value()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()

        self._expect(TokenKind.RBRACE)
        self._expect(TokenKind.COLON)
        self._expect(TokenKind.LPAREN)
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.ARROW)
        self._expect(TokenKind.LPAREN)
        self._expect(TokenKind.RPAREN)

        if sym_name is None:
            raise self._err("Generic ltc.template_lut missing sym_name attribute")
        return sym_name, tuple(entries)

    def _parse_generic_func(self) -> MlirFunc:
        self._expect(TokenKind.STRING, "func.func")
        self._expect(TokenKind.LPAREN)
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.LPAREN)
        body = self._parse_region()
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.LBRACE)

        sym_name: str | None = None
        param_tys: tuple[LtcType, ...] = ()
        result_types: tuple[LtcType, ...] = ()
        has_function_type = False
        while self._cur().kind != TokenKind.RBRACE:
            key = self._expect(TokenKind.IDENT).value
            self._expect(TokenKind.EQUAL)
            if key == "sym_name":
                sym_name = self._expect(TokenKind.STRING).value
            elif key == "function_type":
                has_function_type = True
                param_tys = self._parse_type_list_or_single()
                self._expect(TokenKind.ARROW)
                result_types = self._parse_type_list_or_single()
            else:
                _ = self._parse_attr_value()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()

        self._expect(TokenKind.RBRACE)
        self._expect(TokenKind.COLON)
        self._expect(TokenKind.LPAREN)
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.ARROW)
        self._expect(TokenKind.LPAREN)
        self._expect(TokenKind.RPAREN)

        if sym_name is None:
            raise self._err("Generic func.func missing sym_name attribute")
        if not has_function_type:
            raise self._err(f"Generic func.func @{sym_name} missing function_type attribute")

        if body.blocks and body.blocks[0].args:
            entry_arg_types = tuple(ty for _, ty in body.blocks[0].args)
            if entry_arg_types != param_tys:
                raise self._err(
                    f"Generic func.func @{sym_name} entry block arg types {entry_arg_types} "
                    f"do not match function_type params {param_tys}"
                )
            params = body.blocks[0].args
        elif param_tys:
            if body.blocks:
                raise self._err(
                    f"Generic func.func @{sym_name} entry block is missing parameter arguments"
                )
            params = tuple((f"%{idx}", ty) for idx, ty in enumerate(param_tys))
        else:
            params = ()
        return MlirFunc(
            sym_name=sym_name,
            params=params,
            result_types=result_types,
            body=body,
        )

    def _parse_module_body(self) -> tuple[str, tuple[TemplateEntry, ...], tuple[MlirFunc, ...]]:
        lut_sym: str | None = None
        lut_entries: tuple[TemplateEntry, ...] = ()
        funcs: list[MlirFunc] = []

        while self._cur().kind != TokenKind.RBRACE:
            tok = self._cur()
            if tok.kind == TokenKind.EOF:
                raise self._err("Unexpected EOF inside module body", tok)
            if tok.kind == TokenKind.IDENT and tok.value == "ltc.template_lut":
                if lut_sym is not None:
                    raise self._err("Duplicate ltc.template_lut inside module", tok)
                lut_sym, lut_entries = self._parse_template_lut()
                self._skip_optional_loc()
                continue
            if tok.kind == TokenKind.IDENT and tok.value == "func.func":
                funcs.append(self._parse_func())
                self._skip_optional_loc()
                continue
            raise self._err(
                f"Top-level operation {tok.value!r} lacks a valid module symbol op declaration",
                tok,
                code=ErrorCode.PARSE_MLIR_NON_SYMBOL_TOP_OP,
            )

        if lut_sym is None:
            raise self._err("Module is missing required ltc.template_lut top-level operation")
        return lut_sym, lut_entries, tuple(funcs)

    def _parse_template_lut(self) -> tuple[str, tuple[TemplateEntry, ...]]:
        self._expect(TokenKind.IDENT, "ltc.template_lut")
        sym_tok = self._expect(TokenKind.AT_IDENT)
        sym_name = sym_tok.value[1:]
        self._expect(TokenKind.LBRACKET)
        entries: list[TemplateEntry] = []
        while self._cur().kind != TokenKind.RBRACKET:
            attr_name, fields = self._parse_struct_attr()
            if attr_name != "#ltc.tmpl":
                raise self._err(f"Expected #ltc.tmpl entry in template_lut, got {attr_name!r}")
            entries.append(
                TemplateEntry(
                    id=_req_int(fields, "id", "#ltc.tmpl"),
                    kind=_req_str(fields, "kind", "#ltc.tmpl"),
                    d_eff=_req_int(fields, "d_eff", "#ltc.tmpl"),
                    w_cut=_req_int(fields, "w_cut", "#ltc.tmpl"),
                    p_cyc=_req_float(fields, "p_cyc", "#ltc.tmpl"),
                    d_eps_drop=_req_float(fields, "d_eps_drop", "#ltc.tmpl"),
                    t_dec_ns=_req_int(fields, "t_dec_ns", "#ltc.tmpl"),
                )
            )
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RBRACKET)
        return sym_name, tuple(entries)

    def _parse_func(self) -> MlirFunc:
        self._expect(TokenKind.IDENT, "func.func")
        sym_tok = self._expect(TokenKind.AT_IDENT)
        sym_name = sym_tok.value[1:]

        self._expect(TokenKind.LPAREN)
        params: list[tuple[str, LtcType]] = []
        while self._cur().kind != TokenKind.RPAREN:
            p_tok = self._expect(TokenKind.PCT_IDENT)
            self._expect(TokenKind.COLON)
            p_ty = self._parse_type()
            self._skip_optional_loc()
            params.append((p_tok.value, p_ty))
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RPAREN)

        result_types: tuple[LtcType, ...] = ()
        if self._cur().kind == TokenKind.ARROW:
            self._advance()
            result_types = self._parse_type_list_or_single()

        if self._cur().kind == TokenKind.IDENT and self._cur().value == "attributes":
            self._advance()
            self._parse_attr_dict()

        self._skip_optional_loc()
        body = self._parse_region(entry_params=tuple(params))
        return MlirFunc(
            sym_name=sym_name,
            params=tuple(params),
            result_types=result_types,
            body=body,
        )

    def _parse_region(
        self,
        *,
        entry_params: tuple[tuple[str, LtcType], ...] = (),
    ) -> MlirRegion:
        self._expect(TokenKind.LBRACE)
        blocks: list[MlirBlock] = []

        if self._cur().kind == TokenKind.RBRACE:
            self._advance()
            return MlirRegion(blocks=())

        if self._cur().kind == TokenKind.CARET_IDENT:
            seen_labels: set[str] = set()
            first_block = True
            while self._cur().kind != TokenKind.RBRACE:
                lbl_tok = self._expect(TokenKind.CARET_IDENT)
                if lbl_tok.value in seen_labels:
                    raise self._err(
                        f"Duplicate block label {lbl_tok.value!r} in region",
                        lbl_tok,
                    )
                seen_labels.add(lbl_tok.value)
                b_args: list[tuple[str, LtcType]] = []
                if self._cur().kind == TokenKind.LPAREN:
                    self._advance()
                    while self._cur().kind != TokenKind.RPAREN:
                        a_tok = self._expect(TokenKind.PCT_IDENT)
                        self._expect(TokenKind.COLON)
                        a_ty = self._parse_type()
                        self._skip_optional_loc()
                        b_args.append((a_tok.value, a_ty))
                        if self._cur().kind == TokenKind.COMMA:
                            self._advance()
                    self._expect(TokenKind.RPAREN)
                self._expect(TokenKind.COLON)
                block_args = tuple(b_args) if b_args else (entry_params if first_block else ())
                first_block = False
                ops = self._parse_block_ops()
                blocks.append(MlirBlock(label=lbl_tok.value, args=block_args, ops=tuple(ops)))
        else:
            seen_labels = {"^entry"}
            ops = self._parse_block_ops()
            blocks.append(MlirBlock(label="^entry", args=entry_params, ops=tuple(ops)))
            while self._cur().kind == TokenKind.CARET_IDENT:
                lbl_tok = self._expect(TokenKind.CARET_IDENT)
                if lbl_tok.value in seen_labels:
                    raise self._err(
                        f"Duplicate block label {lbl_tok.value!r} in region",
                        lbl_tok,
                    )
                seen_labels.add(lbl_tok.value)
                b_args = []
                if self._cur().kind == TokenKind.LPAREN:
                    self._advance()
                    while self._cur().kind != TokenKind.RPAREN:
                        a_tok = self._expect(TokenKind.PCT_IDENT)
                        self._expect(TokenKind.COLON)
                        a_ty = self._parse_type()
                        self._skip_optional_loc()
                        b_args.append((a_tok.value, a_ty))
                        if self._cur().kind == TokenKind.COMMA:
                            self._advance()
                    self._expect(TokenKind.RPAREN)
                self._expect(TokenKind.COLON)
                more_ops = self._parse_block_ops()
                blocks.append(
                    MlirBlock(label=lbl_tok.value, args=tuple(b_args), ops=tuple(more_ops))
                )

        self._expect(TokenKind.RBRACE)
        return MlirRegion(blocks=tuple(blocks))

    def _parse_block_ops(self) -> list[MlirOp]:
        ops: list[MlirOp] = []
        while self._cur().kind not in (TokenKind.RBRACE, TokenKind.CARET_IDENT, TokenKind.EOF):
            ops.append(self._parse_op())
            self._skip_optional_loc()
        return ops

    def _parse_op(self) -> MlirOp:
        lhs_names: list[str] = []
        if self._cur().kind == TokenKind.PCT_IDENT:
            lhs_names.append(self._advance().value)
            while self._cur().kind == TokenKind.COMMA:
                self._advance()
                lhs_names.append(self._expect(TokenKind.PCT_IDENT).value)
            self._expect(TokenKind.EQUAL)

        if self._cur().kind == TokenKind.STRING:
            return self._parse_generic_op(lhs_names)

        op_tok = self._expect(TokenKind.IDENT)
        op_name = op_tok.value

        if op_name in ("return", "func.return"):
            return self._parse_return_op(lhs_names)
        if op_name == "scf.yield":
            return self._parse_yield_op(lhs_names)
        if op_name == "cf.br":
            return self._parse_cf_br(lhs_names)
        if op_name == "cf.cond_br":
            return self._parse_cf_cond_br(lhs_names)
        if op_name == "cf.switch":
            return self._parse_cf_switch(lhs_names)
        if op_name == "scf.if":
            return self._parse_scf_if(lhs_names)
        if op_name == "ltc.cond_clifford":
            return self._parse_cond_clifford(lhs_names)

        return self._parse_custom_op(op_name, lhs_names)

    def _parse_generic_op(self, lhs_names: list[str]) -> MlirOp:
        op_name = self._expect(TokenKind.STRING).value
        self._expect(TokenKind.LPAREN)
        operands: list[str] = []
        while self._cur().kind != TokenKind.RPAREN:
            operands.append(self._expect(TokenKind.PCT_IDENT).value)
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RPAREN)

        successors: list[str] = []
        if self._cur().kind == TokenKind.LBRACKET:
            self._advance()
            while self._cur().kind != TokenKind.RBRACKET:
                successors.append(self._expect(TokenKind.CARET_IDENT).value)
                if self._cur().kind == TokenKind.COMMA:
                    self._advance()
            self._expect(TokenKind.RBRACKET)

        regions: list[MlirRegion] = []
        if self._cur().kind == TokenKind.LPAREN:
            self._advance()
            while self._cur().kind != TokenKind.RPAREN:
                regions.append(self._parse_region())
                if self._cur().kind == TokenKind.COMMA:
                    self._advance()
            self._expect(TokenKind.RPAREN)

        attrs: dict[str, AttrValue] = {}
        if self._cur().kind == TokenKind.LBRACE:
            attrs = self._parse_attr_dict()

        self._expect(TokenKind.COLON)
        self._expect(TokenKind.LPAREN)
        while self._cur().kind != TokenKind.RPAREN:
            self._parse_type()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.ARROW)
        res_types = self._parse_type_list_or_single()
        results = self._pair_results(lhs_names, res_types, op_name)
        if op_name == "scf.if":
            self._validate_scf_if_regions(regions)
        return MlirOp(
            op_name=op_name,
            results=results,
            operands=tuple(operands),
            attrs=_sort_attrs(attrs),
            regions=tuple(regions),
            successors=tuple(successors),
        )

    def _parse_return_op(self, lhs_names: list[str]) -> MlirOp:
        if lhs_names:
            raise self._err("func.return cannot define SSA results")
        operands: list[str] = []
        while self._cur().kind == TokenKind.PCT_IDENT:
            operands.append(self._advance().value)
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
            else:
                break
        if self._cur().kind == TokenKind.COLON:
            self._advance()
            self._parse_type()
            while self._cur().kind == TokenKind.COMMA:
                self._advance()
                self._parse_type()
        return MlirOp(op_name="func.return", results=(), operands=tuple(operands), attrs=())

    def _parse_yield_op(self, lhs_names: list[str]) -> MlirOp:
        if lhs_names:
            raise self._err("scf.yield cannot define SSA results")
        operands: list[str] = []
        while self._cur().kind == TokenKind.PCT_IDENT:
            operands.append(self._advance().value)
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
            else:
                break
        if self._cur().kind == TokenKind.COLON:
            self._advance()
            self._parse_type()
            while self._cur().kind == TokenKind.COMMA:
                self._advance()
                self._parse_type()
        return MlirOp(op_name="scf.yield", results=(), operands=tuple(operands), attrs=())

    def _parse_branch_args(self) -> list[str]:
        args: list[str] = []
        if self._cur().kind == TokenKind.LPAREN:
            self._advance()
            while self._cur().kind != TokenKind.RPAREN:
                args.append(self._expect(TokenKind.PCT_IDENT).value)
                self._expect(TokenKind.COLON)
                self._parse_type()
                if self._cur().kind == TokenKind.COMMA:
                    self._advance()
            self._expect(TokenKind.RPAREN)
        return args

    def _parse_cf_br(self, lhs_names: list[str]) -> MlirOp:
        if lhs_names:
            raise self._err("cf.br cannot define SSA results")
        target = self._expect(TokenKind.CARET_IDENT).value
        b_args = self._parse_branch_args()
        return MlirOp(
            op_name="cf.br",
            results=(),
            operands=tuple(b_args),
            attrs=(),
            successors=(target,),
        )

    def _parse_cf_cond_br(self, lhs_names: list[str]) -> MlirOp:
        if lhs_names:
            raise self._err("cf.cond_br cannot define SSA results")
        cond = self._expect(TokenKind.PCT_IDENT).value
        self._expect(TokenKind.COMMA)
        true_dest = self._expect(TokenKind.CARET_IDENT).value
        true_args = self._parse_branch_args()
        self._expect(TokenKind.COMMA)
        false_dest = self._expect(TokenKind.CARET_IDENT).value
        false_args = self._parse_branch_args()
        attrs: dict[str, AttrValue] = {}
        if true_args or false_args:
            attrs["operand_segment_sizes"] = (1, len(true_args), len(false_args))
        return MlirOp(
            op_name="cf.cond_br",
            results=(),
            operands=(cond, *true_args, *false_args),
            attrs=_sort_attrs(attrs),
            successors=(true_dest, false_dest),
        )

    def _parse_cf_switch(self, lhs_names: list[str]) -> MlirOp:
        if lhs_names:
            raise self._err("cf.switch cannot define SSA results")
        val = self._expect(TokenKind.PCT_IDENT).value
        self._expect(TokenKind.COLON)
        sel_tok = self._cur()
        sel_ty = self._parse_type()
        if not isinstance(sel_ty, str) or sel_ty not in _INT_BIT_WIDTHS:
            raise self._err(
                f"cf.switch selector type must be integer (i1, i32, i64), got {sel_ty!r}",
                tok=sel_tok,
                code=ErrorCode.LTC_CFG_MALFORMED,
                invariant="CFG",
                actual=str(sel_ty),
            )
        lo, hi = switch_case_bounds(_INT_BIT_WIDTHS[sel_ty])
        self._expect(TokenKind.COMMA)
        self._expect(TokenKind.LBRACKET)

        default_dest: str | None = None
        cases: list[tuple[int, str]] = []
        seen_cases: set[int] = set()
        while self._cur().kind != TokenKind.RBRACKET:
            if self._cur().kind == TokenKind.IDENT and self._cur().value == "default":
                self._advance()
                self._expect(TokenKind.COLON)
                default_dest = self._expect(TokenKind.CARET_IDENT).value
                default_args = self._parse_branch_args()
                if default_args:
                    raise self._err(
                        "cf.switch does not support branch arguments on default destination"
                    )
            else:
                case_tok = self._expect(TokenKind.INT)
                case_val = int(case_tok.value)
                if case_val in seen_cases:
                    raise self._err(
                        f"Duplicate case value {case_val} in cf.switch",
                        tok=case_tok,
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                        actual=str(case_val),
                    )
                seen_cases.add(case_val)
                if case_val < lo or case_val > hi:
                    raise self._err(
                        f"cf.switch case value {case_val} outside {sel_ty} range [{lo}, {hi}]",
                        tok=case_tok,
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                        expected=f"[{lo}, {hi}]",
                        actual=str(case_val),
                    )
                self._expect(TokenKind.COLON)
                dest = self._expect(TokenKind.CARET_IDENT).value
                case_args = self._parse_branch_args()
                if case_args:
                    raise self._err(
                        f"cf.switch does not support branch arguments on case {case_val}"
                    )
                cases.append((case_val, dest))
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RBRACKET)

        if default_dest is None:
            raise self._err("cf.switch requires a default destination")
        cases.sort(key=lambda pair: pair[0])
        successors = (default_dest, *(dest for _, dest in cases))
        attrs: dict[str, AttrValue] = {"case_values": tuple(c for c, _ in cases)}
        return MlirOp(
            op_name="cf.switch",
            results=(),
            operands=(val,),
            attrs=_sort_attrs(attrs),
            successors=successors,
        )

    def _validate_scf_if_regions(self, regions: list[MlirRegion]) -> None:
        for reg_idx, reg in enumerate(regions):
            if not reg.blocks:
                raise self._err(
                    f"scf.if region {reg_idx} must contain at least one block",
                    code=ErrorCode.LTC_CFG_MALFORMED,
                    invariant="CFG",
                    expected=">= 1 block",
                    actual="0",
                )
            for blk in reg.blocks:
                if not blk.ops:
                    raise self._err(
                        f"Empty block {blk.label!r} in scf.if region {reg_idx}",
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                    )
                for idx, op in enumerate(blk.ops[:-1]):
                    if op.op_name in (
                        "func.return",
                        "cf.br",
                        "cf.cond_br",
                        "cf.switch",
                        "scf.yield",
                    ):
                        raise self._err(
                            f"Terminator op {op.op_name!r} at index {idx} in scf.if block {blk.label!r} must appear only at end of block",
                            code=ErrorCode.LTC_CFG_MALFORMED,
                            invariant="CFG",
                        )
                tail_op = blk.ops[-1].op_name
                if tail_op != "scf.yield":
                    raise self._err(
                        f"scf.if block {blk.label!r} must terminate with 'scf.yield', got {tail_op!r}",
                        code=ErrorCode.LTC_CFG_MALFORMED,
                        invariant="CFG",
                        expected="scf.yield",
                        actual=tail_op,
                    )

    def _parse_scf_if(self, lhs_names: list[str]) -> MlirOp:
        cond = self._expect(TokenKind.PCT_IDENT).value
        res_types: tuple[LtcType, ...] = ()
        if self._cur().kind == TokenKind.ARROW:
            self._advance()
            res_types = self._parse_type_list_or_single()

        then_region = self._parse_region()
        regions: list[MlirRegion] = [then_region]
        if self._cur().kind == TokenKind.IDENT and self._cur().value == "else":
            self._advance()
            regions.append(self._parse_region())

        self._validate_scf_if_regions(regions)

        attrs: dict[str, AttrValue] = {}
        if self._cur().kind == TokenKind.LBRACE:
            attrs = self._parse_attr_dict()

        results = self._pair_results(lhs_names, res_types, "scf.if")
        return MlirOp(
            op_name="scf.if",
            results=results,
            operands=(cond,),
            attrs=_sort_attrs(attrs),
            regions=tuple(regions),
        )

    def _parse_cond_clifford(self, lhs_names: list[str]) -> MlirOp:
        gate = self._expect(TokenKind.STRING).value
        q_op = self._expect(TokenKind.PCT_IDENT).value
        self._expect(TokenKind.IDENT, "if")
        cond_op = self._expect(TokenKind.PCT_IDENT).value

        attrs: dict[str, AttrValue] = {"gate": gate}
        if self._cur().kind == TokenKind.LBRACE:
            parsed_attrs = self._parse_attr_dict()
            attrs.update(parsed_attrs)

        res_types = self._parse_op_func_signature()
        results = self._pair_results(lhs_names, res_types, "ltc.cond_clifford")
        return MlirOp(
            op_name="ltc.cond_clifford",
            results=results,
            operands=(q_op, cond_op),
            attrs=_sort_attrs(attrs),
        )

    def _parse_custom_op(self, op_name: str, lhs_names: list[str]) -> MlirOp:
        operands: list[str] = []
        while self._cur().kind == TokenKind.PCT_IDENT:
            operands.append(self._advance().value)
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
            else:
                break

        attrs: dict[str, AttrValue] = {}
        if self._cur().kind == TokenKind.LBRACE:
            attrs = self._parse_attr_dict()

        res_types = self._parse_op_func_signature()
        results = self._pair_results(lhs_names, res_types, op_name)
        return MlirOp(
            op_name=op_name,
            results=results,
            operands=tuple(operands),
            attrs=_sort_attrs(attrs),
        )

    def _parse_op_func_signature(self) -> tuple[LtcType, ...]:
        self._expect(TokenKind.COLON)
        self._expect(TokenKind.LPAREN)
        while self._cur().kind != TokenKind.RPAREN:
            self._parse_type()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.ARROW)
        return self._parse_type_list_or_single()

    def _pair_results(
        self,
        lhs_names: list[str],
        res_types: tuple[LtcType, ...],
        op_name: str,
    ) -> tuple[tuple[str, LtcType], ...]:
        if len(lhs_names) != len(res_types):
            raise self._err(
                f"Operation {op_name!r} defines {len(lhs_names)} SSA result(s) "
                f"but signature declares {len(res_types)}"
            )
        return tuple(zip(lhs_names, res_types, strict=True))

    def _parse_type_list_or_single(self) -> tuple[LtcType, ...]:
        if self._cur().kind == TokenKind.LPAREN:
            self._advance()
            types: list[LtcType] = []
            while self._cur().kind != TokenKind.RPAREN:
                types.append(self._parse_type())
                if self._cur().kind == TokenKind.COMMA:
                    self._advance()
            self._expect(TokenKind.RPAREN)
            return tuple(types)
        return (self._parse_type(),)

    def _parse_type(self) -> LtcType:
        tok = self._cur()
        if tok.kind == TokenKind.IDENT:
            if tok.value == "i1":
                self._advance()
                return "i1"
            if tok.value == "i32":
                self._advance()
                return "i32"
            if tok.value == "i64":
                self._advance()
                return "i64"
            if tok.value == "f64":
                self._advance()
                return "f64"
            raise self._err(f"Unsupported MLIR scalar type {tok.value!r}", tok)

        if tok.kind == TokenKind.BANG_IDENT:
            self._advance()
            if tok.value in self._type_aliases:
                return self._type_aliases[tok.value]
            if tok.value == "!ltc.lqubit":
                kv = self._parse_angle_kv_dict()
                family = _req_str(kv, "family", "!ltc.lqubit")
                orient = _req_str(kv, "orient", "!ltc.lqubit")
                d = _req_int(kv, "d", "!ltc.lqubit")
                if family not in _VALID_FAMILIES:
                    raise self._err(f"Invalid lqubit family {family!r}", tok)
                if orient not in _VALID_ORIENTS:
                    raise self._err(f"Invalid lqubit orient {orient!r}", tok)
                return LqubitType(
                    family=cast(Literal["rotated_surface", "q412"], family),
                    d=d,
                    orient=cast(Literal["xz", "zx", "iso"], orient),
                )
            if tok.value == "!ltc.factory_slot":
                kv = self._parse_angle_kv_dict()
                kind = _req_str(kv, "kind", "!ltc.factory_slot")
                phase = _req_str(kv, "phase", "!ltc.factory_slot")
                if kind not in _VALID_FACTORY_KINDS:
                    raise self._err(f"Invalid factory_slot kind {kind!r}", tok)
                if phase not in _VALID_FACTORY_PHASES:
                    raise self._err(f"Invalid factory_slot phase {phase!r}", tok)
                return FactorySlotType(
                    kind=cast(Literal["magic_t", "magic_ccz"], kind),
                    phase=cast(Literal["isolated", "merge_committed", "entangled"], phase),
                )
            if tok.value == "!ltc.seam_batch":
                kv = self._parse_angle_kv_dict()
                d_s = _req_int(kv, "d_s", "!ltc.seam_batch")
                mode = _req_str(kv, "mode", "!ltc.seam_batch")
                batch_size = _req_int(kv, "batch_size", "!ltc.seam_batch")
                if mode not in _VALID_SEAM_MODES:
                    raise self._err(f"Invalid seam_batch mode {mode!r}", tok)
                return SeamBatchType(
                    d_s=d_s,
                    mode=cast(SeamMode, mode),
                    batch_size=batch_size,
                )
            raise self._err(f"Unknown MLIR type {tok.value!r}", tok)

        raise self._err(f"Expected MLIR type, got {tok.kind.value} ({tok.value!r})", tok)

    def _parse_struct_attr(self) -> StructAttr:
        tag_tok = self._expect(TokenKind.HASH_IDENT)
        fields = self._parse_angle_kv_dict()
        return (tag_tok.value, fields)

    def _parse_angle_kv_dict(self) -> dict[str, AttrValue]:
        self._expect(TokenKind.LANGLE)
        fields: dict[str, AttrValue] = {}
        while self._cur().kind != TokenKind.RANGLE:
            key = self._expect(TokenKind.IDENT).value
            self._expect(TokenKind.EQUAL)
            fields[key] = self._parse_attr_value()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RANGLE)
        return fields

    def _parse_module_attr_dict(self) -> dict[str, AttrValue | StructAttr]:
        self._expect(TokenKind.LBRACE)
        result: dict[str, AttrValue | StructAttr] = {}
        while self._cur().kind != TokenKind.RBRACE:
            key = self._expect(TokenKind.IDENT).value
            self._expect(TokenKind.EQUAL)
            if self._cur().kind == TokenKind.HASH_IDENT:
                h_tok = self._cur()
                if h_tok.value in self._attr_aliases:
                    self._advance()
                    result[key] = self._attr_aliases[h_tok.value]
                elif self._peek(1).kind == TokenKind.LANGLE:
                    result[key] = self._parse_struct_attr()
                else:
                    result[key] = self._parse_attr_value()
            else:
                result[key] = self._parse_attr_value()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RBRACE)
        return result

    def _parse_attr_dict(self) -> dict[str, AttrValue]:
        self._expect(TokenKind.LBRACE)
        result: dict[str, AttrValue] = {}
        while self._cur().kind != TokenKind.RBRACE:
            key = self._expect(TokenKind.IDENT).value
            self._expect(TokenKind.EQUAL)
            result[key] = self._parse_attr_value()
            if self._cur().kind == TokenKind.COMMA:
                self._advance()
        self._expect(TokenKind.RBRACE)
        return result

    def _parse_attr_value(self) -> AttrValue:
        tok = self._cur()

        if tok.kind == TokenKind.STRING:
            self._advance()
            return tok.value

        if tok.kind == TokenKind.INT:
            self._advance()
            val: int | float = int(tok.value)
            if self._cur().kind == TokenKind.COLON:
                self._advance()
                ty_tok = self._expect(TokenKind.IDENT)
                if ty_tok.value == "f64":
                    val = float(val)
                elif ty_tok.value not in ("i1", "i32", "i64"):
                    raise self._err(f"Unsupported integer attr type {ty_tok.value!r}", ty_tok)
            return val

        if tok.kind == TokenKind.FLOAT:
            self._advance()
            fval = parse_f64_literal(tok.value)
            if self._cur().kind == TokenKind.COLON:
                self._advance()
                ty_tok = self._expect(TokenKind.IDENT)
                if ty_tok.value != "f64":
                    raise self._err(f"Expected f64 type suffix, got {ty_tok.value!r}", ty_tok)
            return fval

        if tok.kind == TokenKind.IDENT:
            if tok.value == "true":
                self._advance()
                return True
            if tok.value == "false":
                self._advance()
                return False
            raise self._err(f"Unexpected identifier {tok.value!r} in attribute value", tok)

        if tok.kind == TokenKind.AT_IDENT:
            self._advance()
            return tok.value

        if tok.kind == TokenKind.HASH_IDENT:
            self._advance()
            if tok.value == "#ltc.none":
                return None
            if tok.value == "#ltc.branch":
                self._expect(TokenKind.LANGLE)
                b_str = self._expect(TokenKind.STRING).value
                self._expect(TokenKind.RANGLE)
                return b_str
            raise self._err(f"Unsupported attribute reference {tok.value!r}", tok)

        if tok.kind == TokenKind.LBRACKET:
            self._advance()
            items: list[AttrValue] = []
            while self._cur().kind != TokenKind.RBRACKET:
                items.append(self._parse_attr_value())
                if self._cur().kind == TokenKind.COMMA:
                    self._advance()
            self._expect(TokenKind.RBRACKET)
            return tuple(items)

        if tok.kind == TokenKind.LBRACE:
            nested = self._parse_attr_dict()
            return _sort_attrs(nested)

        raise self._err(
            f"Unexpected token {tok.kind.value} ({tok.value!r}) in attribute value", tok
        )

    def _build_module(
        self,
        mod_attrs: dict[str, AttrValue | StructAttr],
        lut_sym: str,
        lut_entries: tuple[TemplateEntry, ...],
        funcs: tuple[MlirFunc, ...],
    ) -> MlirModule:
        version_raw = mod_attrs.get("ltc.version")
        if not isinstance(version_raw, str):
            raise self._err("Missing or non-string module attribute 'ltc.version'")

        verified_raw = mod_attrs.get("ltc.schedule_verified")
        if not isinstance(verified_raw, bool):
            raise self._err("Missing or non-bool module attribute 'ltc.schedule_verified'")

        active_patches_raw = mod_attrs.get("ltc.active_patches")
        if not isinstance(active_patches_raw, int) or isinstance(active_patches_raw, bool):
            raise self._err("Missing or non-integer module attribute 'ltc.active_patches'")

        resid_tmpl_id_raw = mod_attrs.get("ltc.resid_tmpl_id")
        if not isinstance(resid_tmpl_id_raw, int) or isinstance(resid_tmpl_id_raw, bool):
            raise self._err("Missing or non-integer module attribute 'ltc.resid_tmpl_id'")

        profile = _build_profile(_req_struct(mod_attrs, "ltc.profile", "#ltc.profile_fingerprint"))
        envelope = _build_envelope(_req_struct(mod_attrs, "ltc.envelope", "#ltc.defect_envelope"))
        budget = _build_budget(_req_struct(mod_attrs, "ltc.budget", "#ltc.error_budget"))
        policy = _build_policy(_req_struct(mod_attrs, "ltc.policy", "#ltc.rendezvous_policy"))
        stall_model = _build_stall_model(
            _req_struct(mod_attrs, "ltc.stall_model", "#ltc.stall_model")
        )
        admitted = _build_admitted(_req_struct(mod_attrs, "ltc.admitted", "#ltc.admitted_contract"))

        return MlirModule(
            ltc_version=version_raw,
            schedule_verified=verified_raw,
            active_patches=active_patches_raw,
            resid_tmpl_id=resid_tmpl_id_raw,
            profile=profile,
            envelope=envelope,
            budget=budget,
            policy=policy,
            stall_model=stall_model,
            admitted=admitted,
            template_lut_sym=lut_sym,
            template_lut=lut_entries,
            functions=funcs,
        )


def _sort_attrs(attrs: dict[str, AttrValue]) -> tuple[tuple[str, AttrValue], ...]:
    return tuple(sorted(attrs.items(), key=lambda kv: kv[0].encode("utf-8")))


def _req_struct(
    mod_attrs: dict[str, AttrValue | StructAttr],
    key: str,
    expected_tag: str,
) -> dict[str, AttrValue]:
    raw = mod_attrs.get(key)
    if (
        isinstance(raw, tuple)
        and len(raw) == 2
        and isinstance(raw[0], str)
        and isinstance(raw[1], dict)
        and raw[0] == expected_tag
    ):
        return raw[1]
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        f"Missing or invalid module attribute {key!r} (expected {expected_tag})",
    )


def _req_str(fields: dict[str, AttrValue], key: str, ctx: str) -> str:
    val = fields.get(key)
    if isinstance(val, str):
        return val
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        f"Missing or non-string field {key!r} in {ctx}",
    )


def _req_int(fields: dict[str, AttrValue], key: str, ctx: str) -> int:
    val = fields.get(key)
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        f"Missing or non-integer field {key!r} in {ctx}",
    )


def _opt_int(fields: dict[str, AttrValue], key: str, ctx: str) -> int | None:
    if key not in fields:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Missing field {key!r} in {ctx}",
        )
    val = fields[key]
    if val is None:
        return None
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        f"Expected int or #ltc.none for field {key!r} in {ctx}",
    )


def _req_float(fields: dict[str, AttrValue], key: str, ctx: str) -> float:
    val = fields.get(key)
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        f"Missing or non-float field {key!r} in {ctx}",
    )


def _opt_float(fields: dict[str, AttrValue], key: str, ctx: str) -> float | None:
    if key not in fields:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Missing field {key!r} in {ctx}",
        )
    val = fields[key]
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        f"Expected float or #ltc.none for field {key!r} in {ctx}",
    )


def _req_str_tuple(fields: dict[str, AttrValue], key: str, ctx: str) -> tuple[str, ...]:
    val = fields.get(key)
    if not isinstance(val, tuple):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Missing or non-array field {key!r} in {ctx}",
        )
    out: list[str] = []
    for item in val:
        if not isinstance(item, str):
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                f"Expected string elements in {ctx}.{key}",
            )
        out.append(item)
    return tuple(out)


def _build_profile(f: dict[str, AttrValue]) -> ProfileFingerprint:
    ctx = "#ltc.profile_fingerprint"
    raw_table = f.get("t_dec_table")
    if not isinstance(raw_table, tuple):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX, "PARSE_MLIR", f"Missing t_dec_table in {ctx}"
        )
    rows: list[CleanDecodeRow] = []
    for row in raw_table:
        if (
            not isinstance(row, tuple)
            or len(row) != 3
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in row)
        ):
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                f"Each t_dec_table entry in {ctx} must be [d_clean, w_cut_clean, t_dec_ns]",
            )
        r0, r1, r2 = cast(tuple[int, int, int], row)
        rows.append(CleanDecodeRow(d_clean=r0, w_cut_clean=r1, t_dec_ns=r2))

    return ProfileFingerprint(
        profile_hash=_req_str(f, "profile_hash", ctx),
        machine=_req_str(f, "machine", ctx),
        d=_req_int(f, "d", ctx),
        ctrl_fw=_req_str(f, "ctrl_fw", ctx),
        dec_fw=_req_str(f, "dec_fw", ctx),
        p_phys=_req_float(f, "p_phys", ctx),
        tau_se_ns=_req_int(f, "tau_se_ns", ctx),
        t_io_ns=_req_int(f, "t_io_ns", ctx),
        t_dec0_ns=_req_int(f, "t_dec0_ns", ctx),
        D_hw_max_cyc=_req_int(f, "D_hw_max_cyc", ctx),
        lambda_fault_per_cyc=_req_float(f, "lambda_fault_per_cyc", ctx),
        n_detect_cyc=_req_int(f, "n_detect_cyc", ctx),
        t_solve_wc_ns=_req_int(f, "t_solve_wc_ns", ctx),
        barrier_set=_req_str_tuple(f, "barrier_set", ctx),
        t_dec_table=tuple(rows),
    )


def _build_envelope(f: dict[str, AttrValue]) -> DefectEnvelope:
    ctx = "#ltc.defect_envelope"
    raw_classes = _req_str_tuple(f, "classes", ctx)
    for cls_name in raw_classes:
        if cls_name not in _VALID_FAULT_CLASSES:
            raise LtcError.create(
                ErrorCode.V1_EMPTY_FAULT_CLASSES,
                "V1",
                f"Invalid fault class {cls_name!r} in {ctx}.classes",
            )
    reroute_mode = _req_str(f, "reroute_mode", ctx)
    if reroute_mode not in _VALID_REROUTE_MODES:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Invalid reroute_mode {reroute_mode!r} in {ctx}",
        )
    template_scope = _req_str(f, "template_scope", ctx)
    if template_scope != "bulk_edge_corner":
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Unsupported template_scope {template_scope!r} in {ctx}",
        )
    return DefectEnvelope(
        k_max=_req_int(f, "k_max", ctx),
        k_resid=_req_int(f, "k_resid", ctx),
        c_max=_req_int(f, "c_max", ctx),
        classes=cast(tuple[FaultClass, ...], raw_classes),
        reroute_mode=cast(RerouteMode, reroute_mode),
        template_scope="bulk_edge_corner",
    )


def _build_budget(f: dict[str, AttrValue]) -> ErrorBudget:
    ctx = "#ltc.error_budget"
    obj = _req_str(f, "sweep_objective", ctx)
    if obj not in _VALID_SWEEP_OBJECTIVES:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Invalid sweep_objective {obj!r} in {ctx}",
        )
    raw_cands = f.get("sweep_candidates")
    if not isinstance(raw_cands, tuple):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Missing sweep_candidates in {ctx}",
        )
    cands: list[tuple[int, int]] = []
    for pair in raw_cands:
        if (
            not isinstance(pair, tuple)
            or len(pair) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in pair)
        ):
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                f"Each sweep_candidates entry in {ctx} must be [d, pool]",
            )
        cands.append(cast(tuple[int, int], pair))

    return ErrorBudget(
        eps_max=_req_float(f, "eps_max", ctx),
        alpha_cut=_req_float(f, "alpha_cut", ctx),
        beta_fault=_req_float(f, "beta_fault", ctx),
        sweep_objective=cast(SweepObjective, obj),
        sweep_candidates=tuple(cands),
    )


def _build_policy(f: dict[str, AttrValue]) -> RendezvousPolicy:
    ctx = "#ltc.rendezvous_policy"
    select = _req_str(f, "select", ctx)
    if select not in _VALID_SELECT_MODES:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX, "PARSE_MLIR", f"Invalid select {select!r}"
        )
    batch_commit = _req_str(f, "batch_commit", ctx)
    if batch_commit not in _VALID_BATCH_COMMITS:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX, "PARSE_MLIR", f"Invalid batch_commit {batch_commit!r}"
        )
    distill_trigger = _req_str(f, "distill_trigger", ctx)
    if distill_trigger != "async_below_watermark":
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Invalid distill_trigger {distill_trigger!r}",
        )
    decay_model = _req_str(f, "decay_model", ctx)
    if decay_model != "depolarizing_0.25":
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX, "PARSE_MLIR", f"Invalid decay_model {decay_model!r}"
        )
    return RendezvousPolicy(
        select=cast(Literal["oldest_direct", "freshest_direct"], select),
        batch_commit=cast(Literal["full_seam_batch", "refill_seam_batch"], batch_commit),
        distill_trigger="async_below_watermark",
        watermark_pairs=_req_int(f, "watermark_pairs", ctx),
        f0_nominal=_req_float(f, "f0_nominal", ctx),
        f_cross=_req_float(f, "f_cross", ctx),
        f_discard=_req_float(f, "f_discard", ctx),
        tau_coh_us=_req_float(f, "tau_coh_us", ctx),
        decay_model="depolarizing_0.25",
        link_rate_hz=_req_float(f, "link_rate_hz", ctx),
    )


def _build_stall_model(f: dict[str, AttrValue]) -> StallModel:
    ctx = "#ltc.stall_model"
    mode = _req_str(f, "mode", ctx)
    if mode not in _VALID_STALL_MODES:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX, "PARSE_MLIR", f"Invalid stall mode {mode!r}"
        )
    return StallModel(
        mode=cast(StallMode, mode),
        W_max_cyc=_opt_int(f, "W_max_cyc", ctx),
        gamma_timeout=_opt_float(f, "gamma_timeout", ctx),
        gamma_stall=_opt_float(f, "gamma_stall", ctx),
        plugin_id=_req_str(f, "plugin_id", ctx),
        contention_group=_req_str(f, "contention_group", ctx),
    )


def _build_admitted(f: dict[str, AttrValue]) -> AdmittedContract:
    ctx = "#ltc.admitted_contract"
    raw_sym = _req_str(f, "template_lut_sym", ctx)
    lut_sym = raw_sym[1:] if raw_sym.startswith("@") else raw_sym
    return AdmittedContract(
        profile_hash=_req_str(f, "profile_hash", ctx),
        admitted_d=_req_int(f, "admitted_d", ctx),
        admitted_pool=_req_int(f, "admitted_pool", ctx),
        D_buf_cyc=_req_int(f, "D_buf_cyc", ctx),
        H_max_cyc=_req_int(f, "H_max_cyc", ctx),
        spec_cap_cyc=_req_int(f, "spec_cap_cyc", ctx),
        T_prog_cyc=_req_int(f, "T_prog_cyc", ctx),
        M_max=_req_int(f, "M_max", ctx),
        eps_wc=_req_float(f, "eps_wc", ctx),
        eps_slack=_req_float(f, "eps_slack", ctx),
        template_lut_sym=lut_sym,
        witness_hash=_req_str(f, "witness_hash", ctx),
    )


def parse_mlir(source: str) -> MlirModule:
    """Parse textual ltc v1.0 MLIR into an immutable MlirModule AST."""
    tokens = tokenize_mlir(source)
    return _MlirParser(tokens).parse_module()
