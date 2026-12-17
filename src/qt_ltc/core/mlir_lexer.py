from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from qt_ltc.core.errors import ErrorCode, LtcError


class TokenKind(StrEnum):
    IDENT = "IDENT"
    HASH_IDENT = "HASH_IDENT"
    BANG_IDENT = "BANG_IDENT"
    AT_IDENT = "AT_IDENT"
    PCT_IDENT = "PCT_IDENT"
    CARET_IDENT = "CARET_IDENT"
    STRING = "STRING"
    INT = "INT"
    FLOAT = "FLOAT"
    LBRACE = "LBRACE"
    RBRACE = "RBRACE"
    LBRACKET = "LBRACKET"
    RBRACKET = "RBRACKET"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LANGLE = "LANGLE"
    RANGLE = "RANGLE"
    EQUAL = "EQUAL"
    COLON = "COLON"
    COMMA = "COMMA"
    ARROW = "ARROW"
    EOF = "EOF"


@dataclass(frozen=True, slots=True)
class Token:
    kind: TokenKind
    value: str
    line: int
    col: int


_SINGLE_CHAR_TOKENS: dict[str, TokenKind] = {
    "{": TokenKind.LBRACE,
    "}": TokenKind.RBRACE,
    "[": TokenKind.LBRACKET,
    "]": TokenKind.RBRACKET,
    "(": TokenKind.LPAREN,
    ")": TokenKind.RPAREN,
    "<": TokenKind.LANGLE,
    ">": TokenKind.RANGLE,
    "=": TokenKind.EQUAL,
    ":": TokenKind.COLON,
    ",": TokenKind.COMMA,
}

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _is_ident_start(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def _is_ident_cont(ch: str) -> bool:
    return _is_ident_start(ch) or ("0" <= ch <= "9") or ch == "."


def _is_ssa_cont(ch: str) -> bool:
    return _is_ident_cont(ch) or ch == "$"


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def tokenize_mlir(source: str) -> list[Token]:
    """Pure character-scanning lexer for the ltc v1.0 MLIR subset (no regex)."""
    tokens: list[Token] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    def err(msg: str, err_line: int, err_col: int) -> LtcError:
        return LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            msg,
            location=f"line {err_line}, col {err_col}",
        )

    while i < n:
        ch = source[i]

        # Whitespace
        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # Line comment // ...
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            col += 2
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        start_line = line
        start_col = col

        # Arrow '->' or negative numeric literal
        if ch == "-":
            if i + 1 < n and source[i + 1] == ">":
                tokens.append(Token(TokenKind.ARROW, "->", start_line, start_col))
                i += 2
                col += 2
                continue
            if i + 1 < n and _is_digit(source[i + 1]):
                tok, i, col = _scan_number(source, i, start_line, start_col, err)
                tokens.append(tok)
                continue
            raise err("Unexpected '-' (expected '->' or numeric literal)", start_line, start_col)

        # Single-character punctuation
        single_kind = _SINGLE_CHAR_TOKENS.get(ch)
        if single_kind is not None:
            tokens.append(Token(single_kind, ch, start_line, start_col))
            i += 1
            col += 1
            continue

        # String literal
        if ch == '"':
            tok, i, col = _scan_string(source, i, start_line, start_col, err)
            tokens.append(tok)
            continue

        # Prefixed sigil identifiers
        if ch in ("#", "!", "@", "%", "^"):
            tok, i, col = _scan_sigil(source, i, start_line, start_col, err)
            tokens.append(tok)
            continue

        # Numeric literal
        if _is_digit(ch):
            tok, i, col = _scan_number(source, i, start_line, start_col, err)
            tokens.append(tok)
            continue

        # Bare identifier (including dialect-qualified names like func.func)
        if _is_ident_start(ch):
            start = i
            i += 1
            col += 1
            while i < n and _is_ident_cont(source[i]):
                i += 1
                col += 1
            tokens.append(Token(TokenKind.IDENT, source[start:i], start_line, start_col))
            continue

        raise err(f"Unexpected character {ch!r}", start_line, start_col)

    tokens.append(Token(TokenKind.EOF, "", line, col))
    return tokens


def _scan_string(
    source: str,
    start: int,
    line: int,
    col: int,
    err_fn: object,
) -> tuple[Token, int, int]:
    n = len(source)
    i = start + 1
    cur_col = col + 1
    chars: list[str] = []

    while i < n:
        ch = source[i]
        if ch == '"':
            return Token(TokenKind.STRING, "".join(chars), line, col), i + 1, cur_col + 1
        if ch == "\n":
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                "Unterminated string literal before newline",
                location=f"line {line}, col {col}",
            )
        if ch == "\\":
            i += 1
            cur_col += 1
            if i >= n:
                break
            esc = source[i]
            if esc == '"':
                chars.append('"')
            elif esc == "\\":
                chars.append("\\")
            elif esc == "n":
                chars.append("\n")
            elif esc == "t":
                chars.append("\t")
            elif esc == "r":
                chars.append("\r")
            else:
                raise LtcError.create(
                    ErrorCode.PARSE_MLIR_SYNTAX,
                    "PARSE_MLIR",
                    f"Unsupported escape sequence '\\{esc}' in string literal",
                    location=f"line {line}, col {cur_col}",
                )
            i += 1
            cur_col += 1
            continue
        chars.append(ch)
        i += 1
        cur_col += 1

    del err_fn
    raise LtcError.create(
        ErrorCode.PARSE_MLIR_SYNTAX,
        "PARSE_MLIR",
        "Unterminated string literal at EOF",
        location=f"line {line}, col {col}",
    )


def _scan_sigil(
    source: str,
    start: int,
    line: int,
    col: int,
    err_fn: object,
) -> tuple[Token, int, int]:
    del err_fn
    n = len(source)
    sigil = source[start]
    i = start + 1
    cur_col = col + 1

    if sigil == "@" and i < n and source[i] == '"':
        str_tok, next_i, next_col = _scan_string(source, i, line, cur_col, None)
        return Token(TokenKind.AT_IDENT, f"@{str_tok.value}", line, col), next_i, next_col

    if i >= n:
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Dangling sigil {sigil!r} at EOF",
            location=f"line {line}, col {col}",
        )

    if sigil in ("#", "!"):
        if not _is_ident_start(source[i]):
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                f"Expected identifier after {sigil!r}",
                location=f"line {line}, col {cur_col}",
            )
        while i < n and _is_ident_cont(source[i]):
            i += 1
            cur_col += 1
        kind = TokenKind.HASH_IDENT if sigil == "#" else TokenKind.BANG_IDENT
        return Token(kind, source[start:i], line, col), i, cur_col

    # @, %, ^ allow digits immediately after sigil (e.g., %0, ^bb0)
    if not _is_ssa_cont(source[i]):
        raise LtcError.create(
            ErrorCode.PARSE_MLIR_SYNTAX,
            "PARSE_MLIR",
            f"Expected identifier or number after {sigil!r}",
            location=f"line {line}, col {cur_col}",
        )
    while i < n and _is_ssa_cont(source[i]):
        i += 1
        cur_col += 1
    if sigil == "@":
        kind = TokenKind.AT_IDENT
    elif sigil == "%":
        kind = TokenKind.PCT_IDENT
    else:
        kind = TokenKind.CARET_IDENT
    return Token(kind, source[start:i], line, col), i, cur_col


def _scan_number(
    source: str,
    start: int,
    line: int,
    col: int,
    err_fn: object,
) -> tuple[Token, int, int]:
    del err_fn
    n = len(source)
    i = start
    cur_col = col

    if source[i] == "-":
        i += 1
        cur_col += 1

    # IEEE-754 hex float literal: 0x<hex digits>
    if source[start] == "0" and i + 1 < n and source[i] == "0" and source[i + 1] in ("x", "X"):
        i += 2
        cur_col += 2
        hex_start = i
        while i < n and source[i] in _HEX_DIGITS:
            i += 1
            cur_col += 1
        if i == hex_start:
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                "Expected hex digits after '0x'",
                location=f"line {line}, col {col}",
            )
        return Token(TokenKind.FLOAT, source[start:i], line, col), i, cur_col

    while i < n and _is_digit(source[i]):
        i += 1
        cur_col += 1

    is_float = False
    if i < n and source[i] == ".":
        is_float = True
        i += 1
        cur_col += 1
        while i < n and _is_digit(source[i]):
            i += 1
            cur_col += 1

    if i < n and source[i] in ("e", "E"):
        is_float = True
        i += 1
        cur_col += 1
        if i < n and source[i] in ("+", "-"):
            i += 1
            cur_col += 1
        exp_start = i
        while i < n and _is_digit(source[i]):
            i += 1
            cur_col += 1
        if i == exp_start:
            raise LtcError.create(
                ErrorCode.PARSE_MLIR_SYNTAX,
                "PARSE_MLIR",
                "Expected exponent digits in float literal",
                location=f"line {line}, col {col}",
            )

    kind = TokenKind.FLOAT if is_float else TokenKind.INT
    return Token(kind, source[start:i], line, col), i, cur_col
