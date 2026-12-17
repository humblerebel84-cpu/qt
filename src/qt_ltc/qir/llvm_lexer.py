from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from qt_ltc.core.errors import ErrorCode, LtcError


class LlvmTokenKind(StrEnum):
    IDENT = "IDENT"
    PCT_IDENT = "PCT_IDENT"
    AT_IDENT = "AT_IDENT"
    BANG_IDENT = "BANG_IDENT"
    HASH_IDENT = "HASH_IDENT"
    STRING = "STRING"
    INT = "INT"
    FLOAT = "FLOAT"
    BANG = "BANG"
    LBRACE = "LBRACE"
    RBRACE = "RBRACE"
    LPAREN = "LPAREN"
    RPAREN = "RPAREN"
    LBRACKET = "LBRACKET"
    RBRACKET = "RBRACKET"
    LANGLE = "LANGLE"
    RANGLE = "RANGLE"
    COMMA = "COMMA"
    EQUAL = "EQUAL"
    COLON = "COLON"
    STAR = "STAR"
    ELLIPSIS = "ELLIPSIS"
    EOF = "EOF"


@dataclass(frozen=True, slots=True)
class LlvmToken:
    kind: LlvmTokenKind
    value: str
    line: int
    col: int


_SINGLE_CHAR: dict[str, LlvmTokenKind] = {
    "{": LlvmTokenKind.LBRACE,
    "}": LlvmTokenKind.RBRACE,
    "(": LlvmTokenKind.LPAREN,
    ")": LlvmTokenKind.RPAREN,
    "[": LlvmTokenKind.LBRACKET,
    "]": LlvmTokenKind.RBRACKET,
    "<": LlvmTokenKind.LANGLE,
    ">": LlvmTokenKind.RANGLE,
    ",": LlvmTokenKind.COMMA,
    "=": LlvmTokenKind.EQUAL,
    ":": LlvmTokenKind.COLON,
    "*": LlvmTokenKind.STAR,
}

_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_ident_start(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch in ("_", "$", ".")


def _is_ident_cont(ch: str) -> bool:
    return _is_ident_start(ch) or _is_digit(ch) or ch == "-"


def _is_bare_ident_cont(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or _is_digit(ch) or ch in ("_", "$", ".")


def _err(msg: str, line: int, col: int) -> LtcError:
    return LtcError.create(
        ErrorCode.PARSE_LLVM_SYNTAX,
        "PARSE_LLVM",
        msg,
        location=f"line {line}, col {col}",
    )


def tokenize_llvm(source: str) -> list[LlvmToken]:
    """Pure character-scanning lexer for textual LLVM IR (no regex)."""
    tokens: list[LlvmToken] = []
    n = len(source)
    i = 0
    line = 1
    col = 1

    while i < n:
        ch = source[i]

        if ch in (" ", "\t", "\r"):
            i += 1
            col += 1
            continue
        if ch == "\n":
            i += 1
            line += 1
            col = 1
            continue

        # LLVM line comment ';' ... '\n'
        if ch == ";":
            while i < n and source[i] != "\n":
                i += 1
                col += 1
            continue

        start_line = line
        start_col = col

        # Ellipsis '...'
        if ch == "." and i + 2 < n and source[i + 1] == "." and source[i + 2] == ".":
            tokens.append(LlvmToken(LlvmTokenKind.ELLIPSIS, "...", start_line, start_col))
            i += 3
            col += 3
            continue

        single = _SINGLE_CHAR.get(ch)
        if single is not None:
            tokens.append(LlvmToken(single, ch, start_line, start_col))
            i += 1
            col += 1
            continue

        if ch == '"':
            tok, i, col = _scan_string(source, i, start_line, start_col)
            tokens.append(tok)
            continue

        if ch == "!":
            if i + 1 < n and (source[i + 1] in ("{", '"')):
                tokens.append(LlvmToken(LlvmTokenKind.BANG, "!", start_line, start_col))
                i += 1
                col += 1
                continue
            tok, i, col = _scan_prefixed(source, i, start_line, start_col, LlvmTokenKind.BANG_IDENT)
            tokens.append(tok)
            continue

        if ch == "%":
            tok, i, col = _scan_prefixed(source, i, start_line, start_col, LlvmTokenKind.PCT_IDENT)
            tokens.append(tok)
            continue

        if ch == "@":
            tok, i, col = _scan_prefixed(source, i, start_line, start_col, LlvmTokenKind.AT_IDENT)
            tokens.append(tok)
            continue

        if ch == "#":
            tok, i, col = _scan_prefixed(source, i, start_line, start_col, LlvmTokenKind.HASH_IDENT)
            tokens.append(tok)
            continue

        if ch == "-" or _is_digit(ch):
            if ch == "-" and (i + 1 >= n or not _is_digit(source[i + 1])):
                raise _err("Unexpected '-' (expected numeric literal)", start_line, start_col)
            tok, i, col = _scan_number(source, i, start_line, start_col)
            tokens.append(tok)
            continue

        if _is_ident_start(ch):
            start = i
            i += 1
            col += 1
            while i < n and _is_bare_ident_cont(source[i]):
                i += 1
                col += 1
            tokens.append(LlvmToken(LlvmTokenKind.IDENT, source[start:i], start_line, start_col))
            continue

        raise _err(f"Unexpected character {ch!r} in LLVM IR", start_line, start_col)

    tokens.append(LlvmToken(LlvmTokenKind.EOF, "", line, col))
    return tokens


def _scan_string(source: str, start: int, line: int, col: int) -> tuple[LlvmToken, int, int]:
    n = len(source)
    i = start + 1
    cur_col = col + 1
    chars: list[str] = []

    while i < n:
        ch = source[i]
        if ch == '"':
            return LlvmToken(LlvmTokenKind.STRING, "".join(chars), line, col), i + 1, cur_col + 1
        if ch == "\n":
            raise _err("Unterminated LLVM string literal before newline", line, col)
        if ch == "\\":
            i += 1
            cur_col += 1
            if i >= n:
                break
            nxt = source[i]
            if nxt == "\\":
                chars.append("\\")
                i += 1
                cur_col += 1
            elif nxt == '"':
                chars.append('"')
                i += 1
                cur_col += 1
            elif i + 1 < n and nxt in _HEX_DIGITS and source[i + 1] in _HEX_DIGITS:
                byte_val = int(source[i : i + 2], 16)
                chars.append(chr(byte_val))
                i += 2
                cur_col += 2
            else:
                chars.append(nxt)
                i += 1
                cur_col += 1
            continue
        chars.append(ch)
        i += 1
        cur_col += 1

    raise _err("Unterminated LLVM string literal at EOF", line, col)


def _scan_prefixed(
    source: str,
    start: int,
    line: int,
    col: int,
    kind: LlvmTokenKind,
) -> tuple[LlvmToken, int, int]:
    n = len(source)
    sigil = source[start]
    i = start + 1
    cur_col = col + 1

    if i < n and source[i] == '"':
        str_tok, next_i, next_col = _scan_string(source, i, line, cur_col)
        return LlvmToken(kind, f"{sigil}{str_tok.value}", line, col), next_i, next_col

    if i >= n or not (_is_ident_cont(source[i])):
        raise _err(f"Expected identifier or index after {sigil!r}", line, col)

    while i < n and _is_ident_cont(source[i]):
        i += 1
        cur_col += 1
    return LlvmToken(kind, source[start:i], line, col), i, cur_col


def _scan_number(source: str, start: int, line: int, col: int) -> tuple[LlvmToken, int, int]:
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
            raise _err("Expected hex digits after '0x'", line, col)
        return LlvmToken(LlvmTokenKind.FLOAT, source[start:i], line, col), i, cur_col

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
            raise _err("Expected exponent digits in float literal", line, col)

    kind = LlvmTokenKind.FLOAT if is_float else LlvmTokenKind.INT
    return LlvmToken(kind, source[start:i], line, col), i, cur_col
