from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import tomllib
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from jsonschema import Draft202012Validator

from qt_ltc.cli.main import main as cli_main
from qt_ltc.cli.qir_canonical import main as qir_canonical_main
from qt_ltc.core import ErrorCode, sha256_bytes
from qt_ltc.qir.bitcode_bridge import assemble_to_bitcode
from qt_ltc.verifier import validate_qir_projection_schema

REPO_ROOT = Path(__file__).resolve().parents[2]
VALID_DIR = REPO_ROOT / "tests" / "fixtures" / "valid"
SCHEMAS_DIR = REPO_ROOT / "schemas"
GOLDEN_MLIR = VALID_DIR / "distributed_t_gadget_tail.mlir"
GOLDEN_LL = VALID_DIR / "distributed_t_gadget_tail.ll"
GOLDEN_WITNESS = VALID_DIR / "distributed_t_gadget_tail.witness.json"
ADMIT_CATALOG = VALID_DIR / "admission_catalog.json"
ADMIT_BUDGET = VALID_DIR / "admission_budget.json"
ADMIT_POLICY = VALID_DIR / "admission_policy.json"
ADMIT_STALL = VALID_DIR / "admission_stall.json"


@pytest.fixture
def m5d_tmp() -> Iterator[Path]:
    try:
        with tempfile.TemporaryDirectory(prefix="qt_ltc_m5d_") as raw:
            yield Path(raw)
    except PermissionError:
        with tempfile.TemporaryDirectory(dir=REPO_ROOT, prefix=".tmp_test_") as raw:
            yield Path(raw)


def _admit_bundle(out_dir: Path) -> tuple[Path, Path, Path]:
    rc = cli_main(
        [
            "admit",
            "--circuit",
            str(GOLDEN_MLIR),
            "--catalog",
            str(ADMIT_CATALOG),
            "--budget",
            str(ADMIT_BUDGET),
            "--policy",
            str(ADMIT_POLICY),
            "--stall",
            str(ADMIT_STALL),
            "--out-dir",
            str(out_dir),
            "--artifact-scope",
            "mlir_and_qir",
        ]
    )
    assert rc == 0
    stem = GOLDEN_MLIR.stem
    return (
        out_dir / f"{stem}.ll",
        out_dir / f"{stem}.bc",
        out_dir / f"{stem}.witness.json",
    )


def test_m5d_qir_canonical_ll_and_bc_parity_and_schema(
    m5d_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    admitted_ll, admitted_bc, admitted_witness = _admit_bundle(m5d_tmp / "admitted")
    capsys.readouterr()

    witness_obj = cast(dict[str, Any], json.loads(admitted_witness.read_text(encoding="utf-8")))
    expected_qir_hash = str(witness_obj["verified_qir_hash"])
    stamped_witness_hash = str(witness_obj["witness_hash"])

    # 1. With --strip-witness-hash --hash-only: .ll and .bc match verified_qir_hash identically
    assert qir_canonical_main([str(admitted_ll), "--strip-witness-hash", "--hash-only"]) == 0
    ll_hash_out = capsys.readouterr().out.strip()
    assert qir_canonical_main([str(admitted_bc), "--strip-witness-hash", "--hash-only"]) == 0
    bc_hash_out = capsys.readouterr().out.strip()
    assert ll_hash_out == expected_qir_hash
    assert bc_hash_out == expected_qir_hash

    # 2. Without --strip-witness-hash: .ll and .bc produce byte-identical JCS output & matching hash,
    #    preserving stamped witness_hash in admitted[11].
    assert qir_canonical_main([str(admitted_ll)]) == 0
    ll_unstamped_jcs = capsys.readouterr().out
    assert qir_canonical_main([str(admitted_bc)]) == 0
    bc_unstamped_jcs = capsys.readouterr().out
    assert ll_unstamped_jcs == bc_unstamped_jcs
    assert sha256_bytes(ll_unstamped_jcs.rstrip("\n").encode("utf-8")) != expected_qir_hash

    assert qir_canonical_main([str(admitted_ll), "--hash-only"]) == 0
    ll_stamped_hash = capsys.readouterr().out.strip()
    assert qir_canonical_main([str(admitted_bc), "--hash-only"]) == 0
    bc_stamped_hash = capsys.readouterr().out.strip()
    assert ll_stamped_hash == bc_stamped_hash
    assert ll_stamped_hash == sha256_bytes(ll_unstamped_jcs.rstrip("\n").encode("utf-8"))

    unstamped_obj = cast(dict[str, Any], json.loads(ll_unstamped_jcs))
    assert unstamped_obj["module_metadata"]["admitted"][11] == stamped_witness_hash

    # 3. --json envelope & packaged qir_projection.schema.json validation (--input flag form too)
    proj_out = m5d_tmp / "proj.json"
    assert (
        qir_canonical_main(
            [
                "--input",
                str(admitted_ll),
                "--strip-witness-hash",
                "--out",
                str(proj_out),
                "--json",
            ]
        )
        == 0
    )
    json_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert json_payload["status"] == "PASS"
    assert json_payload["qir_canonicalization"] == "qir_ltc_projection_jcs_v1"
    assert json_payload["strip_witness_hash"] is True
    assert json_payload["qir_hash"] == expected_qir_hash

    proj_disk = proj_out.read_text(encoding="utf-8")
    assert proj_disk.endswith("\n")
    assert sha256_bytes(proj_disk.rstrip("\n").encode("utf-8")) == expected_qir_hash

    schema_raw = json.loads(
        (SCHEMAS_DIR / "qir_projection.schema.json").read_text(encoding="utf-8")
    )
    Draft202012Validator.check_schema(schema_raw)
    Draft202012Validator(schema_raw).validate(json_payload["projection"])
    assert validate_qir_projection_schema(json_payload["projection"]) is None

    # Default stamped --json distinguishes qir_ltc_projection_jcs_v1_stamped and validates slot [11]
    assert qir_canonical_main([str(admitted_ll), "--json"]) == 0
    stamped_json = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert stamped_json["qir_canonicalization"] == "qir_ltc_projection_jcs_v1_stamped"
    assert stamped_json["strip_witness_hash"] is False
    assert stamped_json["stamped_witness_hash"] == stamped_witness_hash
    assert stamped_json["qir_hash"] == ll_stamped_hash
    assert (
        validate_qir_projection_schema(stamped_json["projection"], allow_stamped_witness_hash=True)
        is None
    )


def test_m5d_qir_canonical_fail_closed_and_atomic_out(
    m5d_tmp: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # 1. Missing input file -> exit 2 (CLI_IO_ERROR)
    assert qir_canonical_main([str(m5d_tmp / "missing.ll"), "--json"]) == 2
    missing_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert missing_payload["status"] == "FAIL"
    assert missing_payload["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

    # Missing argument & conflicting argument -> exit 2
    assert qir_canonical_main(["--json"]) == 2
    capsys.readouterr()
    assert qir_canonical_main([str(GOLDEN_LL), "--input", str(GOLDEN_LL), "--json"]) == 2
    capsys.readouterr()

    # Non-UTF-8 text in .ll -> exit 2
    bad_utf8 = m5d_tmp / "bad_utf8.ll"
    bad_utf8.write_bytes(b"\xff\xfe\xfd")
    assert qir_canonical_main([str(bad_utf8), "--json"]) == 2
    capsys.readouterr()

    # 2. Tampered/unsupported QIR metadata or malformed .ll -> exit 1 with structured FAIL JSON
    tampered_ll = m5d_tmp / "tampered.ll"
    tampered_ll.write_text(
        GOLDEN_LL.read_text(encoding="utf-8").replace("!qir.ltc.version", "!qir.ltc.removed"),
        encoding="utf-8",
    )
    assert qir_canonical_main([str(tampered_ll), "--strip-witness-hash", "--json"]) == 1
    tampered_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert tampered_payload["status"] == "FAIL"
    assert len(tampered_payload["diagnostics"]) >= 1
    assert tampered_payload["diagnostics"][0]["code"] == ErrorCode.QIR_MISSING_METADATA.value

    # Malformed LLVM IR text -> exit 1
    bad_ir = m5d_tmp / "malformed.ll"
    bad_ir.write_text("define invalid syntax here {\n", encoding="utf-8")
    assert qir_canonical_main([str(bad_ir), "--json"]) == 1
    capsys.readouterr()

    # 3. Corrupt .bc bitcode bytes -> exit 1
    corrupt_bc = m5d_tmp / "corrupt.bc"
    corrupt_bc.write_bytes(b"BC\xc0\xdecorrupt_payload_bytes")
    assert qir_canonical_main([str(corrupt_bc), "--strip-witness-hash", "--json"]) == 1
    corrupt_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert corrupt_payload["status"] == "FAIL"
    assert corrupt_payload["diagnostics"][0]["code"] == ErrorCode.PARSE_LLVM_SYNTAX.value

    # 4. Atomic --out preserves pre-existing target bytes on os.replace OSError -> exit 2
    protected = m5d_tmp / "existing_proj.json"
    sentinel = b'{"keep": true}\n'
    protected.write_bytes(sentinel)

    def _boom_replace(src: Any, dst: Any) -> None:
        raise OSError("simulated atomic write failure")

    monkeypatch.setattr(os, "replace", _boom_replace)
    rc_write_err = qir_canonical_main(
        [str(GOLDEN_LL), "--strip-witness-hash", "--out", str(protected), "--json"]
    )
    capsys.readouterr()
    assert rc_write_err == 2
    assert protected.read_bytes() == sentinel

    # 5. Finding 3: malformed !qir.ltc.admitted[11] fails closed in default mode (exit 1)
    bad_slot11 = m5d_tmp / "bad_slot11.ll"
    bad_slot11.write_text(
        GOLDEN_LL.read_text(encoding="utf-8").replace(
            json.loads(GOLDEN_WITNESS.read_text(encoding="utf-8"))["witness_hash"],
            "NOT_A_HASH",
        ),
        encoding="utf-8",
    )
    assert qir_canonical_main([str(bad_slot11), "--json"]) == 1
    bad_slot11_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert bad_slot11_payload["status"] == "FAIL"
    assert bad_slot11_payload["diagnostics"][0]["code"] == ErrorCode.SCHEMA_VALIDATION_FAILED.value

    # 6. Optional hardening: same-file --out refuses in-place overwrite (exit 2)
    source_copy = m5d_tmp / "source_copy.ll"
    orig_bytes = GOLDEN_LL.read_bytes()
    source_copy.write_bytes(orig_bytes)
    assert qir_canonical_main([str(source_copy), "--out", str(source_copy), "--json"]) == 2
    same_file_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert same_file_payload["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value
    assert source_copy.read_bytes() == orig_bytes


def test_m5d_undefined_cfg_targets_fail_closed(
    m5d_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Finding 1: undefined branch, switch, and phi labels emit structured LtcError (never KeyError)."""
    base_ll = GOLDEN_LL.read_text(encoding="utf-8")

    # (a) Undefined unconditional branch target
    bad_br = m5d_tmp / "bad_br.ll"
    bad_br.write_text(
        base_ll.replace("ret ptr %q_comp", "br label %does_not_exist"), encoding="utf-8"
    )
    assert qir_canonical_main([str(bad_br), "--strip-witness-hash", "--json"]) == 1
    br_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert br_payload["status"] == "FAIL"
    assert br_payload["diagnostics"][0]["code"] == ErrorCode.LTC_UNDEFINED_BLOCK.value

    # (b) Undefined switch target
    bad_switch = m5d_tmp / "bad_switch.ll"
    bad_switch.write_text(
        base_ll.replace("ret ptr %q_comp", "switch i32 0, label %does_not_exist []"),
        encoding="utf-8",
    )
    assert qir_canonical_main([str(bad_switch), "--strip-witness-hash", "--json"]) == 1
    sw_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert sw_payload["status"] == "FAIL"
    assert sw_payload["diagnostics"][0]["code"] == ErrorCode.LTC_UNDEFINED_BLOCK.value

    # (c) Undefined phi predecessor
    bad_phi = m5d_tmp / "bad_phi.ll"
    bad_phi.write_text(
        base_ll.replace(
            "ret ptr %q_comp",
            "%p_bad = phi ptr [ %q_comp, %missing_pred ]\n  ret ptr %p_bad",
        ),
        encoding="utf-8",
    )
    assert qir_canonical_main([str(bad_phi), "--strip-witness-hash", "--json"]) == 1
    phi_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert phi_payload["status"] == "FAIL"
    assert phi_payload["diagnostics"][0]["code"] == ErrorCode.LTC_UNDEFINED_BLOCK.value

    # (d) qt-ltc verify --qir hits the same structured diagnostic instead of crashing with KeyError
    assert (
        cli_main(
            [
                "verify",
                "--ir",
                str(GOLDEN_MLIR),
                "--witness",
                str(GOLDEN_WITNESS),
                "--qir",
                str(bad_br),
                "--json",
            ]
        )
        == 1
    )
    verify_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert verify_payload["verdict"] == "FAIL"
    assert verify_payload["diagnostics"][0]["code"] == ErrorCode.LTC_UNDEFINED_BLOCK.value


def test_m5d_windows_stdout_utf8_and_lf_and_version_alignment(m5d_tmp: Path) -> None:
    """Finding 2 & 4: piped CLI stdout is strictly UTF-8 + Unix LF, and pyproject aligns to 0.3.0."""
    # Subprocess with raw bytes capture (no text=True, no PYTHONIOENCODING override!) to test OS defaults
    env = dict(os.environ)
    env.pop("PYTHONIOENCODING", None)

    # 1. Missing non-ASCII path under qir-canonical --json -> exit 2, UTF-8, zero CRLF
    missing_non_ascii = m5d_tmp / "missing_αβγ_δ.ll"
    proc_missing = subprocess.run(
        [sys.executable, "-m", "qt_ltc.cli.qir_canonical", str(missing_non_ascii), "--json"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc_missing.returncode == 2
    assert b"\r\n" not in proc_missing.stdout
    assert b"\r\n" not in proc_missing.stderr
    missing_obj = cast(dict[str, Any], json.loads(proc_missing.stdout.decode("utf-8")))
    assert missing_obj["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

    # 2. Valid IR with non-ASCII string under default JCS, --hash-only, and --json -> UTF-8 LF bytes
    non_ascii_ll = m5d_tmp / "non_ascii_αβγ.ll"
    non_ascii_ll.write_text(
        GOLDEN_LL.read_text(encoding="utf-8").replace('!"clean"', '!"clean_αβγ"'),
        encoding="utf-8",
    )
    for extra_args in ([], ["--hash-only"], ["--strip-witness-hash", "--json"]):
        proc_ok = subprocess.run(
            [sys.executable, "-m", "qt_ltc.cli.qir_canonical", str(non_ascii_ll), *extra_args],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            check=False,
        )
        assert proc_ok.returncode == 0
        assert b"\r\n" not in proc_ok.stdout
        assert proc_ok.stdout.endswith(b"\n")
        decoded = proc_ok.stdout.decode("utf-8")
        if extra_args != ["--hash-only"]:
            json.loads(decoded)

    # 3. qt-ltc verify --ir non-ASCII missing path -> exit 2, UTF-8, zero CRLF
    proc_verify = subprocess.run(
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.main",
            "verify",
            "--ir",
            str(missing_non_ascii),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc_verify.returncode == 2
    assert b"\r\n" not in proc_verify.stdout
    assert proc_verify.stderr == b""
    assert (
        json.loads(proc_verify.stdout.decode("utf-8"))["diagnostics"][0]["code"] == "CLI_IO_ERROR"
    )

    # 3b. R2: python -m qt_ltc.cli.main verify on passing golden produces zero RuntimeWarning on stderr
    proc_verify_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.main",
            "verify",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--qir",
            str(GOLDEN_LL),
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc_verify_ok.returncode == 0
    assert b"\r\n" not in proc_verify_ok.stdout
    assert proc_verify_ok.stderr == b""

    # 4. Finding 4: pyproject.toml version aligns with v0.3.0 release docs
    pyproject_obj = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    version = pyproject_obj["project"]["version"]
    assert version == "0.3.0"
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert f"`v{version}`" in readme_text


def test_m5d_closed_pipe_exits_cleanly() -> None:
    """R1: closed stdout pipe must not crash with OSError [Errno 22] or exit 120 on Windows."""
    for cmd in (
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.qir_canonical",
            str(GOLDEN_LL),
            "--strip-witness-hash",
            "--json",
        ],
        [
            sys.executable,
            "-m",
            "qt_ltc.cli.main",
            "verify",
            "--ir",
            str(GOLDEN_MLIR),
            "--witness",
            str(GOLDEN_WITNESS),
            "--json",
        ],
    ):
        r_fd, w_fd = os.pipe()
        os.close(r_fd)
        proc = subprocess.Popen(
            cmd,
            cwd=str(REPO_ROOT),
            stdout=w_fd,
            stderr=subprocess.PIPE,
        )
        os.close(w_fd)
        _, err_bytes = proc.communicate(timeout=15)
        assert proc.returncode == 0
        assert err_bytes == b""


def test_m5d_custom_schema_unresolved_ref_returns_diagnostic(m5d_tmp: Path) -> None:
    """R3: custom schemas without $defs.sha256Digest or with broken $refs never leak exceptions."""
    # (a) Valid custom schema without $defs.sha256Digest still validates stamped slot [11] cleanly
    minimal_schema = m5d_tmp / "minimal_qir_proj.schema.json"
    minimal_schema.write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "required": ["projection_version", "module_metadata"],
                "properties": {
                    "projection_version": {"const": "qir_ltc_projection_jcs_v1"},
                    "module_metadata": {
                        "type": "object",
                        "required": ["admitted"],
                        "properties": {
                            "admitted": {
                                "type": "array",
                                "minItems": 12,
                                "maxItems": 12,
                                "prefixItems": [
                                    {"type": "string"},
                                    {"type": "integer"},
                                    {"type": "integer"},
                                    {"type": "integer"},
                                    {"type": "integer"},
                                    {"type": "integer"},
                                    {"type": "integer"},
                                    {"type": "integer"},
                                    {"type": "number"},
                                    {"type": "number"},
                                    {"type": "string"},
                                    {"const": ""},
                                ],
                            }
                        },
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    sample_stamped: dict[str, Any] = {
        "projection_version": "qir_ltc_projection_jcs_v1",
        "module_metadata": {
            "admitted": [
                "sha256:" + "a" * 64,
                9,
                400,
                14,
                9,
                9,
                72,
                2,
                0.0064,
                0.0036,
                "lut_sc_grid_2d_d9",
                "sha256:" + "b" * 64,
            ]
        },
    }
    assert (
        validate_qir_projection_schema(
            sample_stamped, schema_path=minimal_schema, allow_stamped_witness_hash=True
        )
        is None
    )

    # (b) Broken internal $ref inside a custom schema returns SCHEMA_VALIDATION_FAILED (no Unresolvable crash)
    broken_ref_schema = m5d_tmp / "broken_ref.schema.json"
    broken_ref_schema.write_text(
        json.dumps(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "type": "object",
                "properties": {"projection_version": {"$ref": "#/$defs/nonexistent"}},
            }
        ),
        encoding="utf-8",
    )
    diag = validate_qir_projection_schema(sample_stamped, schema_path=broken_ref_schema)
    assert diag is not None
    assert diag.code is ErrorCode.SCHEMA_VALIDATION_FAILED


def test_m5d_phi_predecessor_validation_all_blocks(
    m5d_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """R4: phi predecessors validated across all blocks & reachable edges (no silent drop)."""
    ll_template = GOLDEN_LL.read_text(encoding="utf-8")

    # (a) Malformed phi in an UNREACHABLE block -> fails closed (LTC_UNDEFINED_BLOCK)
    dead_undef_phi = ll_template.replace(
        "ret ptr %q_comp",
        "ret ptr %q_comp\n\ndead:\n  %p_dead = phi ptr [ %q_comp, %nowhere ]\n  ret ptr %p_dead",
    )
    dead_undef_p = m5d_tmp / "dead_undef_phi.ll"
    dead_undef_p.write_text(dead_undef_phi, encoding="utf-8")
    assert qir_canonical_main([str(dead_undef_p), "--strip-witness-hash", "--json"]) == 1
    p_dead_undef = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert p_dead_undef["diagnostics"][0]["code"] == ErrorCode.LTC_UNDEFINED_BLOCK.value

    # (b) Reachable phi listing defined-but-unreachable %dead predecessor -> fails closed (LTC_CFG_MALFORMED)
    dead_pred_phi = ll_template.replace(
        "ret ptr %q_comp",
        "br label %merge\n\ndead:\n  br label %merge\n\nmerge:\n"
        "  %p_m = phi ptr [ %q_comp, %entry ], [ %q_comp, %dead ]\n  ret ptr %p_m",
    )
    dead_pred_p = m5d_tmp / "dead_pred_phi.ll"
    dead_pred_p.write_text(dead_pred_phi, encoding="utf-8")
    assert qir_canonical_main([str(dead_pred_p), "--strip-witness-hash", "--json"]) == 1
    p_dead_pred = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert p_dead_pred["diagnostics"][0]["code"] == ErrorCode.LTC_CFG_MALFORMED.value

    # (c) Reachable phi listing non-predecessor %entry when only %t branches to %merge -> fails closed
    non_pred_phi = ll_template.replace(
        "ret ptr %q_comp",
        "br label %t_bb\n\nt_bb:\n  br label %merge\n\nmerge:\n"
        "  %p_np = phi ptr [ %q_comp, %entry ], [ %q_comp, %t_bb ]\n  ret ptr %p_np",
    )
    non_pred_p = m5d_tmp / "non_pred_phi.ll"
    non_pred_p.write_text(non_pred_phi, encoding="utf-8")
    assert qir_canonical_main([str(non_pred_p), "--strip-witness-hash", "--json"]) == 1
    p_non_pred = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert p_non_pred["diagnostics"][0]["code"] == ErrorCode.LTC_CFG_MALFORMED.value

    # (d) Valid reachable phi matching true CFG predecessors passes cleanly
    valid_phi = ll_template.replace(
        "ret ptr %q_comp",
        "br i1 1, label %t_bb, label %f_bb\n\nt_bb:\n  br label %merge\n\n"
        "f_bb:\n  br label %merge\n\nmerge:\n"
        "  %p_ok = phi ptr [ %q_comp, %t_bb ], [ %q_comp, %f_bb ]\n  ret ptr %p_ok",
    )
    valid_phi_p = m5d_tmp / "valid_phi.ll"
    valid_phi_p.write_text(valid_phi, encoding="utf-8")
    assert qir_canonical_main([str(valid_phi_p), "--strip-witness-hash", "--json"]) == 0
    capsys.readouterr()


def test_m5d_lone_surrogate_diagnostic_safe(monkeypatch: pytest.MonkeyPatch) -> None:
    """R5: lone-surrogate CLI paths never crash strict UTF-8 diagnostic emission."""
    out_buf = io.BytesIO()
    err_buf = io.BytesIO()
    fake_out = io.TextIOWrapper(out_buf, encoding="utf-8", errors="strict", newline="\n")
    fake_err = io.TextIOWrapper(err_buf, encoding="utf-8", errors="strict", newline="\n")
    monkeypatch.setattr(sys, "stdout", fake_out)
    monkeypatch.setattr(sys, "stderr", fake_err)

    surrogate_ll = "missing_\ud800.ll"
    assert qir_canonical_main([surrogate_ll, "--json"]) == 2
    payload = cast(dict[str, Any], json.loads(out_buf.getvalue().decode("utf-8")))
    assert payload["status"] == "FAIL"
    assert payload["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value

    # Plain non-JSON stderr fallback also escapes surrogates cleanly
    assert qir_canonical_main([surrogate_ll]) == 2
    assert b"CLI_IO_ERROR" in err_buf.getvalue()

    out_buf.seek(0)
    out_buf.truncate(0)
    assert cli_main(["verify", "--ir", "missing_\ud800.mlir", "--json"]) == 2
    v_payload = cast(dict[str, Any], json.loads(out_buf.getvalue().decode("utf-8")))
    assert v_payload["diagnostics"][0]["code"] == ErrorCode.CLI_IO_ERROR.value


def test_m5d_cli_package_does_not_shadow_submodule() -> None:
    """F1: qt_ltc.cli does not export main, avoiding submodule shadowing and runpy warnings."""
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"

    proc_help = subprocess.run(
        [sys.executable, "-m", "qt_ltc.cli.main", "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc_help.returncode == 0
    assert proc_help.stderr == b""

    probe_code = (
        "import types, qt_ltc.cli; "
        "assert not hasattr(qt_ltc.cli, 'main'); "
        "from qt_ltc.cli.main import main; "
        "assert isinstance(qt_ltc.cli.main, types.ModuleType); "
        "assert callable(main)"
    )
    proc_probe = subprocess.run(
        [sys.executable, "-c", probe_code],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        check=False,
    )
    assert proc_probe.returncode == 0
    assert proc_probe.stderr == b""


def test_m5d_argparse_closed_pipe_exits_cleanly() -> None:
    """F2: closed stdout/stderr pipes during argparse --help or invalid flags never exit 120."""
    for help_cmd in (
        [sys.executable, "-m", "qt_ltc.cli.qir_canonical", "--help"],
        [sys.executable, "-m", "qt_ltc.cli.main", "--help"],
        [sys.executable, "-m", "qt_ltc.cli.main", "verify", "--help"],
    ):
        r_fd, w_fd = os.pipe()
        os.close(r_fd)
        proc = subprocess.Popen(
            help_cmd,
            cwd=str(REPO_ROOT),
            stdout=w_fd,
            stderr=subprocess.PIPE,
        )
        os.close(w_fd)
        _, err_bytes = proc.communicate(timeout=15)
        assert proc.returncode == 0
        assert err_bytes == b""

    for err_cmd in (
        [sys.executable, "-m", "qt_ltc.cli.qir_canonical", "--not-a-flag"],
        [sys.executable, "-m", "qt_ltc.cli.main", "--not-a-flag"],
    ):
        r_fd, w_fd = os.pipe()
        os.close(r_fd)
        proc = subprocess.Popen(
            err_cmd,
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=w_fd,
        )
        os.close(w_fd)
        out_bytes, _ = proc.communicate(timeout=15)
        assert proc.returncode == 2
        assert b"Exception ignored" not in out_bytes


def test_m5d_phi_completeness_and_duplicate_predecessor_rejected(
    m5d_tmp: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """F3: phi missing a reachable predecessor or duplicating a single-edge pred fails closed."""
    ll_template = GOLDEN_LL.read_text(encoding="utf-8")

    # (a) Diamond entry -> (t_bb, f_bb) -> merge where merge's phi omits %f_bb -> LTC_CFG_MALFORMED
    missing_pred_phi = ll_template.replace(
        "ret ptr %q_comp",
        "br i1 1, label %t_bb, label %f_bb\n\nt_bb:\n  br label %merge\n\n"
        "f_bb:\n  br label %merge\n\nmerge:\n"
        "  %p_miss = phi ptr [ %q_comp, %t_bb ]\n  ret ptr %p_miss",
    )
    missing_pred_p = m5d_tmp / "missing_pred_phi.ll"
    missing_pred_p.write_text(missing_pred_phi, encoding="utf-8")
    assert qir_canonical_main([str(missing_pred_p), "--strip-witness-hash", "--json"]) == 1
    miss_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert miss_payload["diagnostics"][0]["code"] == ErrorCode.LTC_CFG_MALFORMED.value

    # (b) Single entry -> merge edge where phi lists %entry twice -> LTC_CFG_MALFORMED
    dup_pred_phi = ll_template.replace(
        "ret ptr %q_comp",
        "br label %merge\n\nmerge:\n"
        "  %p_dup = phi ptr [ %q_comp, %entry ], [ %q_comp, %entry ]\n  ret ptr %p_dup",
    )
    dup_pred_p = m5d_tmp / "dup_pred_phi.ll"
    dup_pred_p.write_text(dup_pred_phi, encoding="utf-8")
    assert qir_canonical_main([str(dup_pred_p), "--strip-witness-hash", "--json"]) == 1
    dup_payload = cast(dict[str, Any], json.loads(capsys.readouterr().out))
    assert dup_payload["diagnostics"][0]["code"] == ErrorCode.LTC_CFG_MALFORMED.value

    # (c) Valid multi-edge switch targeting %merge twice with identical incoming values passes
    multi_switch_ok = ll_template.replace(
        "ret ptr %q_comp",
        "switch i32 0, label %merge [ i32 1, label %merge ]\n\nmerge:\n"
        "  %p_sw = phi ptr [ %q_comp, %entry ], [ %q_comp, %entry ]\n  ret ptr %p_sw",
    )
    multi_switch_ok_p = m5d_tmp / "multi_switch_ok.ll"
    multi_switch_ok_p.write_text(multi_switch_ok, encoding="utf-8")
    assert qir_canonical_main([str(multi_switch_ok_p), "--strip-witness-hash", "--json"]) == 0
    capsys.readouterr()


_HASHSEED_CANON_SCRIPT = """
import sys
from qt_ltc.cli.qir_canonical import main

sys.exit(main([sys.argv[1], "--strip-witness-hash", "--hash-only"]))
"""


@pytest.mark.determinism
def test_m5d_qir_canonical_determinism_across_pythonhashseed(m5d_tmp: Path) -> None:
    ll_text = GOLDEN_LL.read_text(encoding="utf-8")
    bc_path = m5d_tmp / "golden.bc"
    bc_path.write_bytes(assemble_to_bitcode(ll_text))
    witness_obj = cast(dict[str, Any], json.loads(GOLDEN_WITNESS.read_text(encoding="utf-8")))
    expected = str(witness_obj["verified_qir_hash"])

    observed: list[str] = []
    for hash_seed in ("0", "1", "42", "random"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONIOENCODING"] = "utf-8"
        for target in (GOLDEN_LL, bc_path):
            completed = subprocess.run(
                [sys.executable, "-c", _HASHSEED_CANON_SCRIPT, str(target)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            digest = completed.stdout.strip()
            assert digest == expected
            observed.append(digest)
    assert len(set(observed)) == 1
