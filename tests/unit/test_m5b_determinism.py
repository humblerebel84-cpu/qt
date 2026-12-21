from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from qt_ltc.core.jcs_hash import canonicalize_jcs, sha256_jcs
from qt_ltc.sim import (
    CommitSeamEvent,
    DefectEvent,
    HeraldEvent,
    RerouteCompleteEvent,
    SimConfig,
    SimEvent,
    VerdictLateEvent,
    simulate,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
GOLDEN_MLIR = REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.mlir"
GOLDEN_WITNESS = (
    REPO_ROOT / "tests" / "fixtures" / "valid" / "distributed_t_gadget_tail.witness.json"
)

_SUBPROCESS_DETERMINISM_SCRIPT = """
import sys
from pathlib import Path

from qt_ltc.core.jcs_hash import sha256_jcs
from qt_ltc.sim import (
    BufferTickEvent,
    CommitSeamEvent,
    DefectEvent,
    EpochRequestEvent,
    HeraldEvent,
    OpenWindow,
    ProfileMismatchEvent,
    RerouteCompleteEvent,
    SimConfig,
    VerdictLateEvent,
    simulate,
)

mlir_text = Path("tests/fixtures/valid/distributed_t_gadget_tail.mlir").read_text(encoding="utf-8")
witness_text = Path("tests/fixtures/valid/distributed_t_gadget_tail.witness.json").read_text(
    encoding="utf-8"
)

clean_res = simulate(mlir_text, witness_text, config=SimConfig(branch_policy="seeded", seed=42))

stress = [
    (0, HeraldEvent(cycle=0, f0=0.985)) for _ in range(155)
] + [
    (1, HeraldEvent(cycle=1, f0=0.50)),
    (2, HeraldEvent(cycle=2, f0=0.94)),
    (3, BufferTickEvent(cycle=3)),
    (4, CommitSeamEvent(cycle=4, seam_d=9, component_id=0)),
    (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
    (
        7,
        ProfileMismatchEvent(
            cycle=7,
            component_id=0,
            faster=True,
            new_profile_hash="sha256:hashseed_check",
            new_D_buf_cyc=12,
            oldest_open_window_depth=9,
        ),
    ),
    (10, RerouteCompleteEvent(cycle=10, component_id=0)),
    (15, VerdictLateEvent(cycle=15, component_id=0, delta=(), w=25)),
    (
        25,
        EpochRequestEvent(
            cycle=25,
            component_id=0,
            epoch_id=5,
            open_windows=(OpenWindow(window_id=1, issued_depth=1, d_eps_drop=0.0005),),
        ),
    ),
]
stress_res = simulate(
    mlir_text,
    witness_text,
    stress_events=stress,
    config=SimConfig(branch_policy="worst_case", seed=7),
)

clean_digest = sha256_jcs(clean_res.to_audit_log())
stress_digest = sha256_jcs(stress_res.to_audit_log())
sys.stdout.write(f"{clean_digest}|{stress_digest}")
"""


@pytest.mark.determinism
def test_m5b_in_process_jcs_repeatability_determinism() -> None:
    mlir_text = GOLDEN_MLIR.read_text(encoding="utf-8")
    witness_text = GOLDEN_WITNESS.read_text(encoding="utf-8")
    stress: list[tuple[int, SimEvent]] = [
        (0, HeraldEvent(cycle=0, f0=0.985)) for _ in range(153)
    ] + [
        (1, CommitSeamEvent(cycle=1, seam_d=9, component_id=0)),
        (5, DefectEvent(cycle=5, component_id=0, delta_new=(1,), fault_class="data")),
        (10, RerouteCompleteEvent(cycle=10, component_id=0)),
        (15, VerdictLateEvent(cycle=15, component_id=0, delta=(), w=25)),
    ]

    r1 = simulate(mlir_text, witness_text, stress_events=stress, config=SimConfig(seed=11))
    r2 = simulate(mlir_text, witness_text, stress_events=stress, config=SimConfig(seed=11))
    jcs1 = canonicalize_jcs(r1.to_audit_log())
    jcs2 = canonicalize_jcs(r2.to_audit_log())
    assert jcs1 == jcs2
    assert sha256_jcs(r1.to_audit_log()) == sha256_jcs(r2.to_audit_log())


@pytest.mark.determinism
def test_m5b_cross_pythonhashseed_sha256_jcs_determinism() -> None:
    digests_by_seed: list[tuple[str, str]] = []
    for hash_seed in ("0", "1", "42", "random"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        completed = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_DETERMINISM_SCRIPT],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.returncode == 0, completed.stderr
        clean_hex, stress_hex = completed.stdout.strip().split("|")
        assert clean_hex.startswith("sha256:")
        assert stress_hex.startswith("sha256:")
        digests_by_seed.append((clean_hex, stress_hex))

    first_clean, first_stress = digests_by_seed[0]
    for clean_hex, stress_hex in digests_by_seed[1:]:
        assert clean_hex == first_clean
        assert stress_hex == first_stress
