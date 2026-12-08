"""Verify Z3 SMT-LIB2 invariant proofs."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

PROOFS_DIR = Path(__file__).parent
PROOFS = ("split_sum.smt2", "qc_crop.smt2", "lab2im_pad.smt2")


@pytest.mark.parametrize("filename", PROOFS)
def test_z3_proof_is_unsat(filename: str) -> None:
    """Every negated invariant obligation must return ``unsat`` from Z3."""
    z3 = shutil.which("z3")
    if z3 is None:
        pytest.skip("z3 binary not found on PATH")
    result = subprocess.run(
        [z3, "-T:15", "-smt2", str(PROOFS_DIR / filename)],
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert lines, f"Expected Z3 output from {filename}"
    assert all(line == "unsat" for line in lines), f"Unexpected Z3 output: {result.stdout}"
