"""CI smoke tests for checked-in examples/ scripts (offline, zero API keys)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = REPO_ROOT / "examples"
EXAMPLE_SCRIPTS = sorted(p for p in EXAMPLES_DIR.glob("*.py"))


def test_expected_examples_present() -> None:
    names = [p.name for p in EXAMPLE_SCRIPTS]
    assert names == [
        "drop_in_wrapper.py",
        "offline_smoke.py",
        "openai_swap_in.py",
        "private_workload.py",
    ]


@pytest.mark.parametrize("script_path", EXAMPLE_SCRIPTS, ids=lambda p: p.name)
def test_example_imports_cleanly(script_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(f"somm_example_{script_path.stem}", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def test_offline_smoke_runs_end_to_end(tmp_path: Path) -> None:
    script = EXAMPLES_DIR / "offline_smoke.py"
    proc = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"offline_smoke.py failed:\n{proc.stderr}"
    assert "text='pong' provider=stub model=stub-1" in proc.stdout
    assert "ledger: workload=ping calls=1 ok=1" in proc.stdout
