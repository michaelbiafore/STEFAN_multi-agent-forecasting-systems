#!/usr/bin/env python3
"""Self-test for the Multi-Agent Forecasting workshop.

Run this once after setup to confirm your environment works end to end:

    uv run python selftest.py

It checks, with a clear pass/fail per step:
  1. the system package imports          (import aia_forecaster)
  2. every notebook support module imports (from utils import ...)
  3. the workshop fixtures bundle exists  (dist/workshop-fixtures.zip)
  4. a mock forecast runs to completion   (aia forecast --profile development ...)

Stdlib only. Exits non-zero on the first hard failure so it is safe to
chain in scripts.
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
FIXTURES_ZIP = REPO_ROOT / "dist" / "workshop-fixtures.zip"
VAR_DIR = REPO_ROOT / "var"
DB_PATH = VAR_DIR / "aia.db"

SUPPORT_MODULES = [
    "reproducibility",
    "agent_providers",
    "agent_schemas",
    "agent_tools",
    "agent_research",
    "agent_specialists",
    "agent_pipeline",
    "agent_observability",
    "agent_fixtures",
]

PASS = "✓"  # ✓
FAIL = "✗"  # ✗

_failures: list[str] = []


def ok(msg: str) -> None:
    print(f"  {PASS} {msg}")


def bad(msg: str) -> None:
    print(f"  {FAIL} {msg}")
    _failures.append(msg)


def check_package_import() -> None:
    print("[1/4] System package import")
    try:
        import aia_forecaster  # noqa: F401

        ok("import aia_forecaster")
    except Exception as exc:  # pragma: no cover - diagnostic path
        bad(f"import aia_forecaster failed: {exc!r}")


def check_support_modules() -> None:
    print("[2/4] Notebook support modules (utils/, cwd = notebooks/)")
    # Notebooks import `utils` with their working directory set to notebooks/.
    # Mirror that so the import path matches what students experience.
    if str(NOTEBOOKS_DIR) not in sys.path:
        sys.path.insert(0, str(NOTEBOOKS_DIR))
    try:
        import utils  # noqa: F401
    except Exception as exc:  # pragma: no cover - diagnostic path
        bad(f"import utils failed: {exc!r}")
        return
    for name in SUPPORT_MODULES:
        try:
            __import__(f"utils.{name}")
            ok(f"from utils import {name}")
        except Exception as exc:  # pragma: no cover - diagnostic path
            bad(f"from utils import {name} failed: {exc!r}")


def check_fixtures_present() -> None:
    print("[3/4] Workshop fixtures bundle")
    if FIXTURES_ZIP.is_file():
        ok(f"{FIXTURES_ZIP.relative_to(REPO_ROOT)} exists")
    else:
        bad(f"{FIXTURES_ZIP.relative_to(REPO_ROOT)} is missing")


def ensure_fixtures_unzipped() -> bool:
    """Make sure var/aia.db exists, unzipping the bundle if needed."""
    if DB_PATH.is_file():
        return True
    if not FIXTURES_ZIP.is_file():
        bad("cannot create var/aia.db: fixtures bundle missing")
        return False
    VAR_DIR.mkdir(exist_ok=True)
    try:
        with zipfile.ZipFile(FIXTURES_ZIP) as zf:
            zf.extractall(VAR_DIR)
    except Exception as exc:  # pragma: no cover - diagnostic path
        bad(f"unzip fixtures into var/ failed: {exc!r}")
        return False
    return DB_PATH.is_file()


def check_mock_forecast() -> None:
    print("[4/4] Mock forecast (aia forecast --profile development)")
    if not ensure_fixtures_unzipped():
        bad("var/aia.db unavailable; skipping forecast run")
        return
    ok("var/aia.db present")
    cmd = [
        "aia",
        "forecast",
        "--profile",
        "development",
        "--market",
        "KXFED-27JAN-T3.75",
    ]
    env = dict(os.environ, MPLBACKEND="Agg")
    try:
        proc = subprocess.run(
            cmd,
            cwd=REPO_ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=600,
        )
    except FileNotFoundError:
        bad("`aia` command not found (is the environment synced?)")
        return
    except subprocess.TimeoutExpired:
        bad("mock forecast timed out after 600s")
        return
    if proc.returncode == 0:
        ok("aia forecast --profile development exited 0")
    else:
        bad(f"aia forecast exited {proc.returncode}")
        tail = "\n".join(proc.stdout.splitlines()[-25:])
        print("    --- last 25 lines of output ---")
        for line in tail.splitlines():
            print(f"    {line}")


def main() -> int:
    print("Workshop self-test\n" + "=" * 18)
    check_package_import()
    check_support_modules()
    check_fixtures_present()
    check_mock_forecast()
    print("=" * 18)
    if _failures:
        print(f"SELF-TEST FAILED ({len(_failures)} check(s) failed)")
        return 1
    print("SELF-TEST PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
