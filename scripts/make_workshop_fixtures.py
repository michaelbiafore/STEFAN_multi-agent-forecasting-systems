#!/usr/bin/env python3
"""Build the workshop fixture bundle.

Curates a small, real slice of the production database (a handful of markets
with their full agent traces) plus the LLM/search caches, so a freshly cloned
repo can replay real runs offline — no keys, no network.

The bundle is a downloadable artifact (NOT committed to git; var/ and *.db are
gitignored, and the full db is 277 MB). This script is the reproducible recipe.

Usage:
    uv run python scripts/make_workshop_fixtures.py \
        --source var/aia.db --out dist/workshop-fixtures

Produces:
    <out>/aia.db            curated db (chosen markets + their runs/traces)
    <out>/llm_cache/        copied whole (guarantees cache-replay coverage)
    <out>/search_cache/     copied whole
    <out>.zip               the shippable bundle

Then a student does:  unzip workshop-fixtures.zip -d var/
"""
from __future__ import annotations

import argparse
import shutil
import sqlite3
import subprocess
from pathlib import Path

# Markets curated for the workshop: the Fed-funds Jan-2027 question is the
# Lightning-Lesson "dossier" hero (the 0.78 -> 0.52 supervisor catch); the rest
# give macro variety (rates, inflation, curve, jobs) with long daily series for
# the "forecast tracks the news flow" view.
WORKSHOP_MARKETS = [
    "KXFED-27JAN-T3.75",        # hero — the LL dossier market
    "KXFED-27APR-T3.00",
    "KXPCECORE-26APR-T0.3",
    "KX10Y2Y-26DEC31-T1.00",
    "KXPAYROLLS-26SEP-T60000",
]

# Tables to curate and the column that carries the market_id string.
CHILD_TABLES = ["forecasts", "forecast_runs", "price_snapshots", "evaluations"]


def build_db(source: Path, out_db: Path, max_runs: int | None) -> None:
    out_db.parent.mkdir(parents=True, exist_ok=True)
    if out_db.exists():
        out_db.unlink()

    # 1. Recreate the full schema (PKs, indexes) in the fixture db.
    schema = subprocess.run(
        ["sqlite3", str(source), ".schema"], capture_output=True, text=True, check=True
    ).stdout
    dst = sqlite3.connect(out_db)
    dst.executescript(schema)
    dst.commit()

    # 2. Copy the chosen markets and their children from the source.
    dst.execute("ATTACH DATABASE ? AS full", (str(source),))
    placeholders = ",".join("?" for _ in WORKSHOP_MARKETS)

    dst.execute(
        f"INSERT INTO markets SELECT * FROM full.markets "
        f"WHERE market_id IN ({placeholders})",
        WORKSHOP_MARKETS,
    )
    for table in CHILD_TABLES:
        cols = [r[1] for r in dst.execute(f"PRAGMA table_info({table})")]
        if "market_id" not in cols:
            continue
        dst.execute(
            f"INSERT INTO {table} SELECT * FROM full.{table} "
            f"WHERE market_id IN ({placeholders})",
            WORKSHOP_MARKETS,
        )

    # 3. Optional cap: keep the most-recent N runs per market (traces are heavy,
    #    ~100 KB each). Keeps the bundle lean while preserving a real series.
    if max_runs is not None:
        for mkt in WORKSHOP_MARKETS:
            dst.execute(
                "DELETE FROM forecast_runs WHERE market_id = ? AND run_id NOT IN "
                "(SELECT run_id FROM forecast_runs WHERE market_id = ? "
                " ORDER BY ts DESC LIMIT ?)",
                (mkt, mkt, max_runs),
            )
        # prune forecasts whose run was dropped
        dst.execute(
            "DELETE FROM forecasts WHERE run_id NOT IN (SELECT run_id FROM forecast_runs)"
        )

    dst.commit()
    dst.execute("VACUUM")
    dst.commit()

    # report
    for t in ["markets", "forecasts", "forecast_runs", "price_snapshots"]:
        n = dst.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
        print(f"  {t}: {n}")
    dst.close()
    print(f"  db size: {out_db.stat().st_size / 1e6:.1f} MB")


def copy_caches(repo: Path, out: Path) -> None:
    for name in ["llm_cache", "search_cache"]:
        src = repo / "var" / name
        if not src.exists():
            print(f"  WARN: {src} missing — replay coverage will be partial")
            continue
        dst = out / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(src, dst)
        size = sum(f.stat().st_size for f in dst.rglob("*") if f.is_file())
        print(f"  {name}: {len(list(dst.rglob('*')))} files, {size / 1e6:.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="var/aia.db", type=Path)
    ap.add_argument("--out", default="dist/workshop-fixtures", type=Path)
    ap.add_argument("--max-runs", type=int, default=30,
                    help="max recent runs/market (None to keep all)")
    ap.add_argument("--no-cache", action="store_true", help="skip copying caches")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    out = args.out
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    print("Building curated db…")
    build_db(args.source, out / "aia.db", args.max_runs)
    if not args.no_cache:
        print("Copying caches…")
        copy_caches(repo, out)

    print("Zipping…")
    archive = shutil.make_archive(str(out), "zip", root_dir=out)
    print(f"Done: {archive} ({Path(archive).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
