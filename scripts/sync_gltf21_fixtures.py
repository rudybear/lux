#!/usr/bin/env python3
"""Sync the shared glTF 2.1 conformance fixtures into tests/fixtures/gltf-2.1/.

Source of truth: <gltf-interactivity>/fixtures/gltf-2.1/ (generated there by
scripts/gen-gltf21-fixtures.mjs). Never edit the synced copy by hand: re-run this
script. It replaces the destination wholesale and records the source repo commit
in tests/fixtures/gltf-2.1/SOURCE_COMMIT.

Usage: python3 scripts/sync_gltf21_fixtures.py [--source DIR_OR_REPO] [--check]
  --source  repo root (containing fixtures/gltf-2.1) or the fixtures dir itself.
            Default: $GLTF_INTERACTIVITY_REPO or ~/sources/gltf-interactivity.
  --check   exit 1 if the destination differs from the source (no writes).
"""
import argparse
import filecmp
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEST = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "gltf-2.1"


def find_fixtures(src: Path) -> Path:
    for cand in (src, src / "fixtures" / "gltf-2.1"):
        if (cand / "manifest.json").is_file():
            return cand
    sys.exit(f"no manifest.json under {src}")


def git_head(path: Path) -> str:
    try:
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(path), "status", "--porcelain", "--", str(path)], text=True).strip()
        return head + (" (source tree has uncommitted changes)" if dirty else "")
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=os.environ.get(
        "GLTF_INTERACTIVITY_REPO", str(Path.home() / "sources" / "gltf-interactivity")))
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    src = find_fixtures(Path(args.source).expanduser())
    commit = git_head(src)
    if args.check:
        tmp_ok = DEST.is_dir() and trees_equal_ignoring_marker(src, DEST)
        print("up to date" if tmp_ok else "DIFFERS from source")
        return 0 if tmp_ok else 1
    if DEST.exists():
        shutil.rmtree(DEST)
    shutil.copytree(src, DEST)
    (DEST / "SOURCE_COMMIT").write_text(commit + "\nsource: " + str(src) + "\n")
    print(f"synced {src} -> {DEST} @ {commit}")
    return 0


def trees_equal_ignoring_marker(src: Path, dest: Path) -> bool:
    cmp = filecmp.dircmp(src, dest, ignore=["SOURCE_COMMIT"])
    if cmp.left_only or cmp.right_only:
        return False
    _, mismatch, errors = filecmp.cmpfiles(src, dest, cmp.common_files, shallow=False)
    if mismatch or errors:
        return False
    return all(trees_equal_ignoring_marker(src / d, dest / d) for d in cmp.common_dirs)


if __name__ == "__main__":
    sys.exit(main())
