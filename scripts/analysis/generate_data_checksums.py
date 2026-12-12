"""Generate and verify SHA-256 checksums for MatDecision data and reports.

Scans all regular files under ``data/`` and ``reports/`` (excluding
``reports/CHECKSUMS.txt`` itself and hidden macOS ``.DS_Store`` files),
computes SHA-256 digests, and writes ``reports/CHECKSUMS.txt`` in standard
``sha256sum`` format.

Usage:
    python scripts/analysis/generate_data_checksums.py
    python scripts/analysis/generate_data_checksums.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = REPO_ROOT / "reports" / "CHECKSUMS.txt"
TARGET_DIRS = ("data", "reports")
CHUNK_SIZE = 1024 * 1024


def iter_target_files(repo_root: Path, output_path: Path) -> list[Path]:
    """Return sorted regular files under data/ and reports/, excluding CHECKSUMS.txt."""
    resolved_output = output_path.resolve()
    files: list[Path] = []
    for folder in TARGET_DIRS:
        base = repo_root / folder
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            if path.name == ".DS_Store" or path.resolve() == resolved_output:
                continue
            files.append(path)
    return sorted(files, key=lambda p: p.relative_to(repo_root).as_posix())


def hash_file(path: Path) -> str:
    """Compute the SHA-256 hex digest for a single file."""
    sha256 = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            sha256.update(chunk)
    return sha256.hexdigest()


def write_checksums(repo_root: Path, output_path: Path) -> int:
    """Compute SHA-256 hashes for all target files and write reports/CHECKSUMS.txt."""
    files = iter_target_files(repo_root, output_path)
    lines = [
        f"{hash_file(path)}  {path.relative_to(repo_root).as_posix()}"
        for path in files
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(files)


def verify_checksums(repo_root: Path, checksum_path: Path) -> tuple[int, list[str]]:
    """Verify every recorded SHA-256 digest against disk."""
    errors: list[str] = []
    checked = 0
    for lineno, raw in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "  " not in line:
            errors.append(f"Line {lineno}: malformed entry: {raw}")
            continue
        exp_sha256, rel = line.split("  ", 1)
        target = repo_root / rel
        if not target.is_file():
            errors.append(f"Missing file: {rel}")
            continue
        actual_sha256 = hash_file(target)
        if actual_sha256 != exp_sha256:
            errors.append(
                f"Mismatch for {rel}: expected {exp_sha256[:12]}..., got {actual_sha256[:12]}..."
            )
        checked += 1
    return checked, errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--verify", action="store_true", help="Verify existing checksums file")
    args = parser.parse_args()

    if args.verify:
        checked, errors = verify_checksums(args.repo_root.resolve(), args.output.resolve())
        if errors:
            for err in errors:
                print(f"ERROR: {err}")
            return 1
        print(f"Verified {checked} files (SHA-256): OK")
        return 0

    count = write_checksums(args.repo_root.resolve(), args.output.resolve())
    print(f"Wrote {count} checksum entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
