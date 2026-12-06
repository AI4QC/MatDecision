"""Generate and verify BLAKE2b and MD5 checksums for MatDecision data and reports.

Scans all regular files under ``data/`` and ``reports/`` (excluding
``reports/CHECKSUMS.txt`` itself and hidden macOS ``.DS_Store`` files),
computes deterministic 64-byte BLAKE2b and 32-char MD5 digests alongside
byte sizes, and writes ``reports/CHECKSUMS.txt``.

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


def hash_file(path: Path) -> tuple[str, str, int]:
    """Compute (blake2b_hex, md5_hex, byte_size) for a single file."""
    b2b = hashlib.blake2b()
    md5 = hashlib.md5()
    size = 0
    with path.open("rb") as handle:
        while chunk := handle.read(CHUNK_SIZE):
            b2b.update(chunk)
            md5.update(chunk)
            size += len(chunk)
    return b2b.hexdigest(), md5.hexdigest(), size


def write_checksums(repo_root: Path, output_path: Path) -> int:
    """Compute hashes for all target files and write reports/CHECKSUMS.txt."""
    files = iter_target_files(repo_root, output_path)
    lines = [
        "# MatDecision data and quantitative results checksums",
        "# Format: <blake2b_hex>\\t<md5_hex>\\t<bytes>\\t<relative_path>",
    ]
    for path in files:
        b2b_hex, md5_hex, size = hash_file(path)
        rel = path.relative_to(repo_root).as_posix()
        lines.append(f"{b2b_hex}\t{md5_hex}\t{size}\t{rel}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return len(files)


def verify_checksums(repo_root: Path, checksum_path: Path) -> tuple[int, list[str]]:
    """Verify every recorded BLAKE2b, MD5, and byte size against disk."""
    errors: list[str] = []
    checked = 0
    for lineno, raw in enumerate(checksum_path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) != 4:
            errors.append(f"Line {lineno}: malformed entry: {raw}")
            continue
        exp_b2b, exp_md5, exp_size_str, rel = parts
        target = repo_root / rel
        if not target.is_file():
            errors.append(f"Missing file: {rel}")
            continue
        actual_b2b, actual_md5, actual_size = hash_file(target)
        if actual_b2b != exp_b2b or actual_md5 != exp_md5 or str(actual_size) != exp_size_str:
            errors.append(
                f"Mismatch for {rel}: expected ({exp_b2b[:12]}..., {exp_md5}, {exp_size_str}), "
                f"got ({actual_b2b[:12]}..., {actual_md5}, {actual_size})"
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
        print(f"Verified {checked} files (BLAKE2b + MD5 + size): OK")
        return 0

    count = write_checksums(args.repo_root.resolve(), args.output.resolve())
    print(f"Wrote {count} checksum entries to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
