"""Inspect, verify and restore data using repository-relative paths and SHA-256."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def target(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Expected a repository-relative path: {relative}")
    result = root / path
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes repository: {relative}")
    return result


def valid(path: Path, record: dict) -> bool:
    return (path.is_file() and path.stat().st_size == record["bytes"]
            and sha256(path) == record["sha256"])


def fetch(path: Path, record: dict) -> str:
    if path.exists():
        if valid(path, record):
            return "already_verified"
        raise ValueError("Existing file differs from manifest; it was not overwritten.")
    url = record.get("url")
    if not url or not url.startswith("https://"):
        raise ValueError("No public HTTPS source; copy this optional cache from the data bundle.")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as stream:
            temporary = Path(stream.name)
            request = urllib.request.Request(url, headers={"User-Agent": "MatDecision-data/1.0"})
            with urllib.request.urlopen(request, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
        if not valid(temporary, record):
            raise ValueError("Downloaded bytes or SHA-256 differ from the manifest.")
        # Exclusive creation prevents replacing a file created during the download.
        with path.open("xb") as output, temporary.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                output.write(chunk)
        return "downloaded_verified"
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["status", "verify", "fetch"])
    parser.add_argument("--group", choices=["matbench", "jarvis", "discovery", "prepared"])
    parser.add_argument("--all", action="store_true", help="Include optional prepared caches.")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/manifest.json")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    records = [r for r in manifest["files"] if
               (args.group == r["group"] if args.group else args.all or r["required"])]
    failed = 0
    total = 0
    for record in records:
        try:
            path = target(ROOT, record["path"])
            if args.command == "status":
                result = "present" if path.is_file() else "missing"
            elif args.command == "verify":
                result = "verified" if valid(path, record) else "MISSING_OR_MISMATCH"
            else:
                result = fetch(path, record)
            if result in {"missing", "MISSING_OR_MISMATCH"}:
                failed += 1
            total += record["bytes"]
            print(f"{result:22s} {record['path']}", flush=True)
        except (OSError, ValueError) as exc:
            failed += 1
            print(f"ERROR {record['path']}: {exc}", flush=True)
    print(f"files={len(records)} bytes={total} failed={failed}")
    return int(failed != 0)


if __name__ == "__main__":
    raise SystemExit(main())
