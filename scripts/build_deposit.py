#!/usr/bin/env python3
"""One curated archive of the repository for a manual deposit, without the files whose licence is not settled.

    python scripts/build_deposit.py --rev v0.1.0 --out dist-deposit

An archive that Zenodo makes from a GitHub release is the whole snapshot of the tag. Leaving a file out of
the wheel or the sdist does not leave it out of that. While ``scripts/pending_permission.txt`` names files,
use the archive this script writes, and do not switch the automatic integration on for the repository.

The archive holds the tracked files of one commit, minus the files of the list and the working notes in
``docs/development``. ``LEFT_OUT.txt`` inside it names them. The same commit gives the same bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PENDING = "scripts/pending_permission.txt"
NOTES = "docs/development/"
NEVER = ("POTCAR", "WAVECAR", "CHGCAR", "qmof.csv")


def pending(text: str) -> list[str]:
    """The paths of the list; what follows a # is a comment."""
    return [path for line in text.splitlines() if (path := line.split("#")[0].strip())]


def git(*arguments: str) -> bytes:
    return subprocess.run(["git", *arguments], cwd=ROOT, check=True, capture_output=True).stdout


def build(rev: str, out: Path) -> tuple[Path, list[str], list[str]]:
    commit = git("rev-parse", f"{rev}^{{commit}}").decode().strip()
    when = git("show", "-s", "--format=%cd", "--date=format:%Y %m %d %H %M %S", commit).decode().split()
    stamp = tuple(int(x) for x in when)
    with tarfile.open(fileobj=io.BytesIO(git("-c", "core.autocrlf=false", "archive", commit))) as tar:
        files = {m.name: tar.extractfile(m).read() for m in tar.getmembers() if m.isfile()}  # type: ignore[union-attr]
    listed = pending(files[PENDING].decode("utf-8"))
    unknown = [path for path in listed if path not in files]
    if unknown:
        raise SystemExit(f"build_deposit: the list names files that the commit does not hold: {unknown}")
    left = sorted(p for p in files if p in listed or p.startswith(NOTES))
    kept = {p: body for p, body in files.items() if p not in left}
    forbidden = [p for p in kept if Path(p).name.startswith(NEVER) and not p.endswith(".spec")]
    if forbidden:
        raise SystemExit(f"build_deposit: files that must never be distributed: {forbidden}")
    note = "\n".join(
        [
            f"This archive holds the files of commit {commit} of",
            "https://github.com/humbertogn-coder/mofsift, except those below. Working notes are left out",
            "because no user needs them; the others because the licence of their source is not settled",
            f"({PENDING}).",
            "",
            *left,
            "",
        ]
    )
    kept["LEFT_OUT.txt"] = note.encode()
    out.mkdir(parents=True, exist_ok=True)
    name = f"mofsift-{commit[:12]}"
    target = out / f"{name}-curated.zip"
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(kept):
            info = zipfile.ZipInfo(f"{name}/{path}", date_time=stamp)  # type: ignore[arg-type]
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, kept[path])
    return target, sorted(kept), left


def main() -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--rev", default="HEAD", help="commit or tag (default: HEAD)")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    target, kept, left = build(args.rev, args.out)
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    print(f"{target}: {len(kept)} files, {len(left)} left out\nsha256 {digest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
