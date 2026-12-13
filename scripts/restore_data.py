"""Safely restore a RAGLab runtime ZIP backup into data directories."""

from __future__ import annotations

import argparse
import os
import stat
import tempfile
from pathlib import Path, PurePosixPath
from zipfile import ZipFile


def restore_backup(
    archive_path: str | Path,
    upload_dir: str | Path,
    experiment_dir: str | Path,
    *,
    overwrite: bool = False,
) -> int:
    """Restore only uploads/ and experiments/ entries; reject unsafe ZIP paths."""
    roots = {
        "uploads": Path(upload_dir).resolve(),
        "experiments": Path(experiment_dir).resolve(),
    }
    restored = 0
    with ZipFile(archive_path) as archive:
        entries = []
        for info in archive.infolist():
            relative = PurePosixPath(info.filename)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError(f"Unsafe backup path: {info.filename}")
            if relative.parts[0] not in roots or len(relative.parts) < 2:
                raise ValueError(f"Unexpected backup path: {info.filename}")
            mode = info.external_attr >> 16
            if stat.S_ISLNK(mode):
                raise ValueError(f"Symbolic links are not allowed: {info.filename}")
            if not info.is_dir():
                entries.append((info, relative))

        for info, relative in entries:
            target = roots[relative.parts[0]].joinpath(*relative.parts[1:]).resolve()
            if target != roots[relative.parts[0]] and roots[relative.parts[0]] not in target.parents:
                raise ValueError(f"Backup path escapes destination: {info.filename}")
            if target.exists() and not overwrite:
                raise FileExistsError(f"Refusing to overwrite existing file: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            handle, temporary_name = tempfile.mkstemp(
                prefix=f".{target.name}.", suffix=".restore", dir=target.parent
            )
            try:
                with os.fdopen(handle, "wb") as output, archive.open(info) as source:
                    while block := source.read(1024 * 1024):
                        output.write(block)
                os.replace(temporary_name, target)
            finally:
                Path(temporary_name).unlink(missing_ok=True)
            restored += 1
    return restored


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", help="Path to a RAGLab backup ZIP")
    parser.add_argument("--upload-dir", default="data/uploads")
    parser.add_argument("--experiment-dir", default="reports/experiments")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    count = restore_backup(
        args.archive, args.upload_dir, args.experiment_dir, overwrite=args.overwrite
    )
    print(f"Restored {count} file(s).")


if __name__ == "__main__":
    main()
