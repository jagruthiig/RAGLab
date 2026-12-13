"""Atomic backup and safe restoration for RAGLab runtime data."""

from __future__ import annotations

import argparse
import os
import stat
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile


def create_backup(
    upload_dir: str | Path,
    experiment_dir: str | Path,
    output_dir: str | Path,
) -> Path:
    """Archive persistent runtime data, preserving paths relative to clear roots."""
    uploads = Path(upload_dir)
    experiments = Path(experiment_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = destination / f"raglab-backup-{stamp}.zip"
    handle, temporary_name = tempfile.mkstemp(
        prefix=".raglab-backup-", suffix=".tmp", dir=destination
    )
    os.close(handle)
    temporary = Path(temporary_name)
    try:
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
            for label, root in (("uploads", uploads), ("experiments", experiments)):
                if not root.exists():
                    continue
                for path in sorted(root.rglob("*")):
                    if path.is_file() and not path.is_symlink() and not path.name.startswith("."):
                        archive.write(path, Path(label) / path.relative_to(root))
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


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
            root = roots[relative.parts[0]]
            target = root.joinpath(*relative.parts[1:]).resolve()
            if target != root and root not in target.parents:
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


def backup_main() -> None:
    parser = argparse.ArgumentParser(description="Create a RAGLab runtime backup ZIP.")
    parser.add_argument("--upload-dir", default="data/uploads")
    parser.add_argument("--experiment-dir", default="reports/experiments")
    parser.add_argument("--output-dir", default="backups")
    args = parser.parse_args()
    backup = create_backup(args.upload_dir, args.experiment_dir, args.output_dir)
    print(f"Backup created: {backup}")


def restore_main() -> None:
    parser = argparse.ArgumentParser(description="Safely restore a RAGLab backup ZIP.")
    parser.add_argument("archive", help="Path to a RAGLab backup ZIP")
    parser.add_argument("--upload-dir", default="data/uploads")
    parser.add_argument("--experiment-dir", default="reports/experiments")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    count = restore_backup(
        args.archive, args.upload_dir, args.experiment_dir, overwrite=args.overwrite
    )
    print(f"Restored {count} file(s).")
