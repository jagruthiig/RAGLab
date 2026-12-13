"""Create an atomic ZIP backup of uploaded documents and experiment records."""

from __future__ import annotations

import argparse
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upload-dir", default="data/uploads")
    parser.add_argument("--experiment-dir", default="reports/experiments")
    parser.add_argument("--output-dir", default="backups")
    args = parser.parse_args()
    backup = create_backup(args.upload_dir, args.experiment_dir, args.output_dir)
    print(f"Backup created: {backup}")


if __name__ == "__main__":
    main()
