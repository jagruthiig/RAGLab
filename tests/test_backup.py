from zipfile import ZipFile

from scripts.backup_data import create_backup


def test_backup_contains_uploads_and_experiment_traces(tmp_path):
    uploads = tmp_path / "uploads"
    experiments = tmp_path / "experiments"
    output = tmp_path / "backups"
    (uploads / "nested").mkdir(parents=True)
    (experiments / "traces").mkdir(parents=True)
    (uploads / "nested" / "notes.md").write_text("document", encoding="utf-8")
    (experiments / "traces" / "trace.json").write_text("{}", encoding="utf-8")
    (uploads / ".temporary").write_text("ignore", encoding="utf-8")

    archive_path = create_backup(uploads, experiments, output)

    assert archive_path.is_file()
    with ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {
            "uploads/nested/notes.md",
            "experiments/traces/trace.json",
        }


import pytest
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.restore_data import restore_backup


def test_restore_backup_restores_uploads_and_experiments(tmp_path):
    archive = tmp_path / "backup.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zipped:
        zipped.writestr("uploads/notes.md", "document")
        zipped.writestr("experiments/traces/trace.json", "{}")
    uploads = tmp_path / "restored-uploads"
    experiments = tmp_path / "restored-experiments"

    count = restore_backup(archive, uploads, experiments)

    assert count == 2
    assert (uploads / "notes.md").read_text(encoding="utf-8") == "document"
    assert (experiments / "traces" / "trace.json").read_text(encoding="utf-8") == "{}"


def test_restore_backup_rejects_path_traversal(tmp_path):
    archive = tmp_path / "unsafe.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("uploads/../../outside.txt", "unsafe")
    with pytest.raises(ValueError, match="Unsafe backup path"):
        restore_backup(archive, tmp_path / "uploads", tmp_path / "experiments")
    assert not (tmp_path / "outside.txt").exists()


def test_restore_backup_refuses_overwrite_without_explicit_flag(tmp_path):
    archive = tmp_path / "backup.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.writestr("uploads/notes.md", "new")
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    (uploads / "notes.md").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        restore_backup(archive, uploads, tmp_path / "experiments")
