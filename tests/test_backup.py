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
