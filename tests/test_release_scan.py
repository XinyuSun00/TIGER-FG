"""Regression checks for release scanning without embedding real sensitive values."""
import importlib.util
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("release_scan", ROOT / "scripts/check_release.py")
SCAN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(SCAN)


def test_scan_detects_generated_absolute_paths(tmp_path):
    content = repr(str((tmp_path / "model.pt").resolve()))
    findings = SCAN.scan_text("model.py", content)
    assert any("absolute" in label for _, _, label in findings)
    assert all(content not in str(item) for item in findings)


def test_scan_detects_structured_credentials():
    content = json.dumps(dict([("password", "example-credential")]))
    findings = SCAN.scan_text("settings.json", content)
    assert any(label == "credential assignment" for _, _, label in findings)
    assert all("example-credential" not in str(item) for item in findings)


def test_scan_rejects_non_public_endpoints():
    from urllib.parse import urlunsplit
    content = urlunsplit(("https", "service.invalid", "", "", ""))
    findings = SCAN.scan_text("settings.txt", content)
    assert any("endpoint" in label for _, _, label in findings)


def test_scan_includes_untracked_sources(tmp_path):
    (tmp_path / "new.py").write_text("print('public source')\n", encoding="utf-8")
    count, findings = SCAN.scan_source(tmp_path, ["private-identity"])
    assert count == 1 and findings == []
    count, findings = SCAN.scan_source(tmp_path, ["public source"])
    assert count == 1 and findings[0][2] == "forbidden identity or term"


def test_archive_content_and_metadata_are_scanned(tmp_path):
    archive = tmp_path / "source.zip"
    content = json.dumps(dict([("password", "example-credential")]))
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("source/settings.json", content)
        handle.comment = b"example metadata"
    count, findings = SCAN.scan_archive(archive, [])
    assert count == 1
    assert any(label == "credential assignment" for _, _, label in findings)
    assert any(label == "archive comment" for _, _, label in findings)
